"""Windows Direct3D video layer with the compositor interface of GLVideoLayer."""

from __future__ import annotations

import logging
import math
import time
from typing import NamedTuple

from kitogl._qt import QRect, Qt, QTimer, Signal, _gui
from kitogl.d3d11_device import Device
from kitogl.geometry import DIRECTIONS, eased

_LOG = logging.getLogger(__name__)
EXCLUSIVE_RETRY = 6  # presents between attempts at exclusive full screen (100 ms at 60 Hz)
EXCLUSIVE_PATIENCE = 60  # presents before the layer gives up on it (one second at 60 Hz)


def _user32():
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32")
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.SetForegroundWindow.argtypes = (wintypes.HWND,)
    user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    return user32


def _borrow_foreground(hwnd):
    """Makes `hwnd` the foreground window when another process owns it; returns that window, to give it back."""
    import ctypes
    import os
    from ctypes import wintypes

    try:
        user32 = _user32()
        foreground = user32.GetForegroundWindow()
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(foreground, ctypes.byref(pid))
        if not foreground or pid.value == os.getpid() or not user32.SetForegroundWindow(hwnd):
            return None
        return foreground
    except (OSError, AttributeError):
        return None


def _give_back_foreground(window):
    if window:
        try:
            _user32().SetForegroundWindow(window)
        except (OSError, AttributeError):
            pass


def _foreground_owner():
    """Which process owns the foreground window (`this process` or a process id), for the log."""
    import ctypes
    from ctypes import wintypes

    try:
        user32 = ctypes.WinDLL("user32")
        user32.GetForegroundWindow.restype = wintypes.HWND
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(user32.GetForegroundWindow(), ctypes.byref(pid))
        import os

        return "this process" if pid.value == os.getpid() else f"process {pid.value}"
    except (OSError, AttributeError):
        return "unknown"


class Scene(NamedTuple):
    picture: object = None
    image: object = None
    ink: object = None
    snapshot: object = None


class Composition(NamedTuple):
    destination: Scene
    source: Scene = Scene()
    amount: float = 1.0
    effect: int = 0
    direction: tuple = (0.0, 0.0)
    softness: float = 0.0
    text_only: bool = False


class D3D11VideoLayer(_gui.QWindow):
    """Presents the scene through a flip-model Direct3D swap chain on a native child."""

    failed = Signal()
    scene_presented = Signal()
    presentation_tick = Signal(float, float)
    frameSwapped = Signal()

    def __init__(self, parent):
        super().__init__()
        self.setFlags(Qt.FramelessWindowHint | Qt.WindowDoesNotAcceptFocus | Qt.WindowTransparentForInput)
        self._top_level = int(parent.winId())  # where an exclusive full-screen swap chain has to live
        self.setParent(parent.windowHandle())
        self.renderer_name = "Direct3D 11"
        self.frames_drawn = 0
        self.broken = False
        self._leaving = False
        self._device = None
        self._source = self._outgoing_source = None
        self._text = self._outgoing_text = (None, None)
        self._waiting = self._hold = self._static = False
        self._scene_image = self._spec = self._clock = None
        self._text_only = self._snapshot_active = False
        self._snapshot = None
        self._snapshot_text_only = False
        self._last = None
        self._notify = False
        self.first_frame_prepared = False
        self._startup_started = None
        self._startup_intervals = 0
        self._vsync = True
        # Exclusive full screen: wanted (the caller allows it), and how the attempts went. While it is wanted the swap
        # chain is made on the top-level window; refused for EXCLUSIVE_PATIENCE presents, the layer goes back to a
        # composed swap chain on its own child window for good (never a mode switch in the middle of a video).
        self._exclusive_wanted = False
        self.exclusive_result = 0  # DXGI's answer to the last attempt
        self._exclusive_tries = 0
        self._presents_since_try = 0
        self._rate = 60.0
        self._output_fps = 0
        self._previous = None
        self._epoch = None
        self._refresh_count = 0
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setTimerType(Qt.PreciseTimer)
        self._timer.timeout.connect(self._render)

    def devicePixelRatioF(self):  # noqa: N802 - same surface interface as the widget
        return self.devicePixelRatio()

    def set_presentation_rate(self, rate):
        self._rate = rate

    def set_output_fps(self, fps):
        self._output_fps = fps

    def set_vsync(self, enabled):
        enabled = bool(enabled)
        if self._vsync != enabled:
            self._reset_clock()
            self._vsync = enabled

    def set_exclusive(self, enabled):
        """Allows exclusive full screen (with VSync). Takes effect when the swap chain is made, before it exists."""
        if self._device is None:
            self._exclusive_wanted = bool(enabled)

    @property
    def exclusive(self):
        return self._device is not None and self._device.exclusive

    def _exclusive_target(self):
        return self._exclusive_wanted and self._vsync

    def exposeEvent(self, event):  # noqa: N802 - Qt
        if self.isExposed():
            self.request_animation_frame()
        else:
            self._timer.stop()
            self._reset_clock()

    def resizeEvent(self, event):  # noqa: N802 - Qt
        self.request_animation_frame()

    def request_animation_frame(self):
        if self.isExposed() and not self.broken and not self._leaving and not self._timer.isActive():
            self._timer.start(0)

    def set_picture_source(self, source):
        self._source = source

    def set_waiting_for_picture(self, waiting):
        self._waiting = waiting

    def hold_current_picture(self):
        self._hold = True

    def set_static_destination(self, enabled):
        self._static = enabled
        self._hold = False

    def set_text(self, image, ink):
        self._text = (image, QRect(ink) if ink is not None else None)

    def set_outgoing_video(self, source, text):
        self._outgoing_source = source
        self._outgoing_text = text or (None, None)

    def set_scene_transition(self, source, spec=None, clock=None, text_only=False, snapshot=False):
        self._scene_image, self._spec, self._clock = source, spec, clock
        self._text_only, self._snapshot_active = text_only, snapshot
        self._notify = False

    def notify_on_scene_swap(self):
        self._notify = True

    def current_text(self):
        return self._text

    def static_image(self):
        return self._text[0] if self._static else None

    @property
    def snapshot_video(self):
        return self._snapshot is not None and self._snapshot_text_only

    def capture_scene(self):
        if self.broken or self._device is None or self._last is None:
            return False
        try:
            last = self._last
            text_only = last.text_only and last.destination.picture is not None
            prefix = "text-snapshot" if text_only else "snapshot"
            slot = prefix + ("-b" if self._snapshot == prefix + "-a" else "-a")
            target = self._device.scene_target(slot)
            if text_only:
                self._device.bind(target, clear=True)
                self._device.mix_text(last.source, last.destination, last.amount, last.effect,
                                      last.direction, last.softness)
            else:
                self._draw(last, target)
            self._snapshot = slot
            self._snapshot_text_only = text_only
            return True
        except Exception:
            _LOG.warning("Direct3D scene capture failed", exc_info=True)
            return False

    def _composition(self):
        picture = None if self._static or self._source is None else self._source()
        source = self._outgoing_source() if self._outgoing_source is not None else None
        if self._hold or (self._waiting and source is None):
            return self._last
        if self._waiting:
            return Composition(Scene(source, *self._outgoing_text))
        destination = Scene(picture, *self._text)
        if self._clock is None or self._spec is None:
            return Composition(destination)
        amount = eased(self._clock())
        spec = self._spec
        snapshot = self._snapshot if self._snapshot_active else None
        source_scene = Scene(snapshot=snapshot) if snapshot else (
            Scene(source, *self._outgoing_text) if source is not None else Scene(image=self._scene_image))
        kind = 1 if spec.kind == "wipe" else 2 if spec.kind == "push" else 0
        return Composition(destination, source_scene, amount, kind, DIRECTIONS[spec.direction], spec.softness,
                           self._text_only and (snapshot is None or self._snapshot_text_only))

    def _draw_scene(self, scene):
        device = self._device
        if scene.snapshot is not None:
            device.draw_view(device.scene_target(scene.snapshot).view)
        else:
            if scene.picture is not None:
                device.draw_video(scene.picture)
            device.draw_image(scene.image, scene.ink, blend=scene.ink is not None)

    def _draw(self, composition, destination):
        device = self._device
        if composition.amount >= 1.0:
            device.bind(destination, clear=composition.destination.picture is None)
            self._draw_scene(composition.destination)
            return
        if composition.text_only and composition.destination.picture is not None:
            device.bind(destination)
            device.draw_video(composition.destination.picture)
            device.mix_text(composition.source, composition.destination, composition.amount, composition.effect,
                            composition.direction, composition.softness)
            return
        second = device.scene_target("incoming")
        if composition.effect == 0:
            # A dissolve needs just the composed incoming scene as a texture.
            device.bind(second, clear=True, opaque=True)
            self._draw_scene(composition.destination)
            device.bind(destination, clear=composition.source.picture is None, opaque=True)
            self._draw_scene(composition.source)
            device.draw_view(second.view, opacity=composition.amount)
            return
        first = device.scene_target("outgoing")
        device.bind(first, clear=True)
        self._draw_scene(composition.source)
        device.bind(second, clear=True)
        self._draw_scene(composition.destination)
        device.bind(destination)
        device.mix(first, second, composition.amount, composition.effect, composition.direction, composition.softness)

    def _reset_clock(self):
        self._epoch = self._previous = None
        self._refresh_count = 0

    def _prepare_device(self):
        if self._device is None:
            exclusive = self._exclusive_target()
            self._device = Device(self._top_level if exclusive else int(self.winId()), waitable=not exclusive)
            self._exclusive_tries = self._presents_since_try = 0
        ratio = self.devicePixelRatio()
        size = (round(self.width() * ratio), round(self.height() * ratio))
        if size != self._device.size:
            self._snapshot = None
            self._device.resize(*size)

    def prepare_first_frame(self):
        """Draw the bootstrap frame while the parent is hidden, before playback starts."""
        if self._device is not None or self.broken or min(self.width(), self.height()) <= 0:
            return
        composition = self._composition()
        if composition is None or composition.destination.picture is None:
            return
        try:
            self._prepare_device()
            self._draw(composition, self._device.back)
            self.first_frame_prepared = True
        except Exception:
            self._fail()

    def _startup_ready(self, now, previous, refresh):
        if not self.first_frame_prepared:
            return True
        if not self._vsync:
            self.first_frame_prepared = False
            return True
        if self._startup_started is None:
            self._startup_started = now
        # DXGI can take several refreshes to establish a visible flip chain. Repeat the
        # first picture until two intervals are regular. Bound the hold on a slow display.
        interval = 0 if previous is None else (now - previous) * refresh
        self._startup_intervals = self._startup_intervals + 1 if 0.5 <= interval <= 1.5 else 0
        if self._startup_intervals < 2 and now - self._startup_started < 0.3:
            return False
        self.first_frame_prepared = False
        return True

    def _render(self):
        if self.broken or not self.isExposed() or min(self.width(), self.height()) <= 0:
            return
        try:
            screen = self.screen()
            refresh = max(1.0, screen.refreshRate()) if screen is not None else 60.0
            self._prepare_device()
            if not self._device.wait_for_frame():
                self._timer.start(1)
                return
            if not self._try_exclusive():
                self._prepare_device()  # refused for good: a composed swap chain on the child window
            now = time.perf_counter()
            previous = self._previous
            if self._vsync:
                refreshes = 1 if self._previous is None else max(1, round((now - self._previous) * refresh))
                self._previous = now
            elif self._epoch is None:
                self._epoch = now
                refreshes = 1
            else:
                current = round((now - self._epoch) * refresh)
                refreshes = max(0, current - self._refresh_count)
                self._refresh_count = current
            was_prepared = self.first_frame_prepared
            if self._startup_ready(now, previous, refresh) and (not self._waiting or self._outgoing_source is not None):
                self.presentation_tick.emit(1 if was_prepared else refreshes, refresh)
            composition = self._composition()
            if composition is None:
                return
            self._draw(composition, self._device.back)
            self._device.present(self._vsync)
            self._last = composition
            self.frames_drawn += 1
            self.frameSwapped.emit()
            if self._notify:
                self._notify = False
                self.scene_presented.emit()
            moving = composition.destination.picture is not None or self._clock is not None or self._waiting
            if moving and self.isExposed():
                delay = 0
                if not self._vsync:
                    rate = self._output_fps or (refresh if self._clock is not None else self._rate)
                    delay = max(0, math.ceil((now + 1.0 / rate - time.perf_counter()) * 1000))
                self._timer.start(delay)
            else:
                self._reset_clock()
        except Exception:
            self._fail()

    def _try_exclusive(self):
        """Enters exclusive full screen once the output is on the screen. False when it gave up (device dropped).

        Tried on the first visible present and again every EXCLUSIVE_RETRY presents: DXGI answers
        NOT_CURRENTLY_AVAILABLE now and then right after the window appears. After EXCLUSIVE_PATIENCE presents it gives
        up and the layer presents composed from then on, on its own child window, as without exclusive mode.
        """
        device = self._device
        if device.exclusive or device.swap_flags or not self._exclusive_target():
            return True
        due = self._presents_since_try >= EXCLUSIVE_RETRY or self._exclusive_tries == 0
        self._presents_since_try += 1
        if not due:
            return True
        if self._exclusive_tries * EXCLUSIVE_RETRY >= EXCLUSIVE_PATIENCE:
            # A warning: composed, the picture can lose frames on a busy GPU, and the reason has to reach a log.
            _LOG.warning("exclusive full screen refused %d times (0x%08X, foreground window: %s): presenting composed",
                         self._exclusive_tries, self.exclusive_result & 0xFFFFFFFF, _foreground_owner())
            self._exclusive_wanted = False
            self._snapshot = self._last = None
            device.close()
            self._device = None
            return False
        self._exclusive_tries += 1
        self._presents_since_try = 0
        # DXGI answers NOT_CURRENTLY_AVAILABLE while another process owns the foreground window: in SimpleWorship the
        # control window (its own process) always did, and the output stayed composed and lost frames. The layer's
        # window takes the foreground for the switch only and gives it straight back; the process that had it has to
        # allow that (AllowSetForegroundWindow). Once exclusive, losing the foreground did not end it (measured).
        previous = _borrow_foreground(self._top_level)
        try:
            self.exclusive_result = device.enter_exclusive()
        finally:
            _give_back_foreground(previous)
        if device.exclusive:
            self._snapshot = None  # the scene targets were dropped with the buffers
            _LOG.info("exclusive full screen after %d attempt(s)", self._exclusive_tries)
        return True

    def _fail(self):
        if not self.broken:
            self.broken = True
            self.first_frame_prepared = False
            _LOG.warning("Direct3D rendering failed", exc_info=True)
            self._timer.stop()
            QTimer.singleShot(0, self.failed.emit)

    def prepare_to_hide(self):
        if self._leaving or self._device is None or not self.isExposed():
            return
        self._leaving = True
        self._timer.stop()
        self._device.leave_exclusive()  # the desktop comes back before anything else changes
        # Let the desktop compositor take back the monitor before we destroy the flip surface.
        if self.height() > 1:
            self.setGeometry(self.geometry().adjusted(0, 0, 0, -1))
            import ctypes
            try:
                ctypes.WinDLL("dwmapi").DwmFlush()
            except OSError:
                _LOG.debug("DWM flush unavailable while hiding the output")

    def trim(self):
        self._last = self._snapshot = None
        if self._device is not None:
            self._device.trim()

    def release(self):
        self._timer.stop()
        self._last = self._snapshot = None
        if self._device is not None:
            self._device.close()
            self._device = None

