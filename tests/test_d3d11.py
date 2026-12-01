"""The Direct3D 11 layer (Windows only). Nothing here is shown on the screen."""

from __future__ import annotations

import ctypes as ct
import sys
import unittest
from unittest import mock

WINDOWS = sys.platform == "win32"


@unittest.skipUnless(WINDOWS, "Direct3D 11 is Windows only")
class DeviceTests(unittest.TestCase):
    def setUp(self) -> None:
        from kitogl import d3d11_device

        self.native = d3d11_device

    def test_overlay_is_uploaded_as_qt_stores_it(self) -> None:
        # Converting the overlay to RGBA and copying it twice cost 11.5 ms (35 ms peaks) of the drawing thread for a
        # 2350x456 stanza on a Radeon 610M. Premultiplied ARGB32 is B, G, R, A in memory: Direct3D reads it as it is.
        from kitogl._qt import _gui

        native = self.native
        app = _gui.QGuiApplication.instance() or _gui.QGuiApplication([])  # noqa: F841 - QImage needs one
        try:
            device = native.Device(0)
        except OSError as error:
            self.skipTest(str(error))
        self.addCleanup(device.close)
        device.size = (4, 2)
        image = _gui.QImage(4, 2, _gui.QImage.Format_ARGB32_Premultiplied)
        image.fill(_gui.QColor(200, 100, 30))
        with mock.patch.object(native.ct, "create_string_buffer", wraps=ct.create_string_buffer) as copy:
            view = device._cached_image(image)
        copy.assert_not_called()
        target = device.scene_target("text-snapshot-test")  # 8-bit RGBA: exact channels
        device.bind(target, clear=True)
        device.draw_view(view)

        class Mapped(ct.Structure):
            _fields_ = [("data", native.PTR), ("pitch", native.UINT), ("depth", native.UINT)]

        desc = native.TextureDesc(4, 2, 1, 1, native.RGBA8, 1, 0, 3, 0, 0x20000, 0)
        staging = native.create(device.device, 5, "readback texture", ct.byref(desc), None)
        self.addCleanup(native.release, staging)
        native.method(device.context, 47, None, native.PTR, native.PTR)(device.context, staging, target.texture)
        mapped = Mapped()
        map_resource = native.method(device.context, 14, native.HR, native.PTR, native.UINT, native.UINT,
                                     native.UINT, ct.POINTER(Mapped))
        native.check(map_resource(device.context, staging, 0, 1, 0, ct.byref(mapped)), "readback")
        try:
            pixel = tuple(ct.string_at(mapped.data, 4))
        finally:
            native.method(device.context, 15, None, native.PTR, native.UINT)(device.context, staging, 0)
        self.assertEqual(pixel, (200, 100, 30, 255))

    def _read_pixel(self, device, target):
        native = self.native

        class Mapped(ct.Structure):
            _fields_ = [("data", native.PTR), ("pitch", native.UINT), ("depth", native.UINT)]

        desc = native.TextureDesc(*device.size, 1, 1, native.RGBA8, 1, 0, 3, 0, 0x20000, 0)
        staging = native.create(device.device, 5, "readback texture", ct.byref(desc), None)
        self.addCleanup(native.release, staging)
        native.method(device.context, 47, None, native.PTR, native.PTR)(device.context, staging, target.texture)
        mapped = Mapped()
        map_resource = native.method(device.context, 14, native.HR, native.PTR, native.UINT, native.UINT,
                                     native.UINT, ct.POINTER(Mapped))
        native.check(map_resource(device.context, staging, 0, 1, 0, ct.byref(mapped)), "readback")
        try:
            return tuple(ct.string_at(mapped.data, 4))
        finally:
            native.method(device.context, 15, None, native.PTR, native.UINT)(device.context, staging, 0)

    def test_a_retained_overlay_leaves_the_video_side_transparent(self) -> None:
        # Video fading to Black, interrupted halfway: the retained overlay is black at half coverage, premultiplied,
        # so the live video drawn under it shows through at half strength.
        from kitogl import d3d11_layer
        from kitogl._qt import _gui

        app = _gui.QGuiApplication.instance() or _gui.QGuiApplication([])  # noqa: F841
        try:
            device = self.native.Device(0)
        except OSError as error:
            self.skipTest(str(error))
        self.addCleanup(device.close)
        device.size = (4, 2)
        layer = d3d11_layer.D3D11VideoLayer.__new__(d3d11_layer.D3D11VideoLayer)
        layer._device = device
        red = _gui.QImage(4, 2, _gui.QImage.Format_ARGB32_Premultiplied)
        red.fill(_gui.QColor(255, 0, 0))
        target = device.scene_target("overlay-a")
        for still, expected in ((d3d11_layer.Scene(), (0, 0, 0, 128)), (d3d11_layer.Scene(image=red), (128, 0, 0, 128))):
            with self.subTest(expected=expected):
                composition = d3d11_layer.Composition(still, d3d11_layer.Scene(picture=object()), amount=0.5)
                d3d11_layer.D3D11VideoLayer._draw_overlay(layer, composition, target)
                pixel = self._read_pixel(device, target)
                for value, wanted in zip(pixel, expected):
                    self.assertAlmostEqual(value, wanted, delta=2)
                # The two screen-sized helpers of the capture are given back at once (66 MB at 4K).
                self.assertEqual(set(device.targets), {"overlay-a"})

    def test_trimming_gives_back_the_scene_textures(self) -> None:
        # Screen-sized, and on integrated graphics (the Radeon 610M) they come out of the system's RAM.
        try:
            device = self.native.Device(0)
        except OSError as error:
            self.skipTest(str(error))
        self.addCleanup(device.close)
        device.size = (4, 2)
        for key in ("incoming", "outgoing", "overlay-a", "snapshot-b"):
            device.scene_target(key)
        device.trim()
        self.assertEqual(device.targets, {})

    def _hidden_window(self) -> int:
        from ctypes import wintypes

        user32 = ct.WinDLL("user32")
        user32.CreateWindowExW.restype = wintypes.HWND
        user32.CreateWindowExW.argtypes = (wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                                           ct.c_int, ct.c_int, ct.c_int, ct.c_int, wintypes.HWND, wintypes.HMENU,
                                           wintypes.HINSTANCE, wintypes.LPVOID)
        user32.DestroyWindow.argtypes = (wintypes.HWND,)
        hwnd = user32.CreateWindowExW(0, "STATIC", "kitogl test", 0, 0, 0, 64, 64, None, None, None, None)
        if not hwnd:
            self.skipTest("no native window")
        self.addCleanup(user32.DestroyWindow, hwnd)
        return hwnd

    def test_composed_swap_chain_lets_three_frames_wait(self) -> None:
        # With two, a 4K60 frame's GPU work (shared with the decoder and DWM) sometimes missed its refresh.
        native = self.native
        try:
            device = native.Device(self._hidden_window())
            self.addCleanup(device.close)
            device.resize(64, 64)
        except OSError as error:
            self.skipTest(str(error))
        desc = native.SwapDesc()
        native.check(native.method(device.swap, 18, native.HR, ct.POINTER(native.SwapDesc))(
            device.swap, ct.byref(desc)), "swap chain description")
        swap = native.query(device.swap, native.SWAP_CHAIN_2, "IDXGISwapChain2")
        self.addCleanup(native.release, swap)
        latency = native.UINT()
        native.check(native.method(swap, 32, native.HR, ct.POINTER(native.UINT))(swap, ct.byref(latency)), "latency")
        self.assertEqual((desc.buffers, latency.value), (4, 3))

    def test_a_swap_chain_meant_for_exclusive_full_screen_has_no_waitable_object(self) -> None:
        # DXGI refuses exclusive full screen (DXGI_ERROR_INVALID_CALL) to a swap chain with the waitable object.
        native = self.native
        try:
            device = native.Device(self._hidden_window(), waitable=False)
            self.addCleanup(device.close)
            device.resize(64, 64)
        except OSError as error:
            self.skipTest(str(error))
        self.assertEqual(device.swap_flags, 0)
        self.assertIsNone(device.frame_ready_handle)
        self.assertTrue(device.wait_for_frame())
        self.assertFalse(device.exclusive)


@unittest.skipUnless(WINDOWS, "Direct3D 11 is Windows only")
class LayerTests(unittest.TestCase):
    def setUp(self) -> None:
        from kitogl import d3d11_layer
        from kitogl._qt import _gui

        self.module = d3d11_layer
        self.app = _gui.QGuiApplication.instance() or _gui.QGuiApplication([])
        self.parent = _gui.QWindow()
        self.addCleanup(self.parent.destroy)
        self.parent.resize(64, 64)
        self.layer = d3d11_layer.D3D11VideoLayer(_Holder(self.parent))
        self.addCleanup(self.layer.destroy)
        self.layer.resize(64, 64)
        # The tests must never move the real foreground window.
        self.real_borrow = d3d11_layer._borrow_foreground
        for name, value in (("_borrow_foreground", None), ("_give_back_foreground", None)):
            patcher = mock.patch.object(d3d11_layer, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_exclusive_swap_chain_is_on_the_top_level_window(self) -> None:
        layer = self.layer
        for wanted, hwnd, waitable in ((True, layer._top_level, False), (False, int(layer.winId()), True)):
            with mock.patch.object(self.module, "Device") as device_class:
                device_class.return_value.size = (0, 0)
                layer._device = None
                layer.set_exclusive(wanted)
                layer._prepare_device()
                device_class.assert_called_once_with(hwnd, waitable=waitable)
            layer._device = None

    def test_the_foreground_is_borrowed_for_the_switch_and_given_back(self) -> None:
        # DXGI refused exclusive full screen (NOT_CURRENTLY_AVAILABLE) every time while the control window of another
        # process owned the foreground; the output stayed composed and lost ~29% of its frames.
        layer, module = self.layer, self.module
        layer.set_exclusive(True)
        order = []
        device = mock.Mock(exclusive=False, swap_flags=0)
        device.enter_exclusive.side_effect = lambda: order.append("enter") or 0
        layer._device = device
        with mock.patch.object(module, "_borrow_foreground", side_effect=lambda hwnd: order.append(("borrow", hwnd))
                               or 1234) as borrow, \
                mock.patch.object(module, "_give_back_foreground",
                                  side_effect=lambda window: order.append(("give back", window))):
            layer._try_exclusive()
        borrow.assert_called_once_with(layer._top_level)
        self.assertEqual(order, [("borrow", layer._top_level), "enter", ("give back", 1234)])

    def test_borrowing_does_nothing_when_this_process_has_the_foreground(self) -> None:
        import ctypes
        import os

        user32 = mock.Mock()
        user32.GetForegroundWindow.return_value = 55

        def owner(window, pid):
            ctypes.cast(pid, ctypes.POINTER(ctypes.c_ulong))[0] = os.getpid()

        user32.GetWindowThreadProcessId.side_effect = owner
        with mock.patch.object(self.module, "_user32", return_value=user32):
            self.assertIsNone(self.real_borrow(77))
        user32.SetForegroundWindow.assert_not_called()

        def other_owner(window, pid):
            ctypes.cast(pid, ctypes.POINTER(ctypes.c_ulong))[0] = os.getpid() + 1

        user32.GetWindowThreadProcessId.side_effect = other_owner
        user32.SetForegroundWindow.return_value = 1
        with mock.patch.object(self.module, "_user32", return_value=user32):
            self.assertEqual(self.real_borrow(77), 55)  # the window to give the foreground back to
        user32.SetForegroundWindow.assert_called_once_with(77)

    def test_interrupted_scene_keeps_its_stills_over_the_live_video(self) -> None:
        # A full snapshot froze the video on one picture for the whole next transition; starting from whole scenes
        # instead made the half-mixed picture jump when Logo or a stanza was pressed again in the middle of a fade.
        layer, module = self.layer, self.module
        layer._device = mock.Mock()
        playing = object()
        video, still = module.Scene(picture=playing), module.Scene(image=object())
        for source, destination in ((video, still), (still, video)):
            with self.subTest(source=source):
                layer._device.reset_mock()
                layer._snapshot = None
                layer._last = module.Composition(destination, source, amount=0.5)
                self.assertTrue(layer.capture_scene())
                self.assertEqual(layer._snapshot, "overlay-a")
                self.assertTrue(layer.snapshot_video)  # the caller keeps the video's source alive
                layer._device.draw_video.assert_not_called()  # the video is not baked into the retained picture
                # The next transition starts from the retained stills drawn over the video that is still moving.
                layer.set_picture_source(lambda: playing)
                layer.set_outgoing_video(None, None)
                layer.set_scene_transition(None, mock.Mock(kind="fade", direction="left", softness=0.0),
                                           lambda: 0.0, snapshot=True)
                self.assertEqual(layer._composition().source, module.Scene(playing, snapshot="overlay-a"))

    def test_two_moving_videos_or_a_push_start_from_whole_scenes(self) -> None:
        layer, module = self.layer, self.module
        layer._device = mock.Mock()
        video, still = module.Scene(picture=object()), module.Scene(image=object())
        for composition in (module.Composition(video, module.Scene(picture=object()), amount=0.5),
                            module.Composition(still, video, amount=0.5, effect=2)):
            with self.subTest(composition=composition):
                layer._last = composition
                self.assertFalse(layer.capture_scene())
        layer._device.scene_target.assert_not_called()

    def test_repeated_capture_before_present_does_not_overwrite_its_source(self) -> None:
        layer, module = self.layer, self.module
        layer._device = mock.Mock()
        for text_only in (False, True):
            with self.subTest(text_only=text_only):
                prefix = "text-snapshot" if text_only else "snapshot"
                source = prefix + "-a"
                target = prefix + "-b"
                layer._snapshot = source
                destination = module.Scene(picture=object()) if text_only else module.Scene(image=object())
                layer._last = module.Composition(destination, module.Scene(snapshot=source), amount=0.4,
                                                 effect=1, direction=(-1, 0), text_only=text_only)
                layer._device.reset_mock()
                with mock.patch.object(layer, "_draw") as draw:
                    self.assertTrue(layer.capture_scene())
                    self.assertTrue(layer.capture_scene())
                self.assertEqual(layer._device.scene_target.call_args_list, [mock.call(target), mock.call(target)])
                if text_only:
                    self.assertEqual(layer._device.mix_text.call_count, 2)
                else:
                    self.assertEqual(draw.call_count, 2)


    def test_fast_composed_presents_advance_at_the_outputs_refresh_rate(self) -> None:
        layer, module = self.layer, self.module
        device = mock.Mock(exclusive=False)
        device.wait_for_vblank.return_value = False  # DXGI cannot tell the blank: the remainder is carried
        picture = mock.Mock()
        composition = module.Composition(module.Scene(picture))
        screen = mock.Mock()
        screen.refreshRate.return_value = 60.0
        advances = []
        layer.presentation_tick.connect(lambda count, rate: advances.append(count))
        layer._device = device

        # The desktop running at 180 Hz can let a swap chain on the 60 Hz TV present three times per TV refresh.
        with mock.patch.object(layer, "isExposed", return_value=True), \
                mock.patch.object(layer, "screen", return_value=screen), \
                mock.patch.object(layer, "_prepare_device"), mock.patch.object(layer, "_try_exclusive"), \
                mock.patch.object(layer, "_composition", return_value=composition), mock.patch.object(layer, "_draw"), \
                mock.patch.object(module.time, "perf_counter") as now:
            for index in range(181):
                now.return_value = index / 180
                layer._render()
        self.assertFalse(layer.broken)
        self.assertEqual(sum(advances), 61)

    def test_a_composed_chain_presents_once_per_vertical_blank_of_its_monitor(self) -> None:
        # The TV said 60 Hz and ran at 59.94: carrying the remainder from one present to the next made a present
        # count 0 or 2 refreshes now and then (a repeated or a skipped picture on the screen). Woken by the TV's own
        # vertical blank, every present is one refresh, whatever the jitter of the wake-up.
        layer, module = self.layer, self.module
        device = mock.Mock(swap_flags=1, exclusive=False)
        device.wait_for_vblank.return_value = True
        layer._device = device
        composition = module.Composition(module.Scene(picture=object()))
        screen = mock.Mock()
        screen.refreshRate.return_value = 60.0
        advances = []
        layer.presentation_tick.connect(lambda count, rate: advances.append(count))
        jitter = (0.0, 0.0008, -0.0006, 0.0003, -0.0009)
        with mock.patch.object(layer, "isExposed", return_value=True), \
                mock.patch.object(layer, "screen", return_value=screen), \
                mock.patch.object(layer, "_prepare_device"), mock.patch.object(layer, "_try_exclusive"), \
                mock.patch.object(layer, "_composition", return_value=composition), mock.patch.object(layer, "_draw"), \
                mock.patch.object(layer._timer, "start") as timer, mock.patch.object(module.time, "perf_counter") as now:
            for index in range(1200):
                now.return_value = index / 59.94 + jitter[index % len(jitter)]
                layer._render()
        self.assertFalse(layer.broken)
        self.assertEqual(device.wait_for_vblank.call_count, 1200)
        self.assertEqual(set(advances), {1})
        self.assertEqual(timer.call_args.args[0], 0)  # the blank is the pacing: no timer aimed between refreshes

    def test_exclusive_presents_count_one_refresh_each_and_do_not_wait_twice(self) -> None:
        # Measured on the Samsung in exclusive mode: intervals of 17.5 and then 15.5 ms counted 2 and 0 refreshes.
        layer, module = self.layer, self.module
        device = mock.Mock(swap_flags=0, exclusive=True)
        layer._device = device
        screen = mock.Mock()
        screen.refreshRate.return_value = 60.0
        advances = []
        layer.presentation_tick.connect(lambda count, rate: advances.append(count))
        jitter = (0.0, 0.0008, -0.0012, 0.0003, -0.0009)
        with mock.patch.object(layer, "isExposed", return_value=True), \
                mock.patch.object(layer, "screen", return_value=screen), \
                mock.patch.object(layer, "_prepare_device"), mock.patch.object(layer, "_try_exclusive"), \
                mock.patch.object(layer, "_composition",
                                  return_value=module.Composition(module.Scene(picture=object()))), \
                mock.patch.object(layer, "_draw"), mock.patch.object(layer._timer, "start"), \
                mock.patch.object(module.time, "perf_counter") as now:
            for index in range(1200):
                now.return_value = index / 59.94 + jitter[index % len(jitter)]
                layer._render()
        device.wait_for_vblank.assert_not_called()  # Present waits for it in exclusive mode
        self.assertEqual(device.present.call_count, 1200)
        self.assertEqual(set(advances), {1})

    def test_a_60_hz_startup_releases_the_first_picture_with_fast_composed_presents(self) -> None:
        layer, module = self.layer, self.module
        layer.first_frame_prepared = True
        layer._device = mock.Mock(exclusive=False)
        layer._device.wait_for_vblank.return_value = False  # fast composed presents with no blank to wait for
        picture = mock.Mock()
        composition = module.Composition(module.Scene(picture))
        screen = mock.Mock()
        screen.refreshRate.return_value = 60.0
        layer.presentation_tick.connect(lambda count, rate: advances.append(count))
        advances = []

        with mock.patch.object(layer, "isExposed", return_value=True), \
                mock.patch.object(layer, "screen", return_value=screen), \
                mock.patch.object(layer, "_prepare_device"), mock.patch.object(layer, "_try_exclusive"), \
                mock.patch.object(layer, "_composition", return_value=composition), mock.patch.object(layer, "_draw"), \
                mock.patch.object(module.time, "perf_counter") as now:
            for index in range(7):
                now.return_value = index / 180
                layer._render()
        self.assertFalse(layer.first_frame_prepared)
        self.assertEqual(sum(advances), 1)

    def test_losing_exclusive_full_screen_goes_on_composed_without_failing(self) -> None:
        # A window put over the output took exclusive full screen away and the next Present failed with
        # DXGI_ERROR_INVALID_CALL: the layer failed, the output flashed black and the video started again.
        layer, module = self.layer, self.module
        screen = mock.Mock()
        screen.refreshRate.return_value = 60.0
        failed = []
        layer.failed.connect(lambda: failed.append(True))
        for how in ("present",):
            with self.subTest(how=how):
                layer.set_exclusive(True)
                device = mock.Mock(exclusive=True, swap_flags=0)
                device.is_exclusive.return_value = how != "state"
                if how == "present":
                    device.present.side_effect = OSError("DXGI Present failed (0x887A0001)")
                layer._device = device

                def composed():
                    if layer._device is None:  # what the real one makes: a composed swap chain on the child
                        layer._device = mock.Mock(exclusive=False, swap_flags=1)

                with mock.patch.object(layer, "isExposed", return_value=True), \
                        mock.patch.object(layer, "screen", return_value=screen), \
                        mock.patch.object(layer, "_prepare_device", side_effect=composed), \
                        mock.patch.object(layer, "_try_exclusive", return_value=True), \
                        mock.patch.object(layer, "_composition",
                                          return_value=module.Composition(module.Scene(picture=object()))), \
                        mock.patch.object(layer, "_draw"), mock.patch.object(layer._timer, "start"):
                    layer._render()
                self.app.processEvents()
                self.assertFalse(layer.broken)
                self.assertEqual(failed, [])
                device.close.assert_called_once_with()
                self.assertFalse(layer._exclusive_target())  # composed from now on, on the child window
                self.assertTrue(layer.exclusive_lost)  # the application can skip the next attempt there

    def test_a_full_screen_state_that_reads_windowed_does_not_rebuild_the_swap_chain(self) -> None:
        # Right after the switch GetFullscreenState answered FALSE while Present still worked (RTX 2060 SUPER):
        # rebuilding the swap chain on that answer put a second black flash on the TV when the output came on.
        layer, module = self.layer, self.module
        screen = mock.Mock()
        screen.refreshRate.return_value = 60.0
        device = mock.Mock(exclusive=True, swap_flags=0)
        device.is_exclusive.return_value = False
        layer._device = device
        with mock.patch.object(layer, "isExposed", return_value=True), \
                mock.patch.object(layer, "screen", return_value=screen), \
                mock.patch.object(layer, "_prepare_device"), \
                mock.patch.object(layer, "_try_exclusive", return_value=True), \
                mock.patch.object(layer, "_composition",
                                  return_value=module.Composition(module.Scene(picture=object()))), \
                mock.patch.object(layer, "_draw"), mock.patch.object(layer._timer, "start"):
            layer._render()
        device.close.assert_not_called()
        device.present.assert_called_once_with(True)

    def test_failed_exclusive_switch_falls_back_without_retrying(self) -> None:
        layer = self.layer
        layer.set_exclusive(True)
        device = mock.Mock(exclusive=False, swap_flags=0)
        device.enter_exclusive.return_value = 0x80004005 - (1 << 32)  # E_FAIL on the RTX 2060 SUPER
        layer._device = device

        self.assertFalse(layer._try_exclusive())
        device.enter_exclusive.assert_called_once_with()
        device.close.assert_called_once_with()
        self.assertFalse(layer._exclusive_target())

    def test_refused_exclusive_is_tried_again_then_given_up_for_a_composed_child(self) -> None:
        layer, module = self.layer, self.module
        layer.set_exclusive(True)
        refused = 0x887A0022 - (1 << 32)  # DXGI_ERROR_NOT_CURRENTLY_AVAILABLE
        device = mock.Mock(exclusive=False, swap_flags=0)
        device.enter_exclusive.return_value = refused
        layer._device = device
        presents = 0
        while layer._try_exclusive():
            presents += 1
            self.assertLess(presents, 1000)
        self.assertEqual(device.enter_exclusive.call_count, module.EXCLUSIVE_PATIENCE // module.EXCLUSIVE_RETRY)
        device.close.assert_called_once_with()
        self.assertIsNone(layer._device)
        self.assertFalse(layer._exclusive_target())

        granted = mock.Mock(exclusive=False, swap_flags=0)

        def grant():
            if granted.enter_exclusive.call_count == 2:
                granted.exclusive = True
                return 0
            return refused

        granted.enter_exclusive.side_effect = grant
        layer.set_exclusive(True)
        layer._device = granted
        layer._exclusive_tries = layer._presents_since_try = 0
        for _ in range(200):
            self.assertTrue(layer._try_exclusive())
        self.assertEqual(granted.enter_exclusive.call_count, 2)


class _Holder:
    """What `D3D11VideoLayer` asks of its parent: a native window id and the QWindow."""

    def __init__(self, window) -> None:
        self._window = window

    def winId(self):  # noqa: N802 - Qt's name
        return self._window.winId()

    def windowHandle(self):  # noqa: N802 - Qt's name
        return self._window


if __name__ == "__main__":
    unittest.main()
