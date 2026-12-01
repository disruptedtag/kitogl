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
