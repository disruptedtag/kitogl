"""Direct3D 11 drawing and presentation for the Windows video layer."""

from __future__ import annotations

import ctypes as ct
import time
from collections import OrderedDict, deque
from ctypes import wintypes as wt
from uuid import UUID

from kitogl.geometry import cover_geometry

PTR = ct.c_void_p
UINT = ct.c_uint
HR = ct.c_long
OUT = ct.POINTER(PTR)

RGBA8, RGB10, NV12, P010, BGRA8 = 28, 24, 103, 104, 87
BIND_SHADER, BIND_TARGET, BIND_CONSTANTS = 8, 32, 4

SHADERS = b"""
cbuffer Draw : register(b0) {
    float4 crop;
    float4 levels;
    float4 coefficients;
    float4 effect;
};
Texture2DArray<float> y_plane : register(t0);
Texture2DArray<float2> uv_plane : register(t1);
Texture2D<float4> first_image : register(t2);
Texture2D<float4> second_image : register(t3);
Texture2DArray<float> v_plane : register(t4);
SamplerState linear_sampler : register(s0);
struct Pixel { float4 pos : SV_Position; float2 uv : TEXCOORD0; };

Pixel vertex(uint id : SV_VertexID) {
    Pixel pixel;
    float2 corner = float2((id << 1) & 2, id & 2);
    pixel.uv = corner;
    pixel.pos = float4(corner * float2(2, -2) + float2(-1, 1), 0, 1);
    return pixel;
}

float4 video(Pixel pixel) : SV_Target {
    float2 coordinate = lerp(crop.xy, crop.zw, pixel.uv);
    float3 sample_position = float3(coordinate, 0);
    float y = (y_plane.Sample(linear_sampler, sample_position) - levels.x) * levels.y;
    float2 uv = uv_plane.Sample(linear_sampler, sample_position);
    if (effect.x != 0) uv.y = v_plane.Sample(linear_sampler, sample_position);
    uv = (uv - levels.z) * levels.w;
    return float4(saturate(float3(y + coefficients.x * uv.y,
                                 y - dot(coefficients.yz, uv),
                                 y + coefficients.w * uv.x)), 1);
}

float4 image(Pixel pixel) : SV_Target {
    return first_image.Sample(linear_sampler, pixel.uv) * effect.x;
}

float4 mix_scene(Pixel pixel) : SV_Target {
    float amount = effect.x;
    float2 direction = effect.zw;
    if (effect.y == 2) {
        float2 outgoing = pixel.uv - direction * amount;
        float2 incoming = pixel.uv + direction * (1 - amount);
        return all(incoming >= 0) && all(incoming <= 1)
            ? second_image.Sample(linear_sampler, incoming)
            : first_image.Sample(linear_sampler, outgoing);
    }
    if (effect.y == 1) {
        float2 from_edge = lerp(1 - pixel.uv, pixel.uv, step(0, direction));
        float position = dot(abs(direction), from_edge);
        float softness = levels.x;
        amount = softness > 0
            ? 1 - smoothstep(amount * (1 + softness) - softness, amount * (1 + softness), position)
            : step(position, amount);
    }
    return lerp(first_image.Sample(linear_sampler, pixel.uv),
                second_image.Sample(linear_sampler, pixel.uv), amount);
}

float4 text_sample(Texture2D<float4> source, float4 rectangle, float2 pixel) {
    float2 uv = (pixel - rectangle.xy) / max(rectangle.zw, 1);
    if (all(rectangle.zw > 0) && all(uv >= 0) && all(uv < 1))
        return source.Sample(linear_sampler, uv);
    return float4(0, 0, 0, 0);
}

float4 mix_text(Pixel pixel) : SV_Target {
    float amount = effect.x;
    float2 direction = effect.zw;
    float2 from_pos = pixel.pos.xy;
    float2 to_pos = from_pos;
    if (effect.y == 2) {
        from_pos -= direction * coefficients.xy * amount;
        to_pos += direction * coefficients.xy * (1 - amount);
    }
    float4 from_text = text_sample(first_image, crop, from_pos);
    float4 to_text = text_sample(second_image, levels, to_pos);
    if (effect.y == 2)
        return to_text + from_text * (1 - to_text.a);
    if (effect.y == 1) {
        float2 screen_uv = pixel.pos.xy / coefficients.xy;
        float2 from_edge = lerp(1 - screen_uv, screen_uv, step(0, direction));
        float position = dot(abs(direction), from_edge);
        float softness = coefficients.z;
        amount = softness > 0
            ? 1 - smoothstep(amount * (1 + softness) - softness, amount * (1 + softness), position)
            : step(position, amount);
    }
    return lerp(from_text, to_text, amount);
}

"""


class Guid(ct.Structure):
    _fields_ = [("value", ct.c_ubyte * 16)]

    @classmethod
    def parse(cls, value: str):
        return cls((ct.c_ubyte * 16).from_buffer_copy(UUID(value).bytes_le))


FACTORY = Guid.parse("50c83a1c-e072-4c48-87b0-3630fa36a6d0")
TEXTURE = Guid.parse("6f15aaf2-d208-4e89-9ab4-489535d34f9c")
RESOURCE = Guid.parse("035f3ab4-482e-4e50-b41f-8a7f8bd8960b")
DXGI_DEVICE = Guid.parse("54ec77fa-1377-44e6-8c32-88fd5f44c84c")
SWAP_CHAIN_2 = Guid.parse("a8be2ac4-199f-4946-b331-79599fb98de7")
FRAME_LATENCY_WAITABLE_OBJECT = 64
# Presents DXGI may queue ahead of the screen, and one buffer more for the one being drawn. With two, a 4K60 frame on
# the Radeon 610M had about two refreshes for its GPU work, shared with the decoder and the desktop compositor, and
# missed one refresh in 50-70 every few seconds (AV1: 56-69 jumps in 20 s). With three, the same runs had none.
FRAME_LATENCY = 3
SWAP_BUFFERS = FRAME_LATENCY + 1


class TextureDesc(ct.Structure):
    _fields_ = [(name, UINT) for name in (
        "width", "height", "levels", "slices", "format", "samples", "quality", "usage", "bind", "cpu", "misc",
    )]


class ViewDesc(ct.Structure):
    _fields_ = [(name, UINT) for name in ("format", "dimension", "first", "second", "third", "fourth")]


class SwapDesc(ct.Structure):
    _fields_ = [(name, UINT) for name in (
        "width", "height", "format", "stereo", "samples", "quality", "usage", "buffers", "scaling",
        "effect", "alpha", "flags",
    )]


class Viewport(ct.Structure):
    _fields_ = [(name, ct.c_float) for name in ("x", "y", "width", "height", "near", "far")]


class SamplerDesc(ct.Structure):
    _fields_ = [(name, UINT) for name in ("filter", "u", "v", "w")] + [
        ("bias", ct.c_float), ("anisotropy", UINT), ("compare", UINT), ("border", ct.c_float * 4),
        ("min_lod", ct.c_float), ("max_lod", ct.c_float),
    ]


class BufferDesc(ct.Structure):
    _fields_ = [(name, UINT) for name in ("size", "usage", "bind", "cpu", "misc", "stride")]


class InitialData(ct.Structure):
    _fields_ = [("data", PTR), ("row", UINT), ("slice", UINT)]


class BlendTarget(ct.Structure):
    _fields_ = [(name, UINT) for name in ("enabled", "src", "dst", "op", "src_alpha", "dst_alpha", "alpha_op")] + [
        ("write_mask", ct.c_ubyte),
    ]


class BlendDesc(ct.Structure):
    _fields_ = [("alpha_to_coverage", UINT), ("independent", UINT), ("targets", BlendTarget * 8)]


class PyBuffer(ct.Structure):
    """CPython's `Py_buffer`: lets a read-only buffer (`QImage.constBits`) be read by address, without a copy."""

    _fields_ = [("buf", PTR), ("obj", PTR), ("len", ct.c_ssize_t), ("itemsize", ct.c_ssize_t), ("readonly", ct.c_int),
                ("ndim", ct.c_int), ("format", ct.c_char_p), ("shape", PTR), ("strides", PTR), ("suboffsets", PTR),
                ("internal", PTR)]


class readable_address:  # noqa: N801 - used as a context manager, like `open`
    """The address of `bits` while the `with` block runs; a private copy when the object has no buffer interface."""

    def __init__(self, bits, size):
        self.bits, self.size = bits, size
        self.view = self.copy = None

    def __enter__(self):
        view = PyBuffer()
        get = ct.pythonapi.PyObject_GetBuffer
        get.argtypes = (ct.py_object, ct.POINTER(PyBuffer), ct.c_int)
        get.restype = ct.c_int
        try:
            if get(self.bits, ct.byref(view), 0) == 0:  # PyBUF_SIMPLE: read-only buffers are accepted
                self.view = view
                if view.len < self.size:
                    self.__exit__(None, None, None)
                    raise OSError("the image buffer is smaller than its rows")
                return PTR(view.buf)
        except TypeError:
            pass
        data = self.bits.asstring(self.size) if hasattr(self.bits, "asstring") else bytes(self.bits)
        self.copy = ct.create_string_buffer(data, len(data))
        return ct.cast(self.copy, PTR)

    def __exit__(self, *exc):
        if self.view is not None:
            release_ = ct.pythonapi.PyBuffer_Release
            release_.argtypes = (ct.POINTER(PyBuffer),)
            release_.restype = None
            release_(ct.byref(self.view))
            self.view = None
        self.copy = None
        return False


def method(obj, slot, result, *args):
    pointer = obj if isinstance(obj, int) else obj.value
    vtable = ct.cast(pointer, ct.POINTER(ct.POINTER(PTR)))[0]
    return ct.WINFUNCTYPE(result, PTR, *args)(vtable[slot])


def release(obj):
    if obj:
        method(obj, 2, UINT)(obj)


def check(result, operation):
    if result < 0:
        raise OSError(f"{operation} failed (0x{result & 0xFFFFFFFF:08X})")


def query(obj, iid, operation):
    result = PTR()
    check(method(obj, 0, HR, PTR, OUT)(obj, ct.byref(iid), ct.byref(result)), operation)
    return result


def texture_description(texture):
    desc = TextureDesc()
    method(texture, 10, None, ct.POINTER(TextureDesc))(texture, ct.byref(desc))
    return desc


def device_of(texture):
    device = PTR()
    method(texture, 3, None, OUT)(texture, ct.byref(device))
    return device


def immediate_context(device):
    context = PTR()
    method(device, 40, None, OUT)(device, ct.byref(context))
    return context


def create(device, slot, operation, *inputs):
    result = PTR()
    args = [None if arg is None else ct.cast(arg, PTR) for arg in inputs]
    check(method(device, slot, HR, *([PTR] * len(args)), OUT)(device, *args, ct.byref(result)), operation)
    return result


def create_event(device):
    desc = (UINT * 2)(0, 0)  # D3D11_QUERY_EVENT
    return create(device, 24, "D3D11 event query", ct.byref(desc))


def submit_event(context, event):
    method(context, 28, None, PTR)(context, event)


def event_ready(context, event, *, flush=False):
    flag = 0 if flush else 1  # D3D11_ASYNC_GETDATA_DONOTFLUSH
    result = method(context, 29, HR, PTR, PTR, UINT, UINT)(context, event, None, 0, flag)
    check(result, "D3D11 event result")
    return result == 0


def compile_shader(entry, target):
    compile_ = ct.WinDLL("d3dcompiler_47").D3DCompile
    compile_.restype = HR
    compile_.argtypes = (ct.c_char_p, ct.c_size_t, ct.c_char_p, PTR, PTR, ct.c_char_p, ct.c_char_p,
                         UINT, UINT, OUT, OUT)
    code, errors = PTR(), PTR()
    try:
        check(compile_(SHADERS, len(SHADERS), b"kitogl", None, None, entry, target, 0, 0,
                       ct.byref(code), ct.byref(errors)), f"D3DCompile {entry!r}")
        return ct.string_at(method(code, 3, PTR)(code), method(code, 4, ct.c_size_t)(code))
    finally:
        release(errors)
        release(code)


def make_device():
    device, context = PTR(), PTR()
    factory = ct.WinDLL("d3d11").D3D11CreateDevice
    factory.restype = HR
    factory.argtypes = (PTR, UINT, PTR, UINT, PTR, UINT, UINT, OUT, PTR, OUT)
    check(factory(None, 1, None, 0x20, None, 0, 7, ct.byref(device), None, ct.byref(context)),
          "D3D11CreateDevice")
    return device, context


class Target:
    def __init__(self, device, texture, *, sampled):
        self.texture = texture
        self.target = self.view = None
        try:
            self.target = create(device, 9, "render target", texture, None)
            if sampled:
                self.view = create(device, 7, "render target view", texture, None)
        except BaseException:
            self.close()
            raise

    def close(self):
        release(self.view)
        release(self.target)
        release(self.texture)
        self.view = self.target = self.texture = None


class TextureViews:
    def __init__(self, texture, views):
        self.texture = texture
        self.views = views

    def close(self):
        for view in self.views:
            release(view)
        release(self.texture)


class Device:
    def __init__(self, hwnd, *, waitable=True):
        # `waitable=False` for exclusive full screen: DXGI refuses it to a swap chain with the frame-latency waitable
        # object (DXGI_ERROR_INVALID_CALL). Present itself then blocks when the queue is full.
        self.hwnd = hwnd
        self.device, self.context = make_device()
        self.swap = self.back = self.frame_ready_handle = None
        self.swap_flags = FRAME_LATENCY_WAITABLE_OBJECT if waitable else 0
        self.exclusive = False
        self.size = (0, 0)
        self.images = OrderedDict()
        self.videos = OrderedDict()
        self.software = OrderedDict()
        self.pending = deque()
        self.ready_events = []
        self.targets = {}
        self.used = []
        self.owned = []
        try:
            self._init_draw()
        except BaseException:
            self.close()
            raise

    def _own(self, item):
        self.owned.append(item)
        return item

    def _init_draw(self):
        device = self.device
        for entry in ("vertex", "video", "image", "mix_scene", "mix_text"):
            vertex = entry == "vertex"
            code = compile_shader(entry.encode(), b"vs_4_0" if vertex else b"ps_4_0")
            shader = PTR()
            check(method(device, 12 if vertex else 15, HR, ct.c_char_p, ct.c_size_t, PTR, OUT)(
                device, code, len(code), None, ct.byref(shader)), f"create {entry} shader")
            setattr(self, f"shader_{entry}", self._own(shader))
        sample = SamplerDesc(0x15, 3, 3, 3, 0, 1, 0, (ct.c_float * 4)(), 0, 3.4e38)
        self.sampler = self._own(create(device, 23, "sampler", ct.byref(sample)))
        const = BufferDesc(64, 0, BIND_CONSTANTS, 0, 0, 0)
        self.constants = self._own(create(device, 3, "constants", ct.byref(const), None))
        desc = BlendDesc()
        desc.targets[0] = BlendTarget(1, 2, 6, 1, 2, 6, 1, 15)  # premultiplied source-over
        self.blend = self._own(create(device, 20, "premultiplied alpha blend", ct.byref(desc)))
        c = self.context
        self.draw = method(c, 13, None, UINT, UINT)
        self.set_viewport = method(c, 44, None, UINT, ct.POINTER(Viewport))
        self.set_srvs = method(c, 8, None, UINT, UINT, OUT)
        self.set_target = method(c, 33, None, UINT, OUT, PTR)
        self.clear_target = method(c, 50, None, PTR, ct.POINTER(ct.c_float))
        self.set_shader = method(c, 9, None, PTR, PTR, UINT)
        self.set_blend = method(c, 35, None, PTR, PTR, UINT)
        self.update = method(c, 48, None, PTR, UINT, PTR, PTR, UINT, UINT)
        method(c, 17, None, PTR)(c, None)
        method(c, 24, None, UINT)(c, 4)
        method(c, 11, None, PTR, PTR, UINT)(c, self.shader_vertex, None, 0)
        method(c, 10, None, UINT, UINT, OUT)(c, 0, 1, (PTR * 1)(self.sampler.value))
        method(c, 16, None, UINT, UINT, OUT)(c, 0, 1, (PTR * 1)(self.constants.value))

    def resize(self, width, height):
        size = (width, height)
        if size == self.size:
            return
        self.set_target(self.context, 0, None, None)
        self._drop_targets()
        if self.swap:
            check(method(self.swap, 13, HR, UINT, UINT, UINT, UINT, UINT)(
                self.swap, SWAP_BUFFERS, width, height, RGB10, self.swap_flags), "resize swap chain")
        else:
            dxgi = query(self.device, DXGI_DEVICE, "IDXGIDevice")
            adapter, factory = PTR(), PTR()
            try:
                check(method(dxgi, 7, HR, OUT)(dxgi, ct.byref(adapter)), "DXGI adapter")
                check(method(adapter, 6, HR, PTR, OUT)(adapter, ct.byref(FACTORY), ct.byref(factory)),
                      "DXGI factory")
                desc = SwapDesc(width, height, RGB10, 0, 1, 0, 32, SWAP_BUFFERS, 0, 4, 0, self.swap_flags)
                swap = PTR()
                check(method(factory, 15, HR, PTR, wt.HWND, ct.POINTER(SwapDesc), PTR, PTR, OUT)(
                    factory, self.device, self.hwnd, ct.byref(desc), None, None, ct.byref(swap)),
                    "create flip swap chain")
                self.swap = swap
                if self.swap_flags:
                    self._configure_frame_latency()
            finally:
                release(factory)
                release(adapter)
                release(dxgi)
        back = PTR()
        check(method(self.swap, 9, HR, UINT, PTR, OUT)(
            self.swap, 0, ct.byref(TEXTURE), ct.byref(back)), "swap back buffer")
        self.back = Target(self.device, back, sampled=False)
        self.size = size

    def _configure_frame_latency(self):
        swap = query(self.swap, SWAP_CHAIN_2, "IDXGISwapChain2")
        try:
            check(method(swap, 31, HR, UINT)(swap, FRAME_LATENCY), "set DXGI frame latency")
            self.frame_ready_handle = method(swap, 33, wt.HANDLE)(swap)
            if not self.frame_ready_handle:
                raise OSError("the DXGI frame latency handle is unavailable")
            system = ct.WinDLL("kernel32")
            self.wait = system.WaitForSingleObjectEx
            self.wait.restype = UINT
            self.wait.argtypes = (wt.HANDLE, UINT, wt.BOOL)
            self.close_handle = system.CloseHandle
            self.close_handle.restype = wt.BOOL
            self.close_handle.argtypes = (wt.HANDLE,)
        finally:
            release(swap)

    def wait_for_frame(self):
        return self.frame_ready_handle is None or self.wait(self.frame_ready_handle, 50, False) == 0

    def wait_for_vblank(self):
        """Blocks until the vertical blank of the monitor that shows the swap chain; False when DXGI cannot tell.

        A composed swap chain is not paced by the monitor it is on: with a 180 Hz desktop and a 60 Hz TV it presented
        at 180 Hz, and a timer aimed between the TV's refreshes drifted against them, so the TV showed a repeated
        picture 5 to 17 times a second. Presenting right after the TV's own vertical blank gives each picture one
        whole refresh to reach the desktop compositor.
        """
        if not self.swap:
            return False
        output = PTR()
        if method(self.swap, 15, HR, OUT)(self.swap, ct.byref(output)) < 0 or not output:
            return False
        try:
            return method(output, 10, HR)(output) >= 0
        finally:
            release(output)

    def enter_exclusive(self):
        """Asks DXGI for exclusive full screen on the window's monitor; returns the HRESULT.

        Exclusive, the swap chain is scanned out with no desktop compositor in between. Composed (the default), the
        Radeon 610M dropped and repeated frames whenever DWM's composition missed a refresh, as it did with VLC; in
        exclusive mode the same 4K60 playback and lyric changes lost none. It needs the top-level window and a swap
        chain without the waitable object. DXGI_ERROR_NOT_CURRENTLY_AVAILABLE comes now and then right after the
        window appears: the caller tries again. On success the buffers are resized, as DXGI requires.
        """
        result = method(self.swap, 10, HR, wt.BOOL, PTR)(self.swap, 1, None)
        if result >= 0:
            self.exclusive = True
            width, height = self.size
            self.size = (0, 0)
            self.resize(width, height)
        return result

    def is_exclusive(self):
        state = wt.BOOL()
        if method(self.swap, 11, HR, ct.POINTER(wt.BOOL), PTR)(self.swap, ct.byref(state), None) < 0:
            return False
        return bool(state.value)

    def leave_exclusive(self):
        if self.exclusive and self.swap:
            self.exclusive = False
            method(self.swap, 10, HR, wt.BOOL, PTR)(self.swap, 0, None)

    def _drop_targets(self):
        if self.back is not None:
            self.back.close()
            self.back = None
        for target in self.targets.values():
            target.close()
        self.targets.clear()

    def scene_target(self, key):
        if key not in self.targets:
            # Retained text and overlays need a whole alpha channel; RGB10's has two bits.
            format_ = RGBA8 if key.startswith(("text-snapshot", "overlay")) else RGB10
            desc = TextureDesc(*self.size, 1, 1, format_, 1, 0, 0, BIND_SHADER | BIND_TARGET, 0, 0)
            texture = create(self.device, 5, "scene texture", ct.byref(desc), None)
            self.targets[key] = Target(self.device, texture, sampled=True)
        return self.targets[key]

    def drop_target(self, key):
        """Gives back a scene texture that is not needed any more (Direct3D frees it once the GPU is done with it)."""
        target = self.targets.pop(key, None)
        if target is not None:
            target.close()

    def bind(self, target, *, clear=False, opaque=False):
        self.set_srvs(self.context, 0, 5, (PTR * 5)())
        self.set_target(self.context, 1, (PTR * 1)(target.target.value), None)
        if clear:
            self.clear_target(self.context, target.target, (ct.c_float * 4)(0, 0, 0, float(opaque)))

    def _draw(self, shader, inputs, viewport, parameters=(), *, blend=False):
        context = self.context
        self.set_viewport(context, 1, ct.byref(Viewport(*viewport, 0, 1)))
        self.set_srvs(context, 0, 5, (PTR * 5)(*(value.value if value else None for value in inputs)))
        data = (ct.c_float * 16)(*parameters)
        self.update(context, self.constants, 0, None, ct.byref(data), 0, 0)
        self.set_blend(context, self.blend if blend else None, None, 0xFFFFFFFF)
        self.set_shader(context, shader, None, 0)
        self.draw(context, 3, 0)

    def _video_views(self, picture):
        handle, index = picture.d3d11_handle, picture.d3d11_slice
        entry = self.videos.get(handle)
        if entry is None:
            texture = PTR()
            check(method(self.device, 28, HR, PTR, PTR, OUT)(
                self.device, handle, ct.byref(TEXTURE), ct.byref(texture)), "open shared video texture")
            desc = texture_description(texture)
            entry = (texture, desc, {})
            self.videos[handle] = entry
            if len(self.videos) > 4:
                self._close_video_texture(self.videos.popitem(last=False)[1])
        else:
            self.videos.move_to_end(handle)
        texture, desc, slices = entry
        views = slices.get(index)
        if views is None:
            views = []
            try:
                formats = {NV12: (61, 49), P010: (56, 35)}[desc.format]
                for fmt in formats:
                    # Video decoder surfaces on some drivers only accept one slice per shader view.
                    view = ViewDesc(fmt, 5, 0, 1, index, 1)
                    views.append(create(self.device, 7, "video plane", texture, ct.byref(view)))
            except BaseException:
                for view in views:
                    release(view)
                raise
            slices[index] = views
        return views, desc.width, desc.height, desc.format == P010

    @staticmethod
    def _close_video_texture(entry):
        texture, _, slices = entry
        for views in slices.values():
            for view in views:
                release(view)
        release(texture)

    def _software_views(self, picture):
        size = (picture.width, picture.height)
        entry = self.software.get(size)
        if entry is None:
            planes = []
            half = tuple((dimension + 1) // 2 for dimension in size)
            try:
                for width, height in (size, half, half):
                    desc = TextureDesc(width, height, 1, 1, 61, 1, 0, 0, BIND_SHADER, 0, 0)
                    texture = create(self.device, 5, "software video plane", ct.byref(desc), None)
                    plane = TextureViews(texture, [])
                    planes.append(plane)
                    view = ViewDesc(61, 5, 0, 1, 0, 1)
                    plane.views.append(create(self.device, 7, "software video plane view", texture, ct.byref(view)))
            except BaseException:
                for plane in planes:
                    plane.close()
                raise
            entry = [None, planes]
            self.software[size] = entry
        else:
            self.software.move_to_end(size)
        if len(self.software) > 2:
            for plane in self.software.popitem(last=False)[1][1]:
                plane.close()
        if entry[0] is not picture:
            self.set_srvs(self.context, 0, 5, (PTR * 5)())
            for target, source, (stride, _) in zip(entry[1], picture.planes, picture.line_sizes):
                self.update(self.context, target.texture, 0, None, PTR(source.buffer_ptr), stride, 0)
            entry[0] = picture
        return [plane.views[0] for plane in entry[1]]

    def draw_video(self, picture):
        hardware = hasattr(picture, "d3d11_handle")
        if hardware:
            views, width, height, ten_bit = self._video_views(picture)
            textures = (*views, None, None, None)
        else:
            y_plane, u_plane, v_plane = self._software_views(picture)
            textures = (y_plane, u_plane, None, None, v_plane)
            width, height, ten_bit = picture.width, picture.height, False
        left, top, right, bottom, _ = cover_geometry(picture.width, picture.height, *self.size)
        uv_width, uv_height = picture.width / width, picture.height / height
        crop = (left * uv_width, top * uv_height, right * uv_width, bottom * uv_height)
        # P010 stores ten-bit samples in the high bits of a sixteen-bit UNORM element.
        scale = 65535 / 256 if ten_bit else 255
        levels = ((0, 1, 128 / scale, 1) if picture.full_range else
                  (16 / scale, scale / 219, 128 / scale, scale / 224))
        coefficients = {
            "601": (1.402, .344136, .714136, 1.772),
            "709": (1.5748, .187324, .468124, 1.8556),
            "2020": (1.4746, .164553, .571353, 1.8814),
        }[picture.matrix]
        self._draw(self.shader_video, textures, (0, 0, *self.size),
                   (*crop, *levels, *coefficients, float(not hardware)))
        if hardware:
            self.used.append(picture)

    def _image_view(self, image):
        from kitogl._qt import QImage

        # Premultiplied ARGB32 is stored B, G, R, A: Direct3D's B8G8R8A8 reads Qt's own pixels, with no conversion
        # and no copy. Converting to RGBA and copying the bytes twice took 14-19 ms of the drawing thread for a
        # stanza (about 2000x450) on the Radeon 610M, more than the swap chain's queue covers: a lyric change
        # missed a refresh.
        if image.format() != QImage.Format_ARGB32_Premultiplied:
            image = image.convertToFormat(QImage.Format_ARGB32_Premultiplied)
        size = image.bytesPerLine() * image.height()
        with readable_address(image.constBits(), size) as address:
            info = InitialData(address, image.bytesPerLine(), size)
            desc = TextureDesc(image.width(), image.height(), 1, 1, BGRA8, 1, 0, 1, BIND_SHADER, 0, 0)
            texture = create(self.device, 5, "BGRA image", ct.byref(desc), ct.byref(info))
        try:
            view = create(self.device, 7, "BGRA image view", texture, None)
        except BaseException:
            release(texture)
            raise
        return TextureViews(texture, [view])

    def _cached_image(self, image):
        key = image.cacheKey()
        entry = self.images.get(key)
        if entry is None:
            entry = self._image_view(image)
            self.images[key] = entry
        else:
            self.images.move_to_end(key)
        if len(self.images) > 6:
            self.images.popitem(last=False)[1].close()
        return entry.views[0]

    def draw_image(self, image, rect=None, *, blend=False):
        if image is None or image.isNull():
            return
        viewport = ((0, 0, *self.size) if rect is None else
                    (rect.x(), rect.y(), rect.width(), rect.height()))
        if viewport[2] > 0 and viewport[3] > 0:
            self.draw_view(self._cached_image(image), viewport=viewport, blend=blend)

    def mix_text(self, source, destination, amount, kind, direction, softness):
        from math import ceil, floor

        def overlay(scene):
            if scene.snapshot is not None:
                return self.scene_target(scene.snapshot).view, (0, 0, *self.size)
            image, ink = scene.image, scene.ink
            if image is None or image.isNull() or ink is None or ink.isEmpty():
                return None, (0, 0, 0, 0)
            return self._cached_image(image), (ink.x(), ink.y(), ink.width(), ink.height())

        from_view, source_rect = overlay(source)
        to_view, destination_rect = overlay(destination)
        width, height = self.size
        areas = []
        for view, rect, fraction in ((from_view, source_rect, amount), (to_view, destination_rect, amount - 1)):
            if view:
                x, y, columns, rows = rect
                if kind == 2:
                    x += direction[0] * width * fraction
                    y += direction[1] * height * fraction
                areas.append((x, y, x + columns, y + rows))
        if not areas:
            return
        left = max(0, floor(min(rect[0] for rect in areas)))
        top = max(0, floor(min(rect[1] for rect in areas)))
        right = min(width, ceil(max(rect[2] for rect in areas)))
        bottom = min(height, ceil(max(rect[3] for rect in areas)))
        if right <= left or bottom <= top:
            return
        self._draw(self.shader_mix_text, (None, None, from_view, to_view),
                   (left, top, right-left, bottom-top),
                   (*source_rect, *destination_rect, width, height, softness, 0, amount, kind, *direction),
                   blend=True)

    def draw_view(self, view, *, viewport=None, blend=False, opacity=1.0):
        self._draw(self.shader_image, (None, None, view, None), viewport or (0, 0, *self.size),
                   (*([0.0] * 12), opacity), blend=blend or opacity < 1.0)

    def mix(self, first, second, amount, kind, direction, softness, *, blend=False):
        self._draw(self.shader_mix_scene, (None, None, first.view, second.view), (0, 0, *self.size),
                   (0, 0, 0, 0, softness, 0, 0, 0, 0, 0, 0, 0, amount, kind, *direction), blend=blend)

    def present(self, vsync):
        self.set_srvs(self.context, 0, 5, (PTR * 5)())
        if self.used:
            event = self.ready_events.pop() if self.ready_events else create_event(self.device)
            submit_event(self.context, event)
            self.pending.append((event, self.used))
            self.used = []
        check(method(self.swap, 8, HR, UINT, UINT)(self.swap, int(vsync), 0), "DXGI Present")
        while self.pending and event_ready(self.context, self.pending[0][0]):
            event, _ = self.pending.popleft()
            if len(self.ready_events) < 4:
                self.ready_events.append(event)
            else:
                release(event)

    def trim(self):
        if hasattr(self, "set_srvs"):
            self.set_srvs(self.context, 0, 5, (PTR * 5)())
        for entry in self.images.values():
            entry.close()
        for entry in self.videos.values():
            self._close_video_texture(entry)
        for _, planes in self.software.values():
            for plane in planes:
                plane.close()
        self.images.clear()
        self.videos.clear()
        self.software.clear()
        # The mixing and retained-scene textures are screen-sized (33 MB each at 4K) and, on integrated graphics,
        # come out of the system's RAM: nothing reads them once the layer is idle (it forgets its snapshot first).
        for key in list(self.targets):
            self.drop_target(key)

    def close(self):
        self.leave_exclusive()  # DXGI must not release a swap chain that is still full screen
        self.trim()
        if hasattr(self, "set_target"):
            self.set_target(self.context, 0, None, None)
        self._drop_targets()
        if self.frame_ready_handle:
            self.close_handle(self.frame_ready_handle)
            self.frame_ready_handle = None
        release(self.swap)
        deadline = time.perf_counter() + 0.2
        while self.pending and time.perf_counter() < deadline:
            try:
                if event_ready(self.context, self.pending[0][0], flush=True):
                    release(self.pending.popleft()[0])
                    continue
            except OSError:
                break
            time.sleep(0.001)
        for event, _ in self.pending:
            release(event)
        self.pending.clear()
        for event in self.ready_events:
            release(event)
        self.ready_events.clear()
        self.used.clear()
        for resource in reversed(self.owned):
            release(resource)
        release(self.context)
        release(self.device)


