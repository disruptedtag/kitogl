<p align="center"><img src="assets/kitogl.png" alt="KitoGL" width="320"></p>

# KitoGL

An OpenGL video compositor for Qt in Python (PySide6 and PySide2). It draws a decoded video picture, an RGBA overlay
and scene transitions on a native child surface of a Qt window, and it asks very little of the graphics card:
**OpenGL 2.1 or OpenGL ES 2**, so ANGLE on Windows 7 and 8 runs it too.

It was written for SimpleWorship, a program that projects song lyrics over video backgrounds, where the CPU used to
spend most of a 4K background's time converting and shrinking pictures.

## What it does

- **YUV to RGB in one shader**: 8-bit 4:2:0 planes (or NV12 from a CUDA frame) are uploaded as they come from the
  decoder, padded rows included, and converted with the BT.601, BT.709 or BT.2020 matrix, limited or full range.
- **Cover**: the picture fills the target, centred and cropped, never stretched.
- **Box-filtered shrinking**: up to 4 x 4 bilinear taps per output pixel, written out with no loop, close to OpenCV's
  `INTER_AREA`; plain bilinear when it enlarges.
- **Overlay**: a premultiplied RGBA image (text, for example) drawn only inside its ink rectangle.
- **Scene transitions**: fade, wipe with a soft edge and push, between a live video and a still or another video.
- **Presentation pacing**: one swap per physical refresh with the video's cadence kept by a refresh counter, and a
  timer when the driver ignores vsync.
- **Fails safe**: anything that goes wrong (no context, a shader that does not compile, a software renderer) emits
  `failed`, so the application can draw by other means.

It does not decode. Hand it pictures from PyAV or anything else that gives plane addresses (see `kitogl.picture`).

## Direct3D 11 on Windows (0.2.0)

`kitogl.d3d11_layer.D3D11VideoLayer` has the same compositor interface and draws through a Direct3D 11 flip swap chain
instead of OpenGL. It reads decoder-owned D3D11 textures (NV12 or P010, 10-bit included) through their shared handle,
so a hardware-decoded picture never comes back to memory, and it also takes CPU planes. Written for the AMD Radeon
610M, where the OpenGL path could not keep a 4K60 video moving and flashed green whenever a full-screen GL surface
appeared:

- **Exclusive full screen** with VSync (`set_exclusive(True)`): composed by the desktop window manager, a 4K output
  lost frames whenever DWM missed a refresh (so did VLC's); exclusive, none were lost. DXGI grants it only to the
  top-level window's swap chain without the frame-latency waitable object, so in that mode the layer presents on its
  parent window. Refused (`NOT_CURRENTLY_AVAILABLE` comes now and then), it asks again for one second, then goes back
  for good to a composed swap chain on its own child window. Entering costs about 0.3 s of black.
  DXGI also refuses it while another process owns the foreground window (an application's control window in another
  process, for example): the layer's window takes the foreground for the switch only and gives it straight back, so
  that process has to call `AllowSetForegroundWindow(<this process id>)` beforehand (0.2.1). A window put over the
  output takes exclusive mode away: the layer goes on composed, without failing (0.2.2), and says so
  (`exclusive_lost`), so that an application need not ask for it again on that screen (0.2.3).
- **Three queued frames** (four buffers) when composed, with the frame-latency wait handle. Composed, each picture is
  presented right after the vertical blank of the monitor the swap chain is on, so a desktop at another refresh rate
  does not pace it (0.2.2).
- **Interrupted transitions**: the next one starts from what is on the screen. With a video on one side only the
  stills are retained (as an overlay with alpha) and the video keeps moving under them (0.2.2).
- **Overlay without copies**: Qt's premultiplied ARGB32 is uploaded as B8G8R8A8, read by address.

Measured on the Radeon 610M (Windows 11, 4K60 HDMI) and an RTX 2060 SUPER (1080p60 TV next to a 180 Hz monitor).
Every failure emits `failed`.

## Requirements

- Python 3.8 or newer, and PySide6 or PySide2. KitoGL uses whichever the application already imported
  (`KITOGL_QT=pyside6|pyside2` chooses when none is).
- Pure Python: one wheel for Windows and Linux, 32 and 64 bit.

## Install

From a release. Each release's notes give the wheel's SHA-256; add it as `#sha256=...` to the URL and pip checks it:

```text
pip install "kitogl @ https://github.com/disruptedtag/kitogl/releases/download/v0.2.3/kitogl-0.2.3-py3-none-any.whl"
```

## Use

```python
from kitogl import GLVideoLayer

layer = GLVideoLayer(window)          # a child of `window`, covering it
layer.setGeometry(window.rect())
layer.set_picture_source(player.current_picture)   # a callable that returns the picture to show, or None
layer.set_text(overlay_image, ink_rect)            # optional RGBA overlay
layer.failed.connect(use_the_cpu_path)
layer.show()
```

`GLVideoLayer(parent, allow_software_renderer=False, cuda_uploader_factory=None)`:

- `allow_software_renderer` lets it draw on Mesa's llvmpipe or Windows' "GDI Generic" (useful for tests; slow).
- `cuda_uploader_factory` makes the object that copies a CUDA-resident picture (`cuda_resident = True`) into the
  layer's textures (`upload(picture, textures)`, `close()`), for applications that decode on an NVIDIA card.

`kitogl.color`, `kitogl.geometry` and `kitogl.shaders` need no Qt. `kitogl.trace.set_tracer(...)` receives a few
milestones (context ready, first picture drawn) for an application's own timeline.

## Tests

```text
python -m unittest discover -s tests
```

The drawing tests need an OpenGL surface: they skip on Qt 6's `offscreen` platform. GitHub Actions runs them on Linux
under Xvfb with Mesa; a real card (Windows) is tested by hand.

## License

MIT. See `LICENSE`.
