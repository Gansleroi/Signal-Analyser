"""Experimental offscreen spectrum renderers. Qt still composites the plots."""

import ctypes as ct
from pathlib import Path
import sys
import weakref

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtGui


class Wgpu:
    def __init__(self):
        name = {"darwin": "liblive_wgpu.dylib", "win32": "live_wgpu.dll"}.get(
            sys.platform, "liblive_wgpu.so"
        )
        path = Path(__file__).resolve().parents[1] / "experimental/wgpu/target/release" / name
        try:
            self.lib = ct.CDLL(str(path))
        except OSError as exc:
            raise RuntimeError(
                f"Build experimental/wgpu with cargo build --release: {exc}"
            ) from exc
        lib = self.lib
        lib.renderer_create.restype = ct.c_void_p
        lib.renderer_free.argtypes = [ct.c_void_p]
        lib.renderer_free.restype = None
        lib.renderer_draw.argtypes = [
            ct.c_void_p,
            ct.c_uint32,
            ct.c_uint32,
            ct.c_uint32,
            ct.c_bool,
            ct.c_void_p,
            ct.c_void_p,
        ]
        lib.renderer_draw.restype = ct.c_bool
        self.handle = lib.renderer_create()
        if not self.handle:
            raise RuntimeError("wgpu adapter initialization failed")
        weakref.finalize(self, lib.renderer_free, self.handle)

    def draw(self, vertices, pixels, peak):
        h, w, _ = pixels.shape
        if not self.lib.renderer_draw(
            self.handle, w, h, len(vertices) // 4, peak, vertices.ctypes.data, pixels.ctypes.data
        ):
            raise RuntimeError("wgpu draw failed")


class OpenGL:
    def __init__(self):
        import moderngl as gl

        options = {"backend": "egl"} if sys.platform.startswith("linux") else {}
        ctx = self.ctx = gl.create_standalone_context(**options)
        print("OpenGL:", ctx.info["GL_RENDERER"])
        ctx.enable(gl.BLEND)
        ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA
        self.program = ctx.program(
            vertex_shader="""#version 330
            in vec2 xy;
            in vec4 color;
            out vec4 rgba;
            void main() {
                gl_Position = vec4(xy.x, -xy.y, 0., 1.);
                rgba = color;
            }""",
            fragment_shader="""#version 330
            in vec4 rgba;
            out vec4 pixel;
            void main() { pixel = rgba; }""",
        )
        self.target = None
        self.buffer = None

    def draw(self, vertices, pixels, peak):
        ctx = self.ctx
        h, w, _ = pixels.shape
        if self.target is None or self.target.size != (w, h):
            if self.target is not None:
                self.target.color_attachments[0].release()
                self.target.release()
            self.target = ctx.framebuffer(ctx.renderbuffer((w, h)))
        if self.buffer is None:
            self.buffer = ctx.buffer(reserve=vertices.nbytes, dynamic=True)
            self.vao = ctx.vertex_array(self.program, [(self.buffer, "2f 4f1", "xy", "color")])
        self.buffer.write(vertices)
        self.target.use()
        self.target.clear()
        n = len(vertices) // 4
        self.vao.render(ctx.TRIANGLE_STRIP, 2 * n)
        self.vao.render(ctx.LINE_STRIP, n, 2 * n)
        if peak:
            self.vao.render(ctx.LINE_STRIP, n, 3 * n)
        self.target.read_into(pixels, components=4)


class DeviceCurve(pg.PlotCurveItem):
    """One draw surface for the fill, current spectrum and optional peak."""

    def __init__(self, backend, floor, ceiling):
        self.level_range = (floor, ceiling)
        super().__init__(fillLevel=floor)
        self.backend = {"wgpu": Wgpu, "opengl": OpenGL}[backend]()
        self.floor = floor
        self.peak = None
        self.pixels = None
        self.vertices = None
        self.error = None
        self.draws = 0

    def dataBounds(self, ax, frac=1.0, orthoRange=None):
        # The same item paints the spectrum and peak hold. Qt must invalidate
        # old peaks above the current spectrum, including when peaks are hidden.
        if ax == 1:
            return self.level_range
        return super().dataBounds(ax, frac, orthoRange)

    def paint(self, painter, option, widget):
        if self.xData is None or self.error:
            return
        try:
            self._render(painter)
        except Exception as exc:
            self.error = exc
            print(f"Renderer failed: {exc}", file=sys.stderr)

    def _render(self, painter):
        # Match Qt's logical plot coordinates, including pan, zoom and HiDPI.
        t = painter.worldTransform()
        dpr = painter.device().devicePixelRatioF()
        w = (int(np.ceil(painter.device().width() * dpr)) + 63) // 64 * 64
        h = int(np.ceil(painter.device().height() * dpr))
        if self.pixels is None or self.pixels.shape[:2] != (h, w):
            self.pixels = np.empty((h, w, 4), dtype=np.uint8)
        n = len(self.xData)
        if self.vertices is None or len(self.vertices) != 4 * n:
            self.vertices = np.zeros(4 * n, dtype=[("x", "f4"), ("y", "f4"), ("rgba", "u1", 4)])
        v = self.vertices
        x = (self.xData * t.m11() + t.dx()) * (2 * dpr / w) - 1
        scale, offset = -2 * dpr * t.m22() / h, 1 - 2 * dpr * t.dy() / h
        line = v[2 * n : 3 * n]
        line["x"], line["y"] = x, self.yData * scale + offset
        line["rgba"] = (0, 220, 255, 255)
        v[: 2 * n : 2] = line
        v[1 : 2 * n : 2]["x"] = x
        v[1 : 2 * n : 2]["y"] = self.floor * scale + offset
        v[: 2 * n]["rgba"] = (0, 220, 255, 40)
        if self.peak is not None:
            v[3 * n :]["x"] = x
            v[3 * n :]["y"] = self.peak * scale + offset
            v[3 * n :]["rgba"] = (255, 200, 0, 200)
        self.backend.draw(v, self.pixels, self.peak is not None)
        image = QtGui.QImage(
            self.pixels.data, w, h, w * 4, QtGui.QImage.Format.Format_RGBA8888_Premultiplied
        )
        image.setDevicePixelRatio(dpr)
        painter.save()
        painter.resetTransform()
        painter.drawImage(0, 0, image)
        painter.restore()
        self.draws += 1
