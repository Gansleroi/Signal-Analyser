"""Opt-in integration tests. Build the Rust library before running."""

import os

import numpy as np
import pyqtgraph as pg
import pytest
from pyqtgraph.Qt import QtGui, QtWidgets

from live.app import SpectrumWindow
from live.dsp import Quantizer
from live.engine import AudioEngine
from live.sources import MicSource


def capture(app, backend):
    q = Quantizer()
    engine = AudioEngine(MicSource(), q)
    win = SpectrumWindow(engine, q, renderer=backend)
    win.timer.stop()
    images = []
    rng = np.random.default_rng(42)
    try:
        win.show()
        app.processEvents()
        for i in range(90):
            if i == 30:
                win.chk_log.setChecked(False)
            if i == 60:
                win.resize(1470, 910)
                win.chk_peak.setChecked(False)
            engine.ring.write(rng.normal(0, 0.1, 3072))
            win._tick()
            app.processEvents()
            app.processEvents()
            if i % 30 == 29:
                for plot in (win.plot, win.wf_plot):
                    img = plot.grab().toImage().convertToFormat(QtGui.QImage.Format.Format_RGBA8888)
                    raw = img.constBits().asstring(img.sizeInBytes())
                    images.append(np.frombuffer(raw, np.uint8).reshape(-1, 4))
        if backend != "qt":
            assert win.curve.error is None
            assert win.curve.draws >= 90
        return images
    finally:
        win.close()


@pytest.mark.skipif(os.getenv("LIVE_GPU_TESTS") != "1", reason="requires OpenGL and wgpu")
@pytest.mark.parametrize("backend", ["opengl", "wgpu"])
def test_spectrum_and_waterfall(backend):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    old_order = pg.getConfigOption("imageAxisOrder")
    pg.setConfigOption("imageAxisOrder", "row-major")
    try:
        reference = capture(app, "qt")
        actual = capture(app, backend)
        for i, (a, b) in enumerate(zip(reference, actual, strict=True)):
            if i % 2:
                np.testing.assert_array_equal(a, b)
            else:
                assert np.any((b[:, 1] == 220) & (b[:, 2] == 255))
                assert np.mean(np.any(a != b, axis=1)) < 0.01
    finally:
        pg.setConfigOption("imageAxisOrder", old_order)


def test_peak_decay_invalidates_previous_peak(monkeypatch):
    """MinimalViewportUpdate must clear the old peak even after a drop to silence."""
    from pyqtgraph.Qt import QtCore
    from live import gpu

    class Stub:
        def draw(self, vertices, pixels, peak):
            pixels.fill(0)

    class PaintRegion(QtCore.QObject):
        def eventFilter(self, obj, event):
            if event.type() == QtCore.QEvent.Type.Paint:
                self.region |= event.region()
            return False

    monkeypatch.setattr(gpu, "Wgpu", Stub)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    q = Quantizer()
    win = SpectrumWindow(AudioEngine(MicSource(), q), q, renderer="wgpu")
    win.timer.stop()
    try:
        win.show()
        probe = PaintRegion()
        probe.region = QtGui.QRegion()
        win.plot.viewport().installEventFilter(probe)
        x = win.curve_x
        previous = None
        for level in (-5, -12, None):
            probe.region = QtGui.QRegion()
            win.curve.setData(x, np.full_like(x, -85))
            win.curve.peak = None if level is None else np.full_like(x, level)
            app.processEvents()
            app.processEvents()
            if previous is not None:
                old_peak = win.curve.mapToScene(QtCore.QPointF(x[len(x) // 2], previous))
                assert probe.region.contains(win.plot.mapFromScene(old_peak))
            previous = level
    finally:
        win.close()
