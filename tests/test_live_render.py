"""Проверки отрисовки без звуковой карты."""

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtWidgets

from live.app import DB_MAX, DB_MIN, SpectrumWindow
from live.dsp import Quantizer
from live.engine import AudioEngine
from live.sources import MicSource


def test_live_render_matches_float_waterfall_and_frequency_axis():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    quant = Quantizer()
    engine = AudioEngine(MicSource(), quant)
    win = SpectrumWindow(engine, quant)
    win.timer.stop()
    try:
        assert win.plot.listDataItems() == [win.curve, win.peak_curve]
        win.show()
        app.processEvents()
        rng = np.random.default_rng(42)
        for log in (True, False):
            win.chk_log.setChecked(log)
            win.chk_peak.setChecked(log)
            engine.ring.write(rng.normal(0, 0.1, engine.source.fs // 15))
            win._tick()
            expected_x = np.log10(win.bin_curve.x) if log else win.bin_curve.x
            np.testing.assert_array_equal(win.curve.getData()[0], expected_x)
            assert win.peak_curve.isVisible() == log

            # Эталон — прежний способ цветового преобразования всей матрицы.
            data = np.full(win.wf.shape, DB_MIN, dtype=np.float32)
            data[-1] = win._wf_last
            ref = pg.ImageItem(axisOrder=win.wf_img.axisOrder)
            ref.setLookupTable(win.wf_img.lut)
            ref.setImage(data, autoLevels=False, levels=(DB_MIN, DB_MAX))
            ref.render()
            win.wf_img.render()
            assert win.wf_img.qimage == ref.qimage.convertToFormat(win.wf_img.qimage.format())
    finally:
        win.close()
