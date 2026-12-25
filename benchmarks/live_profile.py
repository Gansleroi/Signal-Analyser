"""Run from the project root with python -m benchmarks.live_profile."""

import argparse
from collections import Counter
from time import perf_counter_ns as now
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtWidgets

from live.app import SpectrumWindow
from live.dsp import HAVE_NUMBA, LiveSpectrum, LogBinner, Quantizer
from live.engine import AudioEngine
from live.sources import _LoopSource

FS = 44100
BLOCK = 1024
TIMING = SimpleNamespace(currentTime=0, outputBufferDacTime=0)


def report(label, samples):
    values = np.asarray(samples) / 1e6
    median, p95, p99 = np.percentile(values, [50, 95, 99])
    print(f"{label:23} {len(values):5} {median:9.4f} {p95:9.4f} {p99:9.4f} ms")


def feed(engine, output):
    engine._cb_output(output, BLOCK, TIMING, False)
    if engine.error:
        raise engine.error


def audio(engine, output):
    q = engine.quantizer
    for bits, fast in [(0, False), (8, False)] + ([(8, True)] if HAVE_NUMBA else []):
        q.use_numba = fast
        q.configure(bits, bool(bits), 3 if bits else 0)
        samples = []
        for i in range(1050):
            start = now()
            feed(engine, output)
            if i >= 50:
                samples.append(now() - start)
        report("ADC off" if not bits else "8 bit order 3 " + ("Numba" if fast else "Python"), samples)
    q.configure(0, False, 0)
    q.use_numba = HAVE_NUMBA


def gui(app, engine, output, fft, fps, frames, variant="default", renderer="qt"):
    win = SpectrumWindow(engine, engine.quantizer, fft, fps, renderer)
    win.timer.stop()
    if variant == "no fill":
        win.curve.brush = None
    if variant == "no peaks":
        win.chk_peak.setChecked(False)
    win.show()
    app.processEvents()
    win.wf_clock.reset(engine.ring.total)
    origin = engine.ring.total
    costs = Counter()
    samples = []

    def measure(method, name):
        def timed(obj, *args, **kwargs):
            key = name
            if name == "paint":
                key = "waterfall paint" if obj is win.wf_plot else "spectrum paint"
            start = now()
            result = method(obj, *args, **kwargs)
            costs[key] += now() - start
            return result
        return timed

    with (patch.object(pg.PlotWidget, "paintEvent", measure(pg.PlotWidget.paintEvent, "paint")),
          patch.object(LiveSpectrum, "analyze", measure(LiveSpectrum.analyze, "FFT + dB")),
          patch.object(LogBinner, "__call__", measure(LogBinner.__call__, "binning"))):
        for i in range(1, frames + 31):
            while engine.ring.total + BLOCK <= origin + i * FS // fps:
                feed(engine, output)
            costs.clear()
            start = now()
            win._tick()
            costs["tick"] = now() - start
            # Scene changes can schedule a paint for the next event pass.
            app.processEvents()
            app.processEvents()
            costs["frame"] = now() - start
            if i > 30:
                samples.append(costs.copy())
    if renderer != "qt":
        if win.curve.error or win.curve.draws < frames:
            raise RuntimeError(f"Only {win.curve.draws} draws") from win.curve.error
    win.close()
    print(f"{renderer} {variant}, FFT {fft}, {fps} fps, budget {1000 / fps:.2f} ms")
    for key in ("frame", "tick", "FFT + dB", "binning", "spectrum paint", "waterfall paint"):
        values = [row[key] for row in samples if row[key]]
        if values:
            report(key, values)
    print("Over budget:", sum(row["frame"] > 1e9 / fps for row in samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--compare", action="store_true", help="Compare spectrum styles")
    parser.add_argument("--renderers", nargs="+", choices=["qt", "opengl", "wgpu"],
                        help="Benchmark spectrum backends with identical input")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    pg.setConfigOptions(imageAxisOrder="row-major", antialias=False)
    app = QtWidgets.QApplication([])
    data = np.random.default_rng(42).normal(0, 0.1, FS * 2)
    engine = AudioEngine(_LoopSource(data, FS), Quantizer(seed=42), block=BLOCK)
    output = np.empty((BLOCK, 2), dtype=np.float32)
    print(app.platformName(), pg.Qt.QT_LIB, pg.__version__, "Numba:", HAVE_NUMBA)
    print("Stage                       N       p50       p95       p99")
    if args.renderers:
        for fft, fps in [(4096, 60), (16384, 60), (4096, 120)]:
            for renderer in args.renderers:
                engine = AudioEngine(_LoopSource(data, FS), Quantizer(seed=42), block=BLOCK)
                gui(app, engine, output, fft, fps, args.frames, renderer=renderer)
        return
    audio(engine, output)
    if args.compare:
        for variant in ("default", "no fill", "no peaks", "default"):
            gui(app, engine, output, 4096, 60, args.frames, variant)
        return
    for fft, fps in [(4096, 30), (4096, 60), (16384, 60)]:
        gui(app, engine, output, fft, fps, args.frames)


if __name__ == "__main__":
    main()
