"""Startup to first painted synthetic frame and steady-state audio callback cost."""

import subprocess
import sys
import time
from types import SimpleNamespace


def first_frame():
    import numpy as np
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtWidgets
    from live.app import SpectrumWindow
    from live.dsp import Quantizer
    from live.engine import AudioEngine
    from live.sources import _LoopSource

    pg.setConfigOptions(imageAxisOrder="row-major", antialias=False)
    app = QtWidgets.QApplication([])
    q = Quantizer()
    engine = AudioEngine(_LoopSource(np.ones(44100), 44100), q)
    win = SpectrumWindow(engine, q, fps=60)
    win.timer.stop()
    engine.ring.write(np.ones(4096))
    win.show()
    win._tick()
    app.processEvents()
    app.processEvents()
    print("ready", flush=True)
    win.close()


def main():
    starts = []
    for _ in range(5):
        start = time.perf_counter()
        with subprocess.Popen(
            [sys.executable, "-m", "benchmarks.live_latency", "--child"],
            stdout=subprocess.PIPE,
            text=True,
        ) as proc:
            if proc.stdout.readline().strip() != "ready":
                raise RuntimeError("Startup failed")
            starts.append(time.perf_counter() - start)
    import numpy as np
    from live.dsp import Quantizer
    from live.engine import AudioEngine
    from live.sources import _LoopSource

    print("Startup seconds", np.round(starts, 3), "median", np.median(starts))
    timing = SimpleNamespace(currentTime=0, outputBufferDacTime=0)
    data = np.random.default_rng(42).normal(0, 0.1, 88200)
    for n in (128, 256, 1024):
        for bits in (0, 8):
            q = Quantizer(bits, bool(bits), 3 if bits else 0, seed=42)
            engine = AudioEngine(_LoopSource(data, 44100), q, block=n)
            out = np.empty((n, 2), np.float32)
            costs = []
            for _ in range(5200):
                start = time.perf_counter_ns()
                engine._cb_output(out, n, timing, False)
                costs.append(time.perf_counter_ns() - start)
                if engine.error:
                    raise engine.error
            print(n, bits, "us p50/p95/p99", np.percentile(costs[200:], [50, 95, 99]) / 1000)


if __name__ == "__main__":
    first_frame() if "--child" in sys.argv else main()
