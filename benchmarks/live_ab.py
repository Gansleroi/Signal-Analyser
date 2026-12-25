"""Run python -m benchmarks.live_ab PATH_TO_PREVIOUS_PROJECT from the new tree."""

from types import SimpleNamespace
import numpy as np
from time import perf_counter_ns as now
import live
import importlib.util
import sys
from pathlib import Path

# Load a trusted previous source tree under a separate package name.
base = Path(sys.argv[1]) / "live" / "__init__.py"
spec = importlib.util.spec_from_file_location("baseline", base)
baseline = importlib.util.module_from_spec(spec)
sys.modules["baseline"] = baseline
spec.loader.exec_module(baseline)
tm = SimpleNamespace(currentTime=0, outputBufferDacTime=0)
x = np.random.default_rng(42).normal(0, 0.1, 88200)
for n in [128, 256, 1024]:
    for bits in (0, 8):
        engines = [
            m.AudioEngine(
                m.sources._LoopSource(x, 44100),
                m.Quantizer(bits, bool(bits), 3 if bits else 0, seed=42),
                block=n,
            )
            for m in (baseline, live)
        ]
        outputs = np.empty((2, n, 2), np.float32)
        times = [[], []]
        for i in range(120):
            for j in (i % 2, 1 - i % 2):
                engine = engines[j]
                out = outputs[j]
                start = now()
                for _ in range(100):
                    engine._cb_output(out, n, tm, False)
                if i >= 20:
                    times[j].append((now() - start) / 100000)
                assert not engine.error
            assert np.array_equal(*outputs)
        print(n, bits, np.median(times, axis=1), flush=True)
