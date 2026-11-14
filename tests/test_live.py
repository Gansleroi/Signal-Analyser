import sys
from pathlib import Path

import numpy as np

path = Path(__file__).resolve().parent.parent
if str(path) not in sys.path:
    sys.path.append(str(path))

from live.dsp import LiveSpectrum, Quantizer, RingBuffer, peak_info
from live.sources import GeneratorSource, parse_signal_spec

FS = 44100


def _sine(freq, ampl, n):
    return ampl * np.sin(2 * np.pi * freq * np.arange(n) / FS)


def test_ring_buffer_wraps_and_keeps_order():
    rb = RingBuffer(10)
    rb.write(np.arange(7, dtype=np.float32))
    rb.write(np.arange(7, 14, dtype=np.float32))
    assert list(rb.latest(10)) == list(range(4, 14))
    assert list(rb.latest(3)) == [11, 12, 13]


def test_spectrum_level_on_bin_center():
    n = 4096
    f = 100 * FS / n                         # ровно в центре бина
    sp = LiveSpectrum(FS, n=n, release=1.0)
    db = sp.process(_sine(f, 0.5, n))
    k = int(np.argmax(db))
    assert abs(sp.freqs[k] - f) < 1e-6
    assert abs(db[k] - 20 * np.log10(0.5)) < 0.05


def test_spectrum_scalloping_within_limit():
    n = 4096
    f = 100.5 * FS / n                       # худший случай: между бинами
    sp = LiveSpectrum(FS, n=n, release=1.0)
    db = sp.process(_sine(f, 1.0, n))
    assert db.max() > -1.5                   # потери окна Ханна <= ~1.42 дБ
    pf, pl = peak_info(db, sp.freqs)
    assert abs(pf - f) < 0.2 * FS / n
    assert abs(pl - 0.0) < 0.6


def test_quantizer_bypass_and_snr():
    x = _sine(1000.3, 0.9, FS).astype(np.float32)
    assert Quantizer(bits=0).process(x) is x
    for bits in (8, 12):
        y = Quantizer(bits=bits).process(x)
        err = y.astype(float) - x
        snr = 10 * np.log10(np.var(x) / np.var(err))
        theory = 6.02 * bits + 1.76 + 20 * np.log10(0.9)
        assert abs(snr - theory) < 2.5, (bits, snr, theory)


def _band_ratio_db(err, lo=(100, 2000), hi=(15000, 21000)):
    w = np.hanning(err.size)
    s = np.abs(np.fft.rfft(err * w)) ** 2
    f = np.fft.rfftfreq(err.size, 1 / FS)
    a = s[(f > lo[0]) & (f < lo[1])].mean()
    b = s[(f > hi[0]) & (f < hi[1])].mean()
    return 10 * np.log10(a / b)


def test_noise_shaping_pushes_noise_to_high_frequencies():
    n = 1 << 15
    x = (0.5 * np.sin(2 * np.pi * 1000.3 * np.arange(n) / FS)
         + 0.2 * np.sin(2 * np.pi * 3141.1 * np.arange(n) / FS)).astype(np.float32)
    flat = _band_ratio_db(Quantizer(bits=4, order=0).process(x).astype(float) - x)
    o1 = _band_ratio_db(Quantizer(bits=4, order=1).process(x).astype(float) - x)
    o2 = _band_ratio_db(Quantizer(bits=4, order=2).process(x).astype(float) - x)
    assert abs(flat) < 3
    assert o1 < -5          # на низких частотах шума заметно меньше, чем на высоких
    assert o2 < o1 - 5


def test_quantizer_blockwise_equals_one_shot():
    x = _sine(440.0, 0.8, 8192).astype(np.float32)
    whole = Quantizer(bits=5, order=2).process(x)
    q = Quantizer(bits=5, order=2)
    parts = np.concatenate([q.process(x[i:i + 1024]) for i in range(0, 8192, 1024)])
    assert np.array_equal(whole, parts)


def test_dither_is_reproducible_and_changes_output():
    x = _sine(440.0, 0.3, 4096).astype(np.float32)
    a = Quantizer(bits=6, dither=True, seed=1).process(x)
    b = Quantizer(bits=6, dither=True, seed=1).process(x)
    c = Quantizer(bits=6, dither=False).process(x)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_generator_loop_is_seamless_and_normalized():
    from signals import SineSignal
    src = GeneratorSource(SineSignal(freq=440.0, ampl=6.0), fs=FS, peak=0.8)
    n = len(src._data)
    out = np.concatenate([src.read(777) for _ in range(2 * n // 777 + 3)])
    assert abs(np.max(np.abs(src._data)) - 0.8) < 1e-3
    # самый большой скачок между соседними отсчётами (включая стык петли)
    # не должен заметно превышать скачок чистого синуса
    max_step = 0.8 * 2 * np.pi * 440.0 / FS
    assert np.max(np.abs(np.diff(out))) < 1.15 * max_step
    assert abs(float(out.mean())) < 0.01


def test_generator_chirp_and_noise_work():
    for spec in ("chirp:100:8000", "pink@0.1", "am:1000:50:0.8@0.5", "damped:440:3"):
        src = GeneratorSource([parse_signal_spec(spec)], fs=FS, loop_s=0.5)
        x = src.read(2048)
        assert x.dtype == np.float32 and np.all(np.isfinite(x))
        assert np.max(np.abs(x)) <= 1.0


def test_spectrum_of_generator_shows_expected_peak():
    src = GeneratorSource([parse_signal_spec("sine:1000@1"),
                           parse_signal_spec("sine:5000@0.1")], fs=FS)
    sp = LiveSpectrum(FS, n=8192, release=1.0)
    db = sp.process(src.read(8192).astype(float))
    pf, _ = peak_info(db, sp.freqs)
    assert abs(pf - 1000.0) < 2.0


def test_parse_signal_spec_errors():
    for bad in ("sine", "unknown:1", "am:100"):
        try:
            parse_signal_spec(bad)
        except ValueError:
            continue
        raise AssertionError(f"ожидалась ошибка для {bad!r}")
