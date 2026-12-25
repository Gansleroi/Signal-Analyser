
import numpy as np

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


def test_ring_windows_are_snapshots_across_wrap():
    rb = RingBuffer(8)
    rb.write(np.arange(6))
    rb.write(np.arange(6, 11))
    snapshots = [(end, n, rb.window(end, n))
                 for end in range(3, 12) for n in range(end - 3 + 1)]
    rb.write(np.zeros(8))
    for end, n, snapshot in snapshots:
        np.testing.assert_array_equal(snapshot, np.arange(end - n, end))


def test_binning_matches_interpolation_and_maxima():
    from live.dsp import LogBinner

    for n in (1024, 4096, 16384):
        freq = np.fft.rfftfreq(n, 1 / FS)
        y = np.random.default_rng(n).normal(size=len(freq))
        for log in (True, False):
            for cols in (600, 1200):
                b = LogBinner(freq, 20 if log else 0, FS / 2, cols, log)
                ref = np.where(b.multi, np.maximum.reduceat(y, b.idx[:-1]),
                               np.interp(b.x, b.freqs, y))
                np.testing.assert_allclose(b(y), ref, atol=1e-12)


def test_audio_callback_matches_reference_including_loop_and_clipping():
    from types import SimpleNamespace
    from live.engine import AudioEngine
    from live.sources import _LoopSource

    data = np.linspace(-3, 3, 777, dtype=np.float32)
    engine = AudioEngine(_LoopSource(data, FS), Quantizer())
    timing = SimpleNamespace(currentTime=0, outputBufferDacTime=0)
    pos = 0
    for n in (128, 256, 1024, 128):
        out = np.empty((n, 2), dtype=np.float32)
        engine._cb_output(out, n, timing, False)
        assert engine.error is None
        chunk = data[np.arange(pos, pos+n) % len(data)]
        np.testing.assert_array_equal(engine.ring.latest(n), chunk)
        np.testing.assert_array_equal(out[:, 0], np.clip(chunk * engine.volume, -1, 1))
        np.testing.assert_array_equal(out[:, 1], out[:, 0])
        pos += n


def test_shaper_matches_python_across_blocks_and_order_changes():
    x = np.random.default_rng(42).normal(size=1024).astype(np.float32)
    fast, ref = Quantizer(seed=7), Quantizer(seed=7)
    ref.use_numba = False
    for order in (1, 3, 2, 0):
        for q in (fast, ref):
            q.configure(8, True, order)
        for block in np.array_split(x, 5):
            np.testing.assert_array_equal(fast.process(block), ref.process(block))
