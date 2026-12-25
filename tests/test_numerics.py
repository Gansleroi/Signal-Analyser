import numpy as np
import pytest

from live.dsp import LiveSpectrum, Quantizer
from signal_analyser import Spectr, Spectrum
from signal_analyser.processing import adc_any_bit, adc_any_bit_ns, dithering
from signals import ImportSignal


def samples(data):
    return ImportSignal(np.asarray(data), np.arange(len(data)), 1)


@pytest.mark.parametrize("size", [1, 2, 7, 8, 63, 64])
def test_one_sided_endpoints(size):
    k = size // 2
    data = np.cos(2 * np.pi * k * np.arange(size) / size)
    spectrum = Spectr(samples(data), size)
    np.testing.assert_array_equal(spectrum.real_freqs(), np.arange(k + 1))
    expected = np.zeros(k + 1)
    expected[-1] = 1
    np.testing.assert_allclose(spectrum.amplspec(), expected, atol=1e-12)
    np.testing.assert_allclose(spectrum.real_amplspec(), expected, atol=1e-12)
    assert spectrum.phase_real_spec()[-1] == pytest.approx(0, abs=1e-10)
    dc = Spectrum(samples(np.ones(size)), size)
    assert dc.amplitude_spectrum()[0] == 1


@pytest.mark.parametrize("hann", [True, False])
@pytest.mark.parametrize("real_first", [True, False])
def test_channel_order_and_cache(hann, real_first):
    t = np.arange(64) / 64
    data = np.column_stack([np.cos(8 * np.pi * t), 1e-8 * np.sin(16 * np.pi * t)])
    sp = Spectrum(samples(data), 64, hann)
    if real_first:
        sp.real_spec()
    window = np.hanning(64) if hann else np.ones(64)
    expected = np.fft.fft(data * window[:, None], axis=0)
    np.testing.assert_allclose(
        sp.amplspec_shifted(), np.abs(np.fft.fftshift(expected, axes=0)) / window.sum()
    )
    np.testing.assert_allclose(sp.real_spec(), expected[:33], atol=1e-12)
    np.testing.assert_allclose(sp.spec(), expected)
    assert sp.phasespec_shifted()[40, 1] == pytest.approx(-90, abs=0.01)
    assert sp.phase_real_spec()[8, 1] == pytest.approx(-90, abs=0.01)
    assert sp.freqs_shifted().shape == (64,)


@pytest.mark.parametrize("data,fs,hann", [([], 1, False), ([1], 0, False), ([1, 2], 1, True)])
def test_bad_fft_input(data, fs, hann):
    with pytest.raises(ValueError):
        Spectrum(samples(data), fs, hann)


def test_live_odd_size():
    x = np.arange(9, dtype=float)
    amplitude = Spectrum(samples(x), 9, True).real_amplspec()
    db = LiveSpectrum(9, 9).analyze(x)
    np.testing.assert_allclose(10 ** (db / 20), amplitude, atol=1e-6)


@pytest.mark.parametrize("adc", [adc_any_bit, adc_any_bit_ns])
def test_constant_auto_range(adc):
    signal = samples(np.full(16, -0.3))
    with np.errstate(all="raise"):
        digital, restored = adc(signal, 8)
    np.testing.assert_array_equal(digital.data, 0)
    np.testing.assert_array_equal(restored.data, signal.data)


@pytest.mark.parametrize("bits", [0, -1, 2.5, True, 53])
@pytest.mark.parametrize("adc", [adc_any_bit, adc_any_bit_ns])
def test_bad_resolution(adc, bits):
    with pytest.raises(ValueError):
        adc(samples([0, 1]), bits)


@pytest.mark.parametrize("data,low,high", [([], 0, 1), ([np.nan], 0, 1), ([1], 1, 1), ([1], 1, 0)])
def test_invalid_range(data, low, high):
    with pytest.raises(ValueError):
        adc_any_bit(samples(data), 8, low, high)


def test_clipping_and_dither():
    signal = samples([-2.0, -1.0, 0.0, 1.0, 2.0])
    digital, restored = adc_any_bit(signal, 2, -1, 1)
    np.testing.assert_array_equal(digital.data, [0, 0, 2, 3, 3])
    np.testing.assert_array_equal(restored.data, [-0.75, -0.75, 0.25, 0.75, 0.75])
    noisy, low, high = dithering(2, signal, seed=5)
    assert (low, high) == (-2, 2)
    assert 0 < np.max(abs(noisy.data - signal.data)) < 1
    np.testing.assert_array_equal(noisy.data, dithering(2, signal, seed=5)[0].data)
    with pytest.raises(ValueError):
        adc_any_bit_ns(signal, 2, order=-1)


@pytest.mark.parametrize("order", range(4))
def test_offline_matches_streaming(order, monkeypatch):
    monkeypatch.setattr(Quantizer, "use_numba", False)
    x = np.linspace(-1.5, 1.5, 101)
    data = np.column_stack([x, -x])
    _, restored = adc_any_bit_ns(samples(data), 4, -1, 1, order)
    for channel in range(2):
        quant = Quantizer(bits=4, order=order)
        expected = np.concatenate(
            [quant.process(block) for block in np.array_split(data[:, channel], 3)]
        )
        np.testing.assert_allclose(restored.data[:, channel], expected)


def test_emd_amplitude_and_grid(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    from signal_analyser.analysis import EMDAnalyzer

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(plt, "show", lambda: None)
    t = np.arange(256) / 256
    x = 2 * np.sin(2 * np.pi * 32 * t)
    analyzer = EMDAnalyzer(ImportSignal(x, t, 256))
    with pytest.raises(ValueError):
        analyzer.plot_imfs()
    with pytest.raises(ValueError):
        analyzer.plot_imf_spectra()
    analyzer.imfs = np.array([x])
    analyzer.plot_imf_spectra(max_frequency=100)
    line = plt.gcf().axes[0].lines[0]
    assert line.get_ydata().max() == pytest.approx(2, abs=1e-4)
    plt.close("all")
    analyzer.t[-1] += 0.01
    with pytest.raises(ValueError):
        analyzer.plot_imf_spectra()


@pytest.mark.parametrize("kind", ["lowpass", "highpass", "bandpass", "bandstop"])
@pytest.mark.parametrize("family", ["fir", "cheby1", "cheby2", "bessel"])
def test_filters_process_channels_independently(kind, family):
    from signal_analyser import FIRFilter, IIRFilter

    params = dict(cut_off1=100, cut_off2=200, btype=kind, fs=1024)
    if family == "fir":
        filt = FIRFilter(n=32, beta=5, **params)
    else:
        filt = IIRFilter(
            n=3,
            ftype=family,
            rp=1 if family == "cheby1" else None,
            rs=40 if family == "cheby2" else None,
            **params,
        )
    assert "100" in str(filt)
    t = np.arange(512) / 1024
    x = np.sin(2 * np.pi * t[:, None] * [40, 150])
    y = filt.apply(samples(x)).data
    for i in range(2):
        np.testing.assert_allclose(y[:, i], filt.apply(samples(x[:, i])).data, atol=1e-10)


def test_envelope_preserves_transients():
    from signal_analyser.visualization.plots import Plot

    values = np.zeros(10000)
    values[1000:2000] = np.nan
    values[4321:4323] = [-10, 20]
    idx = Plot._minmax_indices(values, 0, len(values), 100)
    assert len(idx) <= 102
    assert {0, 4321, 4322, 9999}.issubset(idx)
    assert np.all(np.diff(idx) > 0)


def test_live_window_validation():
    with pytest.raises(ValueError):
        LiveSpectrum(44100, 2)
    with pytest.raises(ValueError):
        LiveSpectrum(44100, 128).analyze(np.ones(64))


@pytest.mark.parametrize("spec", ["rect:300", "pm:400:20:1"])
def test_live_special_sources(spec):
    from live.sources import parse_signal_spec

    signal = parse_signal_spec(spec)
    t = np.arange(1024) / 4096
    data = signal.generate(t)
    np.testing.assert_array_equal(signal.t, t)
    assert str(signal) and np.isfinite(data).all()


@pytest.mark.parametrize("window", ["kaiser", "hann", "hamming", "blackman", "bartlett", "boxcar"])
def test_fir_window(window):
    from scipy.signal import firwin
    from signal_analyser import FIRFilter

    filt = FIRFilter(32, 100, None, "lowpass", 1024, beta=6, window=window)
    expected = ("kaiser", 6) if window == "kaiser" else window
    np.testing.assert_allclose(filt.b, firwin(33, 100, fs=1024, window=expected))
    assert window in str(filt)


@pytest.mark.parametrize("order", [255, 512])
@pytest.mark.parametrize("shape", [(4096,), (4096, 2)])
def test_fft_fir_matches_filtfilt(order, shape):
    from scipy.signal import filtfilt
    from signal_analyser import FIRFilter

    x = np.random.default_rng(42).normal(size=shape)
    source = samples(x.copy())
    filt = FIRFilter(order, 90, 160, "bandpass", 1024, window="hann")
    result = filt.apply(source)
    np.testing.assert_array_equal(source.data, x)
    np.testing.assert_allclose(result.data, filtfilt(filt.b, 1, x, axis=0), atol=1e-12)
    assert not np.shares_memory(result.data, source.data)
    with pytest.raises(ValueError):
        filt.apply(samples(x[:3 * (order + 1)]))


@pytest.mark.parametrize("family", ["fir", "iir"])
def test_response_matches_filtered_tone(family):
    from signal_analyser import FIRFilter, IIRFilter

    if family == "fir":
        filt = FIRFilter(64, 128, None, "lowpass", 1024)
    else:
        filt = IIRFilter(4, 128, "lowpass", 1024, "butter")
    freq, gain = filt.response()
    x = np.cos(2 * np.pi * 128 * np.arange(4096) / 1024)
    y = filt.apply(samples(x)).data
    np.testing.assert_allclose(y[512:-512], x[512:-512] * gain[freq == 128], atol=1e-10)


def test_kaiser_estimate_and_comparison(tmp_path, monkeypatch):
    from signal_analyser import FIRFilter
    import matplotlib.pyplot as plt

    monkeypatch.chdir(tmp_path)
    order, beta = FIRFilter.estimate_order(1024, 40, 100, "highpass")
    assert order % 2 == 0
    filt = FIRFilter(order, 200, None, "highpass", 1024, beta=beta)
    w, gain = filt.response()
    assert np.max(gain[w < 180]) < 10 ** (-97 / 20)
    before = filt.b.copy()
    fig = filt.plot(show=False, compare=True)
    assert len(fig.axes[0].lines) == 7
    assert np.nanmax(abs(fig.axes[1].lines[0].get_ydata())) > 0
    assert np.nanmax(abs(fig.axes[1].lines[1].get_ydata())) == 0
    np.testing.assert_array_equal(before, filt.b)
    plt.close(fig)


def test_narrow_fir_plot_grid():
    from scipy.signal import freqz
    from signal_analyser import FIRFilter

    filt = FIRFilter(64, 420, 425, "bandpass", 44100)
    w, gain = filt.response()
    assert np.all(np.diff(w) > 0)
    assert np.count_nonzero((w >= 420) & (w <= 425)) > 50
    _, h = freqz(filt.b, worN=w, fs=filt.fs)
    np.testing.assert_allclose(gain, abs(h)**2, atol=1e-12)


def test_iir_narrow_band_overflow_and_recovery():
    import warnings
    from signal_analyser import IIRFilter

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError):
            IIRFilter(500, 430, "bandpass", 44100, "butter", 450)
        filt = IIRFilter(4, 430, "bandpass", 44100, "butter", 450)
        t = np.arange(132300) / 44100
        tone = np.sin(2 * np.pi * 440 * t)
        y = filt.apply(samples(tone + np.sin(2 * np.pi * 600 * t))).data
        assert np.isfinite(y).all()
        np.testing.assert_allclose(y[44100:-44100], tone[44100:-44100], atol=1e-6)


def test_iir_rejects_nonfinite_output(monkeypatch):
    from scipy import signal
    from signal_analyser import IIRFilter

    filt = IIRFilter(4, 430, "bandpass", 44100, "butter", 450)
    monkeypatch.setattr(signal, "sosfiltfilt", lambda *args, **kwargs: np.array([np.nan]))
    with pytest.raises(ValueError, match="неконечные"):
        filt.apply(samples(np.ones(100)))


@pytest.mark.parametrize("kind", ["iir", "fir", "long_fir"])
@pytest.mark.parametrize("zero_phase", [False, True])
def test_filter_modes(kind, zero_phase):
    from scipy import signal
    from signal_analyser import FIRFilter, IIRFilter

    x = np.random.default_rng(42).normal(size=(4096, 2))
    if kind == "iir":
        filt = IIRFilter(4, 100, "lowpass", 1024, "butter", zero_phase=zero_phase)
        process = signal.sosfiltfilt if zero_phase else signal.sosfilt
        expected = process(filt.sos, x, axis=0)
        b, a = signal.sos2tf(filt.sos)
    else:
        order = 31 if kind == "fir" else 512
        filt = FIRFilter(order, 100, None, "lowpass", 1024, zero_phase=zero_phase)
        process = signal.filtfilt if zero_phase else signal.lfilter
        b, a = filt.b, [1]
        expected = process(b, a, x, axis=0)
    np.testing.assert_allclose(filt.apply(samples(x)).data, expected, atol=1e-12)
    w, gain = filt.response()
    _, h = signal.freqz(b, a, worN=w, fs=1024)
    np.testing.assert_allclose(gain, abs(h)**(2 if zero_phase else 1), atol=1e-12)
    grid = np.arange(10., 90., 10.)
    _, gd = signal.group_delay((b, a), w=grid, fs=1024)
    np.testing.assert_allclose(filt._delay(grid), gd, atol=1e-9)
    impulse, symmetric = filt.impulse_responses()
    unit = np.zeros(4096)
    unit[2048] = 1
    response = filt.apply(samples(unit)).data
    target = symmetric if zero_phase else impulse
    start = 2048 - (len(impulse) - 1 if zero_phase else 0)
    np.testing.assert_allclose(response[start:start+len(target)], target, atol=1e-10)


def test_one_pass_short_record_and_kaiser():
    from signal_analyser import FIRFilter, IIRFilter

    for filt in (FIRFilter(32, 100, None, "lowpass", 1024, zero_phase=False),
                 IIRFilter(4, 100, "lowpass", 1024, "butter", zero_phase=False)):
        assert filt.apply(samples(np.ones(4))).data.shape == (4,)
    single = FIRFilter.estimate_order(1024, 40, 80, "lowpass", zero_phase=False)
    double = FIRFilter.estimate_order(1024, 40, 80, "lowpass")
    assert single[0] > double[0] and single[1] > double[1]
