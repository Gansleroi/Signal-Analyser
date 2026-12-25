import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import matplotlib.pyplot as plt
import numpy as np
import pytest

import live_main
from live import app
from live.dsp import Quantizer
from live.engine import AudioEngine
from live.sources import FileSource, GeneratorSource, MicSource, parse_signal_spec
from signal_analyser import PSD
from signal_analyser.io import AudioExporter, imp


@pytest.fixture
def stereo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    t = np.arange(8000) / 8000
    data = np.sin(2 * np.pi * t[:, None] * [250, 500])
    AudioExporter.save_to_wav("tones.wav", data, 8000)
    return str(tmp_path / "audio/tones.wav")


def test_stereo_roundtrip(stereo):
    data, fs, t = imp(stereo)
    assert fs == len(t) == 8000
    np.testing.assert_array_equal(data[[0, -1]], 0)
    mono, _, times = imp(stereo, 0.25, 0.1, mono=True)
    np.testing.assert_allclose(mono, data[2000:2800].mean(axis=1))
    assert times[-1] == 799 / 8000
    fig = PSD(fs, data).welch(show=False, save=False)
    peaks = [line.get_xdata()[line.get_ydata().argmax()] for line in fig.axes[0].lines]
    plt.close(fig)
    assert peaks == [250, 500]
    source = FileSource(stereo, channel=1, loop=False)
    source.seek(0.5)
    np.testing.assert_allclose(source.read(4010), np.pad(data[4000:, 1], (0, 10)))
    with pytest.raises(ValueError):
        FileSource(stereo, start_s=1)


@pytest.mark.parametrize("args", [["gen", "sine:440"], ["file", "test.wav"], ["mic"]])
def test_live_renderer_selection(args):
    parser = live_main.build_parser()
    assert parser.parse_args(args).renderer == "qt"
    for renderer in ("qt", "opengl", "wgpu"):
        assert parser.parse_args([*args, "--renderer", renderer]).renderer == renderer


def test_live_entrypoints(monkeypatch, stereo):
    run = Mock()
    monkeypatch.setattr(app, "run", run)
    monkeypatch.setattr(sys, "argv", ["live", "gen", "sine:440", "--device", "2"])
    with pytest.raises(SystemExit) as result:
        runpy.run_module("live", run_name="__main__")
    assert result.value.code == 0
    assert run.call_args.kwargs["device"] == 2
    assert live_main.main(["file", stereo]) == 0
    assert isinstance(run.call_args.args[0], FileSource)
    run.side_effect = OSError("no device")
    assert live_main.main(["mic"]) == 1
    assert isinstance(run.call_args.args[0], MicSource)


@pytest.mark.parametrize("mic", [True, False])
def test_audio_callbacks(mic, monkeypatch):
    stream = Mock(time=1.5, latency=(0, 0.25))
    factory = Mock(return_value=stream)
    monkeypatch.setitem(
        sys.modules, "sounddevice", SimpleNamespace(Stream=factory, OutputStream=factory)
    )
    source = MicSource(8000) if mic else GeneratorSource([parse_signal_spec("sine:250")], fs=8000)
    engine = AudioEngine(source, block=8000)
    engine.start()
    callback = factory.call_args.kwargs["callback"]
    out = np.empty((8000, 2), dtype=np.float32)
    clock = SimpleNamespace(currentTime=1.0, outputBufferDacTime=1.25)
    args = [out, 8000, clock, True]
    if mic:
        args.insert(0, np.ones((8000, 1), dtype=np.float32))
    callback(*args)
    assert engine.error is None and engine.xruns == 1
    if mic:
        np.testing.assert_array_equal(out, 0)
        np.testing.assert_array_equal(engine.ring.latest(8000), 1)
        engine.monitor = True
    else:
        np.testing.assert_allclose(out[:, 0], engine.ring.latest(8000) * 0.5)
    assert engine.audible_pos() == 2000
    clock.outputBufferDacTime = 0
    callback(*args)
    assert engine.lag_seconds() == 0.75
    engine.paused = True
    callback(*args)
    np.testing.assert_array_equal(out, 0)
    assert engine.ring.total == 16000
    engine.stop()
    stream.close.assert_called_once()


def test_window_controls_and_waterfall():
    qt = app.QtWidgets.QApplication.instance() or app.QtWidgets.QApplication([])
    source = GeneratorSource([parse_signal_spec("sine:440")])
    quant = Quantizer()
    engine = AudioEngine(source, quant)
    window = app.SpectrumWindow(engine, quant)
    try:
        window.timer.stop()
        window.chk_log.toggle()
        window.cmb_bits.setCurrentIndex(1)
        assert quant.bits == 16
        window.cmb_fft.setCurrentIndex(0)
        assert window.spec.n == 1024
        window._on_volume(50)
        assert engine.volume == 0.25
        window._on_pause(True)
        window._tick()
        assert engine.paused
        window._on_pause(False)
        window.sld_seek.setValue(500)
        window._on_seek()
        assert source.position == pytest.approx(source.duration / 2, abs=1 / source.fs)
        engine.ring.write(source.read(8192))
        window._tick()
        assert window.wf.max() > -10
        assert window.spec.freqs[window.spec.db.argmax()] == pytest.approx(440, abs=44)
    finally:
        window.close()
        qt.processEvents()
