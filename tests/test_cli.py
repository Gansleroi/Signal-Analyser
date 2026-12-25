import runpy

import matplotlib.pyplot as plt
import numpy as np
import pytest

from signal_analyser.cli.app import Cli, get_choice, get_float_positive, get_int_even


def answers(monkeypatch, values):
    responses = iter(map(str, values))
    monkeypatch.setattr("builtins.input", lambda prompt: next(responses))


@pytest.mark.parametrize("form", range(1, 24))
def test_menu_generators(form, monkeypatch):
    params = [form, 1]
    if form in (1, 2, 3, 4, 5, 6, 7, 8, 13, 22, 23):
        params += [64, 0]
    params += {
        5: [8, 0.5],
        6: [128],
        7: [8, 1],
        8: [2],
        9: [0.02],
        13: [256, 1, 16],
        16: [4],
        21: [2],
        22: [8, 0.5],
        23: [8, 0.5],
    }.get(form, [])
    answers(monkeypatch, [1, 2048, 1, *params, "n", "n", "n", "n", "n"])
    captured = []
    monkeypatch.setattr(
        Cli,
        "_analyse_and_plot",
        lambda self, signal_obj, description: captured.append(signal_obj.data),
    )
    Cli()
    (data,) = captured
    assert data.shape == (2048,)
    assert np.isfinite(data).all()


def test_input_retries(monkeypatch):
    answers(monkeypatch, ["bad", "inf", "nan", -1, 2, "bad", 10, 3, 4, "?", " Y "])
    assert get_float_positive("") == 2
    assert get_int_even("", "", 1, 8) == 4
    assert get_choice("", ["y", "n"]) == "y"


@pytest.mark.parametrize(
    "settings",
    [
        ["iir", "highpass", 1, 500, 3, 80, "ellip", 1, 40],
        ["fir", "highpass", 1, 3, 0, 100, 40, 100],
        ["fir", "bandstop", 2, 16, 50, 100, "kaiser", 6],
        ["fir", "lowpass", 2, 100000, 32, 90, "invalid", "Hann"],
    ],
)
def test_interactive_session(settings, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(plt, "show", lambda: None)
    answers(
        monkeypatch,
        [
            2,
            1024,
            1,
            1,
            1,
            64,
            0,
            1,
            0.2,
            128,
            0,
            "y",
            "y",
            "y",
            "y",
            "y",
            *settings,
            "c" if settings[1] == "lowpass" else "y",
            "n",
            "n",
        ],
    )
    try:
        with pytest.raises(SystemExit) as result:
            runpy.run_module("signal_analyser", run_name="__main__")
        assert result.value.code == 0
        assert list(tmp_path.glob("audio/*.wav"))
        assert list(tmp_path.glob("plots/psd*.png"))
    finally:
        plt.close("all")


def test_iir_retry_without_invalid_export(monkeypatch):
    from scipy import signal
    from signals import ImportSignal

    cli = Cli.__new__(Cli)
    cli.fs = 44100
    t = np.arange(132300) / cli.fs
    source = ImportSignal(np.sin(2 * np.pi * 440 * t), t, cli.fs)
    answers(monkeypatch, ["y", "iir", "bandpass", 2, 500, 6, 430, 450, "butter", 4, "n"])
    design = signal.iirfilter
    orders = []

    def simulate_overflow(**kwargs):
        orders.append(kwargs["N"])
        sos = design(**kwargs)
        if kwargs["N"] == 6:
            sos[0, 0] = np.nan
        return sos

    outputs = []
    monkeypatch.setattr(signal, "iirfilter", simulate_overflow)
    monkeypatch.setattr(cli, "_analyse_and_plot", lambda obj, desc: outputs.append(obj))
    monkeypatch.setattr(cli, "_audio_export", lambda signal_obj: outputs.append(signal_obj))
    cli._handle_filtering(source, "440 Гц")
    assert orders == [6, 4]
    assert len(outputs) == 2 and outputs[0] is outputs[1]
    assert np.isfinite(outputs[0].data).all()
