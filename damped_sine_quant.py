from signals import DampedSineSignal
import numpy as np
from adc import adc_any_bit, dithering
from spec import Spectr
from graph import Plot
import soundfile as sf

BITS = 16
fs = 48000
duration = 2.0

amplitude = 6.0
frequency = 440.0
phase = 0.0
damping = 3.0

N = int(duration * fs)

t = np.arange(N) / fs

signal = DampedSineSignal(ampl=amplitude, freq=frequency, phase=phase, damping=damping)
signal.generate(t=t)

sf.write("audio/Damped_Sine.flac", signal.data, fs, subtype="PCM_24")

spec = Spectr(
    fs=fs,
    signal_obj=signal,
    use_hann=False
)

spec.amplspec_shifted()
spec.phasespec_shifted()
spec.freqs_shifted()

pl = Plot(
    signal=signal.data,
    amplsp=spec.amplitude,
    phasesp=spec.phase_spectrum,
    t=t,
    fs=fs,
    freqs=spec._freqs_shifted,
    description="Затухающий синус"
)

pl.plots()

v_max, v_min = signal.data.max(), signal.data.min()

_, restore = adc_any_bit(signal_obj=signal, bits=BITS, v_min=v_min, v_max=v_max)

sf.write(f"audio/Damped_Sine_adc{BITS}.flac", restore.data, fs, subtype="PCM_24")

spec_restore = Spectr(
    fs=fs,
    signal_obj=restore,
    use_hann=False
)

spec_restore.amplspec_shifted()
spec_restore.phasespec_shifted()
spec_restore.freqs_shifted()

pl_r = Plot(
    signal=restore.data,
    amplsp=spec_restore.amplitude,
    phasesp=spec_restore.phase_spectrum,
    t=t,
    fs=fs,
    freqs=spec_restore._freqs_shifted,
    description=f"Затухающий синус после {BITS} битного АЦП"
)

pl_r.plots()