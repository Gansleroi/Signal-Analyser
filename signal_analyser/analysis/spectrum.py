from functools import cached_property

import numpy as np

from signals.base import SampledSignal


class Spectrum:
    """FFT of a fixed signal, with samples along the first axis."""

    def __init__(self, signal_obj: SampledSignal, fs: float, use_hann: bool = False):
        self.t = signal_obj.t
        self.signal = np.asarray(signal_obj.data)
        if self.signal.ndim not in (1, 2) or not self.signal.size:
            raise ValueError("Ожидается непустой сигнал")
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError("Частота дискретизации должна быть положительной")
        self.fs = fs
        self.use_hann = use_hann
        size = len(self.signal)
        self.n = size // 2 + 1
        self.norm_factor = 1.0
        if use_hann:
            if size < 3:
                raise ValueError("Для окна Ханна нужно хотя бы три отсчёта")
            self.window = np.hanning(size)
            self.norm_factor = self.window.mean()

    def _samples(self):
        if not self.use_hann:
            return self.signal
        window = self.window if self.signal.ndim == 1 else self.window[:, None]
        return self.signal * window

    @cached_property
    def _full(self):
        return np.fft.fft(self._samples(), axis=0)

    @cached_property
    def _real(self):
        return np.fft.rfft(self._samples(), axis=0)

    def spec(self) -> np.ndarray:
        self.data = self._full
        return self.data

    def real_spec(self) -> np.ndarray:
        self.data = self._real
        return self.data

    def freqs(self) -> np.ndarray:
        return np.fft.rfftfreq(len(self.signal), 1 / self.fs)

    def freqs_shifted(self) -> np.ndarray:
        return np.fft.fftshift(np.fft.fftfreq(len(self.signal), 1 / self.fs))

    def amplitude_spectrum(self) -> np.ndarray:
        """One-sided amplitudes for real samples, including DC and Nyquist."""
        amplitude = np.abs(self.real_spec()) / (len(self.signal) * self.norm_factor)
        stop = None if len(self.signal) % 2 else -1
        amplitude[1:stop] *= 2
        self.amplitude = amplitude
        return amplitude

    def amplitude_spectrum_shifted(self) -> np.ndarray:
        amplitude = np.abs(self.spec()) / (len(self.signal) * self.norm_factor)
        self.amplitude = np.fft.fftshift(amplitude, axes=0)
        return self.amplitude

    @staticmethod
    def _phase(transform, tolerance):
        amplitude = np.abs(transform)
        threshold = amplitude.max(axis=0, keepdims=True) * tolerance
        return np.where(amplitude > threshold, np.angle(transform, deg=True), np.nan)

    def phase_spectrum_shifted(self) -> np.ndarray:
        self.phase_spectrum = np.fft.fftshift(self._phase(self.spec(), 1e-6), axes=0)
        return self.phase_spectrum

    def phase_real_spec(self) -> np.ndarray:
        self.phase_spectrum = self._phase(self.real_spec(), 1e-7)
        return self.phase_spectrum

    # Compatibility with the original API.
    real_freqs = freqs
    real_amplspec = amplspec = amplitude_spectrum
    amplspec_shifted = amplitude_spectrum_shifted
    phasespec_shifted = phase_spectrum_shifted


Spectr = Spectrum
