from signals.base import SampledSignal
import copy
import warnings
from scipy import signal
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime

from signal_analyser.processing.autoscale import follow_x

class Filter:

    DB_FLOOR = -120.0

    def view_range(self) -> tuple[float, float]:

        nyq = self.fs / 2.0
        edges = np.atleast_1d(self.Wn).astype(float)
        if self.btype in ('lowpass', 'highpass'):
            return 0.0, min(nyq, 4.0 * edges[0])
        f1, f2 = edges
        width = f2 - f1
        return max(0.0, f1 - 3 * width), min(nyq, f2 + 3 * width)

    def response(self, zoom=True):
        # The reverse pass contributes the complex conjugate of H.
        if self.sos_or_b():
            size = 1 << (max(4096, 8 * self.numtaps) - 1).bit_length()
            w, h = signal.freqz(self.b, worN=size, fs=self.fs)
            lo, hi = self.view_range()
            if zoom and (hi - lo) * 2 * size / self.fs < 256:
                # Resolve very narrow plots without allocating a huge full FFT.
                local = np.linspace(lo, hi, 513)
                values = signal.zoom_fft(self.b, [lo, hi], m=len(local),
                                         fs=self.fs, endpoint=True)
                keep = (w < lo) | (w > hi)
                w = np.concatenate((w[keep], local))
                h = np.concatenate((h[keep], values))
                indices = np.argsort(w)
                w, h = w[indices], h[indices]
        else:
            grid = np.linspace(0, self.fs / 2, 4097)
            if zoom:
                grid = np.union1d(grid, np.linspace(*self.view_range(), 2049))
            w, h = signal.sosfreqz(self.sos, worN=np.union1d(grid, self.Wn), fs=self.fs)
        with np.errstate(over="raise", invalid="raise"):
            gain = np.abs(h) ** 2
        if not np.isfinite(gain).all():
            raise ValueError("Не удалось вычислить конечную АЧХ.")
        return w, gain

    def plot(self, show: bool = True, zoom: bool = True, compare: bool = False):
        w, gain = self.response(zoom)
        mag_db = 20 * np.log10(np.maximum(gain, 1e-10))

        fig, (ax_mag, ax_phase) = plt.subplots(
            2, 1, figsize=(12, 6), sharex=True, layout="constrained")

        ax_mag.plot(w, mag_db, label=getattr(self, "window", self.ftype), linewidth=2)
        if compare and self.sos_or_b():
            for window in self.WINDOWS:
                if window == self.window:
                    continue
                other = copy.copy(self)
                other.window = window
                other.design()
                freq, amplitude = other.response(zoom)
                label = f"kaiser (β={other.beta:g})" if window == "kaiser" else window
                ax_mag.plot(freq, 20 * np.log10(np.maximum(amplitude, 1e-10)),
                            label=label, alpha=0.75)
            ax_mag.legend(ncol=3)
        ax_mag.set_title('АЧХ')
        ax_mag.set_ylabel('Амплитуда (дБ)')
        ax_mag.grid(True)

        ax_phase.plot(w, np.zeros_like(w))
        ax_phase.set_title('ФЧХ после двух проходов')
        ax_phase.set_xlabel('Частота (Гц)')
        ax_phase.set_ylabel('Фаза (радианы)')
        ax_phase.grid(True)

        fig.suptitle(self.__str__())

        follow_x(ax_mag, margin=0.05, clip=(self.DB_FLOOR, None))
        follow_x(ax_phase, margin=0.05)
        ax_mag.set_xlim(*(self.view_range() if zoom else (0, self.fs / 2)))

        folder_name = "plots"
        os.makedirs(folder_name, exist_ok=True)
        now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = os.path.join(folder_name, f"filter_{now}.png")
        fig.savefig(filename, dpi=150)
        print(f"График АЧХ и ФЧХ фильтра сохранен в файл: {filename}")

        if show:
            plt.show()
            plt.close(fig)
        return fig

    def sos_or_b(self):
        return self.ftype is None


class IIRFilter(Filter):
    # Conservative interactive limit. Narrow bands can fail even below it.
    CLI_MAX_ORDER = 32


    def __init__(self, n: int, cut_off1: float, btype: str,
                    fs: float, ftype: str, cut_off2=None, rp=None, rs=None) -> None:
        self.n = n
        self.btype = btype
        self.fs = fs
        self.ftype = ftype
        self.rp = rp
        self.rs = rs
        self.sos: np.ndarray | None = None
        
        if btype in ['bandpass', 'bandstop']:
            if cut_off2 is None:
                raise ValueError("cut_off2 обязателен для"
                " btype='bandpass' или 'bandstop'")
            self.Wn = (cut_off1, cut_off2)
        else:
            self.Wn = cut_off1

        self.design()

    def __str__(self):

        puls = None
        if self.btype == 'bandpass':
            desc = f' Полосовой на {self.Wn[0]} - {self.Wn[1]}'

        elif self.btype == 'lowpass':
            desc = f' ФНЧ на {self.Wn}'

        elif self.btype == 'highpass':
            desc = f' ФВЧ на {self.Wn}'

        elif self.btype == 'bandstop':
            desc = f' Режекторный на {self.Wn}'

        if self.ftype == 'butter':
            f_type = 'Баттерворта'

        elif self.ftype == 'cheby1':
            f_type = 'Чебышёва 1'
            puls = f'Пульсации в полосе пропускания: {self.rp} Дб'

        elif self.ftype == 'cheby2':
            f_type = 'Чебышёва 2'
            puls = f'Пульсации в полосе задерживания: {self.rs} Дб'

        elif self.ftype == 'ellip':
            f_type = 'Эллиптический'
            puls = f'Пульсации в полосе пропускания: {self.rp} Дб, задерживания: {self.rs} Дб'

        elif self.ftype == 'bessel':
            f_type = 'Бесселя'

        if puls is None:
            return "БИХ фильтр "+ f_type + desc

        else:
            return "БИХ фильтр " + f_type + desc + '\n' + puls
    
    def design(self) -> None:

        kwargs = {
            'N': self.n, 'Wn': self.Wn, 'btype': self.btype,
            'ftype': self.ftype, 'output': 'sos', 'fs': self.fs
        }

        if self.rp is not None:
            kwargs['rp'] = self.rp
        if self.rs is not None:
            kwargs['rs'] = self.rs
            
        self.sos = None
        try:
            with warnings.catch_warnings(), np.errstate(over="raise", invalid="raise", divide="raise"):
                warnings.simplefilter("error", RuntimeWarning)
                sos = signal.iirfilter(**kwargs)
        except (RuntimeWarning, ArithmeticError, np.linalg.LinAlgError) as exc:
            raise ValueError("Численная ошибка при расчёте БИХ-фильтра.") from exc

        # Each normalized real biquad must have both poles inside the unit circle.
        a1, a2 = sos[:, 4], sos[:, 5]
        if (not np.isfinite(sos).all() or np.any(~sos[:, :3].any(axis=1))
                or np.any(np.abs(a2) >= 1) or np.any(np.abs(a1) >= 1 + a2)):
            raise ValueError("Некорректные коэффициенты или неустойчивый БИХ-фильтр.")
        self.sos = sos

    def apply(self, signal_obj: SampledSignal) -> SampledSignal:
        if self.sos is None:
            self.design()
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            filtered_data = signal.sosfiltfilt(self.sos, signal_obj.data, axis=0)
        if not np.isfinite(filtered_data).all():
            raise ValueError("После БИХ-фильтрации получены неконечные значения.")
        new_signal = copy.copy(signal_obj)
        new_signal.data = filtered_data
        return new_signal


class FIRFilter(Filter):
    WINDOWS = ("kaiser", "hann", "hamming", "blackman", "bartlett", "boxcar")

    @staticmethod
    def estimate_order(fs, width, attenuation, btype):
        """Estimate Kaiser parameters for the combined stopband attenuation."""
        taps, beta = signal.kaiserord(attenuation / 2, width / (fs / 2))
        order = max(2, taps - 1)
        if btype in ("highpass", "bandstop"):
            order += order % 2
        return order, beta

     
    def __init__(self,n: int, cut_off1: float,
                 cut_off2: float | None, btype: str, fs: float, beta: float | None = None,
                 window: str = "kaiser") -> None:
        self.numtaps = n + 1
        self.window = window
        self.beta = 8.6 if beta is None else beta
        self.fs = fs
        self.btype = btype
        self.b: np.ndarray | None = None
        self.ftype = None

        if btype in ['bandpass', 'bandstop']:
            if cut_off2 is None:
                raise ValueError("cut_off2 обязателен для"
                    " btype='bandpass' или 'bandstop'")
            self.Wn = (cut_off1, cut_off2)
        else:
            self.Wn = cut_off1

        self.design()

    def __str__(self):

        if self.btype == 'bandpass':
            desc = f'Полосовой на {self.Wn[0]} - {self.Wn[1]}'

        elif self.btype == 'lowpass':
            desc = f'ФНЧ на {self.Wn}'

        elif self.btype == 'highpass':
            desc = f'ФВЧ на {self.Wn}'

        elif self.btype == 'bandstop':
            desc = f'Режекторный на {self.Wn}'

        window = self.window
        if window == "kaiser":
            window += f" (β={self.beta})"
        return f"КИХ-фильтр {desc} Гц, окно {window}"


    def design(self):

        self.b = signal.firwin(numtaps=self.numtaps,
                    cutoff=self.Wn,
                    pass_zero=self.btype,
                    window=("kaiser", self.beta) if self.window == "kaiser" else self.window,
                    fs=self.fs
        )


    def apply(self, signal_obj: SampledSignal) -> SampledSignal:
        if self.b is None:
            self.design()

        x = signal_obj.data
        if len(x) <= 3 * self.numtaps:
            raise ValueError(f"Для фильтра требуется более {3 * self.numtaps} отсчётов")
        if self.numtaps < 256:
            filtered_data = signal.filtfilt(self.b, 1.0, x, axis=0)
        else:
            # Only order samples on either side affect the retained output.
            # Odd reflection and two valid convolutions reproduce filtfilt.
            n = self.numtaps - 1
            x = np.asarray(x, dtype=np.result_type(x, self.b))
            padded = np.concatenate((2.0*x[:1] - x[n:0:-1], x,
                                     2.0*x[-1:] - x[-2:-n-2:-1]))
            kernel = self.b.reshape((-1,) + (1,) * (x.ndim - 1))
            forward = signal.oaconvolve(padded, kernel, mode="valid", axes=0)
            filtered_data = signal.oaconvolve(forward, kernel[::-1], mode="valid", axes=0)

        new_signal = copy.copy(signal_obj)
        new_signal.data = filtered_data
        return new_signal
