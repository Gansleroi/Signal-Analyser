"""Обработка сигнала для live-режима (только numpy, без GUI и аудио)."""

import threading
from math import comb

import numpy as np

try:                                   # scipy.fft быстрее numpy.fft
    from scipy.fft import rfft as _rfft
except ImportError:                    # без scipy работает и на numpy
    _rfft = np.fft.rfft


try:                                   # необязательно: ускоряет шумоформирование
    from numba import njit
    HAVE_NUMBA = True
except ImportError:
    njit = None
    HAVE_NUMBA = False


def _shape_kernel(xs, err, coef, vmin, step, levels):
    """Ядро шумоформирования: тот же алгоритм, что в Quantizer.process,
    но на массивах, чтобы numba мог его скомпилировать. err меняется на месте."""
    out = np.empty(xs.size)
    order = coef.size
    for n in range(xs.size):
        v = xs[n]
        for k in range(order):
            v += coef[k] * err[k]
        c = int((v - vmin) / step)
        if c < 0:
            c = 0
        elif c > levels - 1:
            c = levels - 1
        q = vmin + (c + 0.5) * step
        e = q - v
        if e > step:
            e = step
        elif e < -step:
            e = -step
        for k in range(order - 1, 0, -1):
            err[k] = err[k - 1]
        err[0] = e
        out[n] = q
    return out


_shape_fast = njit(cache=True)(_shape_kernel) if HAVE_NUMBA else None


class RingBuffer:
    """Кольцевой буфер: аудио-поток пишет, GUI читает последние n отсчётов."""

    def __init__(self, size: int) -> None:
        self.size = int(size)
        self._buf = np.zeros(self.size, dtype=np.float32)
        self._pos = 0                    # куда пишем следующий отсчёт
        self.total = 0                   # сколько отсчётов записано за всё время
        self._lock = threading.Lock()

    def write(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float32)
        written = x.size
        if x.size >= self.size:
            x = x[-self.size:]
        n = x.size
        with self._lock:
            self.total += written
            end = self._pos + n
            if end <= self.size:
                self._buf[self._pos:end] = x
            else:
                k = self.size - self._pos
                self._buf[self._pos:] = x[:k]
                self._buf[:end - self.size] = x[k:]
            self._pos = end % self.size

    def latest(self, n: int) -> np.ndarray:
        """Последние n отсчётов в хронологическом порядке (копия)."""
        n = min(int(n), self.size)
        with self._lock:
            idx = np.arange(self._pos - n, self._pos)
            return np.take(self._buf, idx, mode="wrap")


    def window(self, end: int, n: int):
        """n отсчётов, заканчивающихся на абсолютной позиции `end`
        (номер отсчёта с начала записи). None, если они уже затёрты
        или ещё не записаны."""
        n = int(n)
        with self._lock:
            if end > self.total or end - n < self.total - self.size:
                return None
            stop = self._pos - (self.total - end)
            return np.take(self._buf, np.arange(stop - n, stop), mode="wrap")


class RowScheduler:
    """Моменты добавления строк водопада: ровно `rate` строк на секунду
    звука, считая по числу записанных отсчётов (а не по тикам таймера).
    Просадка fps не замедляет водопад: просто за тик набегает несколько строк.
    """

    def __init__(self, fs: float, rate: float, start: int = 0) -> None:
        self.hop = float(fs) / float(rate)
        self.reset(start)

    def reset(self, total: int) -> None:
        self._next = total + self.hop

    def poll(self, total: int, max_rows: int) -> list:
        """Абсолютные позиции концов окон для строк, набежавших к `total`."""
        ends = []
        while self._next <= total:
            ends.append(int(self._next))
            self._next += self.hop
        return ends[-max_rows:]


class LiveSpectrum:
    """Амплитудный спектр блока в дБFS: синус с амплитудой 1.0 даёт 0 дБ.

    Нормировка та же, что в Spectr.real_amplspec(): окно Ханна, деление
    на N·mean(window), удвоение (односторонний спектр).
    Сглаживание: мгновенный подъём, экспоненциальный спад (в дБ).
    """

    FLOOR_DB = -140.0

    def __init__(self, fs: float, n: int = 4096, release: float = 0.2,
                 peak_decay_db: float = 0.3) -> None:
        self.fs = float(fs)
        self.release = release
        self.peak_decay_db = peak_decay_db
        self.set_size(n)

    def set_size(self, n: int) -> None:
        if int(n) < 3:
            raise ValueError("Для окна Ханна нужно хотя бы три отсчёта")
        self.n = int(n)
        self.window = np.hanning(self.n)
        self.norm = self.n * self.window.mean()
        self._w32 = self.window.astype(np.float32)
        self.freqs = np.fft.rfftfreq(self.n, 1.0 / self.fs)
        self.db = np.full(self.freqs.size, self.FLOOR_DB)
        self.peak = self.db.copy()

    def reset_peak(self) -> None:
        self.peak = self.db.copy()

    def analyze(self, block: np.ndarray) -> np.ndarray:
        """Спектр блока в дБFS без сглаживания и без изменения состояния."""
        if block.size != self.n:
            raise ValueError(f"ожидался блок из {self.n} отсчётов, получено {block.size}")
        amp = np.abs(_rfft(block.astype(np.float32, copy=False) * self._w32)) / self.norm
        amp[1:None if self.n % 2 else -1] *= 2.0                          # DC и Найквист не удваиваем
        return np.maximum(20.0 * np.log10(amp + 1e-12), self.FLOOR_DB)

    def process(self, block: np.ndarray, dt_scale: float = 1.0) -> np.ndarray:
        db = self.analyze(block)

        # release и спад пика заданы «на кадр при 60 fps»; dt_scale = 60/fps
        rel = 1.0 - (1.0 - self.release) ** dt_scale
        self.db = np.where(db > self.db, db, self.db + (db - self.db) * rel)
        self.peak = np.maximum(self.peak - self.peak_decay_db * dt_scale, db)
        return self.db


class LogBinner:
    """Сжатие линейного спектра до `cols` точек на лог-оси (или линейной).

    Там, где в столбец попадает несколько бинов БПФ, берётся максимум
    (пики не теряются); где бинов меньше одного на столбец (низкие частоты),
    значение интерполируется. Индексы считаются один раз, а не на каждый кадр.
    """

    def __init__(self, freqs: np.ndarray, f_min: float, f_max: float,
                 cols: int, log: bool = True) -> None:
        edges = (np.geomspace(f_min, f_max, cols + 1) if log
                 else np.linspace(f_min, f_max, cols + 1))
        self.freqs = freqs
        self.x = np.sqrt(edges[:-1] * edges[1:]) if log else 0.5 * (edges[:-1] + edges[1:])
        self.idx = np.searchsorted(freqs, edges).clip(0, freqs.size - 1)
        self.multi = np.diff(self.idx) > 1

    def __call__(self, y: np.ndarray) -> np.ndarray:
        mx = np.maximum.reduceat(y, self.idx[:-1])
        return np.where(self.multi, mx, np.interp(self.x, self.freqs, y))


def peak_info(db: np.ndarray, freqs: np.ndarray, fmin: float = 20.0):
    """Частота и уровень главного пика (параболическая интерполяция по дБ)."""
    i0 = int(np.searchsorted(freqs, fmin))
    if i0 >= db.size - 1:
        i0 = 0
    k = int(np.argmax(db[i0:])) + i0
    if 1 <= k < db.size - 1:
        a, b, c = db[k - 1], db[k], db[k + 1]
        den = a - 2.0 * b + c
        delta = 0.5 * (a - c) / den if den != 0 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
        return freqs[k] + delta * (freqs[1] - freqs[0]), b - 0.25 * (a - c) * delta
    return float(freqs[k]), float(db[k])


class Quantizer:
    """Блочный АЦП-квантователь с дизерингом и шумоформированием.

    bits = 0         -> обход (сигнал не меняется)
    dither           -> TPDF-дизеринг ±1 МЗР (как dithering() в adc.py)
    order = 0..3     -> порядок шумоформирования, NTF = (1 - z^-1)^order,
                        т.е. шум вытесняется в область высоких частот.
    Вход/выход в диапазоне [v_min, v_max] (по умолчанию ±1).
    Состояние обратной связи переносится между блоками.
    """

    MAX_ORDER = 3
    use_numba = HAVE_NUMBA          # можно выключить для сравнения: Quantizer.use_numba = False

    def __init__(self, bits: int = 0, dither: bool = False, order: int = 0,
                 v_min: float = -1.0, v_max: float = 1.0,
                 seed: int | None = None) -> None:
        self.v_min, self.v_max = float(v_min), float(v_max)
        self._rng = np.random.default_rng(seed)
        self._lock = threading.Lock()
        self.bits = 0
        self.dither = False
        self.order = 0
        self._err = []
        self.configure(bits, dither, order)
        if self.use_numba:                    # компиляция сейчас, а не посреди воспроизведения
            _shape_fast(np.zeros(2), np.zeros(1), np.array([-1.0]), -1.0, 0.1, 16)

    def configure(self, bits: int | None = None, dither: bool | None = None,
                  order: int | None = None) -> None:
        with self._lock:
            if bits is not None:
                self.bits = int(bits)
            if dither is not None:
                self.dither = bool(dither)
            if order is not None:
                self.order = max(0, min(self.MAX_ORDER, int(order)))
            self._err = [0.0] * self.order

    @property
    def lsb(self) -> float:
        return (self.v_max - self.v_min) / 2 ** self.bits if self.bits else 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        with self._lock:
            bits, dither, order = self.bits, self.dither, self.order
            if bits <= 0:
                return x
            levels = 2 ** bits
            vmin, vmax = self.v_min, self.v_max
            step = (vmax - vmin) / levels

            xs = np.asarray(x, dtype=np.float64)
            if dither:
                xs = (xs + self._rng.uniform(-step / 2, step / 2, xs.shape)
                      + self._rng.uniform(-step / 2, step / 2, xs.shape))

            if order == 0:
                codes = np.clip(np.floor((xs - vmin) / step), 0, levels - 1)
                return (vmin + (codes + 0.5) * step).astype(np.float32)

            coef = [(-1) ** k * comb(order, k) for k in range(1, order + 1)]
            if self.use_numba:
                err_arr = np.array(self._err, dtype=np.float64)
                out = _shape_fast(xs, err_arr, np.array(coef, dtype=np.float64),
                                  vmin, step, levels)
                self._err = err_arr.tolist()
                return out.astype(np.float32)
            err = self._err
            out = np.empty(xs.size, dtype=np.float64)
            for n, v0 in enumerate(xs.tolist()):
                v = v0
                for k in range(order):
                    v += coef[k] * err[k]
                c = int((v - vmin) / step)
                c = 0 if c < 0 else (levels - 1 if c > levels - 1 else c)
                q = vmin + (c + 0.5) * step
                e = q - v
                if e > step:               # защита от неустойчивости при
                    e = step               # перегрузке квантователя
                elif e < -step:
                    e = -step
                err = [e] + err[:-1]
                out[n] = q
            self._err = err
            return out.astype(np.float32)
