"""Обработка сигнала для live-режима (только numpy, без GUI и аудио)."""

import threading
from math import comb

import numpy as np


class RingBuffer:
    """Кольцевой буфер: аудио-поток пишет, GUI читает последние n отсчётов."""

    def __init__(self, size: int) -> None:
        self.size = int(size)
        self._buf = np.zeros(self.size, dtype=np.float32)
        self._pos = 0                    # куда пишем следующий отсчёт
        self._lock = threading.Lock()

    def write(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float32)
        if x.size >= self.size:
            x = x[-self.size:]
        n = x.size
        with self._lock:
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
        self.n = int(n)
        self.window = np.hanning(self.n)
        self.norm = self.n * self.window.mean()
        self.freqs = np.fft.rfftfreq(self.n, 1.0 / self.fs)
        self.db = np.full(self.freqs.size, self.FLOOR_DB)
        self.peak = self.db.copy()

    def reset_peak(self) -> None:
        self.peak = self.db.copy()

    def process(self, block: np.ndarray) -> np.ndarray:
        if block.size != self.n:
            raise ValueError(f"ожидался блок из {self.n} отсчётов, получено {block.size}")
        amp = np.abs(np.fft.rfft(block * self.window)) / self.norm
        amp[1:-1] *= 2.0                          # DC и Найквист не удваиваем
        db = np.maximum(20.0 * np.log10(amp + 1e-12), self.FLOOR_DB)

        self.db = np.where(db > self.db, db,
                           self.db + (db - self.db) * self.release)
        self.peak = np.maximum(self.peak - self.peak_decay_db, db)
        return self.db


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
