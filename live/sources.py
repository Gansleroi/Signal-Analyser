"""Источники звука для live-режима.

Все источники отдают моно float32 в диапазоне [-1, 1] блоками через read().
"""

import numpy as np


class Source:
    name = "source"
    fs = 44100
    live = False        # True: данные приходят снаружи (микрофон)
    seekable = False

    def read(self, frames: int) -> np.ndarray:
        raise NotImplementedError

    def close(self) -> None:
        pass


class _LoopSource(Source):
    """Источник поверх готового массива: читает по кругу или до конца."""

    def __init__(self, data: np.ndarray, fs: int, loop: bool = True,
                 name: str = "") -> None:
        self._data = np.ascontiguousarray(data, dtype=np.float32)
        if self._data.size == 0:
            raise ValueError("Источник не содержит отсчётов")
        self.fs = int(fs)
        self.loop = loop
        self.name = name
        self._pos = 0
        self.seekable = True

    @property
    def duration(self) -> float:
        return len(self._data) / self.fs

    @property
    def position(self) -> float:
        return self._pos / self.fs

    def seek(self, seconds: float) -> None:
        self._pos = int(np.clip(seconds * self.fs, 0, max(0, len(self._data) - 1)))

    def read(self, frames: int) -> np.ndarray:
        n = len(self._data)
        pos, i = self._pos, 0
        if pos + frames <= n:
            self._pos = pos + frames
            return self._data[pos:pos + frames].copy()
        out = np.zeros(frames, dtype=np.float32)
        while i < frames:
            if pos >= n:
                if not self.loop:
                    break
                pos = 0
            k = min(frames - i, n - pos)
            out[i:i + k] = self._data[pos:pos + k]
            i += k
            pos += k
        self._pos = pos
        return out


class GeneratorSource(_LoopSource):
    """Сигналы из signals/ (один или сумма), зацикленные без щелчка.

    Один период петли генерируется обычным signal.generate(t), так что
    любой ваш класс сигнала работает без изменений. Длину петли подбираем так,
    чтобы в неё укладывалось целое число периодов несущей/модулирующей частоты,
    а стык дополнительно сглаживаем кроссфейдом (хвост сигнала подмешивается
    в начало). ЛЧМ-сигнал зацикливается как повторяющаяся развёртка.
    """

    def __init__(self, signals, fs: int = 44100, loop_s: float = 2.0,
                 crossfade_ms: float = 20.0, peak: float = 0.8,
                 remove_dc: bool = True, name: str | None = None) -> None:
        if not isinstance(signals, (list, tuple)):
            signals = [signals]
        fs = int(fs)
        n_loop = self._loop_length(signals, fs, loop_s)
        n_x = min(int(fs * crossfade_ms / 1000.0), n_loop // 4)

        t = np.arange(n_loop + n_x) / fs
        data = np.zeros(t.size)
        for s in signals:
            data += np.asarray(s.generate(t), dtype=np.float64)

        loop = data[:n_loop].copy()
        if n_x > 0:
            w = np.linspace(0.0, 1.0, n_x, endpoint=False)
            loop[:n_x] = data[:n_x] * w + data[n_loop:n_loop + n_x] * (1.0 - w)
        if remove_dc:
            loop -= loop.mean()
        m = np.max(np.abs(loop))
        if m > 0:
            loop *= peak / m

        label = name or " + ".join(str(s) for s in signals)
        super().__init__(loop, fs, loop=True, name=label)

    @staticmethod
    def _loop_length(signals, fs: int, loop_s: float) -> int:
        base = int(round(loop_s * fs))
        freqs = []
        for s in signals:
            if hasattr(s, "freq_end"):            # ЛЧМ: целых периодов нет
                return base
            for attr in ("freq", "freq_mod", "freq_car"):
                f = float(getattr(s, attr, 0.0) or 0.0)
                if f > 0:
                    freqs.append(f)
        if not freqs:
            return base
        cand = np.arange(int(0.75 * base), int(1.25 * base))
        err = np.zeros(cand.size)
        for f in freqs:
            cycles = cand * f / fs
            err += np.abs(cycles - np.round(cycles))
        return int(cand[int(np.argmin(err))])


class FileSource(_LoopSource):
    """Аудиофайл (wav/flac/ogg...), целиком в памяти, моно.

    Стерео сводится в моно (channel="mix") или берётся один канал (0/1).
    Файл на 10 минут стерео 44.1 кГц занимает в памяти ~100 МБ.
    """

    def __init__(self, path: str, start_s: float = 0.0, dur_s: float = 0.0,
                 loop: bool = True, channel="mix") -> None:
        import soundfile as sf

        fs = sf.info(path).samplerate
        data, _ = sf.read(path, start=int(start_s * fs),
                          frames=int(dur_s * fs) if dur_s > 0 else -1,
                          dtype="float32", always_2d=True)
        if channel == "mix":
            mono = data.mean(axis=1)
        else:
            mono = data[:, int(channel)]
        super().__init__(mono, fs, loop=loop, name=str(path).replace("\\", "/").split("/")[-1])


class MicSource(Source):
    """Вход звуковой карты. Данные забирает AudioEngine из callback'а."""

    live = True

    def __init__(self, fs: int = 44100) -> None:
        self.fs = int(fs)
        self.name = "Микрофон"

    def read(self, frames: int) -> np.ndarray:
        raise RuntimeError("MicSource читается напрямую из аудио-callback")


def parse_signal_spec(spec: str):
    """'sine:440@0.5' -> SineSignal(freq=440, ampl=0.5).

    Форматы (после ':' числа через ':', после '@' амплитуда, по умолчанию 1):
      sine:f  square:f  triangle:f  saw:f
      am:несущая:модулирующая[:индекс]      pm:несущая:модулирующая[:индекс]
      chirp:f_нач:f_кон                     damped:f:затухание
      white  pink  brown  blue  violet      (амплитуда = СКО шума)
    """
    import signals as sg

    body, _, amp = spec.partition("@")
    ampl = float(amp) if amp else 1.0
    name, *params = body.strip().lower().split(":")
    p = [float(x) for x in params if x != ""]

    def need(k):
        if len(p) < k:
            raise ValueError(f"'{spec}': для '{name}' нужно параметров: {k}")

    simple = {"sine": sg.SineSignal, "square": sg.SquareSignal,
              "triangle": sg.TriangleSignal, "saw": sg.SawtoothSignal}
    noises = {"white": sg.WhiteNoiseSignal, "pink": sg.PinkNoiseSignal,
              "brown": sg.BrownianNoiseSignal, "blue": sg.BlueNoiseSignal,
              "violet": sg.VioletNoiseSignal}

    if name in simple:
        need(1)
        return simple[name](freq=p[0], ampl=ampl)
    if name == "am":
        need(2)
        return sg.AMSignal(freq=p[0], ampl=ampl, freq_mod=p[1],
                           mod_index=p[2] if len(p) > 2 else 0.5)
    if name == "pm":
        need(2)
        return sg.PMSignal(freq=p[0], ampl=ampl, freq_mod=p[1],
                           mod_index=p[2] if len(p) > 2 else 1.0)
    if name == "chirp":
        need(2)
        return sg.ChirpSignal(freq_start=p[0], freq_end=p[1], ampl=ampl)
    if name == "damped":
        need(2)
        return sg.DampedSineSignal(freq=p[0], ampl=ampl, damping=p[1])
    if name == "rect":
        need(1)
        return sg.Rectangular_radio_pulse(freq=p[0], ampl=ampl, phase=0.0)
    if name in noises:
        return noises[name](ampl=ampl)
    raise ValueError(f"Неизвестный тип сигнала: '{name}'")
