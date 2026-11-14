"""Аудио-движок: одно устройство вывода, звук и спектр из одного блока."""

import numpy as np

from .dsp import RingBuffer


class AudioEngine:
    """Callback звуковой карты берёт блок из источника, пропускает через
    квантователь (если включён), отдаёт в колонки и кладёт в кольцевой буфер,
    откуда GUI берёт последние N отсчётов для БПФ. Поэтому звук и картинка
    синхронны по построению.
    """

    def __init__(self, source, quantizer=None, block: int = 1024,
                 ring_size: int = 1 << 15, device=None) -> None:
        self.source = source
        self.quantizer = quantizer
        self.block = int(block)
        self.device = device
        self.ring = RingBuffer(ring_size)

        self.volume = 0.5          # 0..1, влияет только на звук, не на спектр
        self.paused = False
        self.monitor = not source.live   # микрофон по умолчанию не слышим (обратная связь)
        self.xruns = 0
        self.error: Exception | None = None
        self._stream = None

    # ---- управление ------------------------------------------------------
    def start(self) -> None:
        import sounddevice as sd

        fs = self.source.fs
        if self.source.live:
            self._stream = sd.Stream(samplerate=fs, blocksize=self.block,
                                     channels=(1, 2), dtype="float32",
                                     device=self.device, callback=self._cb_duplex)
        else:
            self._stream = sd.OutputStream(samplerate=fs, blocksize=self.block,
                                           channels=2, dtype="float32",
                                           device=self.device, callback=self._cb_output)
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self.source.close()

    # ---- callback'и (аудио-поток: только лёгкие операции) -----------------
    def _cb_output(self, outdata, frames, time, status) -> None:
        if status:
            self.xruns += 1
        try:
            if self.paused:
                outdata.fill(0)
                return
            self._emit(self.source.read(frames), outdata, play=True)
        except Exception as exc:                  # исключение убило бы поток
            self.error = exc
            outdata.fill(0)

    def _cb_duplex(self, indata, outdata, frames, time, status) -> None:
        if status:
            self.xruns += 1
        try:
            if self.paused:
                outdata.fill(0)
                return
            self._emit(indata[:, 0].copy(), outdata, play=self.monitor)
        except Exception as exc:
            self.error = exc
            outdata.fill(0)

    def _emit(self, chunk: np.ndarray, outdata, play: bool) -> None:
        y = self.quantizer.process(chunk) if self.quantizer else chunk
        self.ring.write(y)
        if play:
            outdata[:] = np.clip(y * self.volume, -1.0, 1.0)[:, None]
        else:
            outdata.fill(0)
