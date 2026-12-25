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
                 ring_size: int = 1 << 17, device=None) -> None:
        self.source = source
        self.quantizer = quantizer
        self.block = int(block)
        self.device = device
        self.ring = RingBuffer(ring_size)

        self.volume = 0.5          # 0..1, влияет только на звук, не на спектр
        self.paused = False
        self.monitor = not source.live   # микрофон по умолчанию не слышим (обратная связь)
        self.sync_offset_s = 0.0   # ручная подстройка А/В-синхронности (+ = картинка позже)
        self._sync = None          # (отсчётов записано, размер блока, currentTime, задержка до ЦАП)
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

    # ---- синхронность картинки со звуком ------------------------------------
    def reset_sync(self) -> None:
        self._sync = None

    def audible_pos(self) -> int:
        """Номер отсчёта, который звучит в колонках прямо сейчас.

        Блок попадает в кольцо в момент callback'а, а из колонок выходит позже
        (буфер звуковой карты). PortAudio сообщает, когда именно блок будет
        воспроизведён (outputBufferDacTime), и по часам потока (stream.time)
        получаем позицию с точностью до долей миллисекунды.
        """
        total = self.ring.total
        s, st = self._sync, self._stream
        if s is None or st is None or (self.source.live and not self.monitor):
            return total
        fs = self.source.fs
        try:
            end_total, frames, t_cb, lag = s
            if not 0.0 <= lag <= 1.0:            # часть драйверов не отдаёт DacTime
                lag = float(st.latency if not isinstance(st.latency, tuple)
                            else st.latency[1])
            pos = (end_total - frames) + (st.time - t_cb - lag + self.sync_offset_s) * fs
        except Exception:
            return total
        return int(min(max(pos, total - 2.0 * fs), total))

    def lag_seconds(self) -> float:
        return (self.ring.total - self.audible_pos()) / self.source.fs

    # ---- callback'и (аудио-поток: только лёгкие операции) -----------------
    def _cb_output(self, outdata, frames, time, status) -> None:
        if status:
            self.xruns += 1
        try:
            if self.paused:
                outdata.fill(0)
                return
            self._emit(self.source.read(frames), outdata, play=True)
            self._sync = (self.ring.total, frames, time.currentTime,
                          time.outputBufferDacTime - time.currentTime)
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
            self._emit(indata[:, 0], outdata, play=self.monitor)
            self._sync = (self.ring.total, frames, time.currentTime,
                          time.outputBufferDacTime - time.currentTime)
        except Exception as exc:
            self.error = exc
            outdata.fill(0)

    def _emit(self, chunk: np.ndarray, outdata, play: bool) -> None:
        y = self.quantizer.process(chunk) if self.quantizer else chunk
        self.ring.write(y)
        if play:
            left = outdata[:, 0]
            np.multiply(y, self.volume, out=left)
            np.clip(left, -1.0, 1.0, out=left)
            outdata[:, 1] = left
        else:
            outdata.fill(0)
