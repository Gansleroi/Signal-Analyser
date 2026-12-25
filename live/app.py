"""Окно live-анализатора на pyqtgraph: спектр, peak hold, водопад, управление."""

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from .dsp import LiveSpectrum, LogBinner, Quantizer, RowScheduler, peak_info
from .engine import AudioEngine

FFT_SIZES = [1024, 2048, 4096, 8192, 16384]
BITS = [("выкл", 0), ("16", 16), ("12", 12), ("8", 8),
        ("6", 6), ("4", 4), ("3", 3), ("2", 2)]
DB_MIN, DB_MAX = -120.0, 6.0
CURVE_COLS = 1200                           # точек кривой (≈ ширина графика)
WF_COLS = 600                               # столбцов водопада
WF_ROWS_PER_SEC = 15                        # строк на секунду звука
WF_SECONDS = 20                             # сколько секунд истории
WF_ROWS = WF_ROWS_PER_SEC * WF_SECONDS
F_MIN = 20.0


class WaterfallImage(pg.ImageItem):
    def render(self):
        super().render()
        # Qt быстрее масштабирует RGB32, чем индексированное изображение.
        if self.qimage is not None:
            self.qimage = self.qimage.convertToFormat(QtGui.QImage.Format.Format_RGB32)


class SpectrumCurve(pg.GraphicsObject):
    """Fixed plot limits let both traces reuse their scene geometry."""

    def __init__(self, pen, brush=None):
        super().__init__()
        self.pen = pen
        self.brush = pg.mkBrush(brush) if brush is not None else None
        self._rect = QtCore.QRectF()
        self._path = None
        self._x = self._y = None

    def boundingRect(self):
        return self._rect

    # Keep both curves available to the plot's data exporters.
    def implements(self, interface=None):
        return ["plotData"] if interface is None else interface == "plotData"

    def name(self):
        return None

    def getData(self):
        return self._x, self._y

    def setData(self, x, y):
        if self._x is not x:
            self.prepareGeometryChange()
            # Include a bin on each side and the complete dB range.
            self._rect = QtCore.QRectF(x[0] - (x[1] - x[0]), DB_MIN,
                                       x[-1] - x[0] + 2 * (x[1] - x[0]), DB_MAX - DB_MIN)
        self._x, self._y = x, y
        self._path = None
        self.update()

    def paint(self, painter, option, widget):
        if self._x is None:
            return
        if self._path is None:
            self._path = pg.arrayToQPath(self._x, self._y, connect="all")
        if self.brush is not None:
            fill = QtGui.QPainterPath(self._path)
            fill.lineTo(self._x[-1], DB_MIN)
            fill.lineTo(self._x[0], DB_MIN)
            fill.closeSubpath()
            painter.fillPath(fill, self.brush)
        painter.setPen(self.pen)
        painter.drawPath(self._path)


class SpectrumWindow(QtWidgets.QMainWindow):
    def __init__(self, engine: AudioEngine, quantizer: Quantizer,
                 fft_size: int = 4096, fps: int = 30, renderer: str = "qt") -> None:
        super().__init__()
        self.renderer = renderer
        self.fps = fps
        self.engine, self.quant = engine, quantizer
        self.fs = engine.source.fs
        self.spec = LiveSpectrum(self.fs, n=fft_size)
        self.wf_clock = RowScheduler(self.fs, WF_ROWS_PER_SEC)
        self._wf_last = None
        self._seeking = False
        self._status_countdown = 0

        self.setWindowTitle(f"Live-анализатор спектра — {engine.source.name}")
        self.resize(1200, 800)
        self._build_ui(fft_size)
        self._rebuild()

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(max(1, int(1000 / fps)))

    # ---- интерфейс -------------------------------------------------------
    def _build_ui(self, fft_size: int) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)

        # --- ряд 1: воспроизведение и отображение
        row1 = QtWidgets.QHBoxLayout()
        self.btn_pause = QtWidgets.QPushButton("Пауза")
        self.btn_pause.setCheckable(True)
        self.btn_pause.toggled.connect(self._on_pause)
        row1.addWidget(self.btn_pause)

        row1.addWidget(QtWidgets.QLabel("Громкость"))
        self.sld_vol = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.sld_vol.setRange(0, 100)
        self.sld_vol.setValue(50)
        self.sld_vol.setFixedWidth(130)
        self.sld_vol.valueChanged.connect(self._on_volume)
        row1.addWidget(self.sld_vol)
        self._on_volume(50)

        if self.engine.source.live:
            self.chk_monitor = QtWidgets.QCheckBox("Слышать вход (в наушниках!)")
            self.chk_monitor.toggled.connect(
                lambda on: setattr(self.engine, "monitor", bool(on)))
            row1.addWidget(self.chk_monitor)

        row1.addWidget(QtWidgets.QLabel("БПФ"))
        self.cmb_fft = QtWidgets.QComboBox()
        for n in FFT_SIZES:
            self.cmb_fft.addItem(str(n), n)
        self.cmb_fft.setCurrentIndex(FFT_SIZES.index(fft_size) if fft_size in FFT_SIZES else 2)
        self.cmb_fft.currentIndexChanged.connect(self._on_fft)
        row1.addWidget(self.cmb_fft)

        self.chk_log = QtWidgets.QCheckBox("Лог. частота")
        self.chk_log.setChecked(True)
        self.chk_log.toggled.connect(lambda _on: self._rebuild())
        row1.addWidget(self.chk_log)

        self.chk_peak = QtWidgets.QCheckBox("Peak hold")
        self.chk_peak.setChecked(True)
        row1.addWidget(self.chk_peak)
        btn_reset = QtWidgets.QPushButton("Сброс пика")
        btn_reset.clicked.connect(lambda: self.spec.reset_peak())
        row1.addWidget(btn_reset)
        row1.addStretch(1)
        root.addLayout(row1)

        # --- ряд 2: «АЦП»
        row2 = QtWidgets.QHBoxLayout()
        row2.addWidget(QtWidgets.QLabel("Разрядность АЦП, бит:"))
        self.cmb_bits = QtWidgets.QComboBox()
        for label, value in BITS:
            self.cmb_bits.addItem(label, value)
        self.cmb_bits.currentIndexChanged.connect(self._on_quant)
        row2.addWidget(self.cmb_bits)

        self.chk_dither = QtWidgets.QCheckBox("Дизеринг (TPDF)")
        self.chk_dither.toggled.connect(self._on_quant)
        row2.addWidget(self.chk_dither)

        row2.addWidget(QtWidgets.QLabel("Шумоформирование, порядок:"))
        self.cmb_order = QtWidgets.QComboBox()
        for k in range(Quantizer.MAX_ORDER + 1):
            self.cmb_order.addItem(str(k), k)
        self.cmb_order.currentIndexChanged.connect(self._on_quant)
        row2.addWidget(self.cmb_order)
        row2.addStretch(1)
        root.addLayout(row2)

        # --- спектр
        self.plot = pg.PlotWidget()
        self.plot.setLabel("left", "Уровень, дБFS")
        self.plot.setLabel("bottom", "Частота, Гц")
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.setMouseEnabled(x=True, y=False)
        if self.renderer == "qt":
            self.curve = SpectrumCurve(
                pen=pg.mkPen((0, 220, 255), width=1),
                brush=(0, 220, 255, 40),
            )
            self.peak_curve = SpectrumCurve(pen=pg.mkPen((255, 200, 0, 200), width=1))
            self.plot.addItem(self.curve)
            self.plot.addItem(self.peak_curve)
        else:
            from .gpu import DeviceCurve
            self.curve = DeviceCurve(self.renderer, DB_MIN, DB_MAX)
            self.plot.addItem(self.curve)
        root.addWidget(self.plot, 3)

        # --- водопад
        self.wf_plot = pg.PlotWidget()
        self.wf_plot.setLabel("bottom", "Частота, Гц")
        self.wf_plot.setMouseEnabled(x=False, y=False)
        self.wf_plot.hideAxis("left")
        self.wf_img = WaterfallImage()
        self.wf_plot.addItem(self.wf_img)
        self._wf_scale = 255.0 / (DB_MAX - DB_MIN)
        try:
            lut = pg.colormap.get("inferno").getLookupTable(0.0, 1.0, 256)
            self.wf_img.setLookupTable(lut)
            self._wf_scale = len(lut) / (DB_MAX - DB_MIN)
        except Exception:
            pass                                    # останется серая шкала
        root.addWidget(self.wf_plot, 2)
        for plot in (self.plot, self.wf_plot):
            for side in ("left", "bottom"):
                plot.getAxis(side).setCacheMode(QtWidgets.QGraphicsItem.CacheMode.DeviceCoordinateCache)

        # --- перемотка (для файлов и генератора)
        if getattr(self.engine.source, "seekable", False):
            row3 = QtWidgets.QHBoxLayout()
            self.lbl_time = QtWidgets.QLabel("0:00 / 0:00")
            self.sld_seek = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            self.sld_seek.setRange(0, 1000)
            self.sld_seek.sliderPressed.connect(lambda: setattr(self, "_seeking", True))
            self.sld_seek.sliderReleased.connect(self._on_seek)
            row3.addWidget(self.sld_seek, 1)
            row3.addWidget(self.lbl_time)
            root.addLayout(row3)

        self.lbl_status = QtWidgets.QLabel("")
        self.statusBar().addWidget(self.lbl_status)

    # ---- перестроение при смене БПФ / оси ----------------------------------
    def _rebuild(self) -> None:
        f_max = self.fs / 2.0
        self.log_x = self.chk_log.isChecked()

        self.plot.setLogMode(x=self.log_x, y=False)
        self.plot.disableAutoRange()
        if self.log_x:
            self.plot.setXRange(np.log10(F_MIN), np.log10(f_max), padding=0)
        else:
            self.plot.setXRange(0, f_max, padding=0)
        self.plot.setYRange(DB_MIN, DB_MAX, padding=0)

        # Водопад: столбцы равномерны по log10(f) (лог-режим) или по f.
        if self.log_x:
            self.wf_freqs = np.geomspace(F_MIN, f_max, WF_COLS)
            x0, x1 = np.log10(F_MIN), np.log10(f_max)
            ticks = [(np.log10(f), lab) for f, lab in
                     [(50, "50"), (100, "100"), (200, "200"), (500, "500"),
                      (1e3, "1k"), (2e3, "2k"), (5e3, "5k"), (1e4, "10k"),
                      (2e4, "20k")] if F_MIN <= f <= f_max]
            self.wf_plot.getAxis("bottom").setTicks([ticks])
        else:
            self.wf_freqs = np.linspace(0.0, f_max, WF_COLS)
            x0, x1 = 0.0, f_max
            self.wf_plot.getAxis("bottom").setTicks(None)

        self._make_binners()
        self.wf_clock.reset(self.engine.audible_pos())
        self.wf = np.zeros((WF_ROWS, WF_COLS), dtype=np.uint8)
        self.wf_img.setImage(self.wf, autoLevels=False)
        self.wf_img.setRect(QtCore.QRectF(x0, 0.0, x1 - x0, float(WF_ROWS)))
        self.wf_plot.disableAutoRange()
        self.wf_plot.setXRange(x0, x1, padding=0)
        self.wf_plot.setYRange(0, WF_ROWS, padding=0)

    def _make_binners(self) -> None:
        """Индексы сжатия спектра; пересчитываются при смене БПФ или оси."""
        f_max = self.fs / 2.0
        lo = F_MIN if self.log_x else 0.0
        fr = self.spec.freqs
        self.bin_curve = LogBinner(fr, lo, f_max, CURVE_COLS, self.log_x)
        self.bin_wf = LogBinner(fr, lo, f_max, WF_COLS, self.log_x)
        # PlotCurveItem принимает готовые координаты, общие для обеих линий.
        self.curve_x = np.log10(self.bin_curve.x) if self.log_x else self.bin_curve.x

    # ---- обработчики -------------------------------------------------------
    def _on_pause(self, on: bool) -> None:
        self.engine.paused = bool(on)
        self.engine.reset_sync()                     # после паузы старые тайминги устарели
        self.wf_clock.reset(self.engine.audible_pos())
        self.btn_pause.setText("Продолжить" if on else "Пауза")

    def _on_volume(self, value: int) -> None:
        self.engine.volume = (value / 100.0) ** 2

    def _on_fft(self) -> None:
        self.spec.set_size(self.cmb_fft.currentData())
        self._make_binners()

    def _on_quant(self, *_args) -> None:
        self.quant.configure(bits=self.cmb_bits.currentData(),
                             dither=self.chk_dither.isChecked(),
                             order=self.cmb_order.currentData())

    def _on_seek(self) -> None:
        src = self.engine.source
        src.seek(self.sld_seek.value() / 1000.0 * src.duration)
        self._seeking = False

    # ---- главный цикл отрисовки ---------------------------------------------
    def _tick(self) -> None:
        src = self.engine.source
        audible = self.engine.audible_pos()
        if getattr(src, "seekable", False) and not self._seeking:
            dur = max(src.duration, 1e-9)
            lag = (self.engine.ring.total - audible) / self.fs
            shown = (src.position - lag) % dur
            self.sld_seek.blockSignals(True)
            self.sld_seek.setValue(int(shown / dur * 1000))
            self.sld_seek.blockSignals(False)
            self.lbl_time.setText(f"{_mmss(shown)} / {_mmss(src.duration)}")

        if self.engine.paused:
            return

        block = self.engine.ring.window(audible, self.spec.n)
        if block is None:
            block = self.engine.ring.latest(self.spec.n)
        db = self.spec.process(block, dt_scale=60.0 / self.fps)

        self.curve.setData(self.curve_x, self.bin_curve(db))
        if self.renderer != "qt":
            self.curve.peak = self.bin_curve(self.spec.peak) if self.chk_peak.isChecked() else None
            if self.curve.error:
                self.timer.stop()
                self.lbl_status.setText(str(self.curve.error))
                return
        elif self.chk_peak.isChecked():
            self.peak_curve.show()
            self.peak_curve.setData(self.curve_x, self.bin_curve(self.spec.peak))
        else:
            self.peak_curve.hide()

        # Водопад: ровно WF_ROWS_PER_SEC строк на секунду звука (по отсчётам).
        ring = self.engine.ring
        ends = self.wf_clock.poll(audible, WF_ROWS)
        if ends:
            rows = np.full((len(ends), WF_COLS), DB_MIN, dtype=np.float32)
            for i, end in enumerate(ends):
                blk = ring.window(end, self.spec.n)
                if blk is not None:
                    self._wf_last = self.bin_wf(self.spec.analyze(blk))
                    rows[i] = self._wf_last
                elif self._wf_last is not None:   # звук затёрт (долгий подвис GUI):
                    rows[i] = self._wf_last       # повторяем предыдущую строку, не рисуем чёрную
            k = len(ends)
            self.wf[:-k] = self.wf[k:]
            # Храним индексы палитры, пересчитываем только новые строки.
            self.wf[-k:] = pg.functions.rescaleData(rows, self._wf_scale, DB_MIN, dtype=np.uint8)
            self.wf_img.setImage(self.wf, autoLevels=False)

        # Числовые показания достаточно обновлять 10 раз в секунду.
        if self._status_countdown and self.engine.error is None:
            self._status_countdown -= 1
            return
        self._status_countdown = max(0, self.fps // 10 - 1)
        pf, pl = peak_info(db, self.spec.freqs)
        rms = 20.0 * np.log10(np.sqrt(np.mean(block.astype(np.float64) ** 2)) + 1e-12)
        bits = self.quant.bits
        text = (f"Пик: {pf:.1f} Гц, {pl:.1f} дБFS   RMS: {rms:.1f} дБFS   "
                f"Δf = {self.fs / self.spec.n:.2f} Гц   "
                f"АЦП: {'выкл' if not bits else f'{bits} бит'}")
        if self.engine.xruns:
            text += f"   сбоев буфера: {self.engine.xruns}"
        if self.engine.error is not None:
            text += f"   ОШИБКА: {self.engine.error}"
        self.lbl_status.setText(text)

    def closeEvent(self, event) -> None:
        self.timer.stop()
        self.engine.stop()
        super().closeEvent(event)


def _mmss(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 60}:{sec % 60:02d}"


def run(source, fft_size: int = 4096, block: int = 1024, fps: int = 30,
        device=None, renderer="qt") -> None:
    pg.setConfigOptions(imageAxisOrder="row-major", antialias=False)  # useOpenGL=True — по желанию, проверить
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    quant = Quantizer()
    engine = AudioEngine(source, quant, block=block, device=device)
    win = SpectrumWindow(engine, quant, fft_size=fft_size, fps=fps, renderer=renderer)
    win.show()
    engine.start()
    (app.exec if hasattr(app, "exec") else app.exec_)()
