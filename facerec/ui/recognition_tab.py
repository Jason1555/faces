"""Модуль распознавания: веб-камера в реальном времени или видеофайл."""
from __future__ import annotations

import csv
import html
from datetime import datetime

from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtGui import QColor, QImage
from PyQt6.QtWidgets import (QComboBox, QFileDialog, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                             QLineEdit, QMessageBox, QProgressBar, QPushButton, QRadioButton,
                             QSlider, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout,
                             QWidget, QAbstractItemView)

from .. import config
from ..database import FaceDatabase
from ..pipeline import FaceResult, RecognitionPipeline
from .camera_hub import CameraHub
from .widgets import Overlay, VideoWidget
from .workers import RecognitionWorker

_MAX_LOG_ROWS = 500
_VIDEO_FILTER = "Видео (*.mp4 *.avi *.mkv *.mov *.wmv *.webm *.m4v);;Все файлы (*.*)"


def _overlay(r: FaceResult, show_score: bool) -> Overlay:
    score = f" {r.similarity:.2f}" if show_score else ""
    if r.status == "small":
        return Overlay(r.box, "слишком мелкое лицо", "neutral")
    if r.recognized:
        return Overlay(r.box, f"{r.name}{score}", "ok")
    return Overlay(r.box, f"Неизвестный{score}", "unknown")


class RecognitionTab(QWidget):
    def __init__(self, db: FaceDatabase, pipeline: RecognitionPipeline, hub: CameraHub,
                 parent=None):
        super().__init__(parent)
        self.db, self.pipeline, self.hub = db, pipeline, hub
        self._worker: RecognitionWorker | None = None
        self._user_picked_source = False
        self._settings = QSettings("FaceID", "FaceID")
        self._build_ui()
        self.reload_gallery()
        self.hub.scan_started.connect(self._on_scan_started)
        self.hub.scanned.connect(self._on_cameras)
        if not self.hub.scanning:
            self._on_cameras(self.hub.cameras)

    # ---------- интерфейс ----------
    def _build_ui(self) -> None:
        # источник
        self.rb_camera = QRadioButton("Веб-камера")
        self.cmb_camera = QComboBox()
        self.btn_rescan = QPushButton("Найти камеры")
        self.rb_file = QRadioButton("Видеофайл")
        self.edt_file = QLineEdit()
        self.edt_file.setReadOnly(True)
        self.edt_file.setPlaceholderText("Файл не выбран")
        self.btn_browse = QPushButton("Обзор…")
        self.lbl_hint = QLabel("")
        self.lbl_hint.setStyleSheet("color: gray;")
        self.btn_rescan.clicked.connect(self.hub.scan)
        self.btn_browse.clicked.connect(self._browse)
        self.rb_camera.toggled.connect(self._on_source_toggled)
        self.rb_file.toggled.connect(self._on_source_toggled)
        self.rb_camera.clicked.connect(lambda: setattr(self, "_user_picked_source", True))
        self.rb_file.clicked.connect(lambda: setattr(self, "_user_picked_source", True))

        src = QGroupBox("Источник видео")
        g = QVBoxLayout(src)
        r1 = QHBoxLayout()
        r1.addWidget(self.rb_camera)
        r1.addWidget(self.cmb_camera, 1)
        r1.addWidget(self.btn_rescan)
        r2 = QHBoxLayout()
        r2.addWidget(self.rb_file)
        r2.addWidget(self.edt_file, 1)
        r2.addWidget(self.btn_browse)
        g.addLayout(r1)
        g.addLayout(r2)
        g.addWidget(self.lbl_hint)

        # управление
        self.btn_start = QPushButton("▶ Старт")
        self.btn_pause = QPushButton("⏸ Пауза")
        self.btn_pause.setEnabled(False)
        self.btn_start.clicked.connect(self._toggle_run)
        self.btn_pause.clicked.connect(self._toggle_pause)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(20, 80)
        self.slider.setValue(int(float(self._settings.value("threshold",
                                                            config.MATCH_THRESHOLD)) * 100))
        self.lbl_thr = QLabel()
        self.slider.valueChanged.connect(self._on_threshold)
        self._on_threshold(self.slider.value())
        self.chk_score = QPushButton("Показывать сходство")
        self.chk_score.setCheckable(True)
        self.chk_score.setChecked(True)

        ctrl = QGroupBox("Управление")
        cl = QVBoxLayout(ctrl)
        row = QHBoxLayout()
        row.addWidget(self.btn_start)
        row.addWidget(self.btn_pause)
        row.addWidget(self.chk_score)
        cl.addLayout(row)
        th = QHBoxLayout()
        th.addWidget(QLabel("Порог сходства:"))
        th.addWidget(self.slider, 1)
        th.addWidget(self.lbl_thr)
        cl.addLayout(th)

        # видео и прогресс
        self.video = VideoWidget("Выберите источник и нажмите «Старт»")
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.lbl_status = QLabel("")
        self.lbl_gallery = QLabel("")

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(src)
        ll.addWidget(ctrl)
        ll.addWidget(self.video, 1)
        ll.addWidget(self.progress)
        st = QHBoxLayout()
        st.addWidget(self.lbl_status, 1)
        st.addWidget(self.lbl_gallery)
        ll.addLayout(st)

        # правая панель: текущий результат и журнал
        self.lbl_now = QLabel("В кадре никого нет")
        self.lbl_now.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_now.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.lbl_now.setWordWrap(True)
        now_box = QGroupBox("Результат распознавания")
        QVBoxLayout(now_box).addWidget(self.lbl_now)
        now_box.setMinimumHeight(120)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Время", "Человек", "Сходство", "Источник"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        btn_csv = QPushButton("Экспорт в CSV…")
        btn_clear = QPushButton("Очистить")
        btn_csv.clicked.connect(self._export_csv)
        btn_clear.clicked.connect(lambda: self.table.setRowCount(0))
        jb = QHBoxLayout()
        jb.addWidget(btn_csv)
        jb.addWidget(btn_clear)
        journal = QGroupBox("Журнал событий")
        jl = QVBoxLayout(journal)
        jl.addWidget(self.table)
        jl.addLayout(jb)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(now_box)
        rl.addWidget(journal, 1)

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([800, 360])
        QVBoxLayout(self).addWidget(split)

    # ---------- источники ----------
    def _on_scan_started(self) -> None:
        self.lbl_hint.setText("Поиск веб-камер…")
        self.btn_rescan.setEnabled(False)

    def _on_cameras(self, cameras: list) -> None:
        self.btn_rescan.setEnabled(self._worker is None)
        self.cmb_camera.clear()
        for idx in cameras:
            self.cmb_camera.addItem(f"Камера {idx}", idx)
        has = bool(cameras)
        self.rb_camera.setEnabled(has)
        if has:
            self.lbl_hint.setText(f"Найдено камер: {len(cameras)} — распознавание в реальном времени")
            if not self._user_picked_source:
                self.rb_camera.setChecked(True)
        else:
            self.lbl_hint.setText("Веб-камера не найдена — используйте распознавание с видеофайла")
            self.rb_file.setChecked(True)
        self._on_source_toggled()

    def _on_source_toggled(self) -> None:
        running = self._worker is not None
        cam = self.rb_camera.isChecked()
        self.cmb_camera.setEnabled(cam and self.rb_camera.isEnabled() and not running)
        self.edt_file.setEnabled(not cam)
        self.btn_browse.setEnabled(not cam and not running)
        self.rb_camera.setEnabled(bool(self.hub.cameras) and not running)
        self.rb_file.setEnabled(not running)

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Видеофайл", "", _VIDEO_FILTER)
        if path:
            self.edt_file.setText(path)

    # ---------- запуск / остановка ----------
    def _toggle_run(self) -> None:
        if self._worker is None:
            self._start()
        else:
            self._stop()

    def _start(self) -> None:
        if self.rb_file.isChecked():
            path = self.edt_file.text().strip()
            if not path:
                self._browse()
                path = self.edt_file.text().strip()
                if not path:
                    return
            source, is_file = path, True
        else:
            if self.cmb_camera.currentData() is None:
                QMessageBox.warning(self, "Нет камеры", "Веб-камера не найдена.")
                return
            source, is_file = int(self.cmb_camera.currentData()), False

        if self.pipeline.gallery.size == 0:
            self.lbl_status.setText("⚠ База лиц пуста — все лица будут «неизвестными»")
        self.pipeline.reset()
        worker = RecognitionWorker(source, is_file, self.pipeline, self)
        worker.frame_ready.connect(self._on_frame)
        worker.progress.connect(self._on_progress)
        worker.face_event.connect(self._on_event)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(self._on_finished)
        self._worker = worker
        self.progress.setVisible(is_file)
        self.progress.setValue(0)
        self.btn_start.setText("■ Стоп")
        self.btn_pause.setEnabled(True)
        self.btn_pause.setText("⏸ Пауза")
        self.btn_rescan.setEnabled(False)
        self._on_source_toggled()
        worker.start()

    def _stop(self) -> None:
        if self._worker is not None:
            self._worker.stop()
            self._worker.wait(5000)

    def _toggle_pause(self) -> None:
        if self._worker is None:
            return
        self._worker.paused = not self._worker.paused
        self.btn_pause.setText("▶ Продолжить" if self._worker.paused else "⏸ Пауза")

    def _on_finished(self) -> None:
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.deleteLater()
        self.btn_start.setText("▶ Старт")
        self.btn_pause.setEnabled(False)
        self.btn_rescan.setEnabled(not self.hub.scanning)
        self.lbl_now.setText("В кадре никого нет")
        self._on_source_toggled()
        if "⚠" not in self.lbl_status.text():
            self.lbl_status.setText("Остановлено")

    def _on_failed(self, message: str) -> None:
        self.lbl_status.setText(f"⚠ {message}")
        self.video.clear(message)
        QMessageBox.warning(self, "Ошибка источника видео", message)

    def shutdown(self) -> None:
        self._stop()

    # ---------- результаты ----------
    def _on_frame(self, image: QImage, results: list, fps: float) -> None:
        show = self.chk_score.isChecked()
        self.video.set_frame(image, [_overlay(r, show) for r in results])
        self.lbl_status.setText(f"FPS: {fps:.1f} · лиц в кадре: {len(results)}")
        if not results:
            self.lbl_now.setText("В кадре никого нет")
            return
        lines = []
        for r in results:
            if r.status == "small":
                lines.append("<span style='color:#95a5a6'>● лицо слишком мелкое</span>")
            elif r.recognized:
                lines.append(f"<span style='color:#27ae60'><b>● {html.escape(r.name or '')}</b>"
                             f"</span> — сходство {r.similarity:.2f}")
            else:
                lines.append(f"<span style='color:#c0392b'><b>● Неизвестный</b></span> — "
                             f"сходство {r.similarity:.2f}")
        self.lbl_now.setText("<br>".join(lines))

    def _on_progress(self, current: int, total: int) -> None:
        if total > 0:
            self.progress.setMaximum(total)
            self.progress.setValue(min(current, total))
            self.progress.setFormat(f"Кадр {current} из {total}")

    def _on_event(self, r: FaceResult, where: str) -> None:
        if r.status != "ok":
            return
        self.table.insertRow(0)
        cells = [datetime.now().strftime("%H:%M:%S"),
                 r.name if r.recognized else "Неизвестный",
                 f"{r.similarity:.2f}", where]
        for col, text in enumerate(cells):
            item = QTableWidgetItem(text)
            item.setForeground(QColor("#27ae60" if r.recognized else "#c0392b")
                               if col == 1 else QColor())
            self.table.setItem(0, col, item)
        if self.table.rowCount() > _MAX_LOG_ROWS:
            self.table.removeRow(self.table.rowCount() - 1)

    def _export_csv(self) -> None:
        if self.table.rowCount() == 0:
            QMessageBox.information(self, "Экспорт", "Журнал пуст.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить журнал", "recognition_log.csv",
                                              "CSV (*.csv)")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["Время", "Человек", "Сходство", "Источник"])
            for row in range(self.table.rowCount() - 1, -1, -1):
                w.writerow([self.table.item(row, c).text() for c in range(4)])

    # ---------- настройки / база ----------
    def _on_threshold(self, value: int) -> None:
        self.pipeline.threshold = value / 100.0
        self.lbl_thr.setText(f"{value / 100:.2f}")
        self._settings.setValue("threshold", value / 100.0)

    def reload_gallery(self) -> None:
        gallery = self.db.load_gallery()
        self.pipeline.set_gallery(gallery)
        self.lbl_gallery.setText(f"В базе: профилей {gallery.person_count}, фото {gallery.size}")
