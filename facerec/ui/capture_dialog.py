"""Диалог съёмки образцов лица с веб-камеры для выбранного профиля."""
from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from ..database import Person
from ..enrollment import EnrollmentService
from ..video import open_camera
from .widgets import Overlay, VideoWidget, bgr_to_qimage


class CaptureDialog(QDialog):
    def __init__(self, service: EnrollmentService, person: Person, camera_index: int,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Съёмка с камеры — {person.name}")
        self.service, self.person = service, person
        self.added = 0
        self._frame: np.ndarray | None = None

        self.video = VideoWidget("Запуск камеры…")
        self.status = QLabel("Смотрите в камеру и нажмите «Снять». Лучше сделать несколько "
                             "кадров с разным поворотом головы и освещением.")
        self.status.setWordWrap(True)
        self.btn_shot = QPushButton("📷 Снять")
        self.btn_shot.setEnabled(False)
        btn_close = QPushButton("Закрыть")
        row = QHBoxLayout()
        row.addWidget(self.btn_shot)
        row.addStretch(1)
        row.addWidget(btn_close)
        lay = QVBoxLayout(self)
        lay.addWidget(self.video, 1)
        lay.addWidget(self.status)
        lay.addLayout(row)
        self.resize(720, 620)

        self.btn_shot.clicked.connect(self._shoot)
        btn_close.clicked.connect(self.accept)

        self._cap = open_camera(camera_index)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        if self._cap is None:
            self.status.setText("Не удалось открыть камеру. Возможно, она занята другой "
                                "программой или вкладкой «Распознавание».")
        else:
            self._timer.start(40)

    def _tick(self) -> None:
        ok, frame = self._cap.read()
        if not ok:
            return
        self._frame = frame
        faces = self.service.engine.detect(frame)
        overlays = [Overlay(f.box, "", "ok" if len(faces) == 1 else "unknown") for f in faces]
        self.video.set_frame(bgr_to_qimage(frame), overlays)
        self.btn_shot.setEnabled(True)

    def _shoot(self) -> None:
        if self._frame is None:
            return
        res = self.service.enroll_image(self.person.id, self._frame.copy(), "камера")
        if res.ok:
            self.added += 1
            extra = f" ({'; '.join(res.warnings)})" if res.warnings else ""
            self.status.setText(f"✔ Снимок добавлен{extra}. Всего за сеанс: {self.added}")
        else:
            self.status.setText(f"✖ Снимок не добавлен: {res.message}")

    def done(self, code: int) -> None:
        self._timer.stop()
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        super().done(code)
