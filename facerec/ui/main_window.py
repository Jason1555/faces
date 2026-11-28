"""Главное окно приложения."""
from __future__ import annotations

from PyQt6.QtWidgets import QMainWindow, QTabWidget

from ..database import FaceDatabase
from ..engine import FaceEngine
from ..enrollment import EnrollmentService
from ..pipeline import RecognitionPipeline
from .camera_hub import CameraHub
from .database_tab import DatabaseTab
from .recognition_tab import RecognitionTab


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FaceID — база лиц и распознавание")
        self.resize(1280, 800)

        self.engine = FaceEngine()
        self.db = FaceDatabase()
        self.service = EnrollmentService(self.db, self.engine)
        self.hub = CameraHub(self)
        self.pipeline = RecognitionPipeline(self.engine)

        self.db_tab = DatabaseTab(self.db, self.service, self.hub)
        self.rec_tab = RecognitionTab(self.db, self.pipeline, self.hub)
        self.db_tab.database_changed.connect(self.rec_tab.reload_gallery)

        tabs = QTabWidget()
        tabs.addTab(self.db_tab, "База лиц")
        tabs.addTab(self.rec_tab, "Распознавание")
        self.setCentralWidget(tabs)
        self.hub.scan()

    def closeEvent(self, event) -> None:
        self.rec_tab.shutdown()
        self.hub.shutdown()
        super().closeEvent(event)
