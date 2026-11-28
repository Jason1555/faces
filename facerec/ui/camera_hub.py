"""Однократный фоновый поиск веб-камер, результат общий для всех вкладок."""
from __future__ import annotations

from PyQt6.QtCore import QObject, QThread, pyqtSignal

from ..video import probe_cameras


class _ScanThread(QThread):
    found = pyqtSignal(list)

    def run(self) -> None:
        self.found.emit(probe_cameras())


class CameraHub(QObject):
    scanned = pyqtSignal(list)    # список индексов найденных камер
    scan_started = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cameras: list[int] = []
        self.scanning = False
        self._thread: _ScanThread | None = None

    def scan(self) -> None:
        if self.scanning:
            return
        self.scanning = True
        self.scan_started.emit()
        self._thread = _ScanThread(self)
        self._thread.found.connect(self._on_found)
        self._thread.start()

    def _on_found(self, cameras: list) -> None:
        self.cameras = cameras
        self.scanning = False
        self.scanned.emit(cameras)

    def shutdown(self) -> None:
        if self._thread is not None:
            self._thread.wait(5000)
