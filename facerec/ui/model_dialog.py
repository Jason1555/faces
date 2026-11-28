"""Диалог первой загрузки моделей (запускается только после согласия пользователя)."""
from __future__ import annotations

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import QMessageBox, QProgressDialog, QWidget

from ..config import ModelSpec
from ..models import download_model, missing_models


class _DownloadThread(QThread):
    progress = pyqtSignal(str, int, int)
    failed = pyqtSignal(str)

    def __init__(self, specs: list[ModelSpec]):
        super().__init__()
        self.specs = specs

    def run(self) -> None:
        try:
            for spec in self.specs:
                download_model(spec, lambda t, d, tot: self.progress.emit(t, d, tot))
        except Exception as e:  # noqa: BLE001
            self.failed.emit(str(e))


def ensure_models_gui(parent: QWidget | None = None) -> bool:
    specs = missing_models()
    if not specs:
        return True
    lines = "\n".join(f"• {s.path.name}" for s in specs)
    answer = QMessageBox.question(
        parent, "Нужны модели",
        "Для работы приложения нужны модели распознавания лиц (ONNX):\n\n"
        f"{lines}\n\nСкачать их сейчас из репозитория OpenCV Zoo (github.com/opencv/opencv_zoo)? "
        "Общий размер около 37 МБ.\n\nМодели можно положить и вручную в папку models/.")
    if answer != QMessageBox.StandardButton.Yes:
        return False

    dlg = QProgressDialog("Подготовка…", "Отмена", 0, 100, parent)
    dlg.setWindowTitle("Загрузка моделей")
    dlg.setWindowModality(Qt.WindowModality.ApplicationModal)
    dlg.setMinimumDuration(0)
    dlg.setAutoClose(False)
    dlg.setAutoReset(False)
    dlg.setCancelButton(None)
    state = {"error": None}

    thread = _DownloadThread(specs)

    def on_progress(title: str, done: int, total: int) -> None:
        dlg.setLabelText(f"{title}: {done / 1048576:.1f} / {total / 1048576:.1f} МБ")
        dlg.setValue(int(done * 100 / total) if total else 0)

    thread.progress.connect(on_progress)
    thread.failed.connect(lambda msg: state.update(error=msg))
    thread.finished.connect(dlg.close)
    thread.start()
    dlg.exec()
    thread.wait()
    if state["error"]:
        QMessageBox.critical(parent, "Ошибка загрузки", state["error"])
        return False
    return not missing_models()
