"""Фоновые потоки: распознавание видеопотока и пакетная загрузка изображений в базу."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QImage

from ..enrollment import EnrollmentService, EnrollResult
from ..pipeline import RecognitionPipeline
from ..validation import ValidationError
from ..video import open_camera, open_video_file
from .widgets import bgr_to_qimage

_MAX_READ_FAILURES = 15


def _format_time(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 60:02d}:{s % 60:02d}"


class RecognitionWorker(QThread):
    frame_ready = pyqtSignal(QImage, list, float)   # кадр, результаты, FPS обработки
    progress = pyqtSignal(int, int)                 # текущий кадр, всего (0 для камеры)
    face_event = pyqtSignal(object, str)            # результат, описание источника/позиции
    failed = pyqtSignal(str)

    def __init__(self, source: int | str, is_file: bool, pipeline: RecognitionPipeline,
                 parent=None):
        super().__init__(parent)
        self.source = source
        self.is_file = is_file
        self.pipeline = pipeline
        self.paused = False

    def stop(self) -> None:
        self.requestInterruption()

    def run(self) -> None:
        cap = open_video_file(self.source) if self.is_file else open_camera(self.source)
        if cap is None:
            what = "видеофайл" if self.is_file else f"камеру {self.source}"
            self.failed.emit(f"Не удалось открыть {what}")
            return
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self.is_file else 0
        has_fps = 1.0 < src_fps < 240.0
        frame_dt = 1.0 / src_fps if self.is_file and has_fps else 0.0
        label = Path(self.source).name if self.is_file else f"Камера {self.source}"
        index, failures, fps, last = 0, 0, 0.0, time.perf_counter()
        try:
            while not self.isInterruptionRequested():
                if self.paused:
                    self.msleep(50)
                    last = time.perf_counter()
                    continue
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    if self.is_file:
                        break                       # конец файла
                    failures += 1
                    if failures >= _MAX_READ_FAILURES:
                        self.failed.emit("Камера перестала передавать кадры")
                        break
                    self.msleep(30)
                    continue
                failures = 0
                index += 1
                results = self.pipeline.process(frame)
                where = label
                if self.is_file and has_fps:
                    where = f"{label} · {_format_time(index / src_fps)}"
                for r in results:
                    if r.is_event:
                        self.face_event.emit(r, where)
                now = time.perf_counter()
                inst = 1.0 / max(now - last, 1e-6)
                fps = inst if fps == 0 else fps * 0.85 + inst * 0.15
                last = now
                self.frame_ready.emit(bgr_to_qimage(frame), results, fps)
                if self.is_file:
                    self.progress.emit(index, total)
                    rest = frame_dt - (time.perf_counter() - t0)
                    if rest > 0:                    # воспроизводим файл в реальном времени
                        self.msleep(int(rest * 1000))
        finally:
            cap.release()


class EnrollWorker(QThread):
    progress = pyqtSignal(int, int, str)   # выполнено, всего, имя файла
    result = pyqtSignal(object)            # EnrollResult

    def __init__(self, service: EnrollmentService, tasks: list[tuple[str, Path]], parent=None):
        super().__init__(parent)
        self.service = service
        self.tasks = tasks

    def run(self) -> None:
        db = self.service.db
        created: set[int] = set()      # профили, созданные именно этой загрузкой
        total = len(self.tasks)
        for i, (name, path) in enumerate(self.tasks, 1):
            if self.isInterruptionRequested():
                break
            try:
                person = db.find_person(name)
                if person is None:
                    person = self.service.get_or_create_person(name)
                    created.add(person.id)
                res = self.service.enroll_file(person.id, path)
            except ValidationError as e:
                res = EnrollResult(path.name, name, False, str(e))
            except Exception as e:  # noqa: BLE001
                res = EnrollResult(path.name, name, False, f"Ошибка: {e}")
            self.result.emit(res)
            self.progress.emit(i, total, path.name)
        # если ни одно фото нового профиля не прошло проверку — пустой профиль не оставляем
        for pid in created:
            person = db.get_person(pid)
            if person is not None and person.sample_count == 0:
                db.delete_person(pid)
