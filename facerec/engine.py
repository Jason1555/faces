"""Обнаружение лиц (YuNet) и извлечение признаков (SFace) на базе OpenCV."""
from __future__ import annotations

import shutil
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import config


@dataclass
class Face:
    box: tuple[int, int, int, int]   # x, y, w, h — в координатах исходного кадра
    score: float
    landmarks: np.ndarray            # (5, 2): правый глаз, левый глаз, нос, углы рта
    row: np.ndarray                  # строка детектора (15,) — нужна для выравнивания

    @property
    def size(self) -> int:
        return min(self.box[2], self.box[3])


def _loadable_path(path: Path) -> str:
    """cv2.dnn на Windows не читает не-ASCII пути — в этом случае берём ASCII-копию."""
    s = str(path)
    if s.isascii():
        return s
    cache = Path(tempfile.gettempdir()) / "faceid_models"
    cache.mkdir(exist_ok=True)
    dst = cache / path.name
    if not dst.exists() or dst.stat().st_size != path.stat().st_size:
        shutil.copyfile(path, dst)
    return str(dst)


class FaceEngine:
    """Потокобезопасная обёртка над детектором и распознавателем."""

    def __init__(self, score_threshold: float = config.DETECT_SCORE_THRESHOLD):
        self._lock = threading.Lock()
        self._detector = cv2.FaceDetectorYN.create(
            _loadable_path(config.DETECTOR_MODEL.path), "", (320, 320),
            score_threshold, config.DETECT_NMS_THRESHOLD, config.DETECT_TOP_K,
        )
        self._recognizer = cv2.FaceRecognizerSF.create(
            _loadable_path(config.RECOGNIZER_MODEL.path), ""
        )

    def detect(self, image: np.ndarray) -> list[Face]:
        """Возвращает лица, отсортированные по убыванию площади."""
        h, w = image.shape[:2]
        scale = min(1.0, config.DETECT_MAX_SIDE / max(h, w))
        small = image
        if scale < 1.0:
            small = cv2.resize(image, (round(w * scale), round(h * scale)),
                               interpolation=cv2.INTER_AREA)
        sh, sw = small.shape[:2]
        with self._lock:
            self._detector.setInputSize((sw, sh))
            _, rows = self._detector.detect(small)
        if rows is None:
            return []
        rows = np.asarray(rows, dtype=np.float32).copy()
        rows[:, :14] /= scale

        faces: list[Face] = []
        for r in rows:
            x0 = max(0, int(round(r[0])))
            y0 = max(0, int(round(r[1])))
            x1 = min(w, int(round(r[0] + r[2])))
            y1 = min(h, int(round(r[1] + r[3])))
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            faces.append(Face((x0, y0, x1 - x0, y1 - y0), float(r[14]),
                              r[4:14].reshape(5, 2), r))
        faces.sort(key=lambda f: f.box[2] * f.box[3], reverse=True)
        return faces

    def extract(self, image: np.ndarray, face: Face) -> np.ndarray:
        """Выравнивает лицо по ключевым точкам и возвращает L2-нормированный вектор (128,)."""
        with self._lock:
            aligned = self._recognizer.alignCrop(image, face.row)
            feat = self._recognizer.feature(aligned)
        vec = np.asarray(feat, dtype=np.float32).reshape(-1)
        return vec / (np.linalg.norm(vec) + 1e-12)
