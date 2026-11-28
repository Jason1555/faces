"""Конвейер распознавания кадра: детекция → признаки → сравнение → решение со сглаживанием."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from . import config, matcher
from .engine import FaceEngine
from .matcher import Gallery

_UNSET = object()


@dataclass
class FaceResult:
    track_id: int
    box: tuple[int, int, int, int]
    det_score: float
    person_id: int | None
    name: str | None            # None → «неизвестный»
    similarity: float
    recognized: bool
    status: str = "ok"          # ok | small (лицо слишком маленькое для распознавания)
    is_event: bool = False      # лицо только что получило устойчивое решение — пишем в журнал


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class _Track:
    __slots__ = ("id", "box", "history", "missed", "reported")

    def __init__(self, track_id: int, box):
        self.id = track_id
        self.box = box
        self.history: deque = deque(maxlen=config.SMOOTHING_WINDOW)  # (person_id|None, name, score)
        self.missed = 0
        self.reported = _UNSET


class FaceTracker:
    """Простое сопоставление лиц между кадрами по IoU — нужно для сглаживания решений."""

    def __init__(self, iou_threshold: float = 0.3, max_missed: int = 15):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.tracks: list[_Track] = []
        self._next_id = 1

    def update(self, boxes) -> list[_Track]:
        pairs = sorted(
            ((_iou(t.box, b), ti, di) for ti, t in enumerate(self.tracks)
             for di, b in enumerate(boxes)),
            reverse=True)
        used_tracks: set[int] = set()
        assigned: dict[int, _Track] = {}
        for value, ti, di in pairs:
            if value < self.iou_threshold:
                break
            if ti in used_tracks or di in assigned:
                continue
            used_tracks.add(ti)
            track = self.tracks[ti]
            track.box = boxes[di]
            track.missed = 0
            assigned[di] = track
        for ti, track in enumerate(self.tracks):
            if ti not in used_tracks:
                track.missed += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        for di, box in enumerate(boxes):
            if di not in assigned:
                track = _Track(self._next_id, box)
                self._next_id += 1
                self.tracks.append(track)
                assigned[di] = track
        return [assigned[i] for i in range(len(boxes))]

    def reset(self) -> None:
        self.tracks.clear()


def _decide(history) -> tuple[int | None, str | None, float]:
    """Голосование по последним кадрам: побеждает самое частое решение (при равенстве — свежее)."""
    stats: dict = {}
    for i, (key, name, score) in enumerate(history):
        s = stats.setdefault(key, [0, i, [], name])
        s[0] += 1
        s[1] = i
        s[2].append(score)
    key = max(stats, key=lambda k: (stats[k][0], stats[k][1]))
    _, _, scores, name = stats[key]
    return key, name, float(np.mean(scores))


class RecognitionPipeline:
    def __init__(self, engine: FaceEngine, gallery: Gallery | None = None,
                 threshold: float = config.MATCH_THRESHOLD):
        self.engine = engine
        self.gallery = gallery or Gallery()
        self.threshold = threshold
        self.tracker = FaceTracker()

    def set_gallery(self, gallery: Gallery) -> None:
        self.gallery = gallery  # присваивание ссылки атомарно — worker подхватит на след. кадре

    def reset(self) -> None:
        self.tracker.reset()

    def process(self, frame: np.ndarray) -> list[FaceResult]:
        faces = self.engine.detect(frame)
        tracks = self.tracker.update([f.box for f in faces])
        gallery, threshold = self.gallery, self.threshold
        results: list[FaceResult] = []
        for face, track in zip(faces, tracks):
            if face.size < config.RECOG_MIN_FACE_SIZE:
                results.append(FaceResult(track.id, face.box, face.score, None, None, 0.0,
                                          False, status="small"))
                continue
            try:
                feature = self.engine.extract(frame, face)
            except cv2.error:
                continue
            m = matcher.match(gallery, feature, threshold)
            track.history.append((m.person_id if m.recognized else None,
                                  m.name if m.recognized else None, m.score))
            key, name, score = _decide(track.history)
            event = False
            if len(track.history) >= config.EVENT_MIN_OBSERVATIONS and \
                    (track.reported is _UNSET or track.reported != key):
                track.reported = key
                event = True
            results.append(FaceResult(track.id, face.box, face.score, key, name, score,
                                      key is not None, is_event=event))
        return results
