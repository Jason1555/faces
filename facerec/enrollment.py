"""Добавление образцов в базу: проверка → детекция → признаки → сохранение профиля."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import config, matcher
from .database import FaceDatabase, Person
from .engine import Face, FaceEngine
from .validation import ValidationError, check_faces, check_image, read_image, validate_name


@dataclass
class EnrollResult:
    source: str
    person_name: str
    ok: bool
    message: str
    warnings: list[str] = field(default_factory=list)
    sample_id: int | None = None


def make_thumbnail(image: np.ndarray, face: Face) -> np.ndarray:
    """Вырезает лицо с полями и ограничивает размер миниатюры."""
    h, w = image.shape[:2]
    x, y, bw, bh = face.box
    m = int(max(bw, bh) * config.THUMB_MARGIN)
    crop = image[max(0, y - m):min(h, y + bh + m), max(0, x - m):min(w, x + bw + m)]
    scale = config.THUMB_MAX_SIDE / max(crop.shape[:2])
    if scale < 1.0:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return crop


class EnrollmentService:
    def __init__(self, db: FaceDatabase, engine: FaceEngine):
        self.db = db
        self.engine = engine

    def get_or_create_person(self, name: str) -> Person:
        name = validate_name(name)
        return self.db.find_person(name) or self.db.create_person(name)

    def enroll_file(self, person_id: int, path: str | Path) -> EnrollResult:
        path = Path(path)
        person = self.db.get_person(person_id)
        name = person.name if person else "?"
        try:
            if person is None:
                raise ValidationError("Профиль не существует")
            image, data = read_image(path)
            return self._enroll(person, image, hashlib.sha256(data).hexdigest(), path.name)
        except ValidationError as e:
            return EnrollResult(path.name, name, False, str(e))
        except Exception as e:  # noqa: BLE001 — не даём одному файлу остановить пакетную загрузку
            return EnrollResult(path.name, name, False, f"Ошибка обработки: {e}")

    def enroll_image(self, person_id: int, image: np.ndarray,
                     source: str = "camera") -> EnrollResult:
        person = self.db.get_person(person_id)
        name = person.name if person else "?"
        try:
            if person is None:
                raise ValidationError("Профиль не существует")
            check_image(image)
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            return self._enroll(person, image, digest, source)
        except ValidationError as e:
            return EnrollResult(source, name, False, str(e))
        except Exception as e:  # noqa: BLE001
            return EnrollResult(source, name, False, f"Ошибка обработки: {e}")

    def _enroll(self, person: Person, image: np.ndarray, digest: str, source: str) -> EnrollResult:
        if self.db.has_sample_hash(person.id, digest):
            raise ValidationError("Это изображение уже добавлено в профиль")
        face, warnings = check_faces(image, self.engine.detect(image))
        feature = self.engine.extract(image, face)

        # предупреждение, если лицо уже очень похоже на другого человека из базы
        other = matcher.match(self.db.load_gallery(), feature, config.MATCH_THRESHOLD,
                              exclude_person_id=person.id)
        if other.recognized:
            warnings.append(f"лицо похоже на профиль «{other.name}» (сходство {other.score:.2f})")

        sample_id = self.db.add_sample(person.id, feature, make_thumbnail(image, face),
                                       digest, face.score, source)
        return EnrollResult(source, person.name, True, "добавлено", warnings, sample_id)
