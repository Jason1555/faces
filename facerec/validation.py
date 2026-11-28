"""Валидация входных данных: имена профилей, файлы изображений, найденные лица."""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

from . import config
from .engine import Face


class ValidationError(ValueError):
    """Входные данные не прошли проверку; текст сообщения показывается пользователю."""


_NAME_RE = re.compile(r"^[\w .,'\-]+$", re.UNICODE)


def validate_name(name: str) -> str:
    """Возвращает нормализованное имя или бросает ValidationError."""
    name = " ".join((name or "").split())
    if not name:
        raise ValidationError("Имя не может быть пустым")
    if len(name) > config.NAME_MAX_LEN:
        raise ValidationError(f"Имя слишком длинное (максимум {config.NAME_MAX_LEN} символов)")
    if not _NAME_RE.match(name):
        raise ValidationError("Имя может содержать только буквы, цифры, пробел и символы . , ' -")
    return name


def read_image(path: str | Path) -> tuple[np.ndarray, bytes]:
    """Проверяет файл и декодирует его в BGR. Возвращает (изображение, байты файла)."""
    path = Path(path)
    if not path.is_file():
        raise ValidationError("Файл не найден")
    if path.suffix.lower() not in config.IMAGE_EXTENSIONS:
        raise ValidationError(f"Неподдерживаемый формат «{path.suffix}»")
    size = path.stat().st_size
    if size == 0:
        raise ValidationError("Файл пустой")
    if size > config.MAX_FILE_SIZE:
        raise ValidationError(f"Файл слишком большой ({size / 1048576:.1f} МБ, максимум "
                              f"{config.MAX_FILE_SIZE // 1048576} МБ)")
    data = path.read_bytes()
    # imdecode вместо imread — корректно работает с не-ASCII путями на Windows
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValidationError("Файл повреждён или не является изображением")
    check_image(image)
    return image, data


def check_image(image: np.ndarray) -> None:
    h, w = image.shape[:2]
    if min(h, w) < config.MIN_IMAGE_SIDE:
        raise ValidationError(f"Изображение слишком маленькое ({w}×{h}, минимум "
                              f"{config.MIN_IMAGE_SIDE} px по меньшей стороне)")
    if max(h, w) > config.MAX_IMAGE_SIDE:
        raise ValidationError(f"Изображение слишком большое ({w}×{h})")


def _sharpness(image: np.ndarray, box: tuple[int, int, int, int]) -> float:
    x, y, w, h = box
    crop = cv2.cvtColor(image[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    crop = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(crop, cv2.CV_64F).var())


def check_faces(image: np.ndarray, faces: list[Face]) -> tuple[Face, list[str]]:
    """Для регистрации нужно ровно одно хорошее лицо. Возвращает (лицо, предупреждения)."""
    if not faces:
        raise ValidationError("Лицо не найдено")
    if len(faces) > 1:
        raise ValidationError(f"Найдено лиц: {len(faces)}. Нужна фотография с одним лицом")
    face = faces[0]
    if face.size < config.ENROLL_MIN_FACE_SIZE:
        raise ValidationError(f"Лицо слишком маленькое ({face.size} px, минимум "
                              f"{config.ENROLL_MIN_FACE_SIZE} px)")
    if face.score < config.ENROLL_MIN_DET_SCORE:
        raise ValidationError(f"Низкая уверенность детектора ({face.score:.2f}) — "
                              "лицо плохо различимо")
    warnings: list[str] = []
    if _sharpness(image, face.box) < config.BLUR_WARN_THRESHOLD:
        warnings.append("изображение может быть размытым")
    r_eye, l_eye, nose = face.landmarks[0], face.landmarks[1], face.landmarks[2]
    eye_dist = abs(float(l_eye[0] - r_eye[0]))
    if eye_dist > 1 and abs(float(nose[0] - (r_eye[0] + l_eye[0]) / 2)) / eye_dist \
            > config.YAW_WARN_RATIO:
        warnings.append("голова сильно повёрнута — лучше использовать фото анфас")
    return face, warnings
