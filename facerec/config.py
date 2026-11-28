"""Пути, адреса моделей и числовые параметры приложения."""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
FACES_DIR = DATA_DIR / "faces"          # миниатюры лиц, по подпапке на профиль
DB_PATH = DATA_DIR / "faces.db"


class ModelSpec(NamedTuple):
    title: str
    path: Path
    url: str
    min_size: int  # меньший файл считаем повреждённым (например, LFS-заглушка)


_ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"

DETECTOR_MODEL = ModelSpec(
    "Детектор лиц YuNet",
    MODELS_DIR / "face_detection_yunet_2023mar.onnx",
    f"{_ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    100_000,
)
RECOGNIZER_MODEL = ModelSpec(
    "Модель признаков SFace",
    MODELS_DIR / "face_recognition_sface_2021dec.onnx",
    f"{_ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    30_000_000,
)
ALL_MODELS = (DETECTOR_MODEL, RECOGNIZER_MODEL)

# --- детектор ---
DETECT_SCORE_THRESHOLD = 0.7
DETECT_NMS_THRESHOLD = 0.3
DETECT_TOP_K = 50
DETECT_MAX_SIDE = 960          # большие кадры уменьшаются перед детекцией

# --- сопоставление ---
EMBEDDING_DIM = 128
MATCH_THRESHOLD = 0.363        # порог косинусного сходства для SFace (рекомендован авторами)
SMOOTHING_WINDOW = 7           # сколько последних кадров учитывается при голосовании
EVENT_MIN_OBSERVATIONS = 3     # сколько кадров нужно, чтобы занести лицо в журнал
RECOG_MIN_FACE_SIZE = 40       # меньшие лица в видео не распознаются (низкое качество)

# --- валидация загружаемых данных ---
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MAX_FILE_SIZE = 25 * 1024 * 1024
MIN_IMAGE_SIDE = 100
MAX_IMAGE_SIDE = 12000
ENROLL_MIN_FACE_SIZE = 80
ENROLL_MIN_DET_SCORE = 0.75
BLUR_WARN_THRESHOLD = 25.0     # дисперсия лапласиана ниже порога → предупреждение о размытии
YAW_WARN_RATIO = 0.35          # сильный поворот головы → предупреждение
NAME_MAX_LEN = 64

THUMB_MAX_SIDE = 220
THUMB_MARGIN = 0.3
