"""Источники видео: веб-камера (с автоопределением) и видеофайл."""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import cv2

_BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY


def probe_cameras(max_index: int = 4) -> list[int]:
    """Индексы камер, с которых действительно удаётся получить кадр."""
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, _BACKEND)
        try:
            if cap.isOpened() and cap.read()[0]:
                found.append(i)
        finally:
            cap.release()
    return found


def open_camera(index: int) -> cv2.VideoCapture | None:
    cap = cv2.VideoCapture(index, _BACKEND)
    if not cap.isOpened():
        cap.release()
        return None
    return cap


def _short_path(path: str) -> str:
    """8.3-имя для файлов с не-ASCII путём (ffmpeg-бэкенд OpenCV на Windows их не всегда читает)."""
    if sys.platform != "win32":
        return path
    buf = ctypes.create_unicode_buffer(32768)
    n = ctypes.windll.kernel32.GetShortPathNameW(path, buf, len(buf))
    return buf.value if 0 < n < len(buf) else path


def open_video_file(path: str | Path) -> cv2.VideoCapture | None:
    path = str(path)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened() and not path.isascii():
        cap.release()
        cap = cv2.VideoCapture(_short_path(path))
    if not cap.isOpened():
        cap.release()
        return None
    return cap
