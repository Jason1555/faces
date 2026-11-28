"""Проверка и загрузка ONNX-моделей (используется и GUI, и scripts setup_models.py)."""
from __future__ import annotations

import os
import urllib.request
from typing import Callable

from .config import ALL_MODELS, ModelSpec

# progress(title, bytes_done, bytes_total)
ProgressCb = Callable[[str, int, int], None]


def is_model_ok(spec: ModelSpec) -> bool:
    return spec.path.is_file() and spec.path.stat().st_size >= spec.min_size


def missing_models() -> list[ModelSpec]:
    return [m for m in ALL_MODELS if not is_model_ok(m)]


def download_model(spec: ModelSpec, progress: ProgressCb | None = None) -> None:
    spec.path.parent.mkdir(parents=True, exist_ok=True)
    tmp = spec.path.with_suffix(spec.path.suffix + ".part")
    req = urllib.request.Request(spec.url, headers={"User-Agent": "FaceID-App"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if progress:
                    progress(spec.title, done, total)
        if tmp.stat().st_size < spec.min_size:
            raise RuntimeError(
                f"Файл {spec.path.name} скачан не полностью "
                f"({tmp.stat().st_size} байт). Повторите попытку."
            )
        os.replace(tmp, spec.path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def ensure_models(progress: ProgressCb | None = None) -> None:
    for spec in missing_models():
        download_model(spec, progress)
