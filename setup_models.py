"""Скачивает модели в папку models/:  python setup_models.py"""
from facerec.models import ensure_models, missing_models


_last: dict[str, str] = {}


def _progress(title: str, done: int, total: int) -> None:
    pct = f"{done * 100 // total}%" if total else f"{done // 1024} КБ"
    if _last.get(title) != pct:  # печатаем только при изменении значения
        _last[title] = pct
        print(f"\r{title}: {pct}   ", end="", flush=True)


if __name__ == "__main__":
    todo = missing_models()
    if not todo:
        print("Все модели уже на месте.")
    else:
        ensure_models(_progress)
        print("\nГотово.")
