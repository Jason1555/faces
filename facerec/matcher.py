"""Сравнение вектора признаков с базой лиц и принятие решения."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import config


@dataclass(frozen=True)
class Gallery:
    """Неизменяемый снимок базы: матрица признаков всех фото + принадлежность профилям."""
    embeddings: np.ndarray = field(
        default_factory=lambda: np.zeros((0, config.EMBEDDING_DIM), np.float32))
    labels: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))  # индекс профиля
    person_ids: tuple[int, ...] = ()
    names: tuple[str, ...] = ()

    @property
    def size(self) -> int:
        return int(self.embeddings.shape[0])

    @property
    def person_count(self) -> int:
        return len(self.person_ids)


@dataclass(frozen=True)
class MatchResult:
    person_id: int | None     # ближайший профиль (даже если порог не пройден)
    name: str | None
    score: float              # косинусное сходство с ближайшим профилем
    recognized: bool          # score >= порога


def match(gallery: Gallery, feature: np.ndarray, threshold: float,
          exclude_person_id: int | None = None) -> MatchResult:
    """Сходство с профилем = максимум по его фото; решение — по порогу."""
    if gallery.size == 0:
        return MatchResult(None, None, 0.0, False)
    sims = gallery.embeddings @ feature
    per_person = np.full(gallery.person_count, -1.0, dtype=np.float32)
    np.maximum.at(per_person, gallery.labels, sims)
    if exclude_person_id is not None and exclude_person_id in gallery.person_ids:
        per_person[gallery.person_ids.index(exclude_person_id)] = -1.0
    idx = int(per_person.argmax())
    best = float(per_person[idx])
    if best <= -1.0:
        return MatchResult(None, None, 0.0, False)
    return MatchResult(gallery.person_ids[idx], gallery.names[idx], best, best >= threshold)
