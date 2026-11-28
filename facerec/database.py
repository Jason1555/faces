"""Хранилище профилей лиц: SQLite (профили + векторы признаков) и миниатюры на диске."""
from __future__ import annotations

import shutil
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import config
from .matcher import Gallery

_SCHEMA = """
CREATE TABLE IF NOT EXISTS persons (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS samples (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id  INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    embedding  BLOB NOT NULL,
    photo_path TEXT,
    image_hash TEXT NOT NULL,
    det_score  REAL,
    source     TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(person_id, image_hash)
);
CREATE INDEX IF NOT EXISTS idx_samples_person ON samples(person_id);
"""


@dataclass(frozen=True)
class Person:
    id: int
    name: str
    created_at: str
    sample_count: int = 0


@dataclass(frozen=True)
class Sample:
    id: int
    person_id: int
    photo_path: Path | None
    det_score: float
    source: str
    created_at: str


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class FaceDatabase:
    def __init__(self, db_path: Path = config.DB_PATH, faces_dir: Path = config.FACES_DIR):
        self.db_path = Path(db_path)
        self.faces_dir = Path(faces_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.faces_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._conn() as c:
            c.executescript(_SCHEMA)

    @contextmanager
    def _conn(self):
        # короткоживущее соединение на операцию — безопасно для вызова из любых потоков
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    # ---------- профили ----------
    def list_persons(self) -> list[Person]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT p.id, p.name, p.created_at, COUNT(s.id) AS n "
                "FROM persons p LEFT JOIN samples s ON s.person_id = p.id "
                "GROUP BY p.id ORDER BY p.name COLLATE NOCASE"
            ).fetchall()
        return [Person(r["id"], r["name"], r["created_at"], r["n"]) for r in rows]

    def get_person(self, person_id: int) -> Person | None:
        return next((p for p in self.list_persons() if p.id == person_id), None)

    def find_person(self, name: str) -> Person | None:
        key = name.casefold()
        return next((p for p in self.list_persons() if p.name.casefold() == key), None)

    def create_person(self, name: str) -> Person:
        if self.find_person(name):
            raise ValueError(f"Профиль «{name}» уже существует")
        with self._conn() as c:
            cur = c.execute("INSERT INTO persons(name, created_at) VALUES (?, ?)", (name, _now()))
            pid = cur.lastrowid
        return Person(pid, name, _now(), 0)

    def rename_person(self, person_id: int, new_name: str) -> None:
        other = self.find_person(new_name)
        if other and other.id != person_id:
            raise ValueError(f"Профиль «{new_name}» уже существует")
        with self._conn() as c:
            c.execute("UPDATE persons SET name = ? WHERE id = ?", (new_name, person_id))

    def delete_person(self, person_id: int) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM persons WHERE id = ?", (person_id,))
        shutil.rmtree(self.faces_dir / str(person_id), ignore_errors=True)

    # ---------- образцы (фото/признаки) ----------
    def has_sample_hash(self, person_id: int, image_hash: str) -> bool:
        with self._conn() as c:
            row = c.execute("SELECT 1 FROM samples WHERE person_id = ? AND image_hash = ?",
                            (person_id, image_hash)).fetchone()
        return row is not None

    def add_sample(self, person_id: int, embedding: np.ndarray, thumbnail_bgr: np.ndarray | None,
                   image_hash: str, det_score: float, source: str) -> int:
        rel_path = None
        if thumbnail_bgr is not None:
            ok, buf = cv2.imencode(".jpg", thumbnail_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                rel_path = f"{person_id}/{uuid.uuid4().hex}.jpg"
                dst = self.faces_dir / rel_path
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(buf.tobytes())
        try:
            with self._conn() as c:
                cur = c.execute(
                    "INSERT INTO samples(person_id, embedding, photo_path, image_hash, det_score,"
                    " source, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (person_id, np.asarray(embedding, np.float32).tobytes(), rel_path,
                     image_hash, det_score, source, _now()),
                )
                return cur.lastrowid
        except Exception:
            if rel_path:
                (self.faces_dir / rel_path).unlink(missing_ok=True)
            raise

    def list_samples(self, person_id: int) -> list[Sample]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT id, person_id, photo_path, det_score, source, created_at "
                "FROM samples WHERE person_id = ? ORDER BY id", (person_id,)).fetchall()
        return [Sample(r["id"], r["person_id"],
                       self.faces_dir / r["photo_path"] if r["photo_path"] else None,
                       r["det_score"] or 0.0, r["source"] or "", r["created_at"]) for r in rows]

    def delete_sample(self, sample_id: int) -> None:
        with self._conn() as c:
            row = c.execute("SELECT photo_path FROM samples WHERE id = ?", (sample_id,)).fetchone()
            c.execute("DELETE FROM samples WHERE id = ?", (sample_id,))
        if row and row["photo_path"]:
            (self.faces_dir / row["photo_path"]).unlink(missing_ok=True)

    # ---------- галерея для распознавания ----------
    def load_gallery(self) -> Gallery:
        with self._conn() as c:
            rows = c.execute(
                "SELECT s.person_id, p.name, s.embedding FROM samples s "
                "JOIN persons p ON p.id = s.person_id ORDER BY s.id").fetchall()
        if not rows:
            return Gallery()
        index: dict[int, int] = {}
        names: list[str] = []
        labels = np.empty(len(rows), np.int64)
        embs = np.empty((len(rows), config.EMBEDDING_DIM), np.float32)
        for i, r in enumerate(rows):
            pid = r["person_id"]
            if pid not in index:
                index[pid] = len(index)
                names.append(r["name"])
            labels[i] = index[pid]
            embs[i] = np.frombuffer(r["embedding"], np.float32)
        return Gallery(embs, labels, tuple(index), tuple(names))
