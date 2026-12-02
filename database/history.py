"""Lightweight SQLite persistence for analyzed image hashes and forensic summaries."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "mirror.db"


@dataclass(slots=True)
class HistoryRecord:
    """Single historical entry stored in SQLite."""

    id: int
    sha256: str
    phash: str
    dhash: str
    ahash: str
    filename: str
    image_format: str
    file_size_bytes: int
    evidence_level: str
    composite_index: float
    analyzed_at: str


class HistoryStore:
    """Manages SQLite persistence of perceptual hashes and past forensic assessments."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        """Create the analysis_history table and indexes if they do not exist."""
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS analysis_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        sha256 TEXT NOT NULL,
                        phash TEXT NOT NULL,
                        dhash TEXT NOT NULL,
                        ahash TEXT NOT NULL,
                        filename TEXT NOT NULL,
                        image_format TEXT NOT NULL,
                        file_size_bytes INTEGER NOT NULL,
                        evidence_level TEXT NOT NULL,
                        composite_index REAL NOT NULL,
                        analyzed_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_history_sha256 ON analysis_history (sha256)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_history_analyzed_at ON analysis_history (analyzed_at DESC)"
                )

    def save_record(
        self,
        *,
        sha256: str,
        phash: str,
        dhash: str,
        ahash: str,
        filename: str,
        image_format: str,
        file_size_bytes: int,
        evidence_level: str,
        composite_index: float,
        analyzed_at: str,
    ) -> int:
        """Insert a new analysis record and return its row ID."""
        with closing(self._connect()) as conn:
            with conn:
                cursor = conn.execute(
                    """
                    INSERT INTO analysis_history (
                        sha256, phash, dhash, ahash, filename, image_format,
                        file_size_bytes, evidence_level, composite_index, analyzed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sha256,
                        phash,
                        dhash,
                        ahash,
                        filename,
                        image_format,
                        file_size_bytes,
                        evidence_level,
                        composite_index,
                        analyzed_at,
                    ),
                )
                return int(cursor.lastrowid)

    def get_all_records(self) -> list[HistoryRecord]:
        """Return all stored history rows ordered newest-first."""
        return self.get_recent_records(limit=None)

    def get_recent_records(self, limit: int | None = 50) -> list[HistoryRecord]:
        """Return recent history rows ordered newest-first."""
        query = (
            "SELECT id, sha256, phash, dhash, ahash, filename, image_format, "
            "file_size_bytes, evidence_level, composite_index, analyzed_at "
            "FROM analysis_history ORDER BY id DESC"
        )
        params: tuple[object, ...] = ()
        if limit is not None:
            query += " LIMIT ?"
            params = (int(limit),)

        with closing(self._connect()) as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            HistoryRecord(
                id=int(row["id"]),
                sha256=str(row["sha256"]),
                phash=str(row["phash"]),
                dhash=str(row["dhash"]),
                ahash=str(row["ahash"]),
                filename=str(row["filename"]),
                image_format=str(row["image_format"]),
                file_size_bytes=int(row["file_size_bytes"]),
                evidence_level=str(row["evidence_level"]),
                composite_index=float(row["composite_index"]),
                analyzed_at=str(row["analyzed_at"]),
            )
            for row in rows
        ]

    def clear(self) -> None:
        """Remove all rows from the history table."""
        with closing(self._connect()) as conn:
            with conn:
                conn.execute("DELETE FROM analysis_history")
