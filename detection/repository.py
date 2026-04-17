"""
repository.py
-------------
Data access layer for detection history.

Architecture: Repository pattern — the abstract base makes it trivial to
swap SQLite for PostgreSQL (or any other DB) without touching any caller.

To migrate to PostgreSQL:
  1. Create PostgresDetectionRepository(DetectionRepository)
  2. Point config.DETECTION_DB_BACKEND = "postgres"
  3. Update the factory at the bottom of this file.
"""

import sqlite3
from abc import ABC, abstractmethod
from contextlib import contextmanager
from datetime import datetime
from typing import Generator, List, Optional

from config import DETECTION_DB_PATH
from detection.models import DetectionEvent


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class DetectionRepository(ABC):
    """
    Storage contract for DetectionEvent objects.

    All methods are synchronous. For async / high-throughput workloads,
    subclass and wrap with asyncio.to_thread() at the call site.
    """

    @abstractmethod
    def save(self, event: DetectionEvent) -> int:
        """Persist event; return the assigned primary key."""

    @abstractmethod
    def get_by_disease(self, disease_name: str, limit: int = 50) -> List[DetectionEvent]:
        """Return the most recent detections for a specific disease."""

    @abstractmethod
    def get_recent(self, limit: int = 100) -> List[DetectionEvent]:
        """Return the most recent detections across all diseases."""

    @abstractmethod
    def update_feedback(self, event_id: int, feedback: str) -> None:
        """Record user feedback ("correct" | "wrong") for a detection."""

    @abstractmethod
    def get_disease_stats(self) -> List[dict]:
        """Aggregate count + avg confidence per disease, sorted by count."""

    @abstractmethod
    def count_by_severity(self, disease_name: str) -> dict:
        """Severity breakdown {mild: N, moderate: N, severe: N} for a disease."""


# ---------------------------------------------------------------------------
# SQLite implementation
# ---------------------------------------------------------------------------

class SQLiteDetectionRepository(DetectionRepository):
    """
    SQLite-backed implementation.  Zero infrastructure, file-based.

    The schema is created on first instantiation and is safe to call
    multiple times (all DDL uses IF NOT EXISTS).
    """

    def __init__(self, db_path: str = DETECTION_DB_PATH) -> None:
        self._db_path = db_path
        # Keep a persistent connection for :memory: databases (used in tests).
        # For file-based databases a new connection is opened per operation,
        # which is safer in multi-threaded contexts.
        self._memory_conn: Optional[sqlite3.Connection] = None
        if db_path == ":memory:":
            self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._memory_conn.row_factory = sqlite3.Row
        self._init_schema()

    # ── context manager for transactions ────────────────────────────────

    @contextmanager
    def _conn(self) -> Generator[sqlite3.Connection, None, None]:
        if self._memory_conn is not None:
            # In-memory: reuse the persistent connection, manual commit/rollback
            try:
                yield self._memory_conn
                self._memory_conn.commit()
            except Exception:
                self._memory_conn.rollback()
                raise
        else:
            conn = sqlite3.connect(self._db_path)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    # ── schema ──────────────────────────────────────────────────────────

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS detection_events (
                    id                INTEGER PRIMARY KEY AUTOINCREMENT,
                    plant_type        TEXT    NOT NULL,
                    disease_name      TEXT    NOT NULL,
                    confidence        REAL    NOT NULL,
                    severity          TEXT,
                    additional_detail TEXT,
                    image_path        TEXT,
                    timestamp         TEXT    NOT NULL,
                    user_feedback     TEXT
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_disease_name
                ON detection_events (disease_name COLLATE NOCASE)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_timestamp
                ON detection_events (timestamp DESC)
            """)

    # ── write operations ─────────────────────────────────────────────────

    def save(self, event: DetectionEvent) -> int:
        with self._conn() as conn:
            cursor = conn.execute(
                """
                INSERT INTO detection_events
                    (plant_type, disease_name, confidence, severity,
                     additional_detail, image_path, timestamp, user_feedback)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.plant_type,
                    event.disease_name,
                    event.confidence,
                    event.severity,
                    event.additional_detail,
                    event.image_path,
                    event.timestamp.isoformat(),
                    event.user_feedback,
                ),
            )
            return cursor.lastrowid

    def update_feedback(self, event_id: int, feedback: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE detection_events SET user_feedback = ? WHERE id = ?",
                (feedback, event_id),
            )

    # ── read operations ──────────────────────────────────────────────────

    def get_by_disease(self, disease_name: str, limit: int = 50) -> List[DetectionEvent]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM detection_events
                WHERE disease_name = ? COLLATE NOCASE
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (disease_name, limit),
            ).fetchall()
        return [_row_to_event(r) for r in rows]

    def get_recent(self, limit: int = 100) -> List[DetectionEvent]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM detection_events ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [_row_to_event(r) for r in rows]

    def get_disease_stats(self) -> List[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT
                    disease_name,
                    plant_type,
                    COUNT(*)                    AS total,
                    ROUND(AVG(confidence), 3)   AS avg_confidence,
                    MAX(timestamp)              AS last_seen
                FROM detection_events
                GROUP BY disease_name, plant_type
                ORDER BY total DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def count_by_severity(self, disease_name: str) -> dict:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT severity, COUNT(*) AS cnt
                FROM detection_events
                WHERE disease_name = ? COLLATE NOCASE
                GROUP BY severity
                """,
                (disease_name,),
            ).fetchall()
        return {(r["severity"] or "unknown"): r["cnt"] for r in rows}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _row_to_event(row: sqlite3.Row) -> DetectionEvent:
    return DetectionEvent(
        id=row["id"],
        plant_type=row["plant_type"],
        disease_name=row["disease_name"],
        confidence=row["confidence"],
        severity=row["severity"],
        additional_detail=row["additional_detail"],
        image_path=row["image_path"],
        timestamp=datetime.fromisoformat(row["timestamp"]),
        user_feedback=row["user_feedback"],
    )


# ---------------------------------------------------------------------------
# Factory  (swap backend here without touching callers)
# ---------------------------------------------------------------------------

def create_repository() -> DetectionRepository:
    """Return the configured repository implementation."""
    # Future: read config.DETECTION_DB_BACKEND and branch to PostgresRepo
    return SQLiteDetectionRepository()
