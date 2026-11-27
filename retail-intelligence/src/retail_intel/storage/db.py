"""SQLite schema and migrations for the on-device store history.

Purpose
    Give the dashboard a history (so a store manager can see the last hour, not just the
    last frame) without any server-side component. The database is a local file in
    ``results/``, written by the same process that runs inference; nothing here talks
    to a network.

Inputs
    A path from ``storage.db_path``; rows produced by
    :mod:`retail_intel.storage.events`.

Outputs
    A migrated SQLite database with WAL journalling and the tables ``gap_events``,
    ``queue_samples``, ``alerts`` and ``run_meta``.

Callers
    ``storage.events.EventStore``, ``server.app``, ``cli.py serve/demo``.

Verification
    ``tests/test_storage.py`` opens a fresh file, asserts the schema version is the
    expected one, runs the migration twice (idempotent), inserts and reads back one row
    of each table, and checks that ``prune`` removes only rows older than the
    retention window while respecting foreign-key-free deletes.

Schema versioning
    ``PRAGMA user_version`` holds the schema version. Migrations are a list of
    ``(version, [sql...])`` applied in order, each in its own transaction. That is the
    smallest thing that can evolve a local file across a semester of edits without
    losing a grader's collected history.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ..logging_setup import get_logger

log = get_logger("storage.db")

__all__ = ["SCHEMA_VERSION", "Database", "connect", "migrate"]

SCHEMA_VERSION = 1

_MIGRATIONS: List[tuple] = [
    (
        1,
        [
            # Gap events are de-duplicated by a geometric key so a shelf that stays
            # empty for two hours is one event with a last_seen, not 30 000 rows.
            """
            CREATE TABLE IF NOT EXISTS gap_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT NOT NULL UNIQUE,
                first_seen REAL NOT NULL,
                last_seen REAL NOT NULL,
                hit_frames INTEGER NOT NULL DEFAULT 1,
                frame_id INTEGER NOT NULL,
                x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
                score REAL NOT NULL,
                row INTEGER NOT NULL,
                width_px REAL NOT NULL,
                width_ratio REAL NOT NULL,
                acknowledged INTEGER NOT NULL DEFAULT 0
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_gap_last_seen ON gap_events(last_seen DESC)",
            """
            CREATE TABLE IF NOT EXISTS queue_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                frame_id INTEGER NOT NULL,
                count INTEGER NOT NULL,
                count_raw INTEGER NOT NULL,
                count_tracked INTEGER NOT NULL,
                wait_min REAL NOT NULL,
                arrival_rate_per_min REAL NOT NULL,
                rate_source TEXT NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_queue_ts ON queue_samples(ts DESC)",
            """
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                kind TEXT NOT NULL,
                severity TEXT NOT NULL,
                message TEXT NOT NULL,
                payload TEXT NOT NULL DEFAULT '{}',
                acknowledged INTEGER NOT NULL DEFAULT 0
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_alert_ts ON alerts(ts DESC)",
            """
            CREATE TABLE IF NOT EXISTS run_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """,
        ],
    )
]


def connect(path: str | Path) -> sqlite3.Connection:
    """Open (and configure) a connection: WAL, foreign keys off, row factory by name."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=10.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    # WAL lets the FastAPI reader and the pipeline writer coexist without blocking.
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def migrate(conn: sqlite3.Connection, target: int = SCHEMA_VERSION) -> int:
    """Apply every migration between the current ``user_version`` and ``target``."""
    current = int(conn.execute("PRAGMA user_version").fetchone()[0])
    for version, statements in _MIGRATIONS:
        if version <= current or version > target:
            continue
        conn.execute("BEGIN")
        try:
            for sql in statements:
                conn.execute(sql)
            conn.execute(f"PRAGMA user_version={version}")
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        log.info("migrated database", extra={"stage": "storage", "from": current, "to": version})
        current = version
    return current


class Database:
    """Tiny thread-safe wrapper: one connection per thread via ``threading.local``.

    The pipeline writes from the infer thread and the API reads from FastAPI's worker,
    so a single shared ``sqlite3.Connection`` would raise "SQLite objects created in a
    thread can only be used in that same thread". Per-thread connections plus WAL is
    the standard, dependency-free answer.
    """

    def __init__(self, path: str | Path):
        self.path = str(path)
        self._local = threading.local()
        conn = self.conn
        migrate(conn)

    @property
    def conn(self) -> sqlite3.Connection:
        conn: Optional[sqlite3.Connection] = getattr(self._local, "conn", None)
        if conn is None:
            conn = connect(self.path)
            self._local.conn = conn
        return conn

    # -- convenience -------------------------------------------------------- #
    def execute(self, sql: str, params: Sequence[object] = ()) -> sqlite3.Cursor:
        return self.conn.execute(sql, tuple(params))

    def executemany(self, sql: str, rows: Sequence[Sequence[object]]) -> None:
        self.conn.executemany(sql, [tuple(r) for r in rows])

    def query(self, sql: str, params: Sequence[object] = ()) -> List[Dict[str, object]]:
        cur = self.conn.execute(sql, tuple(params))
        return [dict(r) for r in cur.fetchall()]

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def schema_version(self) -> int:
        return int(self.conn.execute("PRAGMA user_version").fetchone()[0])