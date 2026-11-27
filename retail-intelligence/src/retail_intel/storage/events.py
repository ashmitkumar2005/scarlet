"""Event and sample persistence: gap alerts, queue history, queries.

Purpose
    Turn the live ``FrameResult`` stream into a queryable local history. This is what
    makes the platform useful to a store manager rather than a demo: "how many gaps did
    we hit today, and how long did the queue get at 18:00".

Inputs
    ``FrameResult`` objects (see :mod:`retail_intel.pipeline.frame_result`) and query
    parameters.

Outputs
    Rows in the SQLite tables from :mod:`retail_intel.storage.db`, and JSON-ready
    query results for ``/api/events``.

Callers
    ``server.app`` (on every processed frame), ``cli.py``, ``tests/test_storage.py``.

Verification
    ``tests/test_storage.py``: inserts three frames containing the same gap and asserts
    one row with ``hit_frames == 3``; inserts queue samples and reads the trailing
    history in order; checks the gap key is stable under ±2 px of detector jitter and
    changes when the gap moves a shelf row.

Deduplication
    ``key = f"r{row}:x{round(x1 / bucket)}"`` with ``bucket = 24 px``. A gap that
    persists for 200 frames is one event with ``hit_frames = 200``; a *different* hole
    on the same row 30 px away is a second event. Serving the same numbers to the
    dashboard is what keeps the alert list readable (one line per problem, not one per
    frame).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

from ..logging_setup import get_logger
from ..pipeline.frame_result import FrameResult
from .db import Database

log = get_logger("storage.events")

__all__ = ["EventStore", "GAP_KEY_BUCKET_PX"]

GAP_KEY_BUCKET_PX = 24.0


@dataclass
class StoreConfig:
    """What persistence needs from the config, kept tiny for testability."""

    db_path: str
    retention_days: int = 7
    queue_sample_every_s: int = 2


class EventStore:
    """Write side of the store history: gap events, queue samples, alerts."""

    def __init__(self, db: Database, cfg: StoreConfig):
        self.db = db
        self.cfg = cfg
        self._last_queue_ts = 0.0
        self._frame_gap_keys: Dict[str, int] = {}
        self.gaps_written = 0
        self.samples_written = 0
        self.alerts_written = 0

    # -- keys --------------------------------------------------------------- #
    @staticmethod
    def gap_key(gap: Dict[str, Any], bucket: float = GAP_KEY_BUCKET_PX) -> str:
        """Stable identity for a gap: shelf row plus coarse horizontal position."""
        box = gap.get("box") or [0, 0, 0, 0]
        return f"r{int(gap.get('row', -1))}:x{int(round(float(box[0]) / bucket))}"

    # -- writes ------------------------------------------------------------- #
    def record_frame(self, result: FrameResult, now: Optional[float] = None) -> Dict[str, int]:
        """Persist this frame's gaps and (throttled) queue sample. Returns write counts."""
        ts = float(result.ts if result.ts else (now or time.time()))
        written = {"gaps": 0, "samples": 0}

        rows = []
        for gap in result.shelf.gaps:
            key = self.gap_key(gap)
            box = gap["box"]
            rows.append(
                (key, ts, ts, 1, int(result.frame_id), float(box[0]), float(box[1]), float(box[2]),
                 float(box[3]), float(gap.get("score", 0.0)), int(gap.get("row", -1)),
                 float(gap.get("width_px", 0.0)), float(gap.get("width_ratio", 0.0)))
            )
        if rows:
            # UPSERT on the geometric key: hit_frames accumulates, last_seen moves.
            self.db.executemany(
                """
                INSERT INTO gap_events
                    (key, first_seen, last_seen, hit_frames, frame_id, x1, y1, x2, y2, score, row, width_px, width_ratio)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    last_seen = excluded.last_seen,
                    hit_frames = gap_events.hit_frames + 1,
                    score = excluded.score,
                    x1 = excluded.x1, y1 = excluded.y1, x2 = excluded.x2, y2 = excluded.y2,
                    width_px = excluded.width_px, width_ratio = excluded.width_ratio
                """,
                rows,
            )
            written["gaps"] = len(rows)
            self.gaps_written += len(rows)

        if ts - self._last_queue_ts >= float(self.cfg.queue_sample_every_s):
            q = result.queue
            self.db.execute(
                """
                INSERT INTO queue_samples
                    (ts, frame_id, count, count_raw, count_tracked, wait_min, arrival_rate_per_min, rate_source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (ts, int(result.frame_id), int(q.count), int(q.count_raw), int(q.count_tracked),
                 float(q.wait_min), float(q.arrival_rate_per_min), q.rate_source),
            )
            self._last_queue_ts = ts
            written["samples"] = 1
            self.samples_written += 1

        return written

    def add_alert(self, kind: str, severity: str, message: str, payload: Optional[Dict[str, Any]] = None,
                  ts: Optional[float] = None) -> int:
        """Append an operator-facing alert (e.g. ``gap_persisted``, ``queue_long``)."""
        cur = self.db.execute(
            "INSERT INTO alerts (ts, kind, severity, message, payload) VALUES (?, ?, ?, ?, ?)",
            (float(ts or time.time()), kind, severity, message, json.dumps(payload or {})),
        )
        self.alerts_written += 1
        return int(cur.lastrowid or 0)

    # -- reads -------------------------------------------------------------- #
    def recent_gaps(self, since: Optional[float] = None, limit: int = 200, min_hits: int = 1) -> List[Dict[str, Any]]:
        """Gaps ordered by recency, optionally only those seen at least ``min_hits`` times."""
        sql = "SELECT * FROM gap_events WHERE hit_frames >= ?"
        params: List[Any] = [int(min_hits)]
        if since is not None:
            sql += " AND last_seen >= ?"
            params.append(float(since))
        sql += " ORDER BY last_seen DESC LIMIT ?"
        params.append(int(limit))
        return self.db.query(sql, params)

    def queue_history(self, since: Optional[float] = None, limit: int = 600) -> List[Dict[str, Any]]:
        """Queue samples in ascending time order (chart-friendly)."""
        sql = "SELECT * FROM queue_samples"
        params: List[Any] = []
        if since is not None:
            sql += " WHERE ts >= ?"
            params.append(float(since))
        sql += " ORDER BY ts DESC LIMIT ?"
        params.append(int(limit))
        rows = self.db.query(sql, params)
        rows.reverse()
        return rows

    def recent_alerts(self, limit: int = 50) -> List[Dict[str, Any]]:
        return self.db.query("SELECT * FROM alerts ORDER BY ts DESC LIMIT ?", [int(limit)])

    def summary(self, window_s: float = 3600.0) -> Dict[str, Any]:
        """Aggregate for the dashboard's header tiles."""
        since = time.time() - float(window_s)
        gaps = self.db.query(
            "SELECT COUNT(*) AS n, COALESCE(MAX(width_ratio), 0) AS max_ratio, COALESCE(SUM(hit_frames),0) AS hits "
            "FROM gap_events WHERE last_seen >= ?",
            [since],
        )[0]
        queue = self.db.query(
            "SELECT COUNT(*) AS n, COALESCE(MAX(count),0) AS max_count, COALESCE(AVG(count),0) AS mean_count, "
            "COALESCE(MAX(wait_min),0) AS max_wait FROM queue_samples WHERE ts >= ?",
            [since],
        )[0]
        return {
            "window_s": round(window_s, 1),
            "gaps_active": int(gaps["n"] or 0),
            "gap_max_width_ratio": round(float(gaps["max_ratio"] or 0), 2),
            "queue_samples": int(queue["n"] or 0),
            "queue_max": int(queue["max_count"] or 0),
            "queue_mean": round(float(queue["mean_count"] or 0), 2),
            "wait_max_min": round(float(queue["max_wait"] or 0), 2),
        }

    # -- maintenance -------------------------------------------------------- #
    def prune(self, now: Optional[float] = None) -> Dict[str, int]:
        """Delete rows older than ``retention_days``; returns per-table counts."""
        cutoff = float(now or time.time()) - float(self.cfg.retention_days) * 86400.0
        removed = {}
        for table, col in (("gap_events", "last_seen"), ("queue_samples", "ts"), ("alerts", "ts")):
            cur = self.db.execute(f"DELETE FROM {table} WHERE {col} < ?", (cutoff,))
            removed[table] = int(cur.rowcount or 0)
        log.info("pruned history", extra={"stage": "storage", **removed})
        return removed

    def stats(self) -> Dict[str, int]:
        return {
            "gaps_written": int(self.gaps_written),
            "samples_written": int(self.samples_written),
            "alerts_written": int(self.alerts_written),
            "schema_version": self.db.schema_version(),
        }