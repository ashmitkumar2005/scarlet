"""SQLite schema, gap de-duplication, queue throttling, alerts and pruning tests.

Purpose
    The store history is what makes the dashboard more than a live view; these tests
    pin the two rules that make it readable: one row per *geometric* gap (not per
    frame) and one queue sample every ``queue_sample_every_s``.
Inputs
    A throw-away database under ``tmp_path`` and hand-built ``FrameResult`` objects
    (no pipeline, no detector, no video).
Outputs
    Assertions only.
Callers
    ``make test``.
Verification
    This *is* the verification for ``storage/db.py`` and ``storage/events.py``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from retail_intel.pipeline.frame_result import FrameResult, QueuePanel, ShelfPanel
from retail_intel.storage.db import SCHEMA_VERSION, Database, migrate
from retail_intel.storage.events import GAP_KEY_BUCKET_PX, EventStore, StoreConfig

DB_NAME = "store.sqlite"


def _gap(x1: float = 100.0, row: int = 0, score: float = 0.90, width_ratio: float = 1.60) -> dict:
    """A gap dict with the shape ``pipeline.shelf`` emits."""
    return {
        "box": [x1, 50.0, x1 + 40.0, 110.0],
        "row": row,
        "score": score,
        "width_px": 40.0,
        "width_ratio": width_ratio,
    }


def _frame(frame_id: int, ts: float, gaps=None, count: int = 2, wait_min: float = 1.5) -> FrameResult:
    """A minimal FrameResult: only the panels the store reads are populated."""
    gaps = list(gaps or [])
    return FrameResult(
        frame_id=frame_id,
        ts=ts,
        shelf=ShelfPanel(gap_count=len(gaps), gaps=gaps, detections=15, rows=2),
        queue=QueuePanel(
            count=count,
            count_raw=count,
            wait_min=wait_min,
            arrival_rate_per_min=3.0,
            rate_source="service",
        ),
    )


@pytest.fixture()
def db(tmp_path: Path) -> Database:
    """A migrated database in a temp dir, closed on teardown."""
    database = Database(tmp_path / DB_NAME)
    yield database
    database.close()


@pytest.fixture()
def store(db: Database, tmp_path: Path) -> EventStore:
    """The write side over ``db`` with the default retention/throttle values."""
    return EventStore(
        db,
        StoreConfig(db_path=str(tmp_path / DB_NAME), retention_days=7, queue_sample_every_s=2),
    )


# --------------------------------------------------------------------------- #
# db.py
# --------------------------------------------------------------------------- #


def test_fresh_database_migrates_and_reports_version(db: Database):
    """A fresh file is migrated to SCHEMA_VERSION and carries all four tables."""
    assert SCHEMA_VERSION == 1
    assert db.schema_version() == SCHEMA_VERSION
    tables = {r["name"] for r in db.query("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"gap_events", "queue_samples", "alerts", "run_meta"} <= tables
    indexes = {r["name"] for r in db.query("SELECT name FROM sqlite_master WHERE type='index'")}
    assert {"idx_gap_last_seen", "idx_queue_ts", "idx_alert_ts"} <= indexes
    # WAL is what lets the API read while the pipeline writes.
    assert db.query("PRAGMA journal_mode")[0]["journal_mode"] == "wal"


def test_migrate_is_idempotent(db: Database):
    """Re-running the migration is a no-op that neither bumps the version nor drops rows."""
    db.execute(
        "INSERT INTO run_meta (key, value) VALUES (?, ?)", ("training_run", "baseline")
    )
    assert migrate(db.conn) == SCHEMA_VERSION
    assert migrate(db.conn) == SCHEMA_VERSION
    assert db.schema_version() == SCHEMA_VERSION
    rows = db.query("SELECT key, value FROM run_meta")
    assert rows == [{"key": "training_run", "value": "baseline"}]

    # A second Database over the same file is already at the target version.
    reopened = Database(db.path)
    try:
        assert reopened.schema_version() == SCHEMA_VERSION
    finally:
        reopened.close()


# --------------------------------------------------------------------------- #
# events.py: gap de-duplication
# --------------------------------------------------------------------------- #


def test_same_gap_across_three_frames_is_one_row(db: Database, store: EventStore):
    """Three frames of the same hole (with +-2 px jitter) collapse into hit_frames == 3."""
    keys = set()
    scores = (0.90, 0.92, 0.95)
    for i, (x1, score) in enumerate(zip((100.0, 101.0, 102.0), scores)):
        keys.add(EventStore.gap_key(_gap(x1=x1)))
        written = store.record_frame(_frame(frame_id=i + 1, ts=1000.0 + i, gaps=[_gap(x1=x1, score=score)]))
        assert written["gaps"] == 1
    assert keys == {"r0:x4"}      # round(100/24) == round(102/24) == 4

    rows = db.query("SELECT * FROM gap_events")
    assert len(rows) == 1
    row = rows[0]
    assert row["key"] == "r0:x4"
    assert row["hit_frames"] == 3
    assert row["first_seen"] == pytest.approx(1000.0)
    assert row["last_seen"] == pytest.approx(1002.0)
    # frame_id stays at the frame that created the event; the box/score track the latest.
    assert row["frame_id"] == 1
    assert row["score"] == pytest.approx(0.95)
    assert row["x1"] == pytest.approx(102.0)
    assert row["acknowledged"] == 0
    assert store.gaps_written == 3


def test_gap_100px_right_is_a_different_key(db: Database, store: EventStore):
    """A different hole on the same row is a second event, not more hits on the first."""
    assert GAP_KEY_BUCKET_PX == 24.0
    assert EventStore.gap_key(_gap(x1=100.0)) == "r0:x4"
    assert EventStore.gap_key(_gap(x1=200.0)) == "r0:x8"
    assert EventStore.gap_key(_gap(x1=100.0, row=1)) == "r1:x4"

    store.record_frame(_frame(1, 1000.0, gaps=[_gap(x1=100.0)]))
    store.record_frame(_frame(2, 1001.0, gaps=[_gap(x1=200.0)]))
    rows = db.query("SELECT key, hit_frames FROM gap_events ORDER BY key")
    assert rows == [{"key": "r0:x4", "hit_frames": 1}, {"key": "r0:x8", "hit_frames": 1}]

    # Two gaps in one frame are two rows (one of them re-hits an existing key).
    store.record_frame(_frame(3, 1002.0, gaps=[_gap(x1=100.0), _gap(x1=200.0, row=1)]))
    assert len(db.query("SELECT * FROM gap_events")) == 3
    assert [r["key"] for r in store.recent_gaps(min_hits=2)] == ["r0:x4"]


# --------------------------------------------------------------------------- #
# events.py: queue samples
# --------------------------------------------------------------------------- #


def test_queue_samples_are_throttled(db: Database, store: EventStore):
    """Samples land at most once per ``queue_sample_every_s`` seconds."""
    assert store.cfg.queue_sample_every_s == 2
    first = store.record_frame(_frame(1, 1000.0, count=1))
    skipped = store.record_frame(_frame(2, 1001.5, count=2))      # only 1.5 s later
    second = store.record_frame(_frame(3, 1003.0, count=3))       # 3 s after the last write

    assert (first["samples"], skipped["samples"], second["samples"]) == (1, 0, 1)
    rows = store.queue_history()
    assert len(rows) == 2
    assert [r["frame_id"] for r in rows] == [1, 3]
    assert [r["ts"] for r in rows] == [pytest.approx(1000.0), pytest.approx(1003.0)]
    assert [r["count"] for r in rows] == [1, 3]
    assert rows[0]["rate_source"] == "service"
    assert store.samples_written == 2


def test_queue_history_is_ascending_and_filterable(db: Database, store: EventStore):
    """queue_history returns chart-friendly ascending order, honouring ``since``/``limit``."""
    for i in range(5):
        store.record_frame(_frame(i + 1, 1000.0 + 2.0 * i, count=i))
    rows = store.queue_history()
    assert [r["count"] for r in rows] == [0, 1, 2, 3, 4]
    assert [r["ts"] for r in rows] == sorted(r["ts"] for r in rows)

    assert [r["count"] for r in store.queue_history(since=1004.0)] == [2, 3, 4]
    assert [r["count"] for r in store.queue_history(limit=2)] == [3, 4]


# --------------------------------------------------------------------------- #
# events.py: alerts, prune, summary
# --------------------------------------------------------------------------- #


def test_add_and_recent_alerts(db: Database, store: EventStore):
    """Alerts come back newest-first with the payload intact as JSON."""
    id_a = store.add_alert("gap_persisted", "warning", "gap r0:x4 for 30 s", {"key": "r0:x4"}, ts=1000.0)
    id_b = store.add_alert("queue_long", "critical", "queue >= 8", {"count": 8}, ts=1005.0)
    id_c = store.add_alert("queue_long", "warning", "queue >= 5", ts=1010.0)

    assert id_a < id_b < id_c
    assert store.alerts_written == 3
    rows = store.recent_alerts()
    assert [r["id"] for r in rows] == [id_c, id_b, id_a]
    assert rows[1]["kind"] == "queue_long" and rows[1]["severity"] == "critical"
    assert json.loads(rows[1]["payload"]) == {"count": 8}
    assert json.loads(rows[2]["payload"]) == {"key": "r0:x4"}
    assert json.loads(rows[0]["payload"]) == {}      # default payload
    assert len(store.recent_alerts(limit=1)) == 1


def test_prune_removes_only_old_rows(db: Database, store: EventStore):
    """Pruning cuts rows older than retention_days and leaves recent history alone."""
    now = time.time()
    old = now - 8 * 86400.0          # inside retention_days=7 -> must go
    store.record_frame(_frame(1, old, gaps=[_gap(x1=100.0)], count=7))
    store.record_frame(_frame(2, now, gaps=[_gap(x1=200.0)], count=3))
    store.add_alert("gap_persisted", "warning", "old", ts=old)
    store.add_alert("queue_long", "critical", "new", ts=now)

    removed = store.prune(now=now)
    assert removed["gap_events"] == 1
    assert removed["queue_samples"] == 1
    assert removed["alerts"] == 1

    assert [r["key"] for r in db.query("SELECT key FROM gap_events")] == ["r0:x8"]
    assert [r["count"] for r in db.query("SELECT count FROM queue_samples")] == [3]
    assert [r["message"] for r in db.query("SELECT message FROM alerts")] == ["new"]

    # Pruning again with nothing stale removes nothing.
    assert store.prune(now=now) == {"gap_events": 0, "queue_samples": 0, "alerts": 0}


def test_summary_shape_and_values(db: Database, store: EventStore):
    """summary() aggregates the window into the exact keys the dashboard tiles read."""
    now = time.time()
    store.record_frame(_frame(1, now - 7200.0, gaps=[_gap(x1=100.0, width_ratio=2.0)], count=9))
    store.record_frame(_frame(2, now - 60.0, gaps=[_gap(x1=200.0, width_ratio=1.5)], count=4))
    store.record_frame(_frame(3, now, gaps=[_gap(x1=200.0, width_ratio=1.5)], count=4, wait_min=2.5))

    summary = store.summary(window_s=3600.0)
    assert set(summary) == {
        "window_s", "gaps_active", "gap_max_width_ratio",
        "queue_samples", "queue_max", "queue_mean", "wait_max_min",
    }
    assert summary["window_s"] == pytest.approx(3600.0)
    assert summary["gaps_active"] == 1                     # the r0:x8 gap only, r0:x4 is 2 h old
    assert summary["gap_max_width_ratio"] == pytest.approx(1.5)
    assert summary["queue_samples"] == 2
    assert summary["queue_max"] == 4
    assert summary["queue_mean"] == pytest.approx(4.0)
    assert summary["wait_max_min"] == pytest.approx(2.5)


def test_stats_reports_written_counters(db: Database, store: EventStore):
    """stats() exposes the write counters and the schema version for /api/state."""
    store.record_frame(_frame(1, 1000.0, gaps=[_gap()]))
    store.record_frame(_frame(2, 1001.0, gaps=[_gap()]))
    store.add_alert("gap_persisted", "warning", "persisted", ts=1002.0)
    stats = store.stats()
    assert stats == {
        "gaps_written": 2,
        "samples_written": 1,
        "alerts_written": 1,
        "schema_version": SCHEMA_VERSION,
    }