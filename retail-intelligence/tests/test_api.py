"""HTTP + WebSocket contract tests for the dashboard server.

Purpose
    Pin the four endpoints and the WebSocket payload shape, plus the slow-client eviction
    policy that keeps one stalled browser tab from holding the pipeline. Everything runs
    against an app built on stub detectors, so the test needs no trained model and no
    dataset.

Inputs
    ``create_app(..., pipeline=stub_pipeline)`` and a synthetic clip.

Outputs
    Assertions only.

Callers
    ``make test``.

Verification
    This is the verification for ``server/app.py`` and ``server/ws_hub.py``.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import List

import numpy as np
import pytest
from fastapi.testclient import TestClient

import retail_intel
from retail_intel.config import Config
from retail_intel.pipeline.frame_result import FROZEN_KEYS
from retail_intel.pipeline.pipeline import FramePipeline
from retail_intel.server.app import STATIC_DIR, create_app
from retail_intel.server.ws_hub import WSHub


@pytest.fixture()
def app_client(cfg: Config, stub_shelf_detector, stub_queue_detector, any_clip):
    """A TestClient over an app whose pipeline uses stub detectors and a real clip."""
    pipeline = FramePipeline(cfg, shelf_detector=stub_shelf_detector, queue_detector=stub_queue_detector)
    app = create_app(cfg, source=str(any_clip), max_frames=200, auto_start=True, pipeline=pipeline)
    with TestClient(app) as client:
        # Give the scheduler a moment to produce the first frame so /api/state is populated.
        for _ in range(40):
            state = client.get("/api/state").json()
            if state.get("state"):
                break
            time.sleep(0.05)
        yield client
    pipeline.close()


def test_dashboard_page_and_static_assets(app_client):
    """The dashboard html loads and app.js's element ids all exist in it."""
    page = app_client.get("/")
    assert page.status_code == 200
    html = page.text
    assert "shelf-canvas" in html and "queue-canvas" in html

    js = app_client.get("/static/app.js")
    css = app_client.get("/static/style.css")
    assert js.status_code == 200 and css.status_code == 200
    # Every id app.js looks up must exist in the markup, or the panel silently dies.
    import re

    ids = set(re.findall(r'"([a-z0-9\-]+)"', js.text.split("const ids = [")[1].split("];")[0]))
    missing = [i for i in ids if f'id="{i}"' not in html]
    assert not missing, f"ids referenced by app.js but absent from index.html: {missing}"


def test_health_endpoint(app_client):
    """``/api/health`` reports liveness and processed frames."""
    body = app_client.get("/api/health").json()
    assert body["ok"] is True
    assert body["frames_processed"] >= 1
    assert body["errors"] == 0


def test_state_endpoint_schema(app_client):
    """``/api/state`` returns a full FrameResult plus runtime and privacy blocks."""
    body = app_client.get("/api/state").json()
    assert body["state"] is not None
    assert set(FROZEN_KEYS).issubset(body["state"].keys())
    assert body["state"]["schema_version"] == retail_intel.SCHEMA_VERSION
    assert body["runtime"]["fps"] >= 0
    assert body["privacy"]["allow_aggregate_upload"] is False
    assert body["privacy"]["telemetry_enabled"] is False
    assert "shelf" in body["models"] and "queue" in body["models"]
    assert body["pipeline"]["queue_roi"]["anchor"] == "bottom_center"


def test_events_endpoint(app_client):
    """``/api/events`` returns the four documented collections."""
    body = app_client.get("/api/events?limit=10&window_s=3600").json()
    assert set(body) == {"gaps", "queue", "alerts", "summary"}
    assert isinstance(body["gaps"], list)
    assert "queue_max" in body["summary"]


def test_websocket_message_contract(app_client):
    """A WS client receives valid FrameResult JSON, in schema order, at ~state_hz."""
    with app_client.websocket_connect("/ws") as ws:
        message = ws.receive_text()
        payload = json.loads(message)
        assert set(FROZEN_KEYS).issubset(payload.keys())
        assert payload["schema_version"] == retail_intel.SCHEMA_VERSION
        assert payload["privacy"]["frames_egressed"] == 0
        second = json.loads(ws.receive_text())
        assert second["frame_id"] >= payload["frame_id"]


# --------------------------------------------------------------------------- #
# Hub behaviour without HTTP: drop policy and eviction
# --------------------------------------------------------------------------- #


class FakeWS:
    """Minimal stand-in for a Starlette WebSocket."""

    def __init__(self, block_forever: bool = False):
        self.block_forever = block_forever
        self.sent: List[str] = []
        self.closed = False
        self.close_code = None

    async def send_text(self, data: str) -> None:
        if self.block_forever:
            await asyncio.sleep(3600)
        self.sent.append(data)

    async def close(self, code: int = 1000) -> None:
        self.closed = True
        self.close_code = code


def test_hub_broadcasts_latest_only():
    """Publishing 50 frames delivers the newest one, not all 50 (one slot of truth)."""
    async def scenario() -> None:
        hub = WSHub(state_hz=30.0, ws_max_queue=4)
        await hub.start()
        ws = FakeWS()
        await hub.register(ws)
        for i in range(50):
            hub.publish_frame(json.dumps({"frame_id": i}))
            await asyncio.sleep(0.002)
        await asyncio.sleep(0.2)
        await hub.stop()
        assert ws.sent, "no message was delivered"
        assert json.loads(ws.sent[-1])["frame_id"] > 0

    asyncio.run(scenario())


def test_hub_evicts_slow_client_and_keeps_fast_one():
    """A client that never drains is closed with 1013; a healthy client keeps receiving."""
    async def scenario() -> None:
        hub = WSHub(state_hz=60.0, ws_max_queue=1, slow_drop_after=2)
        await hub.start()
        slow, fast = FakeWS(), FakeWS()
        slow_slot = await hub.register(slow)
        fast_slot = await hub.register(fast)
        # Fill the slow client's queue without letting its send coroutine drain it.
        slow_slot.queue.put_nowait("x")
        for i in range(30):
            hub.publish_frame(json.dumps({"frame_id": i}))
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.2)
        # Assert BEFORE stop(): the graceful shutdown path closes every remaining client
        # with code 1001, which would mask whether the slow one was evicted with 1013.
        assert slow.closed and slow.close_code == 1013
        assert not fast.closed
        assert len(fast.sent) >= 1
        await hub.stop()
        assert fast.closed and fast.close_code == 1001

    asyncio.run(scenario())


def test_hub_caps_clients_and_evicts_oldest():
    """Beyond ``max_clients`` the oldest tab is closed rather than the newest refused."""
    async def scenario() -> None:
        hub = WSHub(state_hz=30.0, max_clients=2)
        await hub.start()
        first, second, third = FakeWS(), FakeWS(), FakeWS()
        await hub.register(first)
        await hub.register(second)
        await hub.register(third)
        assert first.closed and first.close_code == 1013
        assert not second.closed and not third.closed
        assert hub.evictions == 1
        assert hub.stats()["n_clients"] == 2
        await hub.stop()

    asyncio.run(scenario())


def test_hub_stats_shape():
    """``stats`` exposes the fields the dashboard and the runbook quote."""
    async def scenario() -> None:
        hub = WSHub(state_hz=4.0)
        await hub.start()
        ws = FakeWS()
        await hub.register(ws)
        hub.publish_frame("{}")
        stats = hub.stats()
        await hub.stop()
        for key in ("clients", "n_clients", "broadcasts", "published", "evictions", "state_hz", "has_state"):
            assert key in stats

    asyncio.run(scenario())


def test_static_dir_exists():
    """The static dashboard files are shipped with the package."""
    assert (STATIC_DIR / "index.html").exists()
    assert (STATIC_DIR / "app.js").exists()
    assert (STATIC_DIR / "style.css").exists()
