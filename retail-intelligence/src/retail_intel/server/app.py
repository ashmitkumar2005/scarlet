"""FastAPI application: four endpoints, one WebSocket, no outbound network at all.

Purpose
    Serve the store dashboard and the live frame results from the same process that runs
    inference, on loopback only. This module is the outermost boundary of the privacy
    guarantee: it accepts HTTP, emits JSON, and contains no HTTP *client* of any kind
    (asserted twice — by a static import scan and by a socket ban during the pipeline
    test).

Inputs
    ``Config``; optional ``source`` (override ``video.source``) and ``max_frames``.

Outputs
    ``/`` dashboard (static), ``/api/state``, ``/api/events``, ``/api/health``,
    ``/ws`` (FrameResult stream), ``/static/*``.

Callers
    ``retail_intel.cli serve``, ``uvicorn retail_intel.server.app:app``,
    ``scripts/run_e2e_demo.sh``, ``tests/test_api.py``.

Verification
    ``tests/test_api.py`` exercises every endpoint with FastAPI's TestClient, opens two
    WebSocket clients and validates each message against the frozen FrameResult schema,
    ``tests/test_privacy_no_egress.py`` asserts the static-import rule.

Endpoints
    GET  /                 -> dashboard html (no frames, geometry only)
    GET  /api/state        -> last FrameResult + runtime stats + model inventory
    GET  /api/events       -> recent gaps, queue history, alerts, summary
    GET  /api/health       -> liveness + counters
    WS   /ws               -> FrameResult JSON at server.state_hz
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
import cv2  # local-only preview encoding; never imported on the training path
from typing import Any, Dict, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from ..config import Config, load_config
from ..logging_setup import get_logger
from ..models import registry
from ..pipeline.pipeline import FramePipeline
from ..pipeline.scheduler import PipelineScheduler
from ..storage.db import Database
from ..storage.events import EventStore, StoreConfig
from .ws_hub import WSHub

log = get_logger("server.app")

__all__ = ["create_app", "app"]

STATIC_DIR = Path(__file__).resolve().parent / "static"


class AppContext:
    """Everything the routes need, created in the lifespan and stored on ``app.state``."""

    def __init__(self, cfg: Config, source: Optional[str] = None, max_frames: Optional[int] = None,
                 auto_start: bool = True, pipeline: Optional[FramePipeline] = None):
        self.cfg = cfg
        self.source = source
        self.max_frames = max_frames
        self.auto_start = auto_start
        self.started_at = time.time()
        self.hub: Optional[WSHub] = None
        self.pipeline: Optional[FramePipeline] = None
        self.scheduler: Optional[PipelineScheduler] = None
        self.store: Optional[EventStore] = None
        self.db: Optional[Database] = None
        self._alert_times: Dict[str, float] = {}
        # An injected pipeline lets the tests exercise the real HTTP/WebSocket surface
        # with stub detectors, so the API contract is tested without a trained model.
        self.injected_pipeline = pipeline

    # -- lifecycle ---------------------------------------------------------- #
    async def start(self) -> None:
        self.hub = WSHub(
            state_hz=self.cfg.server.state_hz,
            ws_max_queue=self.cfg.server.ws_max_queue,
            slow_drop_after=self.cfg.server.slow_client_drop_after,
            max_clients=self.cfg.server.max_clients,
        )
        await self.hub.start()
        self.pipeline = self.injected_pipeline or FramePipeline(self.cfg)
        self.db = Database(self.cfg.path(self.cfg.storage.db_path))
        self.store = EventStore(
            self.db,
            StoreConfig(
                db_path=self.cfg.storage.db_path,
                retention_days=self.cfg.storage.retention_days,
                queue_sample_every_s=self.cfg.storage.queue_sample_every_s,
            ),
        )
        self.scheduler = PipelineScheduler(
            self.cfg,
            self.pipeline,
            on_result=self.on_result,
            source=self.source,
            max_frames=self.max_frames,
        )
        if self.auto_start:
            # The scheduler owns its own threads; starting it from the event loop thread
            # would block the loop while the first detectors warm up.
            threading.Thread(target=self.scheduler.start, name="scheduler-start", daemon=True).start()
        log.info("app context ready", extra={"stage": "server", "source": self.source or self.cfg.video.source})

    async def stop(self) -> None:
        if self.scheduler is not None:
            self.scheduler.stop()
        if self.hub is not None:
            await self.hub.stop()
        if self.pipeline is not None:
            self.pipeline.close()
        if self.db is not None:
            self.db.close()
        log.info("app context stopped", extra={"stage": "server"})

    # -- per-frame hook ----------------------------------------------------- #
    def on_result(self, result) -> None:
        """Persist, alert, and publish. Runs on the infer thread."""
        if self.store is not None:
            try:
                self.store.record_frame(result)
            except Exception:  # noqa: BLE001 - storage must never kill inference
                log.exception("storage write failed", extra={"stage": "storage", "frame_id": result.frame_id})
            self._maybe_alert(result)
        if self.hub is not None:
            self.hub.publish_frame(result.to_json())

    def _maybe_alert(self, result) -> None:
        """Rate-limited operator alerts from the live stream (one per kind per minute)."""
        now = time.time()

        def fire(kind: str, severity: str, message: str, payload: Dict[str, Any]) -> None:
            if now - self._alert_times.get(kind, 0.0) < 60.0:
                return
            self._alert_times[kind] = now
            assert self.store is not None
            self.store.add_alert(kind, severity, message, payload, ts=now)

        if result.shelf.gap_count >= 3:
            fire("shelf_gaps", "warn", f"{result.shelf.gap_count} shelf gaps on screen",
                 {"gap_count": result.shelf.gap_count})
        if result.queue.count >= 6:
            fire("queue_long", "warn", f"queue length {result.queue.count}, est. wait {result.queue.wait_min:.1f} min",
                 {"count": result.queue.count, "wait_min": result.queue.wait_min})


def create_app(
    cfg: Config,
    source: Optional[str] = None,
    max_frames: Optional[int] = None,
    auto_start: bool = True,
    pipeline: Optional[FramePipeline] = None,
) -> FastAPI:
    """Build the FastAPI app around a config (used by the CLI and by the tests).

    ``pipeline`` injects a ready-made :class:`FramePipeline`; the tests pass one built on
    stub detectors so the HTTP and WebSocket contracts are verified without depending on
    trained checkpoints.
    """
    ctx = AppContext(cfg, source=source, max_frames=max_frames, auto_start=auto_start, pipeline=pipeline)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await ctx.start()
        try:
            yield
        finally:
            await ctx.stop()

    app = FastAPI(title="G25 Retail Intelligence", version="0.1.0", lifespan=lifespan)
    app.state.ctx = ctx

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    # -- routes ------------------------------------------------------------- #
    @app.get("/")
    async def index() -> FileResponse:
        """The dashboard. It draws geometry from JSON; no image ever reaches the browser."""
        return FileResponse(str(STATIC_DIR / "index.html"))

    @app.get("/api/health")
    async def health() -> Dict[str, Any]:
        """Liveness plus the counters a supervisor needs."""
        snap = ctx.scheduler.snapshot() if ctx.scheduler else {}
        return {
            "ok": True,
            "uptime_s": round(time.time() - ctx.started_at, 1),
            "frames_processed": snap.get("frames_processed", 0),
            "errors": snap.get("errors", 0),
            "clients": ctx.hub.stats()["n_clients"] if ctx.hub else 0,
        }

    @app.get("/api/state")
    async def state() -> JSONResponse:
        """Last FrameResult plus runtime stats, model inventory and the privacy flags."""
        last = ctx.scheduler.last_result if ctx.scheduler else None
        payload = {
            "state": last.to_dict() if last is not None else None,
            "runtime": ctx.scheduler.snapshot() if ctx.scheduler else {},
            "models": registry.manifest(ctx.cfg),
            "pipeline": ctx.pipeline.info() if ctx.pipeline else {},
            "privacy": ctx.cfg.privacy.__dict__,
            "storage": ctx.store.stats() if ctx.store else {},
            "ws": ctx.hub.stats() if ctx.hub else {},
            "uptime_s": round(time.time() - ctx.started_at, 1),
        }
        return JSONResponse(payload)

    @app.get("/api/preview.jpg")
    async def preview() -> Response:
        """Latest frame as JPEG, loopback only, gated by privacy.allow_local_preview.

        Off by default: while it is off the endpoint returns 404 and no pixel ever
        reaches the browser, so the geometry-only guarantee holds. When on, the frame
        is encoded in-process and served to the operator's own screen — it is never
        transmitted off the device.
        """
        if not ctx.cfg.privacy.allow_local_preview:
            return Response(status_code=404)
        frame = ctx.pipeline.last_frame() if ctx.pipeline is not None else None
        if frame is None:
            return Response(status_code=404)
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if not ok:
            return Response(status_code=500)
        return Response(content=buf.tobytes(), media_type="image/jpeg",
                       headers={"Cache-Control": "no-store, no-cache, must-revalidate"})

    @app.get("/api/events")
    async def events(limit: int = 100, window_s: float = 3600.0) -> JSONResponse:
        """Recent gaps, queue history and alerts from the local SQLite store."""
        if ctx.store is None:
            return JSONResponse({"gaps": [], "queue": [], "alerts": [], "summary": {}})
        since = time.time() - float(window_s)
        payload = {
            "gaps": ctx.store.recent_gaps(since=since, limit=limit),
            "queue": ctx.store.queue_history(since=since, limit=max(limit, 200)),
            "alerts": ctx.store.recent_alerts(limit=limit),
            "summary": ctx.store.summary(window_s=window_s),
        }
        return JSONResponse(payload)

    @app.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket) -> None:
        """Stream FrameResult JSON. One message per ``state_hz`` tick."""
        await websocket.accept()
        assert ctx.hub is not None
        slot = await ctx.hub.register(websocket)
        try:
            while True:
                # We never expect client messages; awaiting a receive is how we learn
                # that a tab closed (the alternative is a poll timeout, which would
                # keep a dead socket alive for up to state_hz seconds).
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        except Exception:  # noqa: BLE001 - client vanished
            pass
        finally:
            await ctx.hub.unregister(slot)

    return app


def _default_app() -> FastAPI:
    """Module-level app for ``uvicorn retail_intel.server.app:app``."""
    cfg = load_config("configs/device_dev.yaml")
    return create_app(cfg)


app = _default_app()