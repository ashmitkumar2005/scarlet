"""WebSocket broadcast hub with an explicit slow-client policy.

Purpose
    Fan one ``FrameResult`` out to N browsers without letting one slow tab stall the
    pipeline. The pipeline runs in a plain thread; the WebSocket server runs on an
    asyncio loop; this hub is the only bridge between them.

Inputs
    ``publish_frame(json_str)`` from the infer thread (any frequency), client
    connect/disconnect from FastAPI.

Outputs
    JSON text frames to each subscriber at ``server.state_hz``; per-client drop counts.

Callers
    ``server.app`` (startup/teardown and the ``/ws`` endpoint), ``tests/test_api.py``.

Verification
    ``tests/test_api.py`` opens two concurrent WebSocket clients, checks the first
    message matches the FrameResult schema, and simulates a stalled client (never
    reading) to assert it is unsubscribed after ``slow_client_drop_after`` dropped
    broadcasts while the healthy client keeps receiving.

Policy
    * **One slot of truth.** ``publish_frame`` overwrites a single "latest" slot rather
      than queueing every frame. If inference runs at 30 FPS and the dashboard needs
      4, the dashboard must skip frames — the newest state is the only one worth
      sending.
    * **Per-client bounded queue.** Each client gets ``ws_max_queue`` slots; a full
      queue drops the *new* message for that client (it is already behind, so the next
      broadcast will carry fresher state anyway).
    * **Eviction.** ``slow_client_drop_after`` consecutive drops closes the socket with
      code 1013 (try again later). A tab that has been paused for minutes cannot hold a
      slot in a browser bookmarked on a wall display.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from ..logging_setup import get_logger

log = get_logger("server.ws")

__all__ = ["WSHub", "ClientSlot"]


@dataclass(eq=False)
class ClientSlot:
    """One connected browser.

    ``eq=False`` keeps the default identity hash: slots live in a ``set`` and two
    connections that happen to hold equal-looking fields must stay distinct clients.
    """

    client_id: int
    websocket: Any
    queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=8))
    dropped: int = 0
    consecutive_drops: int = 0
    sent: int = 0
    connected_at: float = field(default_factory=time.time)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "client_id": self.client_id,
            "queued": self.queue.qsize(),
            "sent": self.sent,
            "dropped": self.dropped,
            "connected_s": round(time.time() - self.connected_at, 1),
        }


class WSHub:
    """Single-producer, multi-consumer fan-out for FrameResult payloads."""

    def __init__(self, state_hz: float = 4.0, ws_max_queue: int = 8, slow_drop_after: int = 3,
                 max_clients: int = 8):
        self.state_hz = max(0.5, float(state_hz))
        self.ws_max_queue = int(ws_max_queue)
        self.slow_drop_after = int(slow_drop_after)
        self.max_clients = int(max_clients)
        self._latest: Optional[str] = None
        self._latest_ts: float = 0.0
        self._slots: Set[ClientSlot] = set()
        self._next_id = 1
        self._task: Optional[asyncio.Task] = None
        self._running = False
        self.broadcasts = 0
        self.evictions = 0
        self.published = 0

    # -- pipeline side (any thread) ----------------------------------------- #
    def publish_frame(self, payload: str) -> None:
        """Store the newest payload. Thread-safe by assignment (GIL-atomic reference swap)."""
        self._latest = payload
        self._latest_ts = time.time()
        self.published += 1

    # -- asyncio side -------------------------------------------------------- #
    async def start(self) -> None:
        """Start the broadcast loop (idempotent)."""
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._broadcast_loop(), name="ws-broadcast")

    async def stop(self) -> None:
        """Stop the loop and close every client."""
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._task = None
        for slot in list(self._slots):
            try:
                await slot.websocket.close(code=1001)
            except Exception:  # noqa: BLE001
                pass
        self._slots.clear()

    async def register(self, websocket: Any) -> ClientSlot:
        """Accept a client (caller must have called ``websocket.accept()``)."""
        if len(self._slots) >= self.max_clients:
            # Oldest client out: an operator's laptop beats a forgotten tab. The
            # tie-break on client_id matters — three tabs opened in the same microsecond
            # would otherwise be ordered by set iteration order, which is arbitrary.
            oldest = min(self._slots, key=lambda s: (s.connected_at, s.client_id))
            await self._evict(oldest, reason="max_clients")
        slot = ClientSlot(client_id=self._next_id, websocket=websocket,
                          queue=asyncio.Queue(maxsize=self.ws_max_queue))
        self._next_id += 1
        self._slots.add(slot)
        log.info("ws client connected", extra={"stage": "ws", "client_id": slot.client_id,
                                               "clients": len(self._slots)})
        # Send the current state immediately so a fresh tab is never blank.
        if self._latest is not None:
            await self._send(slot, self._latest)
        return slot

    async def unregister(self, slot: ClientSlot) -> None:
        self._slots.discard(slot)
        log.info("ws client disconnected", extra={"stage": "ws", "client_id": slot.client_id,
                                                  "sent": slot.sent, "dropped": slot.dropped})

    async def _send(self, slot: ClientSlot, payload: str) -> bool:
        try:
            await slot.websocket.send_text(payload)
            slot.sent += 1
            slot.consecutive_drops = 0
            return True
        except Exception as exc:  # noqa: BLE001 - client went away mid-send
            log.debug("ws send failed", extra={"stage": "ws", "client_id": slot.client_id, "err": str(exc)})
            return False

    async def _evict(self, slot: ClientSlot, reason: str) -> None:
        self.evictions += 1
        self._slots.discard(slot)
        log.warning("ws client evicted", extra={"stage": "ws", "client_id": slot.client_id, "reason": reason})
        try:
            await slot.websocket.close(code=1013)
        except Exception:  # noqa: BLE001
            pass

    async def _broadcast_loop(self) -> None:
        """Push the latest payload at ``state_hz``; drop frames for clients that stall."""
        period = 1.0 / self.state_hz
        last_sent_ts = 0.0
        while self._running:
            await asyncio.sleep(period)
            payload = self._latest
            if payload is None or self._latest_ts <= last_sent_ts:
                continue
            last_sent_ts = self._latest_ts
            self.broadcasts += 1
            for slot in list(self._slots):
                if slot.queue.full():
                    slot.dropped += 1
                    slot.consecutive_drops += 1
                    if slot.consecutive_drops >= self.slow_drop_after:
                        await self._evict(slot, reason="slow_client")
                    continue
                slot.queue.put_nowait(payload)
                # Drain the slot's own queue in order; sending from the broadcast loop
                # keeps a single writer per socket (Starlette forbids concurrent sends).
                while not slot.queue.empty():
                    item = slot.queue.get_nowait()
                    ok = await self._send(slot, item)
                    if not ok:
                        await self._evict(slot, reason="send_failed")
                        break

    # -- introspection ------------------------------------------------------- #
    def stats(self) -> Dict[str, Any]:
        return {
            "clients": [s.as_dict() for s in sorted(self._slots, key=lambda s: s.client_id)],
            "n_clients": len(self._slots),
            "broadcasts": int(self.broadcasts),
            "published": int(self.published),
            "evictions": int(self.evictions),
            "state_hz": self.state_hz,
            "has_state": self._latest is not None,
        }