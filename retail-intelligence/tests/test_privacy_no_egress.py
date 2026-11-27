"""Privacy test: no frame, crop, embedding or hash may ever leave the device.

Purpose
    Turn the project's central claim into an executable check, in two independent ways:

    1. **Dynamic**: run the full pipeline for >=50 frames with every non-loopback socket
       connect/send monkeypatched to raise, and assert the run completes, produces valid
       FrameResults, and that the interceptors were never triggered.
    2. **Static**: parse every module under ``src/retail_intel/pipeline/`` and
       ``src/retail_intel/server/`` and assert none of them imports an HTTP client, a
       cloud SDK, or a training-only dependency. The serving path cannot phone home
       because it cannot even name the library that would do it.

Inputs
    Stub detectors (so the test needs no checkpoints) and a short clip.

Outputs
    Assertions only.

Callers
    ``make test``, ``make test-privacy``.

Verification
    This is the verification for docs/PRIVACY.md: the document quotes these two checks
    and the numbers they produced.
"""

from __future__ import annotations

import ast
import socket
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

from retail_intel.config import Config
from retail_intel.pipeline.pipeline import FramePipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src" / "retail_intel"

# Anything that can speak to a network, plus the training-only stacks that must never
# appear on the inference path. Names are matched against import roots.
BANNED_IMPORTS = {
    "requests",
    "httpx",
    "urllib",
    "urllib2",
    "urllib3",
    "http",
    "aiohttp",
    "websockets",
    "socket",
    "ftplib",
    "smtplib",
    "telnetlib",
    "xmlrpc",
    "boto3",
    "botocore",
    "google",
    "azure",
    "openai",
    "anthropic",
    "huggingface_hub",
    "gradio",
    "wandb",
    "mlflow",
    "torch",
    "torchvision",
    "pyarrow",
}

# Modules scanned by the static check: the inference + serving path.
SCANNED_PACKAGES = ("pipeline", "server")


def _iter_modules(root: Path) -> List[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _import_roots(path: Path) -> List[Tuple[str, int]]:
    """Every imported module root in a file, with its line number."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: List[Tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((alias.name.split(".")[0], node.lineno))
        elif isinstance(node, ast.ImportFrom):
            if node.level:                      # relative import inside the package
                continue
            if node.module:
                found.append((node.module.split(".")[0], node.lineno))
    return found


# --------------------------------------------------------------------------- #
# 1. Static check
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("package", SCANNED_PACKAGES)
def test_static_no_network_imports(package: str):
    """No module in the inference or serving path imports a client, SDK or torch."""
    offenders: List[str] = []
    files = _iter_modules(SRC / package)
    assert files, f"no modules found under {SRC / package}"
    for path in files:
        for root, lineno in _import_roots(path):
            if root in BANNED_IMPORTS:
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{lineno} imports {root!r}")
    assert not offenders, "network or training-only imports on the serving path:\n" + "\n".join(offenders)


def test_static_scanned_files_are_the_expected_ones():
    """Guard the guard: the static check must actually be looking at the real modules."""
    names = {p.name for p in _iter_modules(SRC / "pipeline")} | {p.name for p in _iter_modules(SRC / "server")}
    for expected in ("pipeline.py", "scheduler.py", "frame_result.py", "metrics_runtime.py",
                     "app.py", "ws_hub.py"):
        assert expected in names, f"{expected} missing from the scanned set"


# --------------------------------------------------------------------------- #
# 2. Dynamic check
# --------------------------------------------------------------------------- #


class SocketBan:
    """Patch every outbound socket entry point; record and reject non-loopback use.

    Loopback is allowed because the dashboard is served on 127.0.0.1 — that is the same
    machine, and blocking it would make the test assert something the product does not
    claim. Anything else raises.
    """

    def __init__(self) -> None:
        self.attempts: List[str] = []
        self._orig = {}

    @staticmethod
    def _is_loopback(address) -> bool:
        if isinstance(address, tuple) and address:
            host = str(address[0])
            return host in ("127.0.0.1", "::1", "localhost", "0.0.0.0", "")
        return True  # unix sockets / non-INET families are local by construction

    def __enter__(self) -> "SocketBan":
        self._orig["connect"] = socket.socket.connect
        self._orig["connect_ex"] = socket.socket.connect_ex
        self._orig["sendto"] = socket.socket.sendto
        self._orig["create_connection"] = socket.create_connection
        ban = self

        def connect(self, address):  # noqa: ANN001
            if not ban._is_loopback(address):
                ban.attempts.append(f"connect({address!r})")
                raise AssertionError(f"non-loopback connect attempt: {address!r}")
            return ban._orig["connect"](self, address)

        def connect_ex(self, address):  # noqa: ANN001
            if not ban._is_loopback(address):
                ban.attempts.append(f"connect_ex({address!r})")
                raise AssertionError(f"non-loopback connect_ex attempt: {address!r}")
            return ban._orig["connect_ex"](self, address)

        def sendto(self, data, *args):  # noqa: ANN001
            address = args[-1] if args else None
            if not ban._is_loopback(address):
                ban.attempts.append(f"sendto({address!r})")
                raise AssertionError(f"non-loopback sendto attempt: {address!r}")
            return ban._orig["sendto"](self, data, *args)

        def create_connection(address, *args, **kwargs):  # noqa: ANN001
            if not ban._is_loopback(address):
                ban.attempts.append(f"create_connection({address!r})")
                raise AssertionError(f"non-loopback create_connection attempt: {address!r}")
            return ban._orig["create_connection"](address, *args, **kwargs)

        socket.socket.connect = connect          # type: ignore[assignment]
        socket.socket.connect_ex = connect_ex    # type: ignore[assignment]
        socket.socket.sendto = sendto            # type: ignore[assignment]
        socket.create_connection = create_connection  # type: ignore[assignment]
        return self

    def __exit__(self, *exc) -> None:
        socket.socket.connect = self._orig["connect"]            # type: ignore[assignment]
        socket.socket.connect_ex = self._orig["connect_ex"]      # type: ignore[assignment]
        socket.socket.sendto = self._orig["sendto"]              # type: ignore[assignment]
        socket.create_connection = self._orig["create_connection"]  # type: ignore[assignment]


def test_pipeline_runs_50_frames_with_every_socket_banned(cfg: Config, stub_shelf_detector, stub_queue_detector,
                                                          shelf_frame):
    """>=50 frames under a socket ban: completes, valid results, zero attempts."""
    pipeline = FramePipeline(cfg, shelf_detector=stub_shelf_detector, queue_detector=stub_queue_detector)
    results = []
    with SocketBan() as ban:
        try:
            for i in range(55):
                results.append(pipeline.process(shelf_frame, frame_id=i, ts=float(i), source="privacy-test"))
        finally:
            pipeline.close()

    assert len(results) == 55
    assert all(r.is_valid() for r in results)
    assert ban.attempts == [], f"egress attempts: {ban.attempts}"
    assert all(r.privacy["frames_egressed"] == 0 for r in results)


def test_scheduler_runs_under_socket_ban(cfg: Config, stub_shelf_detector, stub_queue_detector, any_clip):
    """The threaded path (capture + infer + emit) is also egress-free."""
    from retail_intel.pipeline.scheduler import PipelineScheduler

    pipeline = FramePipeline(cfg, shelf_detector=stub_shelf_detector, queue_detector=stub_queue_detector)
    seen = []
    with SocketBan() as ban:
        scheduler = PipelineScheduler(cfg, pipeline, on_result=seen.append, source=str(any_clip))
        try:
            scheduler.run_blocking(max_frames=52)
        finally:
            pipeline.close()
    assert len(seen) == 52
    assert ban.attempts == []


def test_frame_result_contains_no_pixel_data(cfg: Config, stub_shelf_detector, stub_queue_detector, shelf_frame):
    """Structural proof: every leaf in the payload is a small number or a short string."""
    import json

    pipeline = FramePipeline(cfg, shelf_detector=stub_shelf_detector, queue_detector=stub_queue_detector)
    try:
        payload = json.loads(pipeline.process(shelf_frame, frame_id=0, ts=0.0).to_json())
    finally:
        pipeline.close()

    def leaves(obj):
        if isinstance(obj, dict):
            for v in obj.values():
                yield from leaves(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                yield from leaves(v)
        else:
            yield obj

    for value in leaves(payload):
        if isinstance(value, str):
            assert len(value) < 200, f"suspiciously long string in payload: {value[:60]!r}"
        else:
            assert isinstance(value, (int, float, bool)) or value is None
    # A raw frame would be a base64 blob of ~100 KB; the whole payload is a few KB.
    assert len(json.dumps(payload)) < 20_000


def test_privacy_flags_default_off(cfg: Config):
    """The only upload path that exists is disabled in the shipped config."""
    assert cfg.privacy.allow_aggregate_upload is False
    assert cfg.privacy.telemetry_enabled is False
    assert cfg.privacy.upload_endpoint == ""
