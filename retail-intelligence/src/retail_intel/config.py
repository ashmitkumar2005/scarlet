"""Configuration loading, validation and env overrides for retail-intelligence.

Purpose
    Turn YAML (plus optional ``extends``) into frozen, validated dataclasses that
    every other module consumes. One place decides what a legal config is, so the
    CLI, the scripts, the server and the tests all agree.

Inputs
    Path to a YAML file (``configs/default.yaml`` or a ``device_*.yaml`` that
    ``extends`` it). Environment variables named
    ``RETAIL_INTEL__<SECTION>__<FIELD>`` override any leaf value.

Outputs
    :class:`Config` — a frozen dataclass tree (Paths, Video, Model, Infer, Shelf,
    Queue, Forecast, Privacy, Storage, Server, Logging, Project).

Callers
    ``retail_intel.cli``, ``scripts/*.py``, ``tests/*.py``, ``server/app.py``.

Verification
    ``tests/test_config.py`` checks the extends-merge, the env override, the
    placeholder denial for the private-by-default egress flags, and that an
    unknown key raises :class:`ConfigError` instead of being silently ignored.
"""

from __future__ import annotations

import copy
import dataclasses
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

__all__ = [
    "Config",
    "ConfigError",
    "load_config",
    "dump_config",
    "to_dict",
]

ENV_PREFIX = "RETAIL_INTEL__"
_ENV_RE = re.compile(r"^" + ENV_PREFIX + r"([A-Za-z0-9_]+)__(.+)$")


class ConfigError(ValueError):
    """Raised when a config file is missing keys, malformed, or has extras."""


# --------------------------------------------------------------------------- #
# Section dataclasses. Every field carries a default so that a device overlay
# only needs to state what it changes, and the merge can stay shallow-per-section.
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ProjectCfg:
    name: str = "retail-intelligence"
    group: str = "G25"
    schema_version: int = 1
    seed: int = 1337
    device_profile: str = "dev"


@dataclass(frozen=True)
class PathsCfg:
    data_dir: str = "data"
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    samples_dir: str = "data/samples"
    artifacts_dir: str = "artifacts"
    results_dir: str = "results"
    figures_dir: str = "results/figures"


@dataclass(frozen=True)
class LoggingCfg:
    level: str = "INFO"
    json: bool = False
    log_file: str = "results/retail_intel.log"


@dataclass(frozen=True)
class VideoCfg:
    source: str = "data/samples/shelf_queue_sample.mp4"
    width: int = 640
    height: int = 640
    fps_cap: int = 30
    ring_size: int = 8
    loop: bool = True
    queue_roi: List[List[float]] = field(
        default_factory=lambda: [[0.05, 0.45], [0.60, 0.45], [0.60, 0.98], [0.05, 0.98]]
    )
    shelf_roi: List[List[float]] = field(
        default_factory=lambda: [[0.30, 0.02], [0.99, 0.02], [0.99, 0.62], [0.30, 0.62]]
    )


@dataclass(frozen=True)
class ModelTaskCfg:
    """Spec of one trained detector (shelf product / queue person / cloud baseline).

    ``family`` selects the ONNX output contract:

    * ``tinydet`` — three raw pyramid heads (``head8/16/32``) decoded by
      ``models.postprocess`` (what both models this project trains on use);
    * ``ssd`` — torchvision's SSDLite contract: ``boxes``, ``scores``, ``labels`` already
      post-NMS in network space (used by the COCO-pretrained person detector, whose own
      anchor/decode/NMS tail is not something we want to re-implement or quantise).
    """

    name: str = ""
    arch: str = "tinydet"
    family: str = "tinydet"
    width_mult: float = 0.5
    classes: List[str] = field(default_factory=lambda: ["object"])
    ckpt: str = ""
    onnx_fp32: str = ""
    onnx_int8: str = ""
    output_names: List[str] = field(default_factory=lambda: ["dets"])
    input_size: Optional[int] = None  # None -> infer.input_size
    # Per-task threshold override. The person detector needs a lower gate than the product
    # detector: a COCO-pretrained SSD sees MOT17 pedestrians (small at 320 px) with modest
    # confidence, and the tracker's min_hits + the median smoother remove the extra noise.
    score_thresh: Optional[float] = None


@dataclass(frozen=True)
class ModelCfg:
    shelf: ModelTaskCfg = field(default_factory=ModelTaskCfg)
    queue: ModelTaskCfg = field(default_factory=ModelTaskCfg)
    cloud: ModelTaskCfg = field(default_factory=ModelTaskCfg)

    def task(self, name: str) -> ModelTaskCfg:
        """Return the spec for ``shelf`` / ``queue`` / ``cloud`` or raise."""
        if name not in ("shelf", "queue", "cloud"):
            raise ConfigError(f"unknown model task {name!r}; expected shelf|queue|cloud")
        return getattr(self, name)


@dataclass(frozen=True)
class InferCfg:
    input_size: int = 640
    precision: str = "fp32"
    num_threads: int = 0
    providers: List[str] = field(default_factory=lambda: ["CPUExecutionProvider"])
    score_thresh: float = 0.30
    iou_thresh: float = 0.50
    max_dets: int = 400
    warmup_iters: int = 5


@dataclass(frozen=True)
class ShelfCfg:
    row_band_frac: float = 0.55
    min_row_boxes: int = 3
    occupancy_pad_px: int = 2
    gap_min_width_frac: float = 0.75
    gap_max_width_frac: float = 6.0
    min_gap_height_frac: float = 0.25
    gap_nms_iou: float = 0.45
    max_gaps: int = 24
    holdout_frac: float = 0.12
    holdout_min_cluster_boxes: int = 1
    holdout_dilate_px: int = 3
    erase_pixels: bool = True
    gap_min_area_frac: float = 0.35
    train_size: int = 640
    epochs: int = 32
    batch_size: int = 8
    lr: float = 0.01
    weight_decay: float = 0.0005
    warmup_epochs: int = 2
    num_workers: int = 4
    max_train_images: int = 2400
    augment: bool = True


@dataclass(frozen=True)
class QueueCfg:
    smooth_window: int = 9
    min_hits: int = 3
    max_age: int = 15
    iou_match_thresh: float = 0.30
    track_high_thresh: float = 0.45
    track_low_thresh: float = 0.15
    anchor: str = "bottom_center"
    service_rate_per_min: float = 4.0
    arrival_window_s: int = 60
    min_lambda_samples: int = 5
    wait_cap_min: float = 45.0
    train_size: int = 640
    epochs: int = 30
    batch_size: int = 8
    lr: float = 0.01
    weight_decay: float = 0.0005
    warmup_epochs: int = 2
    num_workers: int = 4
    max_train_images: int = 3000
    augment: bool = True


@dataclass(frozen=True)
class ForecastCfg:
    enabled: bool = True
    horizon_min: int = 15
    step_s: int = 5
    lags: List[int] = field(default_factory=lambda: [1, 2, 3, 6, 12, 24])
    windows: List[int] = field(default_factory=lambda: [6, 12, 60])
    n_estimators: int = 300
    max_depth: int = 3
    learning_rate: float = 0.05
    ewma_alpha: float = 0.3
    pr_auc_threshold: float = 0.5


@dataclass(frozen=True)
class PrivacyCfg:
    allow_aggregate_upload: bool = False
    upload_endpoint: str = ""
    telemetry_enabled: bool = False
    allow_local_preview: bool = False


@dataclass(frozen=True)
class StorageCfg:
    db_path: str = "results/store.sqlite"
    retention_days: int = 7
    queue_sample_every_s: int = 2


@dataclass(frozen=True)
class ServerCfg:
    host: str = "127.0.0.1"
    port: int = 8000
    state_hz: int = 4
    ws_max_queue: int = 8
    slow_client_drop_after: int = 3
    max_clients: int = 8


@dataclass(frozen=True)
class Config:
    project: ProjectCfg = field(default_factory=ProjectCfg)
    paths: PathsCfg = field(default_factory=PathsCfg)
    logging: LoggingCfg = field(default_factory=LoggingCfg)
    video: VideoCfg = field(default_factory=VideoCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    infer: InferCfg = field(default_factory=InferCfg)
    shelf: ShelfCfg = field(default_factory=ShelfCfg)
    queue: QueueCfg = field(default_factory=QueueCfg)
    forecast: ForecastCfg = field(default_factory=ForecastCfg)
    privacy: PrivacyCfg = field(default_factory=PrivacyCfg)
    storage: StorageCfg = field(default_factory=StorageCfg)
    server: ServerCfg = field(default_factory=ServerCfg)
    source_path: str = ""

    # -- convenience paths -------------------------------------------------- #
    def path(self, *parts: str) -> Path:
        """Join parts under the repository root (the dir holding configs/)."""
        root = Path(self.source_path).resolve().parent.parent if self.source_path else Path.cwd()
        return root.joinpath(*parts)


_SECTION_TYPES: Dict[str, Any] = {
    "project": ProjectCfg,
    "paths": PathsCfg,
    "logging": LoggingCfg,
    "video": VideoCfg,
    "model": ModelCfg,
    "infer": InferCfg,
    "shelf": ShelfCfg,
    "queue": QueueCfg,
    "forecast": ForecastCfg,
    "privacy": PrivacyCfg,
    "storage": StorageCfg,
    "server": ServerCfg,
}


def _deep_merge(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``overlay`` into a copy of ``base``; overlay wins."""
    out = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_yaml(path: Path, _seen: Optional[set] = None) -> Dict[str, Any]:
    """Read ``path`` and resolve its optional single-parent ``extends`` chain."""
    seen = _seen if _seen is not None else set()
    real = path.resolve()
    if real in seen:
        raise ConfigError(f"circular `extends` chain at {path}")
    seen.add(real)
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    parent = raw.pop("extends", None)
    if parent:
        parent_path = (path.parent / parent).resolve()
        base = _read_yaml(parent_path, seen)
        return _deep_merge(base, raw)
    return raw


def _apply_env_overrides(raw: Dict[str, Any]) -> List[str]:
    """Apply ``RETAIL_INTEL__SECTION__FIELD`` (nested via further ``__``)."""
    applied: List[str] = []
    for key, value in sorted(os.environ.items()):
        m = _ENV_RE.match(key)
        if not m:
            continue
        section, rest = m.group(1), m.group(2)
        node = raw.setdefault(section.lower(), {})
        if not isinstance(node, dict):
            raise ConfigError(f"env {key}: section {section!r} is not a mapping in config")
        parts = [p.lower() for p in rest.split("__")]
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(value)
        applied.append(key)
    return applied


def _build_section(name: str, data: Any) -> Any:
    """Construct a section dataclass, rejecting unknown or missing keys."""
    if name == "model":
        if not isinstance(data, dict):
            raise ConfigError("section `model` must be a mapping")
        kwargs = {}
        for task in ("shelf", "queue", "cloud"):
            sub = data.get(task, {})
            if not isinstance(sub, dict):
                raise ConfigError(f"model.{task} must be a mapping")
            kwargs[task] = _build_dataclass(ModelTaskCfg, f"model.{task}", sub)
        extra = set(data) - {"shelf", "queue", "cloud"}
        if extra:
            raise ConfigError(f"unknown keys in `model`: {sorted(extra)}")
        return ModelCfg(**kwargs)
    cls = _SECTION_TYPES[name]
    if not isinstance(data, dict):
        raise ConfigError(f"section `{name}` must be a mapping")
    return _build_dataclass(cls, name, data)


def _build_dataclass(cls: Any, path: str, data: Dict[str, Any]) -> Any:
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ConfigError(f"unknown keys in `{path}`: {sorted(unknown)}")
    errors: List[str] = []
    kwargs: Dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        target = f.type
        try:
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if cls is VideoCfg and f.name in ("queue_roi", "shelf_roi"):
                    raise TypeError("roi must be a list of [x, y] pairs")
            kwargs[f.name] = value
        except Exception as exc:  # pragma: no cover - defensive
            errors.append(f"{path}.{f.name}: {exc}")
    if errors:
        raise ConfigError("; ".join(errors))
    return cls(**kwargs)


def _validate(cfg: Config) -> Config:
    """Semantic checks: things YAML cannot express but a wrong value would break."""
    cfg = _replace_cfg(cfg, _SECTION_TYPES)
    problems: List[str] = []

    if cfg.infer.precision not in ("fp32", "int8"):
        problems.append(f"infer.precision must be fp32|int8, got {cfg.infer.precision!r}")
    if cfg.infer.input_size % 32 != 0:
        problems.append(
            f"infer.input_size must be a multiple of 32 (3 stride levels), got {cfg.infer.input_size}"
        )
    if cfg.infer.num_threads < 0:
        problems.append("infer.num_threads must be >= 0 (0 = auto)")
    for name, roi in (("video.queue_roi", cfg.video.queue_roi), ("video.shelf_roi", cfg.video.shelf_roi)):
        if len(roi) < 3:
            problems.append(f"{name} needs >= 3 vertices, got {len(roi)}")
        for pt in roi:
            if len(pt) != 2 or not all(0.0 <= float(c) <= 1.0 for c in pt):
                problems.append(f"{name} vertices must be normalised [x, y] in 0..1; bad point {pt}")
                break
    if not 0.0 < cfg.shelf.holdout_frac < 1.0:
        problems.append("shelf.holdout_frac must be in (0, 1)")
    if cfg.shelf.gap_min_width_frac <= 0:
        problems.append("shelf.gap_min_width_frac must be > 0")
    if cfg.queue.smooth_window < 1:
        problems.append("queue.smooth_window must be >= 1")
    if cfg.queue.smooth_window % 2 == 0:
        problems.append("queue.smooth_window must be odd so the median window is centred")
    if cfg.queue.service_rate_per_min <= 0:
        problems.append("queue.service_rate_per_min must be > 0 (Little's law divides by it)")
    # The private-by-default contract: an enabled egress flag must name an endpoint.
    if cfg.privacy.allow_aggregate_upload and not cfg.privacy.upload_endpoint:
        problems.append("privacy.allow_aggregate_upload=true requires privacy.upload_endpoint")
    if cfg.model.shelf.classes and len(cfg.model.shelf.classes) != 1:
        problems.append("model.shelf.classes must hold exactly one class (`product`)")
    for task in ("shelf", "queue"):
        tcfg: ModelTaskCfg = cfg.model.task(task)
        if len(tcfg.classes) != 1:
            problems.append(f"model.{task}.classes must hold exactly one class, got {tcfg.classes}")
        if tcfg.width_mult <= 0:
            problems.append(f"model.{task}.width_mult must be > 0")
    if problems:
        raise ConfigError("invalid configuration:\n  - " + "\n  - ".join(problems))
    return cfg


def _replace_cfg(cfg: Config, _types: Dict[str, Any]) -> Config:
    """Coerce numeric strings coming from env vars into ints/floats."""
    updates: Dict[str, Any] = {}
    for sec_name in _SECTION_TYPES:
        sec = getattr(cfg, sec_name)
        if sec_name == "model":
            continue
        changed = {}
        for f in dataclasses.fields(sec):
            val = getattr(sec, f.name)
            default = f.default
            if isinstance(default, bool) or not isinstance(val, (int, float)):
                continue
            # Compare against the *default's* type, not f.type: with
            # `from __future__ import annotations` every f.type is the string "int", so a
            # string check would silently disable the whole coercion path.
            if isinstance(default, int) and not isinstance(val, int):
                changed[f.name] = int(round(float(val)))
            elif isinstance(default, float) and not isinstance(val, float):
                changed[f.name] = float(val)
        if changed:
            updates[sec_name] = dataclasses.replace(sec, **changed)
    return dataclasses.replace(cfg, **updates) if updates else cfg


def load_config(path: str | os.PathLike[str], apply_env: bool = True) -> Config:
    """Load, merge, coerce and validate the configuration at ``path``."""
    p = Path(path)
    raw = _read_yaml(p)
    if apply_env:
        _apply_env_overrides(raw)
    unknown = set(raw) - set(_SECTION_TYPES)
    if unknown:
        raise ConfigError(f"unknown config sections: {sorted(unknown)}")
    kwargs = {name: _build_section(name, raw.get(name, {})) for name in _SECTION_TYPES}
    cfg = Config(**kwargs, source_path=str(p))
    cfg = _validate(cfg)
    # Materialise output directories so nothing downstream has to check-then-mkdir.
    root = p.resolve().parent.parent
    for rel in (
        cfg.paths.data_dir,
        cfg.paths.raw_dir,
        cfg.paths.processed_dir,
        cfg.paths.results_dir,
        cfg.paths.artifacts_dir,
    ):
        (root / rel).mkdir(parents=True, exist_ok=True)
    return cfg


def to_dict(cfg: Config) -> Dict[str, Any]:
    """Plain-dict view (for JSON endpoints, logs and the static FILES table)."""
    out = dataclasses.asdict(cfg)
    out.pop("source_path", None)
    return out


def dump_config(cfg: Config) -> str:
    """YAML dump used by ``retail-intel config`` and the run manifest."""
    return yaml.safe_dump(to_dict(cfg), sort_keys=True)
