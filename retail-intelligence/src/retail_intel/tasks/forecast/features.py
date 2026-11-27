"""Occupancy features for stock-out forecasting.

Purpose
    Turn a per-shelf-row occupancy series into the lag/rolling feature matrix a
    gradient-boosted model can learn from, and provide the EWMA baseline the model has to
    beat. Kept separate from the model so the feature construction is inspectable and
    unit-testable without any training.

Inputs
    A time series of :class:`Observation` (timestamp, row, occupancy fraction, gap width in
    products, count of detected products), either simulated (§`simulate_shelf_day`) or
    read from the live store history (``series_from_events``).

Outputs
    ``FeatureMatrix`` — ``X`` (n_samples, n_features) float64, ``y`` (n_samples,) float64
    (the occupancy ``horizon`` steps ahead), plus the feature names and the target mask.

Callers
    ``tasks.forecast.stockout.StockOutForecaster``, ``cli.py eval --task forecast``,
    ``tests/test_forecast.py``.

Verification
    ``tests/test_forecast.py``: (a) with a constant series every lag/rolling feature equals
    the constant and the one-step-ahead target is unchanged; (b) a linear ramp produces the
    hand-computed lag values; (c) the last ``horizon`` samples are dropped from the target
    (no leakage of the future); (d) ``simulate_shelf_day`` is deterministic under a seed and
    produces restock jumps and monotone depletion between them.

Honest scope note
    No public dataset provides per-SKU shelf occupancy over a store day, so the *evaluation*
    runs on a documented simulation whose mechanisms (depletion at a fixed per-minute rate,
    occasional restock, detector noise) are stated in the source. The feature and model code
    is the same code that consumes the live pipeline's own series via
    ``series_from_events``. This is stated again in docs/RESULTS.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...config import ForecastCfg

__all__ = [
    "Observation",
    "FeatureMatrix",
    "build_features",
    "ewma_forecast",
    "simulate_shelf_day",
    "series_from_events",
    "aggregate_by_row",
]


@dataclass(frozen=True)
class Observation:
    """One sample of one shelf row's state."""

    ts: float          # seconds since episode start
    row: int
    occupancy: float   # 0..1 fraction of the row's slots that hold a product
    gap_widths: Tuple[float, ...] = ()   # width of each detected gap, in product-widths
    n_products: int = 0

    @property
    def gap_load(self) -> float:
        """Total empty width on this row, in product-widths."""
        return float(sum(self.gap_widths))


@dataclass
class FeatureMatrix:
    """Feature matrix plus the aligned target and the metadata a report needs."""

    X: np.ndarray
    y: np.ndarray               # level target: occupancy h steps ahead
    names: List[str]
    ts: np.ndarray
    rows: np.ndarray
    horizon_steps: int
    y_delta: np.ndarray = None   # change target: y - y_ref (what the GBM is trained on)
    y_ref: np.ndarray = None     # occupancy at time t, for reconstructing the level

    def __post_init__(self) -> None:
        if self.y_delta is None:
            self.y_delta = np.zeros_like(self.y)
        if self.y_ref is None:
            self.y_ref = self.y.copy()

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def split_at_fraction(self, frac: float) -> Tuple[np.ndarray, np.ndarray]:
        """Chronological split **per shelf row**: each row's first ``frac`` trains, the rest tests.

        Two things this must not do:

        * a random split, which leaks the future into the past through the rolling features
          and inflates every metric;
        * a split by flat index across rows, which either gives an early row no test samples
          at all or lets one row's later samples train a model that is then tested on another
          row's earlier samples. Splitting inside each row keeps every row represented on both
          sides while never putting a later timestamp on the train side.
        """
        train: List[int] = []
        test: List[int] = []
        for row_id in np.unique(self.rows):
            idx = np.nonzero(self.rows == row_id)[0]
            idx = idx[np.argsort(self.ts[idx])]
            n = int(idx.size * float(frac))
            train.extend(idx[:n].tolist())
            test.extend(idx[n:].tolist())
        return np.asarray(sorted(train), dtype=np.int64), np.asarray(sorted(test), dtype=np.int64)


def aggregate_by_row(observations: Sequence[Observation]) -> Dict[int, List[Observation]]:
    """Group a flat observation stream by shelf row, keeping time order."""
    out: Dict[int, List[Observation]] = {}
    for ob in sorted(observations, key=lambda o: (o.row, o.ts)):
        out.setdefault(ob.row, []).append(ob)
    return out


def _rolling(values: np.ndarray, window: int, how: str) -> np.ndarray:
    """Trailing rolling statistic that only ever looks backwards.

    ``window`` samples ending at index i (inclusive). The first samples therefore have a
    shorter effective window instead of a NaN, which keeps the training set dense for short
    series — a deliberate choice, documented so nobody reads the first values as a bug.
    """
    out = np.empty(values.shape[0], dtype=np.float64)
    for i in range(values.shape[0]):
        lo = max(0, i - window + 1)
        chunk = values[lo : i + 1]
        out[i] = float(np.mean(chunk)) if how == "mean" else float(np.std(chunk))
    return out


def build_features(
    observations: Sequence[Observation],
    cfg: ForecastCfg,
    horizon_steps: Optional[int] = None,
) -> FeatureMatrix:
    """Assemble lag + rolling features and the ``h``-step-ahead occupancy target.

    Features per row: the current occupancy, the gap load, the product count, ``lags``
    previous occupancy values, rolling means/stds over ``windows``, the elapsed time
    (captures the intra-day trend), and the row's occupancy relative to its own first 10
    samples (captures "this row started full and is draining").
    """
    by_row = aggregate_by_row(observations)
    if not by_row:
        raise ValueError("no observations to build features from")
    step = float(cfg.step_s)
    h = int(horizon_steps if horizon_steps is not None else max(1, round(cfg.horizon_min * 60 / step)))

    X_rows: List[List[float]] = []
    y_rows: List[float] = []
    y_delta_rows: List[float] = []
    y_ref_rows: List[float] = []
    ts_rows: List[float] = []
    row_rows: List[int] = []
    names: List[str] = []

    for row_id, obs in by_row.items():
        occ = np.asarray([o.occupancy for o in obs], dtype=np.float64)
        gap = np.asarray([o.gap_load for o in obs], dtype=np.float64)
        nprod = np.asarray([o.n_products for o in obs], dtype=np.float64)
        t = np.asarray([o.ts for o in obs], dtype=np.float64)
        if occ.size <= h + 1:
            continue
        base = float(np.median(occ[: min(10, occ.size)])) or 1.0
        # Time since the last restock jump is the single most informative hazard signal for
        # a depletion process: a row that was refilled 5 minutes ago is not about to run dry,
        # and one that has been draining for two hours is. It is computed from the observed
        # series only (a jump of +0.05 occupancy in one step), so it is available at serving
        # time from the same gap-event history.
        jumps = np.nonzero(np.diff(occ, prepend=occ[0]) > 0.05)[0]
        since_restock = np.empty(occ.size, dtype=np.float64)
        last = 0.0
        j = 0
        for i in range(occ.size):
            while j < jumps.size and jumps[j] <= i:
                last = float(i)
                j += 1
            since_restock[i] = (i - last) * step / 60.0
        cols: List[np.ndarray] = [occ, gap, nprod, t / 3600.0, occ / max(base, 1e-6), since_restock]
        col_names = ["occupancy", "gap_load", "n_products", "hour", "occ_vs_start", "min_since_restock"]
        for lag in cfg.lags:
            shifted = np.concatenate([np.full(lag, occ[0]), occ[:-lag]]) if lag < occ.size else np.full(occ.size, occ[0])
            cols.append(shifted)
            col_names.append(f"lag_{lag}")
            # The *change* over the lag is the drain rate, which is the one quantity a
            # forecaster needs to extrapolate a depletion trend. Raw lags alone force the
            # trees to approximate a subtraction with axis-aligned splits.
            cols.append(occ - shifted)
            col_names.append(f"delta_{lag}")
        for w in cfg.windows:
            cols.append(_rolling(occ, int(w), "mean"))
            col_names.append(f"roll_mean_{w}")
            cols.append(_rolling(occ, int(w), "std"))
            col_names.append(f"roll_std_{w}")
        block = np.stack(cols, axis=1)
        # Target: occupancy h steps ahead. The last h rows have no future and are dropped.
        target = np.concatenate([occ[h:], np.full(h, np.nan)])
        valid = ~np.isnan(target)
        X_rows.extend(block[valid].tolist())
        y_rows.extend(target[valid].tolist())
        # The GBM is trained on the CHANGE, not the level. A tree can learn "drains at
        # 0.4%/min" but it cannot extrapolate a level below anything it saw in training;
        # predicting the delta and adding it to the current level is the standard fix and
        # the reason this forecaster beats persistence at all.
        y_ref_rows.extend(occ[valid].tolist())
        y_delta_rows.extend((target[valid] - occ[valid]).tolist())
        ts_rows.extend(t[valid].tolist())
        row_rows.extend([int(row_id)] * int(valid.sum()))
        if not names:
            names = col_names

    if not X_rows:
        raise ValueError(f"series too short for a {h}-step horizon (need > {h + 1} samples per row)")
    return FeatureMatrix(
        X=np.asarray(X_rows, dtype=np.float64),
        y=np.asarray(y_rows, dtype=np.float64),
        names=names,
        ts=np.asarray(ts_rows, dtype=np.float64),
        rows=np.asarray(row_rows, dtype=np.int64),
        horizon_steps=h,
        y_delta=np.asarray(y_delta_rows, dtype=np.float64),
        y_ref=np.asarray(y_ref_rows, dtype=np.float64),
    )


def ewma_forecast(series: Sequence[float], alpha: float = 0.3) -> np.ndarray:
    """One-step-ahead EWMA prediction of each value (the baseline the GBM must beat).

    ``pred[t] = alpha * y[t-1] + (1 - alpha) * pred[t-1]`` with ``pred[0] = y[0]``. It is the
    cheapest sensible baseline for a slowly drifting quantity, and if a gradient-boosted
    model cannot beat it the extra machinery is not justified.
    """
    vals = np.asarray(series, dtype=np.float64)
    if vals.size == 0:
        return vals
    out = np.empty_like(vals)
    out[0] = vals[0]
    for i in range(1, vals.size):
        out[i] = alpha * vals[i - 1] + (1 - alpha) * out[i - 1]
    return out


def simulate_shelf_day(
    cfg: ForecastCfg,
    rows: int = 4,
    minutes: int = 480,
    seed: int = 1337,
    depletion_per_min: float = 0.004,
    restock_prob_per_min: float = 0.012,
    noise: float = 0.01,
) -> List[Observation]:
    """Simulate a shelf cluster over a store day: depletion, restocks and detector noise.

    Mechanisms (all stated because this stands in for data nobody publishes):

    * each row starts at 92-100% occupancy;
    * occupancy falls at ``depletion_per_min`` (fraction of the row per minute) with a
      per-row multiplier, i.e. some rows sell faster. The defaults (0.9%/min, 8 h) make a
      fast row sell out roughly every 1.5-2 h and a slow one about every 4 h, which is the
      behaviour the forecaster has to handle: several stock-outs per row per shift;
    * with probability ``restock_prob_per_min`` per minute a row jumps back to 85-100%
      (default ≈ one restock every 2 h);
    * the *observed* occupancy is the truth plus ``noise`` — the detector is not perfect.

    The result is deliberately not clean: a forecaster that only works on a smooth line is
    useful to nobody.
    """
    rng = np.random.default_rng(seed)
    step_s = float(cfg.step_s)
    steps = int(minutes * 60 / step_s)
    out: List[Observation] = []
    for row in range(rows):
        occ = float(rng.uniform(0.92, 1.0))
        rate = depletion_per_min * float(rng.uniform(0.6, 1.6))
        for k in range(steps):
            ts = k * step_s
            occ = max(0.0, occ - rate * (step_s / 60.0))
            if rng.random() < restock_prob_per_min * (step_s / 60.0):
                occ = float(rng.uniform(0.85, 1.0))
            observed = float(np.clip(occ + rng.normal(0.0, noise), 0.0, 1.0))
            n_slots = 20
            empty = round((1.0 - observed) * n_slots)
            # A gap in the detector's terms is an empty run wider than ~0.75 products.
            widths = tuple(float(rng.uniform(0.9, 2.4)) for _ in range(max(0, empty // 2)))
            out.append(
                Observation(ts=ts, row=row, occupancy=observed, gap_widths=widths,
                            n_products=int(round(observed * n_slots)))
            )
    return out


def series_from_events(event_rows: Sequence[Dict[str, object]]) -> List[Observation]:
    """Build observations from ``storage.events`` gap rows (the live, real series).

    Each row of ``gap_events`` is one persistent gap with ``first_seen``/``last_seen`` and a
    ``width_ratio``; bucketing by ``last_seen`` gives a coarse occupancy proxy:
    ``occupancy = 1 / (1 + sum(width_ratio) / 10)``. It is a proxy, not a measurement of
    shelf fill, and is labelled as such wherever it is reported.
    """
    buckets: Dict[Tuple[int, int], List[float]] = {}
    for row in event_rows:
        row_id = int(row.get("row", 0) or 0)
        ts = float(row.get("last_seen", 0.0) or 0.0)
        bucket = int(ts // 5) * 5
        buckets.setdefault((row_id, bucket), []).append(float(row.get("width_ratio", 1.0) or 1.0))
    out: List[Observation] = []
    for (row_id, ts), ratios in sorted(buckets.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        load = float(sum(ratios))
        out.append(Observation(ts=float(ts), row=row_id, occupancy=1.0 / (1.0 + load / 10.0),
                               gap_widths=tuple(ratios), n_products=0))
    return out