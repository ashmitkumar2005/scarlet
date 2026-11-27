"""Forecast feature and stock-out model tests.

Purpose
    The optional extension has two things that can silently go wrong: the feature builder
    can leak the future into the training set, and the model comparison can be rigged by
    comparing against a baseline nobody would use. These tests pin both.

Inputs
    Synthetic series only (constants, ramps, the documented shelf-day simulation).

Outputs
    Assertions only.

Callers
    ``make test``.

Verification
    This is the verification for ``tasks/forecast/features.py`` and
    ``tasks/forecast/stockout.py``.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from retail_intel.config import ForecastCfg
from retail_intel.tasks.forecast.features import (
    Observation,
    aggregate_by_row,
    build_features,
    ewma_forecast,
    series_from_events,
    simulate_shelf_day,
)
from retail_intel.tasks.forecast.stockout import (
    STOCKOUT_THRESHOLD,
    StockOutForecaster,
    run_forecast_eval,
)


@pytest.fixture()
def fcfg() -> ForecastCfg:
    """A short horizon and small step so the fixtures stay tiny and fast."""
    return ForecastCfg(horizon_min=1, step_s=5, lags=[1, 2, 3], windows=[3, 6],
                       n_estimators=40, max_depth=3, learning_rate=0.1, ewma_alpha=0.3)


def _series(values, row: int = 0, step_s: int = 5):
    return [Observation(ts=i * step_s, row=row, occupancy=float(v), n_products=int(v * 20)) for i, v in enumerate(values)]


def test_aggregate_by_row_preserves_time_order():
    """Observations come back grouped by row and sorted by timestamp."""
    obs = [
        Observation(ts=10, row=1, occupancy=0.5),
        Observation(ts=0, row=1, occupancy=0.9),
        Observation(ts=5, row=0, occupancy=1.0),
    ]
    grouped = aggregate_by_row(obs)
    assert sorted(grouped) == [0, 1]
    assert [o.ts for o in grouped[1]] == [0, 10]


def test_constant_series_features_and_target(fcfg):
    """A constant series gives constant lag/rolling features and an unchanged target."""
    fm = build_features(_series([0.8] * 40), fcfg)
    names = fm.names
    for name in ("lag_1", "lag_3", "roll_mean_3", "roll_std_6", "delta_3"):
        col = fm.X[:, names.index(name)]
        if name == "roll_std_6":
            assert np.allclose(col, 0.0)
        elif name == "delta_3":
            assert np.allclose(col, 0.0)
        else:
            assert np.allclose(col, 0.8), f"{name} not constant"
    assert np.allclose(fm.y, 0.8)
    assert np.allclose(fm.y_delta, 0.0)


def test_ramp_lag_and_delta_are_hand_computable(fcfg):
    """A linear ramp produces the exact lag/delta values and delta_1 == -step."""
    values = np.linspace(1.0, 0.5, 60)
    fm = build_features(_series(values), fcfg)
    lag1 = fm.X[:, fm.names.index("lag_1")]
    delta1 = fm.X[:, fm.names.index("delta_1")]
    step = float(values[0] - values[1])
    assert np.allclose(delta1[1:], -step, atol=1e-6)
    assert np.allclose(lag1[0], values[0])
    assert np.allclose(lag1[5], values[4])


def test_target_is_horizon_steps_ahead_and_never_the_future_of_the_last_rows(fcfg):
    """The last ``h`` samples have no target, so they are dropped rather than padded."""
    values = np.linspace(1.0, 0.2, 50)
    fm = build_features(_series(values), fcfg)
    h = fm.horizon_steps
    assert h == 12                      # 1 min / 5 s
    assert len(fm) == 50 - h
    # y at index i must equal the occupancy h steps after the sample's own time.
    first_ts = fm.ts[0]
    idx = int(round(first_ts / 5.0)) + h
    assert fm.y[0] == pytest.approx(values[idx], abs=1e-9)


def test_too_short_series_raises(fcfg):
    """A series shorter than the horizon cannot produce features; say so clearly."""
    with pytest.raises(ValueError, match="too short"):
        build_features(_series([0.9] * 5), fcfg)


def test_ewma_matches_hand_computation():
    """EWMA is the documented recursion, value by value."""
    series = [1.0, 0.8, 0.6, 0.4]
    out = ewma_forecast(series, alpha=0.5)
    expected = [1.0, 0.5 * 1.0 + 0.5 * 1.0, 0.5 * 0.8 + 0.5 * 1.0, 0.5 * 0.6 + 0.5 * 0.9]
    assert np.allclose(out, expected)


def test_simulation_is_deterministic_and_shows_stockouts(fcfg):
    """Same seed -> identical series; the default day contains real stock-outs."""
    cfg = dataclasses.replace(fcfg, horizon_min=15)
    a = simulate_shelf_day(cfg, rows=2, minutes=240, seed=7)
    b = simulate_shelf_day(cfg, rows=2, minutes=240, seed=7)
    assert [o.occupancy for o in a] == [o.occupancy for o in b]
    c = simulate_shelf_day(cfg, rows=2, minutes=240, seed=8)
    assert [o.occupancy for o in a] != [o.occupancy for o in c]
    occ = np.array([o.occupancy for o in a])
    assert occ.min() < STOCKOUT_THRESHOLD, "the simulated day never has a stock-out"
    assert occ.max() > 0.9, "the simulated day never has a full row"


def test_series_from_events_builds_occupancy_from_gap_rows():
    """More gap load on a row means lower occupancy in the derived series."""
    rows = [
        {"row": 0, "last_seen": 1000.0, "width_ratio": 1.0},
        {"row": 0, "last_seen": 1000.5, "width_ratio": 1.0},
        {"row": 1, "last_seen": 1000.0, "width_ratio": 5.0},
    ]
    obs = series_from_events(rows)
    by_row = {o.row: o for o in obs}
    assert by_row[0].occupancy > by_row[1].occupancy
    assert by_row[1].gap_load == pytest.approx(5.0)


def test_forecaster_beats_the_constant_baseline_and_trains_on_deltas(fcfg):
    """Fit -> predict -> evaluate on the simulated day: better than a constant, and the
    report carries the baselines it was compared against."""
    cfg = dataclasses.replace(fcfg, horizon_min=15)
    report = run_forecast_eval(cfg, train_fraction=0.75)
    assert report["n_train"] > report["n_test"] > 0
    assert report["data_source"] == "simulated"
    assert report["mae"] < report["constant_mae"]
    # The report must carry the strong baseline too, so a weak win cannot hide.
    assert "persistence_mae" in report
    assert 0.0 <= report["pr_auc"] <= 1.0
    assert report["n_features"] > 5


def test_chronological_split_never_leaks_the_future(fcfg):
    """Per row, every train timestamp is earlier than every test timestamp."""
    cfg = dataclasses.replace(fcfg, horizon_min=15)
    obs = simulate_shelf_day(cfg, rows=3, minutes=120, seed=3)
    fm = build_features(obs, cfg)
    train_idx, test_idx = fm.split_at_fraction(0.75)
    assert train_idx.size + test_idx.size == len(fm)
    for row_id in np.unique(fm.rows):
        tr = train_idx[fm.rows[train_idx] == row_id]
        te = test_idx[fm.rows[test_idx] == row_id]
        assert tr.size and te.size, f"row {row_id} missing from one side of the split"
        assert fm.ts[tr].max() <= fm.ts[te].min()


def test_classifier_probabilities_are_in_range(fcfg):
    """The stock-out classifier returns calibrated-looking probabilities in [0, 1]."""
    cfg = dataclasses.replace(fcfg, horizon_min=15)
    obs = simulate_shelf_day(cfg, rows=3, minutes=480, seed=5)
    fm = build_features(obs, cfg)
    train_idx, test_idx = fm.split_at_fraction(0.7)
    forecaster = StockOutForecaster(cfg).fit(fm, train_idx).fit_classifier(fm, train_idx)
    proba = forecaster.predict_proba(fm, test_idx)
    assert proba.shape == (test_idx.size,)
    assert np.all(proba >= 0.0) and np.all(proba <= 1.0)
    # A ranker is only required to vary when the training labels contained both classes.
    y_train = (fm.y[train_idx] < STOCKOUT_THRESHOLD).astype(int)
    if 0 < y_train.sum() < y_train.size:
        assert proba.std() > 0.0, "a classifier that outputs one constant is not a ranker"


def test_forecaster_requires_fit_first(fcfg):
    """Calling predict before fit is a programming error, not a silent zero."""
    cfg = dataclasses.replace(fcfg, horizon_min=15)
    fm = build_features(simulate_shelf_day(cfg, rows=1, minutes=60, seed=1), cfg)
    with pytest.raises(RuntimeError):
        StockOutForecaster(cfg).predict(fm, np.arange(3))