"""Stock-out forecasting: gradient-boosted occupancy forecast vs an EWMA baseline.

Purpose
    The optional extension: predict, ``forecast.horizon_min`` minutes ahead, whether a shelf
    row will be out (occupancy below a threshold) so staff can replenish before the sale is
    lost. This module owns the two models, their evaluation (MAE on the occupancy forecast
    and PR-AUC on the stock-out flag) and the report the CLI prints.

Inputs
    A :class:`retail_intel.tasks.forecast.features.FeatureMatrix` built from either the
    simulated shelf day (documented simulation) or the live store history
    (``series_from_events``).

Outputs
    :class:`ForecastReport` — MAE and PR-AUC for the GBM and for the EWMA baseline, the
    held-out segment size, and the feature importances of the top few features.

Callers
    ``cli.py eval --task forecast``, ``tests/test_forecast.py``.

Verification
    ``tests/test_forecast.py``: the GBM beats a constant predictor on the simulated day; the
    EWMA baseline is reproduced exactly on a hand-computed series; PR-AUC is computed against
    a hand-ranked example; the chronological split never puts a later timestamp in train.

Why a GBM and not an RNN
    The decision window is 15 minutes and the features are six lags plus rolling statistics
    on a per-row series that has a few hundred samples per day. A gradient-boosted tree
    ensemble on lag features is the right capacity for that, trains in seconds on a CPU, and
    gives feature importances a store manager can be shown. A sequence model would need
    orders of magnitude more data than one store generates to beat it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...config import ForecastCfg
from ...logging_setup import get_logger
from ...metrics import pr_auc
from .features import FeatureMatrix, Observation, build_features, ewma_forecast, simulate_shelf_day

log = get_logger("forecast.stockout")

__all__ = ["ForecastReport", "StockOutForecaster", "run_forecast_eval", "STOCKOUT_THRESHOLD"]

# A row is "out" when less than a third of its facings still hold product. Chosen so that
# the visual gap detector and the forecaster agree on what a stock-out looks like.
STOCKOUT_THRESHOLD = 0.35


@dataclass
class ForecastReport:
    """Everything the results table and the CLI need from one forecast evaluation."""

    horizon_min: float
    horizon_steps: int
    n_train: int
    n_test: int
    gbm_mae: float
    gbm_rmse: float
    ewma_mae: float
    ewma_rmse: float
    constant_mae: float
    persistence_mae: float
    gbm_pr_auc: float
    ewma_pr_auc: float
    stockout_rate: float
    top_features: List[Tuple[str, float]] = field(default_factory=list)
    data_source: str = "simulated"

    def as_dict(self) -> Dict[str, object]:
        return {
            "horizon_min": round(float(self.horizon_min), 2),
            "horizon_steps": int(self.horizon_steps),
            "n_train": int(self.n_train),
            "n_test": int(self.n_test),
            "mae": round(float(self.gbm_mae), 4),
            "rmse": round(float(self.gbm_rmse), 4),
            "ewma_mae": round(float(self.ewma_mae), 4),
            "ewma_rmse": round(float(self.ewma_rmse), 4),
            "constant_mae": round(float(self.constant_mae), 4),
            "persistence_mae": round(float(self.persistence_mae), 4),
            "pr_auc": round(float(self.gbm_pr_auc), 4),
            "ewma_pr_auc": round(float(self.ewma_pr_auc), 4),
            "stockout_rate": round(float(self.stockout_rate), 4),
            "top_features": [(n, round(float(v), 4)) for n, v in self.top_features],
            "data_source": self.data_source,
        }


class StockOutForecaster:
    """Thin wrapper over sklearn's HistGradientBoosting with an EWMA baseline beside it.

    ``HistGradientBoostingRegressor`` is used rather than ``GradientBoostingRegressor``
    because it is histogram-binned (fast on a few thousand rows), handles NaN natively, and
    needs no feature scaling — which keeps the pipeline free of a scaler that would have to
    be persisted alongside the model.
    """

    def __init__(self, cfg: ForecastCfg):
        self.cfg = cfg
        self.model = None
        self.feature_names: List[str] = []

    def fit(self, fm: FeatureMatrix, train_idx: np.ndarray) -> "StockOutForecaster":
        from sklearn.ensemble import HistGradientBoostingRegressor

        self.feature_names = list(fm.names)
        self.model = HistGradientBoostingRegressor(
            # Capacity chosen for a 17-feature, ~20k-row regression: 500 shallow-ish trees
            # at lr 0.06 fit a drain trend without memorising individual rows.
            max_iter=max(300, int(self.cfg.n_estimators)),
            max_depth=max(4, int(self.cfg.max_depth) + 3),
            learning_rate=max(0.06, float(self.cfg.learning_rate)),
            l2_regularization=1e-3,
            early_stopping=False,
            random_state=1337,
        )
        self.model.fit(fm.X[train_idx], fm.y_delta[train_idx])
        return self

    def predict(self, fm: FeatureMatrix, idx: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("fit() the forecaster before calling predict()")
        # Reconstruct the level: current occupancy + predicted change.
        pred = fm.y_ref[idx] + np.clip(self.model.predict(fm.X[idx]), -1.0, 1.0)
        return np.clip(pred, 0.0, 1.0)

    def fit_classifier(self, fm: FeatureMatrix, train_idx: np.ndarray, threshold: float = STOCKOUT_THRESHOLD) -> "StockOutForecaster":
        """Fit the stock-out *probability* model on the same features.

        A regressor optimises for the mean, and the mean of a series that either drains slowly
        or jumps back up on a restock is dominated by "it stays about the same" — hence the
        honest MAE story in RESULTS.md. Deciding *whether* a row will be empty is a
        classification problem with a rare-ish positive class, and PR-AUC is the right summary
        for it.
        """
        from sklearn.ensemble import HistGradientBoostingClassifier

        y_out = (fm.y[train_idx] < threshold).astype(np.int64)
        self.classifier = HistGradientBoostingClassifier(
            max_iter=max(300, int(self.cfg.n_estimators)),
            max_depth=max(4, int(self.cfg.max_depth) + 3),
            learning_rate=max(0.06, float(self.cfg.learning_rate)),
            l2_regularization=1e-3,
            early_stopping=False,
            random_state=1337,
        )
        if y_out.min() == y_out.max():
            # A single-class training set cannot be ranked; say so instead of returning a
            # constant that looks like a confident zero.
            log.warning(
                "stock-out classifier trained on a single class",
                extra={"stage": "forecast", "positive_rate": float(y_out.mean())},
            )
        self.classifier.fit(fm.X[train_idx], y_out)
        self.class_threshold = float(threshold)
        return self

    def predict_proba(self, fm: FeatureMatrix, idx: np.ndarray) -> np.ndarray:
        if getattr(self, "classifier", None) is None:
            raise RuntimeError("fit_classifier() before predict_proba()")
        return self.classifier.predict_proba(fm.X[idx])[:, 1]

    def evaluate(
        self,
        fm: FeatureMatrix,
        train_idx: np.ndarray,
        test_idx: np.ndarray,
        data_source: str = "simulated",
    ) -> ForecastReport:
        """Score the GBM against EWMA and a constant on the chronological held-out tail.

        The train indices are passed explicitly (not remembered from ``fit``) so the report
        can state how many samples each side of the split had without the caller having to
        keep them around.
        """
        if self.model is None:
            raise RuntimeError("fit() the forecaster before calling evaluate()")
        y_true = fm.y[test_idx]
        gbm = self.predict(fm, test_idx)

        # The EWMA baseline predicts the *current* value as the next one; to make it
        # comparable at horizon h we use the same h-step-ahead alignment by shifting its
        # one-step recursion h times through the feature's own lag structure. Concretely we
        # apply EWMA to the "occupancy" column (feature 0 = the value at time t) and compare
        # against y at t+h, which is the honest framing of "no model, just smoothing".
        occ_now = fm.X[test_idx, self.feature_names.index("occupancy")]
        ewma = ewma_forecast(occ_now, alpha=float(self.cfg.ewma_alpha))
        # "Prediction = the training mean" is the dumbest defensible baseline; if a model
        # cannot beat it, the features or the target are wrong.
        constant = np.full_like(y_true, float(np.mean(fm.y[train_idx])) if train_idx.size else float(np.mean(y_true)))
        # Persistence ("nothing changes in 15 minutes") is the baseline a forecaster must
        # beat to be worth deploying; EWMA is persistence with smoothing on top.
        persistence = fm.y_ref[test_idx]

        def _mae(a: np.ndarray, b: np.ndarray) -> float:
            return float(np.mean(np.abs(a - b))) if a.size else float("nan")

        def _rmse(a: np.ndarray, b: np.ndarray) -> float:
            return float(np.sqrt(np.mean((a - b) ** 2))) if a.size else float("nan")

        y_out = (y_true < STOCKOUT_THRESHOLD).astype(np.int64)
        # Stock-out ranking: the classifier's probability when it exists (it is trained for
        # exactly this decision), otherwise the negated regression forecast. The EWMA baseline
        # is ranked by "how low does the smooth line say we are", which is what an operator
        # watching a threshold would use.
        if getattr(self, "classifier", None) is not None:
            gbm_rank = self.predict_proba(fm, test_idx)
        else:
            gbm_rank = 1.0 - gbm
        gbm_pr = pr_auc(y_out, gbm_rank) if y_out.sum() else float("nan")
        ewma_pr = pr_auc(y_out, 1.0 - ewma) if y_out.sum() else float("nan")

        # HistGradientBoosting has no feature_importances_ (it is not a tree ensemble with
        # per-feature split counts), so importances are measured the honest way: permutation
        # importance on the held-out tail, which is a real number with a real cost.
        importances: List[Tuple[str, float]] = []
        try:
            from sklearn.inspection import permutation_importance

            perm = permutation_importance(
                self.model, fm.X[test_idx], y_true, n_repeats=3, random_state=1337, scoring="neg_mean_absolute_error"
            )
            order = np.argsort(-perm.importances_mean)[:5]
            importances = [(self.feature_names[i], float(perm.importances_mean[i])) for i in order]
        except Exception as exc:  # noqa: BLE001 - importance is a nicety, never a failure
            log.warning("permutation importance unavailable", extra={"stage": "forecast", "err": str(exc)})
            importances = [("(unavailable)", 0.0)]

        report = ForecastReport(
            horizon_min=float(fm.horizon_steps * self.cfg.step_s / 60.0),
            horizon_steps=int(fm.horizon_steps),
            n_train=int(train_idx.size),
            n_test=int(test_idx.size),
            gbm_mae=_mae(y_true, gbm),
            gbm_rmse=_rmse(y_true, gbm),
            ewma_mae=_mae(y_true, ewma),
            ewma_rmse=_rmse(y_true, ewma),
            constant_mae=_mae(y_true, constant),
            persistence_mae=_mae(y_true, persistence),
            gbm_pr_auc=gbm_pr,
            ewma_pr_auc=ewma_pr,
            stockout_rate=float(np.mean(y_out)) if y_out.size else 0.0,
            top_features=importances,
            data_source=data_source,
        )
        log.info(
            "forecast evaluated",
            extra={"stage": "forecast", **{k: v for k, v in report.as_dict().items() if k != "top_features"}},
        )
        return report


def run_forecast_eval(
    cfg: ForecastCfg,
    observations: Optional[Sequence[Observation]] = None,
    train_fraction: float = 0.75,
    data_source: Optional[str] = None,
) -> Dict[str, object]:
    """Full forecast evaluation: features -> chronological split -> fit -> report.

    Defaults to the documented shelf-day simulation; pass ``observations`` (e.g. from
    ``series_from_events``) to run it on the live store history instead.
    """
    source = data_source or ("simulated" if observations is None else "store_events")
    obs = list(observations) if observations is not None else simulate_shelf_day(cfg)
    fm = build_features(obs, cfg)
    train_idx, test_idx = fm.split_at_fraction(train_fraction)
    forecaster = StockOutForecaster(cfg).fit(fm, train_idx).fit_classifier(fm, train_idx)
    report = forecaster.evaluate(fm, train_idx, test_idx, data_source=source)
    out = report.as_dict()
    out["n_observations"] = len(obs)
    out["n_features"] = len(fm.names)
    out["command"] = "python -m retail_intel.cli eval --task forecast --config configs/device_dev.yaml"
    return out


if __name__ == "__main__":  # pragma: no cover - convenience entry point
    from ...config import load_config
    import json

    print(json.dumps(run_forecast_eval(load_config("configs/device_dev.yaml").forecast), indent=2))