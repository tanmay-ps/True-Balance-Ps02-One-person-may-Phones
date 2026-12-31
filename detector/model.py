"""Layer 5: Hybrid base risk scorer (Monotonic LightGBM + pure-NumPy ECOD).

Model A (default weight 0.75): Regularized monotonic LightGBM supporting
``binary`` and ``lambdarank`` / ``rank_xendcg`` objectives, serialized as
portable text ``model.txt`` alongside ``model_meta.json``.

Model B (default weight 0.25): Pure-NumPy ECOD (Li et al., 2022, Algorithm 1)
over curated risk-oriented structural and causal burst invariants, supporting
both ``right_tail`` (suppressing benign left-tail triggers on zero-inflated
invariants) and standard two-tail ``ecod_auto`` modes.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from detector.features import FEATURE_COLUMNS

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = Path("detector/artifacts")
MODEL_FILENAME = "model.txt"
META_FILENAME = "model_meta.json"

MONOTONE_CONSTRAINTS: dict[str, int] = {col: 0 for col in FEATURE_COLUMNS}
for _col in (
    "comp_size",
    "comp_edge_type_count",
    "device_distinct_persons",
    "sim_distinct_devices",
    "sim_distinct_pins",
    "account_distinct_persons",
    "person_distinct_devices",
    "person_distinct_accounts",
    "branch_poisson_surprise_30m",
    "pin_poisson_surprise_30m",
    "pin_ifsc_30m_count",
    "er_max_name_sim",
    "is_odd_hour",
    "node_weighted_degree",
):
    MONOTONE_CONSTRAINTS[_col] = 1
for _col in (
    "comp_min_dt_mins",
    "comp_median_dt_mins",
    "node_min_edge_dt_mins",
):
    MONOTONE_CONSTRAINTS[_col] = -1

# Curated monotone risk-oriented invariants for ECOD; sign=-1 orients gaps so higher=riskier.
ECOD_FEATURE_SPECS: tuple[tuple[str, float], ...] = (
    ("comp_size", 1.0),
    ("comp_edge_type_count", 1.0),
    ("comp_min_dt_mins", -1.0),
    ("comp_median_dt_mins", -1.0),
    ("comp_max_degree", 1.0),
    ("comp_2hop_density", 1.0),
    ("node_degree", 1.0),
    ("node_weighted_degree", 1.0),
    ("node_2hop_count", 1.0),
    ("node_min_edge_dt_mins", -1.0),
    ("device_distinct_persons", 1.0),
    ("device_distinct_sims", 1.0),
    ("device_distinct_accounts", 1.0),
    ("sim_distinct_devices", 1.0),
    ("sim_distinct_persons", 1.0),
    ("sim_distinct_pins", 1.0),
    ("account_distinct_persons", 1.0),
    ("account_distinct_devices", 1.0),
    ("person_distinct_devices", 1.0),
    ("person_distinct_accounts", 1.0),
    ("person_distinct_sims", 1.0),
    ("er_max_name_sim", 1.0),
    ("er_branch_15m_count", 1.0),
    ("er_pin_15m_count", 1.0),
    ("er_session_count", 1.0),
    ("branch_poisson_surprise_30m", 1.0),
    ("pin_poisson_surprise_30m", 1.0),
    ("branch_30m_same_amt_count", 1.0),
    ("pin_ifsc_30m_count", 1.0),
    ("is_odd_hour", 1.0),
)

ECOD_FEATURE_NAMES: tuple[str, ...] = tuple(name for name, _ in ECOD_FEATURE_SPECS)

DEFAULT_LGB_PARAMS: dict[str, Any] = {
    "max_depth": 4,
    "num_leaves": 15,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "learning_rate": 0.05,
    "seed": 42,
    "bagging_seed": 42,
    "feature_fraction_seed": 42,
    "num_threads": 1,
    "deterministic": True,
    "force_col_wise": True,
    "verbose": -1,
}


@dataclass
class ECODResult:
    """Outputs of pure-NumPy ECOD scoring."""

    scores: np.ndarray          # ECDF-calibrated [0, 1] scores, shape (n,)
    raw_scores: np.ndarray      # Unnormalized negative log-tail sums, shape (n,)
    contributions: np.ndarray   # Per-feature contributions, shape (n, d_ecod)
    feature_names: tuple[str, ...]


@dataclass
class ModelScoreResult:
    """Combined Layer 5 scoring output."""

    blended_scores: np.ndarray
    lgb_scores: np.ndarray | None
    ecod_result: ECODResult
    mode: str                   # "hybrid" | "lgb_only" | "ecod_only" | "ecod_fallback"
    meta: dict[str, Any]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    z = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def score_ecod(
    features: pd.DataFrame,
    *,
    mode: str = "right_tail",
    feature_specs: Sequence[tuple[str, float]] = ECOD_FEATURE_SPECS,
) -> ECODResult:
    """Pure-NumPy ECOD anomaly scorer (Li et al., 2022, Algorithm 1).

    Args:
        features: Numeric feature DataFrame indexed by ``application_id``.
        mode: ``"right_tail"`` (default; suppresses false left-tail spikes on
            zero-inflated risk invariants) or ``"ecod_auto"`` (full Algorithm 1
            comparing ``O_left``, ``O_right``, and skewness-selected ``O_auto``).
        feature_specs: Sequence of ``(column_name, orientation_sign)`` pairs.
    """
    if mode not in ("right_tail", "ecod_auto"):
        raise ValueError(f"Unsupported ECOD mode: {mode!r}")

    n = len(features)
    active_specs = [
        (col, sign) for col, sign in feature_specs if col in features.columns
    ]
    names = tuple(col for col, _ in active_specs)
    d = len(active_specs)
    if n == 0 or d == 0:
        return ECODResult(
            scores=np.zeros(n, dtype=np.float64),
            raw_scores=np.zeros(n, dtype=np.float64),
            contributions=np.zeros((n, d), dtype=np.float64),
            feature_names=names,
        )

    X = np.column_stack(
        [
            features[col].to_numpy(dtype=np.float64, copy=False) * sign
            for col, sign in active_specs
        ]
    )
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    o_left = np.zeros((n, d), dtype=np.float64)
    o_right = np.zeros((n, d), dtype=np.float64)
    skew_neg = np.zeros(d, dtype=bool)
    eps = 1e-12
    nf = float(n)

    for j in range(d):
        col = X[:, j]
        col_sorted = np.sort(col)
        if col_sorted[0] == col_sorted[-1]:
            continue
        p_ge = (n - np.searchsorted(col_sorted, col, side="left")) / nf
        o_right[:, j] = -np.log(np.clip(p_ge, eps, 1.0))

        if mode == "ecod_auto":
            p_le = np.searchsorted(col_sorted, col, side="right") / nf
            o_left[:, j] = -np.log(np.clip(p_le, eps, 1.0))
            mean = float(np.mean(col))
            diff = col - mean
            var = float(np.mean(diff * diff))
            if var > 0.0:
                std = float(np.sqrt(var))
                skew = float(np.mean((diff / std) ** 3))
                skew_neg[j] = skew < 0.0

    if mode == "right_tail":
        contrib = o_right
        raw = np.sum(o_right, axis=1)
    else:
        sum_left = np.sum(o_left, axis=1)
        sum_right = np.sum(o_right, axis=1)
        o_auto = np.where(skew_neg[None, :], o_left, o_right)
        sum_auto = np.sum(o_auto, axis=1)
        raw = np.maximum(np.maximum(sum_left, sum_right), sum_auto)
        # Pick the winning tail per row for interpretable driver attribution.
        use_left = (sum_left >= sum_right) & (sum_left >= sum_auto)
        use_auto = (~use_left) & (sum_auto > sum_right)
        contrib = o_right.copy()
        if np.any(use_left):
            contrib[use_left] = o_left[use_left]
        if np.any(use_auto):
            contrib[use_auto] = o_auto[use_auto]

    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    if n == 1:
        ecdf = np.zeros(1, dtype=np.float64)
    else:
        raw_sorted = np.sort(raw)
        ranks = np.searchsorted(raw_sorted, raw, side="left")
        ecdf = np.clip(ranks / float(n - 1), 0.0, 1.0)

    return ECODResult(
        scores=ecdf,
        raw_scores=raw,
        contributions=contrib,
        feature_names=names,
    )


def get_monotone_constraint_list(
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    constraints_map: Mapping[str, int] | None = None,
) -> list[int]:
    """Return monotone constraint vector aligned strictly to ``feature_columns``."""
    cmap = MONOTONE_CONSTRAINTS if constraints_map is None else constraints_map
    return [int(cmap.get(col, 0)) for col in feature_columns]


def train_lgb_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    *,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    objective: str = "binary",
    groups: Sequence[int] | None = None,
    X_val: pd.DataFrame | None = None,
    y_val: np.ndarray | None = None,
    val_groups: Sequence[int] | None = None,
    num_boost_round: int = 300,
    params_override: Mapping[str, Any] | None = None,
    constraints_map: Mapping[str, int] | None = None,
) -> tuple[lgb.Booster, dict[str, float]]:
    """Train a regularized monotonic LightGBM model with optional rank calibration."""
    if objective not in ("binary", "lambdarank", "rank_xendcg"):
        raise ValueError(f"Unsupported objective: {objective!r}")

    cols = list(feature_columns)
    X_tr = X_train.loc[:, cols].to_numpy(dtype=np.float64, copy=False)
    y_tr = np.asarray(y_train, dtype=np.float64)
    mono = get_monotone_constraint_list(cols, constraints_map)

    params = dict(DEFAULT_LGB_PARAMS)
    params["objective"] = objective
    params["monotone_constraints"] = mono
    if objective == "binary":
        params["metric"] = "binary_logloss"
    else:
        params["metric"] = "ndcg"
        params["ndcg_eval_at"] = [100, 300, 500]
        params["label_gain"] = [0, 1]
    if params_override:
        params.update(params_override)

    ds_kwargs: dict[str, Any] = {"feature_name": cols}
    if objective != "binary":
        ds_kwargs["group"] = list(groups) if groups is not None else [len(y_tr)]
    dtrain = lgb.Dataset(X_tr, label=y_tr, **ds_kwargs)

    valid_sets: list[lgb.Dataset] = []
    callbacks: list[Any] = []
    # Only apply early stopping for binary logloss; NDCG@k saturates near 1.0 on tree 1.
    if objective == "binary" and X_val is not None and y_val is not None and len(y_val) > 0:
        Xv = X_val.loc[:, cols].to_numpy(dtype=np.float64, copy=False)
        yv = np.asarray(y_val, dtype=np.float64)
        v_kwargs: dict[str, Any] = {"feature_name": cols, "reference": dtrain}
        dval = lgb.Dataset(Xv, label=yv, **v_kwargs)
        valid_sets.append(dval)
        callbacks.append(lgb.early_stopping(stopping_rounds=40, verbose=False))

    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=valid_sets if valid_sets else None,
        callbacks=callbacks if callbacks else None,
    )

    calibration = {"rank_cal_a": 1.0, "rank_cal_b": 0.0}
    if objective != "binary":
        cal_X = X_val if (X_val is not None and y_val is not None and len(y_val) > 0) else X_train
        cal_y = np.asarray(y_val if (X_val is not None and y_val is not None and len(y_val) > 0) else y_train, dtype=np.int64)
        raw_margins = np.asarray(
            booster.predict(cal_X.loc[:, cols].to_numpy(dtype=np.float64, copy=False), raw_score=True),
            dtype=np.float64,
        )
        std = float(np.std(raw_margins))
        mean = float(np.mean(raw_margins))
        if len(np.unique(cal_y)) >= 2 and std > 1e-9:
            z = (raw_margins - mean) / std
            lr = LogisticRegression(C=100.0, random_state=42, max_iter=500)
            lr.fit(z.reshape(-1, 1), cal_y)
            a_z = float(lr.coef_[0, 0])
            b_z = float(lr.intercept_[0])
            if a_z <= 0.0:
                a = 1.0 / std
                b = -mean * a
            else:
                a = a_z / std
                b = b_z - (a_z * mean / std)
            calibration = {"rank_cal_a": a, "rank_cal_b": b}
        else:
            inv_std = 1.0 / max(std, 1e-6)
            calibration = {"rank_cal_a": inv_std, "rank_cal_b": -mean * inv_std}

    return booster, calibration


def predict_lgb_proba(
    booster: lgb.Booster,
    features: pd.DataFrame,
    *,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    objective: str = "binary",
    rank_cal_a: float = 1.0,
    rank_cal_b: float = 0.0,
) -> np.ndarray:
    """Predict calibrated [0, 1] probabilities from a trained LightGBM booster."""
    cols = list(feature_columns)
    X = features.loc[:, cols].to_numpy(dtype=np.float64, copy=False)
    if len(X) == 0:
        return np.zeros(0, dtype=np.float64)
    if objective == "binary":
        preds = np.asarray(booster.predict(X), dtype=np.float64)
    else:
        margins = np.asarray(booster.predict(X, raw_score=True), dtype=np.float64)
        preds = _sigmoid(rank_cal_a * margins + rank_cal_b)
    preds = np.nan_to_num(preds, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(preds, 0.0, 1.0)


def predict_lgb_shap(
    booster: lgb.Booster,
    features: pd.DataFrame,
    *,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
) -> np.ndarray:
    """Compute exact LightGBM TreeSHAP contributions of shape ``(n, p)``."""
    cols = list(feature_columns)
    X = features.loc[:, cols].to_numpy(dtype=np.float64, copy=False)
    if len(X) == 0:
        return np.zeros((0, len(cols)), dtype=np.float64)
    contrib = np.asarray(booster.predict(X, pred_contrib=True), dtype=np.float64)
    # Last column is the bias/expected value term.
    return contrib[:, :-1]


def save_artifacts(
    booster: lgb.Booster,
    meta: Mapping[str, Any],
    model_dir: str | Path = DEFAULT_MODEL_DIR,
) -> tuple[Path, Path]:
    """Serialize LightGBM booster and ``model_meta.json`` under ``model_dir``."""
    out_dir = Path(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / MODEL_FILENAME
    meta_path = out_dir / META_FILENAME
    booster.save_model(str(model_path))
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(dict(meta), f, indent=2, sort_keys=True)
    return model_path, meta_path


def load_artifacts(
    model_dir: str | Path = DEFAULT_MODEL_DIR,
) -> tuple[lgb.Booster | None, dict[str, Any]]:
    """Load trained LightGBM booster and metadata, or ``(None, {})`` if missing."""
    base = Path(model_dir)
    model_path = base / MODEL_FILENAME
    meta_path = base / META_FILENAME
    if not model_path.exists() or not meta_path.exists():
        return None, {}
    with meta_path.open(encoding="utf-8") as f:
        meta = json.load(f)
    booster = lgb.Booster(model_file=str(model_path))
    return booster, meta


def score_applications(
    features: pd.DataFrame,
    *,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    booster: lgb.Booster | None = None,
    meta: Mapping[str, Any] | None = None,
    w_lgb_override: float | None = None,
    ecod_mode_override: str | None = None,
) -> ModelScoreResult:
    """Run Layer 5 hybrid scoring with automatic ECOD-only cold-start fallback."""
    loaded_meta: dict[str, Any] = dict(meta) if meta is not None else {}
    active_booster = booster
    if active_booster is None and meta is None:
        active_booster, loaded_meta = load_artifacts(model_dir)

    ecod_mode = ecod_mode_override or str(loaded_meta.get("ecod_mode", "right_tail"))
    ecod_result = score_ecod(features, mode=ecod_mode)

    if active_booster is None:
        logger.warning(
            "No trained LightGBM artifact found in %s; falling back to pure ECOD.",
            model_dir,
        )
        return ModelScoreResult(
            blended_scores=ecod_result.scores.copy(),
            lgb_scores=None,
            ecod_result=ecod_result,
            mode="ecod_fallback",
            meta=loaded_meta,
        )

    feat_cols = loaded_meta.get("feature_columns", list(FEATURE_COLUMNS))
    objective = str(loaded_meta.get("objective", "binary"))
    w_lgb = float(
        loaded_meta.get("blend_weight", 0.75)
        if w_lgb_override is None
        else w_lgb_override
    )
    w_lgb = max(0.0, min(1.0, w_lgb))

    if w_lgb <= 0.0:
        return ModelScoreResult(
            blended_scores=ecod_result.scores.copy(),
            lgb_scores=None,
            ecod_result=ecod_result,
            mode="ecod_only",
            meta=loaded_meta,
        )

    lgb_scores = predict_lgb_proba(
        active_booster,
        features,
        feature_columns=feat_cols,
        objective=objective,
        rank_cal_a=float(loaded_meta.get("rank_cal_a", 1.0)),
        rank_cal_b=float(loaded_meta.get("rank_cal_b", 0.0)),
    )

    if w_lgb >= 1.0:
        blended = lgb_scores.copy()
        mode = "lgb_only"
    else:
        blended = w_lgb * lgb_scores + (1.0 - w_lgb) * ecod_result.scores
        mode = "hybrid"

    blended = np.clip(np.nan_to_num(blended, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    return ModelScoreResult(
        blended_scores=blended,
        lgb_scores=lgb_scores,
        ecod_result=ecod_result,
        mode=mode,
        meta=loaded_meta,
    )
