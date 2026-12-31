"""Train final PS-02 LightGBM model and save ``detector/artifacts/``.

Generates multi-seed synthetic training and validation datasets strictly via
``generator/generate.py`` subprocess (zero generator imports in ``detector/``).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from detector.features import FEATURE_COLUMNS
from detector.model import (
    DEFAULT_LGB_PARAMS,
    DEFAULT_MODEL_DIR,
    MONOTONE_CONSTRAINTS,
    save_artifacts,
    train_lgb_model,
)
from eval.evaluate import print_evaluation_summary
from eval.lofo import generate_dataset_subprocess, prepare_dataset, score_and_eval


def train_final_model(
    *,
    train_seeds: Sequence[int] = (101, 102, 103),
    val_seed: int = 201,
    rows: int = 5000,
    fraud_ratio: float = 0.064,
    cache_dir: Path = Path("data/train_cache"),
    model_dir: Path = DEFAULT_MODEL_DIR,
    objective: str = "binary",
    blend_weight: float = 0.75,
    ecod_mode: str = "right_tail",
    alpha: float = 0.30,
    propagate_steps: int = 2,
    tau: float = 0.55,
    weak_bridge_weight: float = 0.45,
    weak_bridge_days: float = 30.0,
    leiden_min_modularity: float = 0.15,
    alpha_eb: float = 48.0,
    num_boost_round: int = 300,
    seed: int = 42,
) -> dict:
    """Train final regularized monotonic LightGBM model and serialize artifacts."""
    train_sets = []
    for s in train_seeds:
        d = generate_dataset_subprocess(
            cache_dir / f"train_s{s}",
            rows=rows,
            fraud_ratio=fraud_ratio,
            seed=s,
        )
        train_sets.append(
            prepare_dataset(
                d,
                f"train_s{s}",
                weak_bridge_weight=weak_bridge_weight,
                weak_bridge_days=weak_bridge_days,
                leiden_min_modularity=leiden_min_modularity,
                alpha_eb=alpha_eb,
                seed=seed,
            )
        )

    val_dir = generate_dataset_subprocess(
        cache_dir / f"val_s{val_seed}",
        rows=rows,
        fraud_ratio=fraud_ratio,
        seed=val_seed,
    )
    val_ds = prepare_dataset(
        val_dir,
        f"val_s{val_seed}",
        weak_bridge_weight=weak_bridge_weight,
        weak_bridge_days=weak_bridge_days,
        leiden_min_modularity=leiden_min_modularity,
        alpha_eb=alpha_eb,
        seed=seed,
    )

    X_train = pd.concat([d.features_df for d in train_sets], axis=0, ignore_index=True)
    y_train = np.concatenate([d.y_true for d in train_sets])
    groups = [len(d.y_true) for d in train_sets]

    booster, cal = train_lgb_model(
        X_train,
        y_train,
        feature_columns=FEATURE_COLUMNS,
        objective=objective,
        groups=groups,
        X_val=val_ds.features_df,
        y_val=val_ds.y_true,
        val_groups=[len(val_ds.y_true)],
        num_boost_round=num_boost_round,
    )

    meta = {
        "feature_columns": list(FEATURE_COLUMNS),
        "monotone_constraints": dict(MONOTONE_CONSTRAINTS),
        "objective": objective,
        "blend_weight": float(blend_weight),
        "ecod_mode": ecod_mode,
        "alpha": float(alpha),
        "propagate_steps": int(propagate_steps),
        "tau": float(tau),
        "alpha_eb": float(alpha_eb),
        "weak_bridge_weight": float(weak_bridge_weight),
        "weak_bridge_days": float(weak_bridge_days),
        "leiden_min_modularity": float(leiden_min_modularity),
        "rank_cal_a": float(cal["rank_cal_a"]),
        "rank_cal_b": float(cal["rank_cal_b"]),
        "lgb_params": dict(DEFAULT_LGB_PARAMS),
        "seed": int(seed),
    }

    val_metrics = score_and_eval(
        val_ds,
        booster,
        meta,
        w_lgb=blend_weight,
        ecod_mode=ecod_mode,
        alpha=alpha,
        steps=propagate_steps,
        tau=tau,
        enable_burst_clustering=False,
    )
    print_evaluation_summary(val_metrics, title=f"Validation (seed={val_seed})")

    meta["training_summary"] = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_seeds": list(train_seeds),
        "val_seed": int(val_seed),
        "rows_per_dataset": int(rows),
        "fraud_ratio": float(fraud_ratio),
        "train_rows": int(len(y_train)),
        "train_positives": int(np.sum(y_train)),
        "best_iteration": int(booster.best_iteration),
        "val_metrics": {
            k: val_metrics[k]
            for k in (
                "score",
                "recall_at_2pct_fpr",
                "actual_fpr",
                "ring_precision",
                "ring_recall",
                "matched_rings",
                "predicted_rings",
                "true_rings",
                "status_counts",
            )
        },
    }

    model_path, meta_path = save_artifacts(booster, meta, model_dir=model_dir)
    print(f"Saved model to {model_path} and metadata to {meta_path}.")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Train final PS-02 LightGBM model.")
    ap.add_argument("--train-seeds", default="101,102,103")
    ap.add_argument("--val-seed", type=int, default=201)
    ap.add_argument("--rows", type=int, default=5000)
    ap.add_argument("--fraud-ratio", type=float, default=0.064)
    ap.add_argument("--cache-dir", default="data/train_cache")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--objective", default="binary", choices=("binary", "lambdarank", "rank_xendcg"))
    ap.add_argument("--blend-weight", type=float, default=0.75)
    ap.add_argument("--ecod-mode", default="right_tail", choices=("right_tail", "ecod_auto"))
    ap.add_argument("--alpha", type=float, default=0.30)
    ap.add_argument("--propagate-steps", type=int, default=2)
    ap.add_argument("--tau", type=float, default=0.55)
    ap.add_argument("--weak-bridge-weight", type=float, default=0.45)
    ap.add_argument("--weak-bridge-days", type=float, default=30.0)
    ap.add_argument("--leiden-min-modularity", type=float, default=0.15)
    ap.add_argument("--alpha-eb", type=float, default=48.0)
    ap.add_argument("--num-boost-round", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tseeds = [int(x.strip()) for x in args.train_seeds.split(",") if x.strip()]
    train_final_model(
        train_seeds=tseeds,
        val_seed=args.val_seed,
        rows=args.rows,
        fraud_ratio=args.fraud_ratio,
        cache_dir=Path(args.cache_dir),
        model_dir=Path(args.model_dir),
        objective=args.objective,
        blend_weight=args.blend_weight,
        ecod_mode=args.ecod_mode,
        alpha=args.alpha,
        propagate_steps=args.propagate_steps,
        tau=args.tau,
        weak_bridge_weight=args.weak_bridge_weight,
        weak_bridge_days=args.weak_bridge_days,
        leiden_min_modularity=args.leiden_min_modularity,
        alpha_eb=args.alpha_eb,
        num_boost_round=args.num_boost_round,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
