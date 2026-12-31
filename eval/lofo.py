"""Leave-One-Attack-Family-Out (LOFO) CV and ablation suite for PS-02.

Invokes ``generator/generate.py`` strictly as an external subprocess to build
blind CSV datasets (zero generator imports or constants inside ``detector/``).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from detector.er import PERMITTED_COLUMNS, CausalEntityResolver
from detector.features import FEATURE_COLUMNS, extract_feature_bundle
from detector.graph import GraphBuildResult, build_application_graph
from detector.model import (
    MONOTONE_CONSTRAINTS,
    score_applications,
    train_lgb_model,
)
from detector.pipeline import read_applications_csv
from detector.propagate import cluster_isolated_bursts, propagate_scores
from eval.evaluate import evaluate_predictions, load_labels

BASE_FAMILIES: tuple[str, ...] = (
    "shared_payout_mule",
    "device_farm_fuzzy_id",
    "burner_sim_hopper",
    "identifier_rotation_relay",
    "coordinated_branch_burst",
)

HYBRID_FAMILIES: tuple[str, ...] = (
    "bursting_mule_farm",
    "fuzzy_relay_chain",
)

ALL_FAMILIES: tuple[str, ...] = BASE_FAMILIES + HYBRID_FAMILIES


@dataclass
class PreparedDataset:
    """Cached Layers 1–4 outputs for one blind CSV dataset."""

    name: str
    app_ids: list[str]
    er_rows: list[dict[str, Any]]
    graph_result: GraphBuildResult
    features_df: pd.DataFrame
    labels_map: dict[str, str]
    y_true: np.ndarray
    raw_rows: list[dict[str, str]]
    burst_clusters: dict[str, list[str]] | None = None


def generate_dataset_subprocess(
    out_dir: Path,
    *,
    rows: int = 5000,
    fraud_ratio: float = 0.064,
    seed: int = 101,
    exclude_families: Sequence[str] = (),
) -> Path:
    """Invoke ``generator/generate.py`` externally to create blind CSV files."""
    apps_path = out_dir / "applications.csv"
    labels_path = out_dir / "labels.csv"
    if apps_path.exists() and labels_path.exists():
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "generator/generate.py",
        "--out-dir",
        str(out_dir),
        "--rows",
        str(rows),
        "--fraud-ratio",
        str(fraud_ratio),
        "--seed",
        str(seed),
    ]
    if exclude_families:
        cmd.extend(["--exclude-family", ",".join(exclude_families)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    if proc.returncode != 0:
        raise RuntimeError(f"generator failed: {proc.stderr}")
    return out_dir


def prepare_dataset(
    data_dir: Path,
    name: str,
    *,
    weak_bridge_weight: float = 0.45,
    weak_bridge_days: float = 30.0,
    leiden_min_modularity: float = 0.15,
    alpha_eb: float = 48.0,
    seed: int = 42,
) -> PreparedDataset:
    """Read blind CSVs and compute Layers 1–4 deterministically."""
    raw_rows = read_applications_csv(data_dir / "applications.csv")
    labels_map = load_labels(data_dir / "labels.csv")
    compliant = [{c: r.get(c, "") for c in PERMITTED_COLUMNS} for r in raw_rows]
    er_rows = CausalEntityResolver().resolve_applications(
        compliant, preserve_order=True
    )
    graph_result = build_application_graph(
        er_rows,
        max_component_size=15,
        hub_threshold=40,
        weak_bridge_weight=weak_bridge_weight,
        weak_bridge_days=weak_bridge_days,
        enable_leiden=True,
        leiden_min_modularity=leiden_min_modularity,
        seed=seed,
    )
    feat_bundle = extract_feature_bundle(
        er_rows,
        graph_result.pruned_graph,
        pruned_hairball_nodes=graph_result.pruned_hairball_nodes,
        alpha_eb=alpha_eb,
    )
    app_ids = list(feat_bundle.features.index)
    y_true = np.array(
        [1 if aid in labels_map else 0 for aid in app_ids], dtype=np.int64
    )
    return PreparedDataset(
        name=name,
        app_ids=app_ids,
        er_rows=er_rows,
        graph_result=graph_result,
        features_df=feat_bundle.features,
        labels_map=labels_map,
        y_true=y_true,
        raw_rows=raw_rows,
    )


def run_union_find_baseline(ds: PreparedDataset) -> dict[str, Any]:
    """Replicate the exact starter-kit Union-Find baseline on ``ds``."""
    rows = ds.raw_rows
    n = len(rows)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_seen: dict[tuple[str, str], int] = {}
    for i, r in enumerate(rows):
        for field in ("device_id", "sim_hash", "payout_account_hash"):
            key = (field, r[field])
            if key in first_seen:
                parent[find(i)] = find(first_seen[key])
            else:
                first_seen[key] = i

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    app_ids: list[str] = []
    scores: list[float] = []
    rings: list[str] = []
    for i, r in enumerate(rows):
        g = groups[find(i)]
        size = len(g)
        app_ids.append(r["application_id"])
        scores.append(min(1.0, (size - 1) / 10.0))
        rings.append(f"G{min(g):05d}" if size >= 3 else "")

    df = pd.DataFrame(
        {"application_id": app_ids, "fraud_score": scores, "ring_id": rings}
    )
    return evaluate_predictions(df, ds.labels_map)


def score_and_eval(
    ds: PreparedDataset,
    booster: Any,
    meta: Mapping[str, Any],
    *,
    w_lgb: float = 0.75,
    ecod_mode: str = "right_tail",
    alpha: float = 0.30,
    steps: int = 2,
    tau: float = 0.55,
    enable_burst_clustering: bool = False,
) -> dict[str, Any]:
    """Run Layers 5–7 on a cached ``PreparedDataset`` and return PS-02 metrics."""
    model_res = score_applications(
        ds.features_df,
        booster=booster,
        meta=meta,
        w_lgb_override=w_lgb,
        ecod_mode_override=ecod_mode,
    )
    final_scores = propagate_scores(
        model_res.blended_scores,
        ds.app_ids,
        ds.graph_result.pruned_graph,
        alpha=alpha,
        steps=steps,
    )
    score_by_id = {aid: float(s) for aid, s in zip(ds.app_ids, final_scores)}

    cand_list: list[tuple[str, list[str], str]] = [
        (min(members), sorted(members), "graph")
        for members in ds.graph_result.clusters_by_id.values()
    ]
    if enable_burst_clustering:
        if ds.burst_clusters is None:
            ds.burst_clusters = cluster_isolated_bursts(
                ds.er_rows, ds.graph_result.pruned_graph
            )
        for members in ds.burst_clusters.values():
            cand_list.append((min(members), sorted(members), "isolated_burst"))
    cand_list.sort(key=lambda item: (item[0], item[2]))

    ring_id_by_app: dict[str, str] = {}
    ridx = 1
    for _, members, _ in cand_list:
        if len(members) < 3:
            continue
        m_scores = np.array([score_by_id[m] for m in members], dtype=np.float64)
        if float(np.percentile(m_scores, 75)) >= tau:
            rid = f"G{ridx:04d}"
            ridx += 1
            for m in members:
                ring_id_by_app[m] = rid

    df = pd.DataFrame(
        {
            "application_id": ds.app_ids,
            "fraud_score": final_scores,
            "ring_id": [ring_id_by_app.get(aid, "") for aid in ds.app_ids],
        }
    )
    return evaluate_predictions(df, ds.labels_map)


def _concat_datasets(datasets: Sequence[PreparedDataset]) -> tuple[pd.DataFrame, np.ndarray, list[int]]:
    X = pd.concat([d.features_df for d in datasets], axis=0, ignore_index=True)
    y = np.concatenate([d.y_true for d in datasets])
    groups = [len(d.y_true) for d in datasets]
    return X, y, groups


def _mean_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    keys = ("score", "recall_at_2pct_fpr", "ring_precision", "ring_recall")
    return {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}


def _train_fold_model(
    train_sets: Sequence[PreparedDataset],
    *,
    objective: str = "binary",
    num_boost_round: int = 250,
) -> tuple[Any, dict[str, Any]]:
    X_tr, y_tr, groups = _concat_datasets(train_sets)
    booster, cal = train_lgb_model(
        X_tr,
        y_tr,
        feature_columns=FEATURE_COLUMNS,
        objective=objective,
        groups=groups,
        num_boost_round=num_boost_round,
    )
    meta = {
        "feature_columns": list(FEATURE_COLUMNS),
        "monotone_constraints": dict(MONOTONE_CONSTRAINTS),
        "objective": objective,
        "blend_weight": 0.75,
        "ecod_mode": "right_tail",
        "rank_cal_a": cal["rank_cal_a"],
        "rank_cal_b": cal["rank_cal_b"],
    }
    return booster, meta


def _print_md_table(headers: list[str], rows: list[list[Any]]) -> None:
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        print("| " + " | ".join(str(x) for x in row) + " |")


def run_lofo(
    *,
    families: Sequence[str] = ALL_FAMILIES,
    train_seeds: Sequence[int] = (101, 102),
    eval_seed: int = 301,
    rows: int = 5000,
    fraud_ratio: float = 0.064,
    cache_dir: Path = Path("data/lofo_cache"),
    out_path: Path = Path("eval/lofo_report.json"),
) -> dict[str, Any]:
    """Run full LOFO CV and ablation study, returning structured report."""
    t_all = time.perf_counter()
    print(f"Preparing LOFO datasets in {cache_dir} (rows={rows}, train_seeds={list(train_seeds)}, eval_seed={eval_seed})...")

    # Mixed 7-family evaluation dataset (never seen in training).
    mixed_dir = generate_dataset_subprocess(
        cache_dir / f"eval_mixed_s{eval_seed}",
        rows=rows,
        fraud_ratio=fraud_ratio,
        seed=eval_seed,
    )
    mixed_ds = prepare_dataset(mixed_dir, f"mixed_s{eval_seed}")
    mixed_train_dirs = [
        generate_dataset_subprocess(
            cache_dir / f"train_mixed_s{s}",
            rows=rows,
            fraud_ratio=fraud_ratio,
            seed=s,
        )
        for s in train_seeds
    ]
    mixed_train_sets = [
        prepare_dataset(d, f"train_mixed_s{s}") for d, s in zip(mixed_train_dirs, train_seeds)
    ]

    # Per-family train (excluding F) & pure eval (only F) datasets.
    fold_train_sets: dict[str, list[PreparedDataset]] = {}
    fold_eval_sets: dict[str, PreparedDataset] = {}

    for fam in families:
        t_list: list[PreparedDataset] = []
        for s in train_seeds:
            tdir = generate_dataset_subprocess(
                cache_dir / f"train_no_{fam}_s{s}",
                rows=rows,
                fraud_ratio=fraud_ratio,
                seed=s,
                exclude_families=[fam],
            )
            t_list.append(prepare_dataset(tdir, f"no_{fam}_s{s}"))
        fold_train_sets[fam] = t_list

        others = [f for f in ALL_FAMILIES if f != fam]
        edir = generate_dataset_subprocess(
            cache_dir / f"eval_only_{fam}_s{eval_seed}",
            rows=rows,
            fraud_ratio=fraud_ratio,
            seed=eval_seed,
            exclude_families=others,
        )
        fold_eval_sets[fam] = prepare_dataset(edir, f"only_{fam}_s{eval_seed}")

    # Train fold binary models once and reuse across ablations.
    print("Training binary LOFO fold models...")
    fold_binary: dict[str, tuple[Any, dict[str, Any]]] = {}
    for fam in families:
        fold_binary[fam] = _train_fold_model(fold_train_sets[fam], objective="binary")

    mixed_booster, mixed_meta = _train_fold_model(mixed_train_sets, objective="binary")

    # 1. Main LOFO table + Union-Find baseline comparison.
    uf_by_fam: dict[str, dict[str, Any]] = {}
    full_by_fam: dict[str, dict[str, Any]] = {}
    lofo_rows_md: list[list[Any]] = []
    for fam in families:
        uf_m = run_union_find_baseline(fold_eval_sets[fam])
        full_m = score_and_eval(
            fold_eval_sets[fam],
            fold_binary[fam][0],
            fold_binary[fam][1],
            w_lgb=0.75,
            ecod_mode="right_tail",
            alpha=0.30,
            steps=2,
            tau=0.55,
            enable_burst_clustering=False,
        )
        uf_by_fam[fam] = uf_m
        full_by_fam[fam] = full_m
        lofo_rows_md.append([
            fam,
            f"{full_m['recall_at_2pct_fpr']:.3f}",
            f"{full_m['ring_precision']:.3f}",
            f"{full_m['ring_recall']:.3f}",
            f"{full_m['score']:.2f}",
            f"{uf_m['score']:.2f}",
            f"{full_m['score'] - uf_m['score']:+.2f}",
            f"{full_m['matched_rings']}/{full_m['true_rings']}",
            str(full_m["status_counts"]),
        ])

    uf_mean_all = _mean_metrics(list(uf_by_fam.values()))
    full_mean_all = _mean_metrics(list(full_by_fam.values()))
    base_fams_present = [f for f in BASE_FAMILIES if f in full_by_fam]
    full_mean_base = _mean_metrics([full_by_fam[f] for f in base_fams_present])
    uf_mean_base = _mean_metrics([uf_by_fam[f] for f in base_fams_present])

    mixed_uf = run_union_find_baseline(mixed_ds)
    mixed_full = score_and_eval(
        mixed_ds,
        mixed_booster,
        mixed_meta,
        w_lgb=0.75,
        ecod_mode="right_tail",
        alpha=0.30,
        steps=2,
        tau=0.55,
        enable_burst_clustering=False,
    )

    print("\n## LOFO Per-Family Results (Full Hybrid Pipeline vs. Exact Union-Find Baseline)\n")
    _print_md_table(
        ["Held-out Family", "Rec@2%FPR", "RingP", "RingR", "Score", "UF Base", "Delta", "Matched", "Status"],
        lofo_rows_md + [
            [
                "**Mean (5 base)**",
                f"{full_mean_base['recall_at_2pct_fpr']:.3f}",
                f"{full_mean_base['ring_precision']:.3f}",
                f"{full_mean_base['ring_recall']:.3f}",
                f"{full_mean_base['score']:.2f}",
                f"{uf_mean_base['score']:.2f}",
                f"{full_mean_base['score'] - uf_mean_base['score']:+.2f}",
                "-",
                "-",
            ],
            [
                "**Mean (all 7)**",
                f"{full_mean_all['recall_at_2pct_fpr']:.3f}",
                f"{full_mean_all['ring_precision']:.3f}",
                f"{full_mean_all['ring_recall']:.3f}",
                f"{full_mean_all['score']:.2f}",
                f"{uf_mean_all['score']:.2f}",
                f"{full_mean_all['score'] - uf_mean_all['score']:+.2f}",
                "-",
                "-",
            ],
            [
                "**Mixed 7-fam (in-dist)**",
                f"{mixed_full['recall_at_2pct_fpr']:.3f}",
                f"{mixed_full['ring_precision']:.3f}",
                f"{mixed_full['ring_recall']:.3f}",
                f"{mixed_full['score']:.2f}",
                f"{mixed_uf['score']:.2f}",
                f"{mixed_full['score'] - mixed_uf['score']:+.2f}",
                f"{mixed_full['matched_rings']}/{mixed_full['true_rings']}",
                str(mixed_full["status_counts"]),
            ],
        ],
    )

    def _eval_lofo_config(
        models: Mapping[str, tuple[Any, dict[str, Any]]],
        **kwargs: Any,
    ) -> dict[str, float]:
        per_fam = [
            score_and_eval(fold_eval_sets[f], models[f][0], models[f][1], **kwargs)
            for f in families
        ]
        return _mean_metrics(per_fam)

    # 2. Propagation ablation.
    prop_configs = [
        ("alpha=0.00 (no prop)", dict(alpha=0.0, steps=0)),
        ("steps=1, alpha=0.15", dict(alpha=0.15, steps=1)),
        ("steps=1, alpha=0.25", dict(alpha=0.25, steps=1)),
        ("steps=1, alpha=0.35", dict(alpha=0.35, steps=1)),
        ("steps=2, alpha=0.15", dict(alpha=0.15, steps=2)),
        ("steps=2, alpha=0.25", dict(alpha=0.25, steps=2)),
        ("steps=2, alpha=0.30", dict(alpha=0.30, steps=2)),
        ("steps=2, alpha=0.35", dict(alpha=0.35, steps=2)),
    ]
    prop_results: dict[str, dict[str, float]] = {}
    prop_md: list[list[Any]] = []
    for label, kw in prop_configs:
        m = _eval_lofo_config(fold_binary, w_lgb=0.75, ecod_mode="right_tail", tau=0.55, **kw)
        mm = score_and_eval(mixed_ds, mixed_booster, mixed_meta, w_lgb=0.75, ecod_mode="right_tail", tau=0.55, **kw)
        prop_results[label] = {**m, "mixed_score": mm["score"]}
        prop_md.append([label, f"{m['recall_at_2pct_fpr']:.4f}", f"{m['ring_precision']:.4f}", f"{m['ring_recall']:.4f}", f"{m['score']:.2f}", f"{mm['score']:.2f}"])

    print("\n## Ablation: Propagation (Smooth Diffusion)\n")
    _print_md_table(["Config", "LOFO Rec@2%", "LOFO RingP", "LOFO RingR", "LOFO Score", "Mixed Score"], prop_md)

    # 3. Scorer blend & ECOD tail mode ablation.
    scorer_configs = [
        ("LGB-only (w=1.0)", dict(w_lgb=1.0, ecod_mode="right_tail")),
        ("Hybrid (w=0.75, right_tail)", dict(w_lgb=0.75, ecod_mode="right_tail")),
        ("Hybrid (w=0.75, ecod_auto)", dict(w_lgb=0.75, ecod_mode="ecod_auto")),
        ("Hybrid (w=0.85, right_tail)", dict(w_lgb=0.85, ecod_mode="right_tail")),
        ("ECOD-only (w=0.0, right_tail)", dict(w_lgb=0.0, ecod_mode="right_tail")),
        ("ECOD-only (w=0.0, ecod_auto)", dict(w_lgb=0.0, ecod_mode="ecod_auto")),
    ]
    scorer_results: dict[str, dict[str, float]] = {}
    scorer_md: list[list[Any]] = []
    for label, kw in scorer_configs:
        m = _eval_lofo_config(fold_binary, alpha=0.30, steps=2, tau=0.55, **kw)
        mm = score_and_eval(mixed_ds, mixed_booster, mixed_meta, alpha=0.30, steps=2, tau=0.55, **kw)
        scorer_results[label] = {**m, "mixed_score": mm["score"]}
        scorer_md.append([label, f"{m['recall_at_2pct_fpr']:.4f}", f"{m['ring_precision']:.4f}", f"{m['ring_recall']:.4f}", f"{m['score']:.2f}", f"{mm['score']:.2f}"])

    print("\n## Ablation: Scorer Blend & ECOD Tail Mode\n")
    _print_md_table(["Config", "LOFO Rec@2%", "LOFO RingP", "LOFO RingR", "LOFO Score", "Mixed Score"], scorer_md)

    # 4. Objective ablation: binary vs lambdarank.
    print("\nTraining lambdarank LOFO fold models...")
    fold_rank: dict[str, tuple[Any, dict[str, Any]]] = {}
    for fam in families:
        fold_rank[fam] = _train_fold_model(fold_train_sets[fam], objective="lambdarank")
    mixed_rank_booster, mixed_rank_meta = _train_fold_model(mixed_train_sets, objective="lambdarank")

    obj_results: dict[str, dict[str, float]] = {}
    obj_md: list[list[Any]] = []
    for obj_name, fmodels, mboost, mmeta in (
        ("binary", fold_binary, mixed_booster, mixed_meta),
        ("lambdarank", fold_rank, mixed_rank_booster, mixed_rank_meta),
    ):
        m = _eval_lofo_config(fmodels, w_lgb=0.75, ecod_mode="right_tail", alpha=0.30, steps=2, tau=0.55)
        mm = score_and_eval(mixed_ds, mboost, mmeta, w_lgb=0.75, ecod_mode="right_tail", alpha=0.30, steps=2, tau=0.55)
        obj_results[obj_name] = {**m, "mixed_score": mm["score"]}
        obj_md.append([obj_name, f"{m['recall_at_2pct_fpr']:.4f}", f"{m['ring_precision']:.4f}", f"{m['ring_recall']:.4f}", f"{m['score']:.2f}", f"{mm['score']:.2f}"])

    print("\n## Ablation: LightGBM Objective (binary vs. lambdarank)\n")
    _print_md_table(["Objective", "LOFO Rec@2%", "LOFO RingP", "LOFO RingR", "LOFO Score", "Mixed Score"], obj_md)

    # 5. Burst clustering ablation (off vs on).
    burst_results: dict[str, Any] = {}
    burst_md: list[list[Any]] = []
    for flag in (False, True):
        m_all = _eval_lofo_config(
            fold_binary, w_lgb=0.75, ecod_mode="right_tail", alpha=0.30, steps=2, tau=0.55,
            enable_burst_clustering=flag,
        )
        m_cbb = (
            score_and_eval(
                fold_eval_sets["coordinated_branch_burst"],
                fold_binary["coordinated_branch_burst"][0],
                fold_binary["coordinated_branch_burst"][1],
                w_lgb=0.75, ecod_mode="right_tail", alpha=0.30, steps=2, tau=0.55,
                enable_burst_clustering=flag,
            )
            if "coordinated_branch_burst" in fold_eval_sets
            else {}
        )
        mm = score_and_eval(
            mixed_ds, mixed_booster, mixed_meta, w_lgb=0.75, ecod_mode="right_tail", alpha=0.30, steps=2, tau=0.55,
            enable_burst_clustering=flag,
        )
        key = "on" if flag else "off"
        burst_results[key] = {
            "lofo_mean": m_all,
            "coordinated_branch_burst": {
                k: m_cbb.get(k, 0.0) for k in ("score", "recall_at_2pct_fpr", "ring_precision", "ring_recall")
            },
            "mixed": {
                k: mm[k] for k in ("score", "recall_at_2pct_fpr", "ring_precision", "ring_recall", "false_positive_ring_count")
            },
        }
        burst_md.append([
            f"burst={key}",
            f"{m_all['ring_precision']:.4f}",
            f"{m_all['ring_recall']:.4f}",
            f"{m_all['score']:.2f}",
            f"{m_cbb.get('ring_precision', 0.0):.3f}/{m_cbb.get('ring_recall', 0.0):.3f}",
            f"{mm['ring_precision']:.4f}",
            f"{mm['ring_recall']:.4f}",
            f"{mm['score']:.2f}",
        ])

    print("\n## Ablation: Experimental Degree-0 Burst Clustering\n")
    _print_md_table(
        ["Setting", "LOFO RingP", "LOFO RingR", "LOFO Score", "CBB P/R", "Mixed RingP", "Mixed RingR", "Mixed Score"],
        burst_md,
    )

    # 6. Tau threshold sweep.
    tau_values = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    tau_results: dict[str, dict[str, float]] = {}
    tau_md: list[list[Any]] = []
    for tau in tau_values:
        m = _eval_lofo_config(fold_binary, w_lgb=0.75, ecod_mode="right_tail", alpha=0.30, steps=2, tau=tau)
        mm = score_and_eval(mixed_ds, mixed_booster, mixed_meta, w_lgb=0.75, ecod_mode="right_tail", alpha=0.30, steps=2, tau=tau)
        tau_results[f"{tau:.2f}"] = {**m, "mixed_ring_p": mm["ring_precision"], "mixed_ring_r": mm["ring_recall"], "mixed_score": mm["score"]}
        tau_md.append([f"{tau:.2f}", f"{m['ring_precision']:.4f}", f"{m['ring_recall']:.4f}", f"{m['score']:.2f}", f"{mm['ring_precision']:.4f}", f"{mm['ring_recall']:.4f}", f"{mm['score']:.2f}"])

    print("\n## Sweep: Cluster Risk Gate `tau`\n")
    _print_md_table(["tau", "LOFO RingP", "LOFO RingR", "LOFO Score", "Mixed RingP", "Mixed RingR", "Mixed Score"], tau_md)

    # 7. Weak-bridge pruning sensitivity on mixed dataset + pruned edge count check.
    print("\nRunning weak-bridge sensitivity sweep on mixed evaluation set...")
    bridge_results: dict[str, dict[str, Any]] = {}
    bridge_md: list[list[Any]] = []
    for w_thr, d_thr in ((0.40, 30.0), (0.45, 30.0), (0.55, 25.0), (0.65, 21.0), (0.45, 45.0)):
        b_ds = prepare_dataset(
            mixed_dir,
            f"mixed_w{w_thr}_d{d_thr}",
            weak_bridge_weight=w_thr,
            weak_bridge_days=d_thr,
        )
        bm = score_and_eval(b_ds, mixed_booster, mixed_meta, w_lgb=0.75, ecod_mode="right_tail", alpha=0.30, steps=2, tau=0.55)
        key = f"w={w_thr:.2f},d={int(d_thr)}"
        bridge_results[key] = {
            "score": bm["score"],
            "recall_at_2pct_fpr": bm["recall_at_2pct_fpr"],
            "ring_precision": bm["ring_precision"],
            "ring_recall": bm["ring_recall"],
            "pruned_edges": len(b_ds.graph_result.pruned_edges_log),
            "status_counts": bm["status_counts"],
        }
        bridge_md.append([
            key,
            len(b_ds.graph_result.pruned_edges_log),
            f"{bm['recall_at_2pct_fpr']:.4f}",
            f"{bm['ring_precision']:.4f}",
            f"{bm['ring_recall']:.4f}",
            f"{bm['score']:.2f}",
            str(bm["status_counts"]),
        ])

    print("\n## Sensitivity: Weak-Bridge Pruning Threshold (Mixed 7-Family Eval)\n")
    _print_md_table(["Threshold", "Pruned Edges", "Rec@2%", "RingP", "RingR", "Score", "Status"], bridge_md)

    elapsed_s = round(time.perf_counter() - t_all, 2)
    report: dict[str, Any] = {
        "meta": {
            "families": list(families),
            "train_seeds": list(train_seeds),
            "eval_seed": eval_seed,
            "rows": rows,
            "fraud_ratio": fraud_ratio,
            "elapsed_sec": elapsed_s,
        },
        "lofo_per_family": {
            fam: {
                "hybrid": {k: full_by_fam[fam][k] for k in ("score", "recall_at_2pct_fpr", "ring_precision", "ring_recall", "matched_rings", "true_rings", "predicted_rings", "status_counts")},
                "union_find_baseline": {k: uf_by_fam[fam][k] for k in ("score", "recall_at_2pct_fpr", "ring_precision", "ring_recall", "matched_rings", "true_rings", "predicted_rings", "status_counts")},
            }
            for fam in families
        },
        "lofo_summary": {
            "hybrid_mean_base5": full_mean_base,
            "union_find_mean_base5": uf_mean_base,
            "hybrid_mean_all7": full_mean_all,
            "union_find_mean_all7": uf_mean_all,
            "mixed_hybrid": {k: mixed_full[k] for k in ("score", "recall_at_2pct_fpr", "ring_precision", "ring_recall", "matched_rings", "true_rings", "predicted_rings", "status_counts")},
            "mixed_union_find": {k: mixed_uf[k] for k in ("score", "recall_at_2pct_fpr", "ring_precision", "ring_recall", "matched_rings", "true_rings", "predicted_rings", "status_counts")},
        },
        "ablations": {
            "propagation": prop_results,
            "scorer_blend_and_ecod": scorer_results,
            "objective": obj_results,
            "burst_clustering": burst_results,
            "tau_sweep": tau_results,
            "weak_bridge_sensitivity": bridge_results,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved LOFO report to {out_path} in {elapsed_s:.1f}s.")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Run LOFO CV and ablations for PS-02.")
    ap.add_argument("--families", default=",".join(ALL_FAMILIES))
    ap.add_argument("--train-seeds", default="101,102")
    ap.add_argument("--eval-seed", type=int, default=301)
    ap.add_argument("--rows", type=int, default=5000)
    ap.add_argument("--fraud-ratio", type=float, default=0.064)
    ap.add_argument("--cache-dir", default="data/lofo_cache")
    ap.add_argument("--out", default="eval/lofo_report.json")
    args = ap.parse_args()

    fams = [x.strip() for x in args.families.split(",") if x.strip()]
    tseeds = [int(x.strip()) for x in args.train_seeds.split(",") if x.strip()]
    run_lofo(
        families=fams,
        train_seeds=tseeds,
        eval_seed=args.eval_seed,
        rows=args.rows,
        fraud_ratio=args.fraud_ratio,
        cache_dir=Path(args.cache_dir),
        out_path=Path(args.out),
    )


if __name__ == "__main__":
    main()
