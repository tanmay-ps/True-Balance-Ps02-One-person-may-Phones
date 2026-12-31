"""Exact PS-02 competition metric evaluator and ring diagnostics.

Metric formula (0–100):
    score = 50 * Recall@2%FPR + 25 * Ring Precision + 25 * Ring Recall

A predicted cluster matches a true ring when their Jaccard overlap is >= 0.5
(resolved deterministically via greedy 1-to-1 max-Jaccard matching).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve


def load_labels(labels_path: str | Path) -> dict[str, str]:
    """Load ``labels.csv`` into ``{application_id: ring_id}``."""
    labels: dict[str, str] = {}
    with Path(labels_path).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            aid = row["application_id"].strip()
            rid = row["ring_id"].strip()
            if aid and rid:
                labels[aid] = rid
    return labels


def load_scores(scores_path: str | Path) -> pd.DataFrame:
    """Load ``scores.csv`` preserving exact ``ring_id`` strings."""
    df = pd.read_csv(scores_path, dtype={"application_id": str, "ring_id": str})
    expected = ["application_id", "fraud_score", "ring_id"]
    if list(df.columns) != expected:
        raise ValueError(f"Expected columns {expected}, got {list(df.columns)}")
    df["application_id"] = df["application_id"].fillna("").astype(str).str.strip()
    df["ring_id"] = df["ring_id"].fillna("").astype(str).str.strip()
    df["fraud_score"] = df["fraud_score"].astype(float)
    return df


def compute_recall_at_fpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    max_fpr: float = 0.02,
) -> tuple[float, float, float]:
    """Compute exact ``Recall@max_fpr`` via ROC curve (tie-safe).

    Returns ``(recall, actual_fpr, threshold)``.
    """
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0:
        return 1.0, 0.0, 1.0
    if n_neg == 0:
        return 1.0, 0.0, float(np.min(s))

    fpr, tpr, thresholds = roc_curve(y, s, drop_intermediate=False)
    valid = np.where(fpr <= max_fpr + 1e-12)[0]
    if len(valid) == 0:
        return 0.0, 0.0, float(np.max(s)) + 1.0
    best_idx = int(valid[np.argmax(tpr[valid])])
    return float(tpr[best_idx]), float(fpr[best_idx]), float(thresholds[best_idx])


def evaluate_predictions(
    scores_df: pd.DataFrame,
    labels_map: Mapping[str, str],
    *,
    jaccard_threshold: float = 0.5,
    max_fpr: float = 0.02,
    family_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Compute exact PS-02 score and per-ring diagnostic breakdown."""
    app_ids = scores_df["application_id"].astype(str).tolist()
    y_score = scores_df["fraud_score"].to_numpy(dtype=np.float64)
    pred_ring_col = scores_df["ring_id"].fillna("").astype(str).tolist()

    if len(app_ids) != len(set(app_ids)):
        raise ValueError("Duplicate application_id detected in scores.")
    if not np.all(np.isfinite(y_score)):
        raise ValueError("Non-finite fraud_score detected in scores.")
    if np.any(y_score < 0.0) or np.any(y_score > 1.0):
        raise ValueError("fraud_score outside [0.0, 1.0] detected in scores.")

    app_set = set(app_ids)
    missing_labeled = [aid for aid in labels_map if aid not in app_set]
    if missing_labeled:
        raise ValueError(
            f"Scores missing {len(missing_labeled)} labeled application_ids."
        )

    y_true = np.array([1 if aid in labels_map else 0 for aid in app_ids], dtype=np.int64)
    recall, actual_fpr, threshold = compute_recall_at_fpr(
        y_true, y_score, max_fpr=max_fpr
    )

    true_rings: dict[str, set[str]] = defaultdict(set)
    for aid, rid in labels_map.items():
        true_rings[rid].add(aid)

    pred_rings: dict[str, set[str]] = defaultdict(set)
    for aid, rid in zip(app_ids, pred_ring_col):
        if rid:
            pred_rings[rid].add(aid)

    # Candidate pairs with Jaccard >= threshold (deterministic greedy 1-to-1 matching).
    candidates: list[tuple[float, str, str]] = []
    for p_id in sorted(pred_rings.keys()):
        p_set = pred_rings[p_id]
        for t_id in sorted(true_rings.keys()):
            t_set = true_rings[t_id]
            inter = len(p_set & t_set)
            if inter == 0:
                continue
            union = len(p_set | t_set)
            jacc = inter / float(union)
            if jacc >= jaccard_threshold:
                candidates.append((jacc, p_id, t_id))

    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    matched_pred: dict[str, tuple[str, float]] = {}
    matched_true: dict[str, tuple[str, float]] = {}
    for jacc, p_id, t_id in candidates:
        if p_id in matched_pred or t_id in matched_true:
            continue
        matched_pred[p_id] = (t_id, jacc)
        matched_true[t_id] = (p_id, jacc)

    n_matched = len(matched_true)
    n_pred = len(pred_rings)
    n_true = len(true_rings)

    ring_precision = (
        float(n_matched) / float(n_pred)
        if n_pred > 0
        else (1.0 if n_true == 0 else 0.0)
    )
    ring_recall = float(n_matched) / float(n_true) if n_true > 0 else 1.0
    total_score = 50.0 * recall + 25.0 * ring_precision + 25.0 * ring_recall

    # Per-ring diagnostics.
    score_by_id = dict(zip(app_ids, y_score))
    ring_diagnostics: list[dict[str, Any]] = []
    status_counts: dict[str, int] = {
        "matched": 0,
        "fragmented": 0,
        "over_merged": 0,
        "missed": 0,
    }
    family_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for t_id in sorted(true_rings.keys()):
        t_set = true_rings[t_id]
        overlaps: list[tuple[float, int, str, int]] = []
        for p_id in sorted(pred_rings.keys()):
            p_set = pred_rings[p_id]
            inter = len(t_set & p_set)
            if inter > 0:
                jacc = inter / float(len(t_set | p_set))
                overlaps.append((jacc, inter, p_id, len(p_set)))
        overlaps.sort(key=lambda item: (-item[0], -item[1], item[2]))

        if t_id in matched_true:
            best_pred_id, best_jacc = matched_true[t_id]
            status = "matched"
        elif not overlaps:
            best_pred_id, best_jacc = "", 0.0
            status = "missed"
        else:
            best_jacc, best_inter, best_pred_id, best_pred_size = overlaps[0]
            if best_pred_size > 1.5 * len(t_set) and best_inter >= 0.5 * len(t_set):
                status = "over_merged"
            elif len(overlaps) >= 2:
                status = "fragmented"
            else:
                status = "missed"

        status_counts[status] += 1
        member_hits = sum(1 for m in t_set if score_by_id[m] >= threshold)
        rec_entry = {
            "true_ring_id": t_id,
            "size": len(t_set),
            "best_pred_ring_id": best_pred_id,
            "best_jaccard": round(best_jacc, 4),
            "num_overlapping_preds": len(overlaps),
            "member_recall_at_2pct": round(member_hits / float(len(t_set)), 4),
            "status": status,
        }
        if family_map and t_id in family_map:
            fam = family_map[t_id]
            rec_entry["family"] = fam
            family_buckets[fam].append(rec_entry)
        ring_diagnostics.append(rec_entry)

    false_positive_rings = [
        {"pred_ring_id": p_id, "size": len(pred_rings[p_id])}
        for p_id in sorted(pred_rings.keys())
        if p_id not in matched_pred
    ]

    per_family: dict[str, dict[str, Any]] = {}
    for fam in sorted(family_buckets.keys()):
        items = family_buckets[fam]
        n_f = len(items)
        matched_f = sum(1 for x in items if x["status"] == "matched")
        app_tot = sum(x["size"] for x in items)
        app_rec_weighted = (
            sum(x["member_recall_at_2pct"] * x["size"] for x in items) / float(app_tot)
            if app_tot > 0
            else 0.0
        )
        per_family[fam] = {
            "num_rings": n_f,
            "num_apps": app_tot,
            "matched_rings": matched_f,
            "ring_recall": round(matched_f / float(n_f), 4) if n_f > 0 else 0.0,
            "mean_best_jaccard": round(
                float(np.mean([x["best_jaccard"] for x in items])), 4
            ),
            "recall_at_2pct_fpr": round(app_rec_weighted, 4),
        }

    return {
        "score": round(total_score, 4),
        "recall_at_2pct_fpr": round(recall, 4),
        "actual_fpr": round(actual_fpr, 5),
        "score_threshold": round(threshold, 6),
        "ring_precision": round(ring_precision, 4),
        "ring_recall": round(ring_recall, 4),
        "matched_rings": n_matched,
        "predicted_rings": n_pred,
        "true_rings": n_true,
        "status_counts": status_counts,
        "false_positive_ring_count": len(false_positive_rings),
        "false_positive_rings": false_positive_rings[:20],
        "per_family": per_family,
        "ring_diagnostics": ring_diagnostics,
    }


def evaluate_files(
    scores_path: str | Path,
    labels_path: str | Path,
    *,
    family_map_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load CSV files and return exact PS-02 evaluation metrics."""
    scores_df = load_scores(scores_path)
    labels_map = load_labels(labels_path)
    family_map: dict[str, str] | None = None
    if family_map_path is not None:
        with Path(family_map_path).open(encoding="utf-8") as f:
            family_map = json.load(f)
    return evaluate_predictions(scores_df, labels_map, family_map=family_map)


def print_evaluation_summary(metrics: Mapping[str, Any], *, title: str = "Evaluation") -> None:
    """Print concise human-readable metric summary and per-ring status."""
    print(f"=== {title} ===")
    print(
        f"Score: {metrics['score']:.2f} / 100  "
        f"(Recall@2%FPR={metrics['recall_at_2pct_fpr']:.4f} [actual FPR={metrics['actual_fpr']:.4f}, thr={metrics['score_threshold']:.4f}], "
        f"RingP={metrics['ring_precision']:.4f}, RingR={metrics['ring_recall']:.4f})"
    )
    print(
        f"Rings: matched={metrics['matched_rings']} / true={metrics['true_rings']} "
        f"(predicted={metrics['predicted_rings']}, FP rings={metrics['false_positive_ring_count']}) "
        f"status={metrics['status_counts']}"
    )
    if metrics.get("per_family"):
        print("\n| Family | Rings | Apps | Matched | RingR | Mean Jaccard | Recall@2%FPR |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for fam, info in metrics["per_family"].items():
            print(
                f"| {fam} | {info['num_rings']} | {info['num_apps']} | {info['matched_rings']} | "
                f"{info['ring_recall']:.3f} | {info['mean_best_jaccard']:.3f} | {info['recall_at_2pct_fpr']:.3f} |"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate PS-02 scores.csv against labels.csv.")
    ap.add_argument("--scores", required=True, help="Path to scores.csv")
    ap.add_argument("--labels", required=True, help="Path to labels.csv")
    ap.add_argument("--family-map", default=None, help="Optional JSON mapping ring_id -> attack_family")
    ap.add_argument("--out", default=None, help="Optional JSON output report path")
    ap.add_argument("--show-rings", action="store_true", help="Print per-ring diagnostics table")
    args = ap.parse_args()

    metrics = evaluate_files(
        args.scores,
        args.labels,
        family_map_path=args.family_map,
    )
    print_evaluation_summary(metrics, title=f"{args.scores} vs {args.labels}")
    if args.show_rings:
        print("\n| True Ring | Size | Best Pred | Jaccard | Overlaps | Rec@2% | Status |")
        print("| --- | ---: | --- | ---: | ---: | ---: | --- |")
        for r in metrics["ring_diagnostics"]:
            print(
                f"| {r['true_ring_id']} | {r['size']} | {r['best_pred_ring_id'] or '-'} | "
                f"{r['best_jaccard']:.3f} | {r['num_overlapping_preds']} | "
                f"{r['member_recall_at_2pct']:.3f} | {r['status']} |"
            )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
