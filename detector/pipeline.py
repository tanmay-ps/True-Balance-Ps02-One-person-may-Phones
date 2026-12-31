"""Layer 7: End-to-end orchestration, ring gating & Analyst Ring View export.

Reads strictly the 11 compliant input columns from ``applications.csv``, runs
Layers 1–7 deterministically, writes ``scores.csv`` with exact header
``application_id,fraud_score,ring_id``, and optionally exports compact
explainability JSON (exact LightGBM TreeSHAP + ECOD drivers + Poisson burst
surprise + bipartite entity links).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import networkx as nx
import numpy as np
import pandas as pd

from detector.er import PERMITTED_COLUMNS, CausalEntityResolver
from detector.features import FEATURE_COLUMNS, extract_feature_bundle
from detector.graph import GraphBuildResult, build_application_graph
from detector.model import (
    DEFAULT_MODEL_DIR,
    ECODResult,
    load_artifacts,
    predict_lgb_shap,
    score_applications,
)
from detector.propagate import cluster_isolated_bursts, propagate_scores

OUTPUT_COLUMNS: tuple[str, str, str] = ("application_id", "fraud_score", "ring_id")


@dataclass
class PipelineResult:
    """Structured result returned by ``run_pipeline_on_rows``."""

    scores_df: pd.DataFrame
    timings_ms: dict[str, float]
    model_mode: str
    graph_result: GraphBuildResult
    features_df: pd.DataFrame
    explanations: dict[str, Any] | None
    config: dict[str, Any]


def read_applications_csv(input_path: str | Path) -> list[dict[str, str]]:
    """Read strictly the 11 permitted columns from ``applications.csv``."""
    path = Path(input_path)
    rows: list[dict[str, str]] = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV or missing header: {path}")
        missing = [c for c in PERMITTED_COLUMNS if c not in reader.fieldnames]
        if missing:
            raise ValueError(
                f"Input CSV missing required compliant columns: {missing}"
            )
        seen_ids: set[str] = set()
        for raw in reader:
            row = {col: raw.get(col, "") for col in PERMITTED_COLUMNS}
            aid = row["application_id"].strip()
            if not aid:
                raise ValueError("Encountered empty 'application_id'")
            if aid in seen_ids:
                raise ValueError(f"Duplicate 'application_id': {aid!r}")
            seen_ids.add(aid)
            rows.append(row)
    return rows


def write_scores_csv(scores_df: pd.DataFrame, output_path: str | Path) -> None:
    """Write validated ``scores.csv`` with exact header and finite floats."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(OUTPUT_COLUMNS)
        for row in scores_df.itertuples(index=False):
            score_val = float(row.fraud_score)
            if not np.isfinite(score_val):
                score_val = 0.0
            score_val = max(0.0, min(1.0, score_val))
            ring_val = "" if row.ring_id is None else str(row.ring_id)
            writer.writerow([str(row.application_id), f"{score_val:.6f}", ring_val])


def _build_explanations(
    *,
    flagged_rings: list[tuple[str, list[str], float, str]],
    diagnostics: Mapping[str, Mapping[str, Any]],
    pruned_graph: nx.Graph,
    features_df: pd.DataFrame,
    ecod_result: ECODResult,
    booster: lgb.Booster | None,
    feature_columns: Sequence[str],
    model_mode: str,
    config: Mapping[str, Any],
    timings_ms: Mapping[str, float],
    n_rows: int,
) -> dict[str, Any]:
    id_to_pos = {str(aid): i for i, aid in enumerate(features_df.index)}
    shap_mat: np.ndarray | None = None
    if booster is not None and flagged_rings:
        ring_app_ids: list[str] = []
        for _, members, _, _ in flagged_rings:
            ring_app_ids.extend(members)
        if ring_app_ids:
            shap_sub = predict_lgb_shap(
                booster,
                features_df.loc[ring_app_ids],
                feature_columns=feature_columns,
            )
            shap_by_id = {
                aid: shap_sub[idx] for idx, aid in enumerate(ring_app_ids)
            }
            shap_mat = shap_sub
        else:
            shap_by_id = {}
    else:
        shap_by_id = {}

    del shap_mat

    rings_out: list[dict[str, Any]] = []
    for ring_id, members, cluster_risk, source in flagged_rings:
        sorted_members = sorted(members)
        member_set = set(sorted_members)
        timestamps = [
            datetime.fromisoformat(str(diagnostics[m]["ts"]))
            for m in sorted_members
        ]
        start_ts = min(timestamps)
        end_ts = max(timestamps)
        span_mins = round((end_ts - start_ts).total_seconds() / 60.0, 2)

        bipartite_edges: list[dict[str, str]] = []
        entity_members: dict[str, dict[str, set[str]]] = {
            "device": {},
            "sim": {},
            "account": {},
            "person": {},
        }
        for m in sorted_members:
            diag = diagnostics[m]
            for kind, key in (
                ("device", "res_device_id"),
                ("sim", "res_sim_id"),
                ("account", "res_account_id"),
                ("person", "res_person_id"),
            ):
                ent_id = str(diag.get(key, ""))
                if ent_id:
                    bipartite_edges.append(
                        {"application_id": m, "entity_type": kind, "entity_id": ent_id}
                    )
                    entity_members[kind].setdefault(ent_id, set()).add(m)

        shared_counts = {
            kind: sum(1 for apps in mapping.values() if len(apps) >= 2)
            for kind, mapping in entity_members.items()
        }

        # Max Poisson burst surprise (branch & PIN) across ring members.
        max_b = max(
            (diagnostics[m]["branch_burst"] for m in sorted_members),
            key=lambda d: d["surprise"],
        )
        max_p = max(
            (diagnostics[m]["pin_burst"] for m in sorted_members),
            key=lambda d: d["surprise"],
        )

        # Top LightGBM TreeSHAP positive contributors averaged over ring members.
        top_lgb: list[dict[str, Any]] = []
        if shap_by_id:
            mean_shap = np.mean(
                np.vstack([shap_by_id[m] for m in sorted_members]), axis=0
            )
            order = np.argsort(-mean_shap)
            for idx in order[:5]:
                val = float(mean_shap[idx])
                if val <= 0.0 and top_lgb:
                    break
                top_lgb.append(
                    {"feature": str(feature_columns[idx]), "mean_shap": round(val, 4)}
                )

        # Top ECOD drivers averaged over ring members.
        top_ecod: list[dict[str, Any]] = []
        if len(ecod_result.feature_names) > 0:
            idxs = [id_to_pos[m] for m in sorted_members]
            mean_ecod = np.mean(ecod_result.contributions[idxs], axis=0)
            eorder = np.argsort(-mean_ecod)
            for idx in eorder[:3]:
                top_ecod.append(
                    {
                        "feature": str(ecod_result.feature_names[idx]),
                        "mean_neg_log_p": round(float(mean_ecod[idx]), 4),
                    }
                )

        # Graph edge summary inside ring.
        edge_types_seen: set[str] = set()
        for u in sorted_members:
            if pruned_graph.has_node(u):
                for v in pruned_graph.neighbors(u):
                    if v in member_set and u < v:
                        edge_types_seen.update(pruned_graph[u][v]["anchor_types"])

        shared_parts = [
            f"{cnt} shared {kind}{'s' if cnt != 1 else ''}"
            for kind, cnt in shared_counts.items()
            if cnt > 0
        ]
        if shared_parts:
            link_phrase = ", ".join(shared_parts)
        elif source == "isolated_burst":
            link_phrase = "zero shared hard anchors (co-timed branch/PIN burst)"
        else:
            link_phrase = "linked canonical anchors"

        top_driver = (
            top_lgb[0]["feature"]
            if top_lgb
            else (top_ecod[0]["feature"] if top_ecod else "risk_score")
        )
        burst_clause = (
            f"peak branch burst {max_b['observed']} vs {max_b['expected']:.3f} expected "
            f"(surprise {max_b['surprise']:.2f})"
            if max_b["surprise"] >= 2.0
            else f"max branch surprise {max_b['surprise']:.2f}"
        )
        summary_sentence = (
            f"{ring_id} flags {len(sorted_members)} applications over {span_mins:.0f} min "
            f"(p75 risk {cluster_risk:.2f}) via {link_phrase}; {burst_clause}; "
            f"top driver: {top_driver}."
        )

        rings_out.append(
            {
                "ring_id": ring_id,
                "source": source,
                "size": len(sorted_members),
                "cluster_risk_p75": round(float(cluster_risk), 6),
                "member_ids": sorted_members,
                "start_ts": start_ts.isoformat(),
                "end_ts": end_ts.isoformat(),
                "time_span_mins": span_mins,
                "shared_entity_counts": shared_counts,
                "edge_anchor_types": sorted(edge_types_seen),
                "bipartite_edges": bipartite_edges,
                "max_branch_poisson_surprise": max_b,
                "max_pin_poisson_surprise": max_p,
                "top_lgb_contributors": top_lgb,
                "top_ecod_drivers": top_ecod,
                "plain_english_summary": summary_sentence,
            }
        )

    flagged_apps = sum(r["size"] for r in rings_out)
    return {
        "summary": {
            "total_applications": n_rows,
            "flagged_ring_count": len(rings_out),
            "flagged_application_count": flagged_apps,
            "model_mode": model_mode,
            "config": dict(config),
            "timings_ms": {k: round(float(v), 2) for k, v in timings_ms.items()},
        },
        "rings": rings_out,
    }


def run_pipeline_on_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    booster: lgb.Booster | None = None,
    meta: Mapping[str, Any] | None = None,
    enable_burst_clustering: bool = False,
    export_explanations: bool = False,
    tau_override: float | None = None,
    alpha_override: float | None = None,
    steps_override: int | None = None,
    w_lgb_override: float | None = None,
    ecod_mode_override: str | None = None,
    weak_bridge_weight_override: float | None = None,
    weak_bridge_days_override: float | None = None,
    leiden_min_modularity_override: float | None = None,
    seed: int = 42,
) -> PipelineResult:
    """Run Layers 1–7 deterministically on compliant application rows."""
    t_start = time.perf_counter()
    timings_ms: dict[str, float] = {}

    # Load model metadata up front so graph/feature hyperparameters align.
    active_booster = booster
    loaded_meta: dict[str, Any] = dict(meta) if meta is not None else {}
    if active_booster is None and meta is None:
        active_booster, loaded_meta = load_artifacts(model_dir)

    alpha_eb = float(loaded_meta.get("alpha_eb", 48.0))
    alpha_prop = float(
        loaded_meta.get("alpha", 0.30) if alpha_override is None else alpha_override
    )
    prop_steps = int(
        loaded_meta.get("propagate_steps", 2)
        if steps_override is None
        else steps_override
    )
    tau = float(loaded_meta.get("tau", 0.55) if tau_override is None else tau_override)
    weak_w = float(
        loaded_meta.get("weak_bridge_weight", 0.45)
        if weak_bridge_weight_override is None
        else weak_bridge_weight_override
    )
    weak_days = float(
        loaded_meta.get("weak_bridge_days", 30.0)
        if weak_bridge_days_override is None
        else weak_bridge_days_override
    )
    leiden_min_mod = float(
        loaded_meta.get("leiden_min_modularity", 0.15)
        if leiden_min_modularity_override is None
        else leiden_min_modularity_override
    )
    feat_cols = list(loaded_meta.get("feature_columns", FEATURE_COLUMNS))

    # Strip any non-permitted keys strictly before ER ingestion.
    compliant_rows = [
        {col: r.get(col, "") for col in PERMITTED_COLUMNS} for r in rows
    ]
    input_ids = [str(r["application_id"]).strip() for r in compliant_rows]

    # Layer 1 & 2: Causal Entity Resolution (Spec V3.1)
    t0 = time.perf_counter()
    er_rows = CausalEntityResolver().resolve_applications(
        compliant_rows, preserve_order=True
    )
    timings_ms["er"] = (time.perf_counter() - t0) * 1000.0

    # Layer 3: Weighted Application Graph & Anti-Hairball Clustering
    t0 = time.perf_counter()
    graph_result = build_application_graph(
        er_rows,
        max_component_size=15,
        hub_threshold=40,
        weak_bridge_weight=weak_w,
        weak_bridge_days=weak_days,
        enable_leiden=True,
        leiden_min_modularity=leiden_min_mod,
        seed=seed,
    )
    timings_ms["graph"] = (time.perf_counter() - t0) * 1000.0

    # Layer 4: 3-Tier Deterministic Feature Matrix + Poisson Scan Stats
    t0 = time.perf_counter()
    feat_bundle = extract_feature_bundle(
        er_rows,
        graph_result.pruned_graph,
        pruned_hairball_nodes=graph_result.pruned_hairball_nodes,
        alpha_eb=alpha_eb,
    )
    features_df = feat_bundle.features
    timings_ms["features"] = (time.perf_counter() - t0) * 1000.0

    # Layer 5: Hybrid Base Risk Scorer (Monotonic LightGBM + ECOD)
    t0 = time.perf_counter()
    model_result = score_applications(
        features_df,
        model_dir=model_dir,
        booster=active_booster,
        meta=loaded_meta,
        w_lgb_override=w_lgb_override,
        ecod_mode_override=ecod_mode_override,
    )
    timings_ms["model"] = (time.perf_counter() - t0) * 1000.0

    # Layer 6: Smooth Score Diffusion (+ optional isolated burst clustering)
    t0 = time.perf_counter()
    ordered_ids = list(features_df.index)
    final_scores = propagate_scores(
        model_result.blended_scores,
        ordered_ids,
        graph_result.pruned_graph,
        alpha=alpha_prop,
        steps=prop_steps,
    )
    burst_clusters: dict[str, list[str]] = {}
    if enable_burst_clustering:
        burst_clusters = cluster_isolated_bursts(er_rows, graph_result.pruned_graph)
    timings_ms["propagate"] = (time.perf_counter() - t0) * 1000.0

    # Layer 7: Component Risk Gating (size >= 3 and p75 >= tau)
    t0 = time.perf_counter()
    score_by_id = {aid: float(s) for aid, s in zip(ordered_ids, final_scores)}
    candidate_list: list[tuple[str, list[str], str]] = [
        (min(members), sorted(members), "graph")
        for members in graph_result.clusters_by_id.values()
    ]
    for members in burst_clusters.values():
        candidate_list.append((min(members), sorted(members), "isolated_burst"))
    candidate_list.sort(key=lambda item: (item[0], item[2]))

    ring_id_by_app: dict[str, str] = {}
    flagged_rings: list[tuple[str, list[str], float, str]] = []
    ring_idx = 1
    for _, members, source in candidate_list:
        if len(members) < 3:
            continue
        member_scores = np.array([score_by_id[m] for m in members], dtype=np.float64)
        cluster_risk = float(np.percentile(member_scores, 75))
        if cluster_risk >= tau:
            ring_id = f"G{ring_idx:04d}"
            ring_idx += 1
            flagged_rings.append((ring_id, members, cluster_risk, source))
            for m in members:
                ring_id_by_app[m] = ring_id

    scores_df = pd.DataFrame(
        {
            "application_id": input_ids,
            "fraud_score": [score_by_id[aid] for aid in input_ids],
            "ring_id": [ring_id_by_app.get(aid, "") for aid in input_ids],
        }
    )
    timings_ms["gating"] = (time.perf_counter() - t0) * 1000.0
    timings_ms["total"] = (time.perf_counter() - t_start) * 1000.0

    config = {
        "alpha": alpha_prop,
        "propagate_steps": prop_steps,
        "tau": tau,
        "w_lgb": float(
            loaded_meta.get("blend_weight", 0.75)
            if w_lgb_override is None
            else w_lgb_override
        ),
        "ecod_mode": ecod_mode_override or str(loaded_meta.get("ecod_mode", "right_tail")),
        "weak_bridge_weight": weak_w,
        "weak_bridge_days": weak_days,
        "leiden_min_modularity": leiden_min_mod,
        "enable_burst_clustering": bool(enable_burst_clustering),
        "community_backend": graph_result.community_backend,
    }

    explanations: dict[str, Any] | None = None
    if export_explanations:
        explanations = _build_explanations(
            flagged_rings=flagged_rings,
            diagnostics=feat_bundle.diagnostics,
            pruned_graph=graph_result.pruned_graph,
            features_df=features_df,
            ecod_result=model_result.ecod_result,
            booster=active_booster,
            feature_columns=feat_cols,
            model_mode=model_result.mode,
            config=config,
            timings_ms=timings_ms,
            n_rows=len(input_ids),
        )

    return PipelineResult(
        scores_df=scores_df,
        timings_ms=timings_ms,
        model_mode=model_result.mode,
        graph_result=graph_result,
        features_df=features_df,
        explanations=explanations,
        config=config,
    )


def run_pipeline(
    input_path: str | Path,
    output_path: str | Path,
    *,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    explain_out: str | Path | None = None,
    enable_burst_clustering: bool = False,
    print_timings: bool = False,
    seed: int = 42,
) -> PipelineResult:
    """CLI-level pipeline runner reading CSV, scoring, and writing outputs."""
    rows = read_applications_csv(input_path)
    result = run_pipeline_on_rows(
        rows,
        model_dir=model_dir,
        enable_burst_clustering=enable_burst_clustering,
        export_explanations=explain_out is not None,
        seed=seed,
    )
    write_scores_csv(result.scores_df, output_path)
    if explain_out is not None and result.explanations is not None:
        exp_path = Path(explain_out)
        exp_path.parent.mkdir(parents=True, exist_ok=True)
        with exp_path.open("w", encoding="utf-8") as f:
            json.dump(result.explanations, f, indent=2)
    if print_timings:
        parts = [
            f"{stage}={result.timings_ms[stage]:.1f}ms"
            for stage in ("er", "graph", "features", "model", "propagate", "gating", "total")
        ]
        print("timings: " + " ".join(parts) + f" (mode={result.model_mode})")
    return result
