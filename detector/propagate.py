"""Layer 6: Graph score propagation (Smooth diffusion) + optional burst clustering.

Implements the unsupervised *Smooth* step from Huang et al. (ICLR 2021,
*Correct & Smooth*) over the post-pruned application graph from Layer 3:

    p^(t+1) = (1 - alpha) * p^(t) + alpha * (W_tilde @ p^(t))

Degree-0 isolated nodes keep ``p^(t+1)_i = p^(0)_i``. No labeled *Correct*
residual step is performed at inference time.

Also includes an experimental, default-disabled DBSCAN spatio-temporal burst
clustering helper for isolated nodes sharing ``(res_branch_id, pin_code)``.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import networkx as nx
import numpy as np
from scipy import sparse
from sklearn.cluster import DBSCAN

_NULL_STRINGS: frozenset[str] = frozenset({"", "null", "none", "nan", "na"})


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    s = val if type(val) is str else str(val)
    s = s.strip()
    if not s or (len(s) <= 4 and s.lower() in _NULL_STRINGS):
        return ""
    return s


def _parse_ts(val: Any) -> datetime:
    if isinstance(val, datetime):
        dt = val
    else:
        dt = datetime.fromisoformat(str(val).strip())
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def build_row_normalized_adjacency(
    node_ids: Sequence[str],
    pruned_graph: nx.Graph,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Build deterministic sparse row-normalized adjacency ``W_tilde``.

    Returns ``(W_tilde, has_edge_mask)`` aligned strictly to ``node_ids``.
    """
    n = len(node_ids)
    if n == 0:
        return sparse.csr_matrix((0, 0), dtype=np.float64), np.zeros(0, dtype=bool)

    idx_map = {nid: i for i, nid in enumerate(node_ids)}
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    has_edge = np.zeros(n, dtype=bool)

    for i, u in enumerate(node_ids):
        if not pruned_graph.has_node(u):
            continue
        nbr_weights: list[tuple[int, float]] = []
        w_sum = 0.0
        for v in sorted(pruned_graph.neighbors(u)):
            j = idx_map.get(v)
            if j is None:
                continue
            w = float(pruned_graph[u][v].get("weight", 1.0))
            if w > 0.0:
                nbr_weights.append((j, w))
                w_sum += w
        if w_sum > 0.0 and nbr_weights:
            has_edge[i] = True
            inv = 1.0 / w_sum
            for j, w in nbr_weights:
                rows.append(i)
                cols.append(j)
                data.append(w * inv)

    W_tilde = sparse.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float64)
    return W_tilde, has_edge


def propagate_scores(
    base_scores: np.ndarray,
    node_ids: Sequence[str],
    pruned_graph: nx.Graph,
    *,
    alpha: float = 0.30,
    steps: int = 2,
) -> np.ndarray:
    """Apply 1–2 hop *Smooth* score diffusion over the post-pruned graph."""
    p0 = np.clip(
        np.nan_to_num(
            np.asarray(base_scores, dtype=np.float64),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ),
        0.0,
        1.0,
    )
    if len(p0) == 0 or alpha <= 0.0 or steps <= 0:
        return p0.copy()

    alpha_c = float(max(0.0, min(1.0, alpha)))
    W_tilde, has_edge = build_row_normalized_adjacency(node_ids, pruned_graph)
    if not np.any(has_edge):
        return p0.copy()

    p = p0.copy()
    isolated = ~has_edge
    for _ in range(int(steps)):
        diffused = W_tilde @ p
        p_next = (1.0 - alpha_c) * p + alpha_c * diffused
        p_next[isolated] = p0[isolated]
        p = np.clip(p_next, 0.0, 1.0)

    return np.clip(np.nan_to_num(p, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def cluster_isolated_bursts(
    er_rows: Sequence[Mapping[str, Any]],
    pruned_graph: nx.Graph,
    *,
    time_scale_mins: float = 15.0,
    amount_scale: float = 2500.0,
    eps: float = 1.2,
    min_samples: int = 3,
    odd_hours_only: bool = True,
) -> dict[str, list[str]]:
    """Experimental degree-0 spatio-temporal burst clustering (off by default).

    Groups isolated (degree-0) nodes sharing ``(res_branch_id, pin_code)`` via
    deterministic DBSCAN on ``(ts_mins / time_scale_mins, amount / amount_scale)``.
    """
    buckets: dict[tuple[str, str], list[tuple[datetime, float, str]]] = defaultdict(list)

    for row in er_rows:
        app_id = _clean_str(row.get("application_id", ""))
        if not app_id:
            continue
        if pruned_graph.has_node(app_id) and pruned_graph.degree(app_id) > 0:
            continue
        branch = _clean_str(row.get("res_branch_id", ""))
        pin = _clean_str(row.get("pin_code", ""))
        if not branch or not pin:
            continue
        ts = _parse_ts(row.get("ts", ""))
        if odd_hours_only and not (0 <= ts.hour <= 5):
            continue
        try:
            amt = float(row.get("amount", 0.0))
        except (TypeError, ValueError):
            amt = 0.0
        if not np.isfinite(amt):
            amt = 0.0
        buckets[(branch, pin)].append((ts, amt, app_id))

    burst_clusters: dict[str, list[str]] = {}
    idx = 1
    for key in sorted(buckets.keys()):
        items = buckets[key]
        if len(items) < min_samples:
            continue
        items.sort(key=lambda t: (t[0], t[2]))
        t0 = items[0][0]
        coords = np.array(
            [
                [
                    (ts - t0).total_seconds() / (60.0 * time_scale_mins),
                    amt / amount_scale,
                ]
                for ts, amt, _ in items
            ],
            dtype=np.float64,
        )
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(coords)
        grouped: dict[int, list[str]] = defaultdict(list)
        for label, (_, _, app_id) in zip(labels, items):
            if label >= 0:
                grouped[int(label)].append(app_id)
        for label in sorted(grouped.keys()):
            members = sorted(grouped[label])
            if len(members) >= min_samples:
                burst_clusters[f"B{idx:04d}"] = members
                idx += 1

    return burst_clusters
