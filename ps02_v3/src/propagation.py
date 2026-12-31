"""Causal 1-hop / 2-hop score propagation over the four strong IDs only."""
import math

import numpy as np

from .features import STRONG_COLUMNS, causal_order

PROPAGATION_COLUMNS = ["p1", "max_1hop_p1", "mean_1hop_p1", "sum_1hop_p1",
                       "max_2hop_p1", "mean_2hop_p1"]


def _strong_keys(df_resolved):
    """Per row: list of (kind, id) for every non-empty strong ID."""
    columns = [df_resolved[c].astype(str).tolist() for c in STRONG_COLUMNS]
    return [[(k, col[i]) for k, col in enumerate(columns) if col[i]]
            for i in range(len(df_resolved))]


def build_strong_adjacency(df_resolved):
    """Undirected neighbour sets by row position, over the whole frame."""
    keys = _strong_keys(df_resolved)
    members = {}
    for i, row in enumerate(keys):
        for key in row:
            members.setdefault(key, []).append(i)
    adjacency = [set() for _ in keys]
    for i, row in enumerate(keys):
        for key in row:
            adjacency[i].update(members[key])
        adjacency[i].discard(i)
    return adjacency


def propagate_scores(df_resolved, X1, p1):
    """Return X2 = X1 + PROPAGATION_COLUMNS. Row i only reads rows earlier than i."""
    p1 = np.asarray(p1, dtype=np.float64)
    if len(p1) != len(df_resolved) or not X1.index.equals(df_resolved.index):
        raise ValueError("df_resolved, X1 and p1 must be aligned")
    keys = _strong_keys(df_resolved)
    order, _ = causal_order(df_resolved)
    members = {}            # (kind, id) -> earlier row positions
    out = np.zeros((len(p1), len(PROPAGATION_COLUMNS)))

    for i in order:
        one = set()
        for key in keys[i]:
            one.update(members.get(key, ()))
        two = set()
        for key in {k for j in one for k in keys[j]}:
            two.update(members[key])
        two -= one
        two.discard(i)

        out[i, 0] = p1[i]
        if one:
            values = [p1[j] for j in one]
            total = math.fsum(values)       # exact, so row order cannot matter
            out[i, 1:4] = max(values), total / len(values), total
        if two:
            values = [p1[j] for j in two]
            out[i, 4:6] = max(values), math.fsum(values) / len(values)
        for key in keys[i]:
            members.setdefault(key, []).append(i)

    X2 = X1.copy()
    for column, name in enumerate(PROPAGATION_COLUMNS):
        X2[name] = out[:, column]
    return X2


ALPHA, STEPS, DEGREE_CAP = 0.30, 2, 25


def diffuse_scores(df_resolved, scores, alpha=ALPHA, steps=STEPS, cap=DEGREE_CAP):
    """Batch (retrospective, NOT causal) smoothing over the strong-ID edges.

    Each step moves a row up towards the mean score of its neighbours; a score is never
    lowered. A neighbour sharing several IDs counts once per ID. Rows with more than
    cap links have their weight scaled by cap / degree (anti-hairball).
    """
    keys = _strong_keys(df_resolved)
    members = {}
    for i, row in enumerate(keys):
        for key in row:
            members.setdefault(key, []).append(i)
    current = np.asarray(scores, dtype=np.float64).tolist()
    for _ in range(steps):
        sums = {k: math.fsum(current[i] for i in m) for k, m in members.items()}
        after = list(current)
        for i, row in enumerate(keys):
            degree = sum(len(members[k]) - 1 for k in row)
            if degree:
                mean = math.fsum(sums[k] - current[i] for k in row) / degree
                if mean > current[i]:
                    weight = alpha * min(1.0, cap / float(degree))
                    after[i] = current[i] + weight * (mean - current[i])
        current = after
    return np.array(current)
