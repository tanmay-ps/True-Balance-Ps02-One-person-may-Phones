"""Turn fraud scores into ring_id labels. Shared by train.py and run.py.

Ring grouping is a batch-level (retrospective) step: a row's ring_id can depend on
later rows. fraud_score itself stays causal.

  strict   : ring_id only on rows with score >= threshold.
  backfill : additionally labels earlier strong-ID component members of each ring,
             including a lone flagged row that has earlier linked applicants.
Burst links (no shared strong ID) never stretch a burst cluster beyond 6 hours from
its first event, whether the link is same-branch or same-PIN.
Cross-PIN bursts: flagged, unlinked rows with the same amount and channel, PINs sharing
their first 3 digits and at most 10 minutes apart are linked (same 6-hour cap).

Backstop (backfill only, never strict, never creates a ring): an unlabelled row with
score >= threshold / 2 and the same PIN, branch and amount as a member of a zero-hardware
burst ring, within that ring's 6 hours, joins it. At most 1% of the batch is added this
way (hard ceiling far below 10%), highest scores first.
A ring needs at least 2 labelled rows; flagged singletons get "" unless
label_singletons=True.
"""
import numpy as np

from .features import causal_order
from .propagation import build_strong_adjacency
from .resolver import normalize_pin

MODES = ("strict", "backfill")
BRANCH_WINDOW = 6 * 3600
PIN_WINDOW = 20 * 60
CROSS_PIN_WINDOW = 10 * 60
BACKSTOP_SHARE = 0.01


def _find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _union(parent, a, b):
    ra, rb = _find(parent, a), _find(parent, b)
    if ra != rb:
        parent[max(ra, rb)] = min(ra, rb)


def assign_rings(df_resolved, fraud_scores, threshold, mode="strict",
                 label_singletons=False, backstop=True):
    """Return an array of "R1", "R2", ... or "" aligned to df_resolved rows."""
    if mode not in MODES:
        raise ValueError("mode must be one of %s" % (MODES,))
    n = len(df_resolved)
    scores = np.asarray(fraud_scores, dtype=np.float64)
    if len(scores) != n:
        raise ValueError("fraud_scores must align with df_resolved")
    order, seconds = causal_order(df_resolved)
    rank = [0] * n
    for position, i in enumerate(order):
        rank[i] = position
    adjacency = build_strong_adjacency(df_resolved)
    flagged = [i for i in order if scores[i] >= threshold]
    is_flagged = set(flagged)
    parent = list(range(n))

    # 1) direct strong-ID links and one unflagged intermediate node
    linked = set()
    through = {}
    for i in flagged:
        for j in adjacency[i]:
            if j in is_flagged:
                _union(parent, i, j)
                linked.add(i)
            else:
                through.setdefault(j, []).append(i)
    for bridged in through.values():
        for other in bridged[1:]:
            _union(parent, bridged[0], other)
        if len(bridged) > 1:
            linked.update(bridged)

    # 2) zero-hardware bursts among flagged rows with no strong link
    pins = [normalize_pin(v) for v in df_resolved["pin_code"].tolist()]
    branches = df_resolved["res_branch_id"].astype(str).tolist()
    last_branch, last_pin, last_cross = {}, {}, {}
    blank = [""] * n
    amounts = df_resolved["amount"].astype(str).tolist() if "amount" in df_resolved else blank
    channels = df_resolved["channel"].astype(str).tolist() if "channel" in df_resolved else blank
    started = {}                # burst cluster root -> time of its first event

    def join_burst(i, previous):
        a, b = _find(parent, i), _find(parent, previous)
        first = min(started.get(a, seconds[i]), started.get(b, seconds[previous]))
        latest = max(seconds[i], seconds[previous])
        if latest - first <= BRANCH_WINDOW:
            _union(parent, a, b)
            started[_find(parent, a)] = first

    for i in flagged:           # already in time order
        if i in linked or not pins[i]:
            continue
        ts = seconds[i]
        started.setdefault(_find(parent, i), ts)
        if branches[i]:
            previous = last_branch.get((pins[i], branches[i]))
            if previous is not None:
                join_burst(i, previous)
            last_branch[(pins[i], branches[i])] = i
        previous = last_pin.get(pins[i])
        if previous is not None and ts - seconds[previous] <= PIN_WINDOW:
            join_burst(i, previous)
        last_pin[pins[i]] = i
        if amounts[i]:
            key = (pins[i][:3], amounts[i], channels[i])
            previous = last_cross.get(key)
            if previous is not None and ts - seconds[previous] <= CROSS_PIN_WINDOW:
                join_burst(i, previous)
            last_cross[key] = i

    clusters = {}
    for i in flagged:
        clusters.setdefault(_find(parent, i), []).append(i)
    groups = list(clusters.values())

    if mode == "backfill":
        component = list(range(n))
        for i in range(n):
            for j in adjacency[i]:
                _union(component, i, j)
        members = {}
        for i in order:
            members.setdefault(_find(component, i), []).append(i)
        # rings that share a strong-ID component become one ring
        merged = list(range(len(groups)))
        owner = {}
        for g, group in enumerate(groups):
            for i in group:
                _union(merged, g, owner.setdefault(_find(component, i), g))
        combined = {}
        for g, group in enumerate(groups):
            combined.setdefault(_find(merged, g), []).extend(group)
        groups = []
        for group in combined.values():
            labelled = set(group)
            for root in {_find(component, i) for i in group}:
                latest = max(rank[i] for i in group if _find(component, i) == root)
                labelled.update(j for j in members[root] if rank[j] < latest)
            groups.append(list(labelled))

    if mode == "backfill" and backstop:
        taken = {i for g in groups for i in g}
        context = {}
        for g, group in enumerate(groups):
            if len(group) >= 2 and all(i in is_flagged and i not in linked for i in group):
                for i in group:
                    if pins[i] and branches[i] and amounts[i]:
                        context.setdefault((pins[i], branches[i], amounts[i]), g)
        budget = int(BACKSTOP_SHARE * n)
        for i in sorted(range(n), key=lambda k: (-scores[k], rank[k])):
            if budget <= 0 or scores[i] < 0.5 * threshold:
                break
            g = context.get((pins[i], branches[i], amounts[i]))
            if g is None or i in taken:
                continue
            times = [seconds[j] for j in groups[g]] + [seconds[i]]
            if max(times) - min(times) <= BRANCH_WINDOW:
                groups[g].append(i)
                taken.add(i)
                budget -= 1

    minimum = 1 if label_singletons else 2
    groups = [g for g in groups if len(g) >= minimum]
    groups.sort(key=lambda g: min(rank[i] for i in g))
    rings = np.full(n, "", dtype=object)
    for number, group in enumerate(groups, start=1):
        for i in group:
            rings[i] = "R%d" % number
    return rings
