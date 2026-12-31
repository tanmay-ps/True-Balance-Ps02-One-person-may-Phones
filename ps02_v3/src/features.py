"""Causal Pass-1 features (X1) on top of the resolver output.

Row i is computed from rows strictly earlier in (ts, application_id) order, plus
row i's own fields. Empty IDs never match. Graph components use only the four
strong IDs. "Distinct" and "component" statistics include the current row.
Unseen / undefined gaps are encoded as -1.
"""
import math
from bisect import insort
from collections import deque

import numpy as np
import pandas as pd

from .resolver import normalize_pin

STRONG_COLUMNS = ("res_account_id", "res_device_id", "res_sim_id", "res_person_id")
ACC, DEV, SIM, PER = 0, 1, 2, 3
GAP_CAP_MINS = 180.0 * 1440.0

BASE_COLUMNS = [
    # strong-ID counts and diversity
    "prior_apps_account", "prior_apps_device", "prior_apps_sim", "prior_apps_person",
    "persons_per_account", "persons_per_device", "accounts_per_device",
    "accounts_per_person", "sims_per_device", "devices_per_sim",
    # causal strong-ID component
    "comp_size", "comp_unique_persons", "comp_unique_accounts", "comp_unique_devices",
    "comp_unique_sims", "comp_edge_density", "comp_edges_per_node", "comp_channel_mixed",
    "comp_min_gap_mins", "comp_median_gap_mins", "comp_span_mins",
    "mins_since_account", "mins_since_device", "mins_since_sim", "mins_since_person",
    # behaviour, burst and ER context
    "er_max_name_sim", "er_branch_15m_count", "er_branch_60m_count", "er_pin_15m_count",
    "er_pin_60m_count", "session_prior_count", "same_amt_pin_1hr_count",
    "pin_unique_ifsc_15m", "session_amt_std", "session_interarrival_std", "amount",
    "amount_high_flag", "is_night_ts", "hour_sin", "hour_cos", "is_web_channel",
    # F10-F15 separators
    "same_person_rapid_1hr", "comp_amt_max_min_ratio", "amt_vs_comp_min_ratio",
    "device_pin_prefix_count_1hr", "device_pin_count_1hr", "node_edge_type_diversity",
    "comp_max_node_edge_diversity",
    # empirical-Bayes Poisson burst surprise
    "eb_branch_15m", "eb_branch_60m", "eb_pin_15m", "eb_pin_60m",
    # V3 same-amount behaviour (counts, shares and rates only; no IDs or PIN values)
    "same_amt_branch_6h_count", "same_amt_pin_share_1h", "eb_same_amt_pin_1h",
]
EB_PRIOR_SECONDS = 7 * 86400.0      # weight of the pooled prior, in seconds of history
ISO_COLUMN = "iso_anomaly_score"


def causal_order(df):
    """(positions sorted by (ts, application_id), epoch seconds per position)."""
    stamps = pd.to_datetime(df["ts"], format="ISO8601")
    seconds = stamps.to_numpy().astype("datetime64[s]").astype(np.int64).tolist()
    ids = [str(v) for v in df["application_id"].tolist()]
    return sorted(range(len(df)), key=lambda i: (seconds[i], ids[i])), seconds


class _IdState(object):
    __slots__ = ("rows", "last_ts", "persons", "accounts", "sims", "devices")

    def __init__(self):
        self.rows = []
        self.last_ts = None
        self.persons, self.accounts, self.sims, self.devices = set(), set(), set(), set()


class _Component(object):
    __slots__ = ("size", "edges", "sets", "channels", "times", "gaps",
                 "amt_min", "amt_max", "diversity")

    def __init__(self, ts, ids, channel, amount, diversity):
        self.size = 1
        self.edges = 0
        self.sets = [{v} if v else set() for v in ids]
        self.channels = {channel}
        self.times = [ts]
        self.gaps = []
        self.amt_min = self.amt_max = amount
        self.diversity = diversity

    def absorb(self, other):
        newest = (other.size == 1 and other.times[0] >= self.times[-1])
        if newest:
            insort(self.gaps, other.times[0] - self.times[-1])
            self.times.append(other.times[0])
        else:
            self.times = sorted(self.times + other.times)
            self.gaps = sorted(b - a for a, b in zip(self.times, self.times[1:]))
        self.size += other.size
        self.edges += other.edges
        for mine, theirs in zip(self.sets, other.sets):
            mine |= theirs
        self.channels |= other.channels
        self.amt_min = min(self.amt_min, other.amt_min)
        self.amt_max = max(self.amt_max, other.amt_max)
        self.diversity = max(self.diversity, other.diversity)


def _find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _trim(queue, ts, width):
    while queue and ts - queue[0][0] > width:
        queue.popleft()
    return queue


def _std(values):
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def _median(ordered):
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])


def _surprise(observed, expected):
    """-log P(Poisson(expected) >= observed)."""
    if observed <= 0:
        return 0.0
    term = math.exp(-expected)
    for k in range(1, observed + 1):
        term *= expected / k            # term = pmf(observed)
    tail, k = term, observed
    while term > tail * 1e-10 and k < observed + 200:
        k += 1
        term *= expected / k
        tail += term
    return -math.log(min(1.0, max(tail, 1e-300)))


class _Rate(object):
    """Causal per-key event rate, shrunk towards the average rate of all keys."""

    def __init__(self):
        self.keys, self.total = {}, 0

    def score(self, key, ts, start):
        entry = self.keys.get(key)
        if entry is None:
            entry = self.keys[key] = [0, deque(), deque()]
        elapsed = float(ts - start)
        pooled = (self.total / (len(self.keys) * elapsed)) if elapsed > 0 else 0.0
        result = []
        for queue, width in ((entry[1], 900), (entry[2], 3600)):
            while queue and ts - queue[0] > width:
                queue.popleft()
            history = entry[0] - len(queue)
            span = max(elapsed - width, 0.0)
            rate = (history + pooled * EB_PRIOR_SECONDS) / (span + EB_PRIOR_SECONDS)
            queue.append(ts)
            result.append(_surprise(len(queue), max(rate * width, 1e-4)))
        entry[0] += 1
        self.total += 1
        return result


def extract_features(df_resolved, iso_forest=None):
    """Return X1 (float64) aligned to df_resolved.index, in input row order."""
    n = len(df_resolved)
    order, seconds = causal_order(df_resolved)
    keys = [df_resolved[c].astype(str).tolist() for c in STRONG_COLUMNS]
    pins = [normalize_pin(v) for v in df_resolved["pin_code"].tolist()]
    branches = df_resolved["res_branch_id"].astype(str).tolist()
    sessions = df_resolved["res_session_id"].astype(str).tolist()
    channels = [str(v).strip().lower() for v in df_resolved["channel"].tolist()]
    amounts = pd.to_numeric(df_resolved["amount"], errors="coerce").fillna(0.0).tolist()
    er_columns = ["er_max_name_sim", "er_branch_15m_count", "er_branch_60m_count",
                  "er_pin_15m_count", "er_pin_60m_count"]
    er_values = df_resolved[er_columns].to_numpy(dtype=np.float64).tolist()

    matrix = np.zeros((n, len(BASE_COLUMNS)), dtype=np.float64)
    states = [{}, {}, {}, {}]
    parent = list(range(n))
    components = {}
    person_hour, device_hour, amount_pin, pin_recent, session_state = {}, {}, {}, {}, {}

    branch_rate, pin_rate, amount_rate = _Rate(), _Rate(), _Rate()
    amount_branch = {}
    start = seconds[order[0]] if order else 0

    for i in order:
        ts, amount, pin, channel = seconds[i], amounts[i], pins[i], channels[i]
        ids = [keys[k][i] for k in range(4)]
        prior = [states[k].get(ids[k]) if ids[k] else None for k in range(4)]
        counts = [len(s.rows) if s else 0 for s in prior]
        since = [min((ts - s.last_ts) / 60.0, GAP_CAP_MINS) if s else -1.0 for s in prior]
        diversity = sum(c > 0 for c in counts)

        def distinct(kind, attribute, current):
            seen = getattr(prior[kind], attribute) if prior[kind] else ()
            extra = 1 if current and current not in seen else 0
            return len(seen) + extra if ids[kind] else 0

        per_id = [
            distinct(ACC, "persons", ids[PER]), distinct(DEV, "persons", ids[PER]),
            distinct(DEV, "accounts", ids[ACC]), distinct(PER, "accounts", ids[ACC]),
            distinct(DEV, "sims", ids[SIM]), distinct(SIM, "devices", ids[DEV]),
        ]

        # incremental component over the strong IDs
        neighbours = set()
        for state in prior:
            if state:
                neighbours.update(state.rows)
        comp = _Component(ts, ids, channel, amount, diversity)
        root = i
        roots = sorted({_find(parent, s.rows[-1]) for s in prior if s},
                       key=lambda r: -components[r].size)
        if roots:
            root = roots[0]
            base = components[root]
            for other in roots[1:]:
                base.absorb(components.pop(other))
                parent[other] = root
            base.absorb(comp)
            parent[i] = root
            comp = base
        components[root] = comp
        comp.edges += len(neighbours)
        size = comp.size

        # windows
        if ids[PER]:
            queue = _trim(person_hour.setdefault(ids[PER], deque()), ts, 3600)
            rapid = len(queue)
            queue.append((ts,))
        else:
            rapid = 0
        zones = pin_count = 0
        if ids[DEV]:
            queue = _trim(device_hour.setdefault(ids[DEV], deque()), ts, 3600)
            queue.append((ts, pin))
            seen_pins = {p for _, p in queue if p}
            pin_count, zones = len(seen_pins), len({p[0] for p in seen_pins})
        same_amount = unique_ifsc = 0
        if pin:
            queue = _trim(amount_pin.setdefault((pin, amount), deque()), ts, 3600)
            same_amount = len(queue)
            queue.append((ts,))
            queue = _trim(pin_recent.setdefault(pin, deque()), ts, 900)
            queue.append((ts, branches[i]))
            unique_ifsc = len({b for _, b in queue if b})
        session_count, amt_std, gap_std = 0, -1.0, -1.0
        if sessions[i]:
            times, values = session_state.setdefault(sessions[i], ([], []))
            session_count = len(times)
            times.append(ts)
            values.append(amount)
            if len(values) >= 2:
                amt_std = _std(values)
            if len(times) >= 3:
                gap_std = _std([b - a for a, b in zip(times, times[1:])])

        branch_same = 0
        if branches[i]:
            queue = _trim(amount_branch.setdefault((branches[i], amount), deque()), ts, 21600)
            branch_same = len(queue)
            queue.append((ts,))
        hour = (ts % 86400) / 3600.0
        nodes_pairs = size * (size - 1) / 2.0
        matrix[i] = counts + per_id + [
            size, len(comp.sets[PER]), len(comp.sets[ACC]), len(comp.sets[DEV]),
            len(comp.sets[SIM]), comp.edges / nodes_pairs if size > 1 else 0.0,
            comp.edges / float(size), float(len(comp.channels) > 1),
            comp.gaps[0] / 60.0 if comp.gaps else -1.0,
            _median(comp.gaps) / 60.0 if comp.gaps else -1.0,
            (comp.times[-1] - comp.times[0]) / 60.0 if size > 1 else -1.0,
        ] + since + er_values[i] + [
            session_count, same_amount, unique_ifsc, amt_std, gap_std, amount,
            float(amount >= 40000), float(hour < 5.0),
            math.sin(2 * math.pi * hour / 24.0), math.cos(2 * math.pi * hour / 24.0),
            float(channel == "web"),
            rapid, comp.amt_max / max(comp.amt_min, 1.0), amount / max(comp.amt_min, 1.0),
            zones, pin_count, diversity, comp.diversity,
        ] + (branch_rate.score(branches[i], ts, start) if branches[i] else [0.0, 0.0]) + (
            pin_rate.score(pin, ts, start) if pin else [0.0, 0.0]) + [
            branch_same, (same_amount + 1.0) / (er_values[i][4] + 1.0) if pin else 0.0,
            amount_rate.score((pin, amount), ts, start)[1] if pin else 0.0]

        # record row i for later rows
        for kind in range(4):
            if not ids[kind]:
                continue
            state = prior[kind] or states[kind].setdefault(ids[kind], _IdState())
            state.rows.append(i)
            state.last_ts = ts
            for bucket, value in ((state.accounts, ids[ACC]), (state.devices, ids[DEV]),
                                  (state.sims, ids[SIM]), (state.persons, ids[PER])):
                if value:
                    bucket.add(value)

    X = pd.DataFrame(matrix, columns=BASE_COLUMNS, index=df_resolved.index)
    if iso_forest is not None:
        X[ISO_COLUMN] = -iso_forest.decision_function(matrix)
    return X
