"""Layer 4: 3-tier deterministic feature extractor + causal Poisson scan stats.

Builds a strictly numeric, NaN/inf-free ``pandas.DataFrame`` indexed by
``application_id`` with fixed column order ``FEATURE_COLUMNS``.

Definitions:
- ``comp_2hop_density`` is defined as the pruned component's subgraph edge
  density ``2 * m / (n * (n - 1))`` for ``n >= 2`` (``0.0`` for isolated nodes).
- ``comp_min_dt_mins``, ``comp_median_dt_mins``, and ``node_min_edge_dt_mins``
  default to ``SENTINEL_DT_MINS = 129600.0`` (90 days) when no edge exists so
  negative monotonicity constraints behave consistently.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
from typing import Any, Iterable, Mapping

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import poisson

SENTINEL_DT_MINS: float = 129600.0  # 90 days * 1440 min/day
_LN10: float = float(np.log(10.0))
_WINDOW_30M = timedelta(minutes=30)
_NULL_STRINGS: frozenset[str] = frozenset({"", "null", "none", "nan", "na"})

FEATURE_COLUMNS: tuple[str, ...] = (
    # Tier 1 — Row, ER soft context & causal Poisson burst surprise (18)
    "er_max_name_sim",
    "er_branch_15m_count",
    "er_branch_60m_count",
    "er_pin_15m_count",
    "er_pin_60m_count",
    "er_session_count",
    "amount",
    "log_amount",
    "is_odd_hour",
    "is_round_amount",
    "is_max_ticket",
    "ch_android",
    "ch_ios",
    "ch_web",
    "branch_poisson_surprise_30m",
    "pin_poisson_surprise_30m",
    "branch_30m_same_amt_count",
    "pin_ifsc_30m_count",
    # Tier 2 — 1-hop entity hub fan-out (15)
    "device_app_count",
    "device_distinct_persons",
    "device_distinct_sims",
    "device_distinct_accounts",
    "sim_app_count",
    "sim_distinct_devices",
    "sim_distinct_persons",
    "sim_distinct_pins",
    "account_app_count",
    "account_distinct_persons",
    "account_distinct_devices",
    "person_app_count",
    "person_distinct_devices",
    "person_distinct_accounts",
    "person_distinct_sims",
    # Tier 3 — Pruned component & 2-hop graph structure (20)
    "comp_size",
    "comp_edge_type_count",
    "comp_min_dt_mins",
    "comp_median_dt_mins",
    "comp_amount_std",
    "comp_same_branch_ratio",
    "comp_same_pin_ratio",
    "comp_odd_hour_ratio",
    "comp_max_degree",
    "comp_avg_degree",
    "comp_2hop_density",
    "node_degree",
    "node_weighted_degree",
    "node_2hop_count",
    "node_min_edge_dt_mins",
    "has_person_edge",
    "has_account_edge",
    "has_sim_edge",
    "has_device_edge",
    "is_in_pruned_hairball",
)


@dataclass
class FeatureResult:
    """Feature matrix plus auxiliary causal diagnostics for Analyst Ring View."""

    features: pd.DataFrame
    diagnostics: dict[str, dict[str, Any]]


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    if type(val) is str:
        if val and len(val) > 4 and val[0] > " " and val[-1] > " ":
            return val
        s = val.strip()
    else:
        s = str(val).strip()
    if not s or (len(s) <= 4 and s.lower() in _NULL_STRINGS):
        return ""
    return s


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    if type(val) is float:
        return val if math.isfinite(val) else default
    if type(val) is int:
        return float(val)
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _parse_ts(val: Any) -> datetime:
    if isinstance(val, datetime):
        dt = val
    else:
        s = _clean_str(val)
        if not s:
            raise ValueError("Missing required timestamp 'ts'")
        dt = datetime.fromisoformat(s)
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _vectorized_poisson_surprise(
    k_arr: np.ndarray,
    mu_arr: np.ndarray,
    *,
    clip_max: float = 12.0,
) -> np.ndarray:
    """Compute ``-log10(P(X >= k | mu))`` vectorized with safe k=0 handling."""
    out = np.zeros(len(k_arr), dtype=np.float64)
    mask = k_arr >= 1
    if np.any(mask):
        k_pos = k_arr[mask]
        mu_pos = np.maximum(mu_arr[mask], 1e-4)
        logsf = poisson.logsf(k_pos - 1, mu_pos)
        vals = -logsf / _LN10
        vals = np.where(np.isfinite(vals), vals, clip_max)
        out[mask] = np.clip(vals, 0.0, clip_max)
    return out


def extract_feature_bundle(
    er_rows: Iterable[Mapping[str, Any]],
    pruned_graph: nx.Graph,
    *,
    pruned_hairball_nodes: set[str] | None = None,
    alpha_eb: float = 48.0,
    min_mu: float = 1e-4,
) -> FeatureResult:
    """Extract the 3-tier deterministic feature matrix and ring diagnostics."""
    raw_list = list(er_rows)
    n = len(raw_list)
    if n == 0:
        empty = pd.DataFrame(columns=list(FEATURE_COLUMNS), dtype=np.float64)
        empty.index.name = "application_id"
        return FeatureResult(features=empty, diagnostics={})

    hairball_set = pruned_hairball_nodes or set()

    # Preserve caller's application_id order for final matrix index.
    input_app_ids: list[str] = []
    parsed_items: list[tuple[datetime, str, dict[str, Any]]] = []
    _fromiso = datetime.fromisoformat
    _utc = timezone.utc
    for raw in raw_list:
        rget = raw.get
        app_id = _clean_str(rget("application_id", ""))
        ts_raw = rget("ts", "")
        if type(ts_raw) is datetime:
            ts = ts_raw
            ts_str = ts.isoformat()
        else:
            ts_str = _clean_str(ts_raw)
            if not ts_str:
                raise ValueError("Missing required timestamp 'ts'")
            ts = _fromiso(ts_str)
        if ts.tzinfo is not None:
            ts = ts.astimezone(_utc).replace(tzinfo=None)
            ts_str = ts.isoformat()
        amt_raw = _safe_float(rget("amount", 0.0))
        amt_val = amt_raw if amt_raw > 0.0 else 0.0
        ch_raw = _clean_str(rget("channel", ""))
        input_app_ids.append(app_id)
        has_sc = "er_session_count" in raw and raw["er_session_count"] is not None
        item = {
            "application_id": app_id,
            "ts_obj": ts,
            "ts_str": ts_str,
            "amount": amt_val,
            "channel": ch_raw.lower() if ch_raw else "",
            "pin_code": _clean_str(rget("pin_code", "")),
            "res_branch_id": _clean_str(rget("res_branch_id", "")),
            "res_session_id": _clean_str(rget("res_session_id", "")),
            "res_device_id": _clean_str(rget("res_device_id", "")),
            "res_sim_id": _clean_str(rget("res_sim_id", "")),
            "res_account_id": _clean_str(rget("res_account_id", "")),
            "res_person_id": _clean_str(rget("res_person_id", "")),
            "er_max_name_sim": _safe_float(rget("er_max_name_sim", 0.0)),
            "er_branch_15m_count": _safe_float(rget("er_branch_15m_count", 0.0)),
            "er_branch_60m_count": _safe_float(rget("er_branch_60m_count", 0.0)),
            "er_pin_15m_count": _safe_float(rget("er_pin_15m_count", 0.0)),
            "er_pin_60m_count": _safe_float(rget("er_pin_60m_count", 0.0)),
            "has_er_session_count": has_sc,
            "er_session_count": _safe_float(raw["er_session_count"]) if has_sc else 0.0,
        }
        parsed_items.append((ts, app_id, item))

    # Causal ordering strictly by (ts, application_id).
    parsed_items.sort(key=lambda tup: (tup[0], tup[1]))
    id_to_row: dict[str, dict[str, Any]] = {it[1]: it[2] for it in parsed_items}

    # --- Tier 1: Causal sliding windows & Empirical-Bayes Poisson scan stats ---
    t0 = parsed_items[0][0]
    branch_win: dict[str, deque[datetime]] = {}
    branch_totals: dict[str, int] = {}
    pin_win: dict[str, deque[datetime]] = {}
    pin_totals: dict[str, int] = {}
    branch_amt_win: dict[tuple[str, int], deque[datetime]] = {}
    pin_ifsc_win: dict[tuple[str, str], deque[datetime]] = {}
    session_counts: dict[str, int] = {}

    b_k = np.zeros(n, dtype=np.int64)
    b_mu = np.full(n, min_mu, dtype=np.float64)
    p_k = np.zeros(n, dtype=np.int64)
    p_mu = np.full(n, min_mu, dtype=np.float64)
    b_same_amt = np.zeros(n, dtype=np.float64)
    p_ifsc_30m = np.zeros(n, dtype=np.float64)
    sess_cnt_arr = np.zeros(n, dtype=np.float64)

    for i, (ts, _, row) in enumerate(parsed_items):
        elapsed_windows = max(1.0, (ts - t0).total_seconds() / 1800.0)
        branch = row["res_branch_id"]
        pin = row["pin_code"]
        sess = row["res_session_id"]
        amt_round = int(round(row["amount"]))

        if row["has_er_session_count"]:
            sess_cnt_arr[i] = row["er_session_count"]
        elif sess:
            c = session_counts.get(sess, 0)
            sess_cnt_arr[i] = float(c)
            session_counts[sess] = c + 1

        if branch:
            n_seen_b = max(1, len(branch_totals))
            global_rate_b = i / (n_seen_b * elapsed_windows) if i > 0 else 0.0
            prior_b = branch_totals.get(branch, 0)
            mu_b = (prior_b + alpha_eb * global_rate_b) / (elapsed_windows + alpha_eb)
            mu_b = max(min_mu, mu_b)
            dq_b = branch_win.get(branch)
            if dq_b is None:
                dq_b = deque()
                branch_win[branch] = dq_b
            else:
                while dq_b and (ts - dq_b[0]) > _WINDOW_30M:
                    dq_b.popleft()
            b_k[i] = len(dq_b)
            b_mu[i] = mu_b
            dq_b.append(ts)
            branch_totals[branch] = prior_b + 1

            ba_key = (branch, amt_round)
            dq_ba = branch_amt_win.get(ba_key)
            if dq_ba is None:
                dq_ba = deque()
                branch_amt_win[ba_key] = dq_ba
            else:
                while dq_ba and (ts - dq_ba[0]) > _WINDOW_30M:
                    dq_ba.popleft()
            b_same_amt[i] = float(len(dq_ba))
            dq_ba.append(ts)

        if pin:
            n_seen_p = max(1, len(pin_totals))
            global_rate_p = i / (n_seen_p * elapsed_windows) if i > 0 else 0.0
            prior_p = pin_totals.get(pin, 0)
            mu_p = (prior_p + alpha_eb * global_rate_p) / (elapsed_windows + alpha_eb)
            mu_p = max(min_mu, mu_p)
            dq_p = pin_win.get(pin)
            if dq_p is None:
                dq_p = deque()
                pin_win[pin] = dq_p
            else:
                while dq_p and (ts - dq_p[0]) > _WINDOW_30M:
                    dq_p.popleft()
            p_k[i] = len(dq_p)
            p_mu[i] = mu_p
            dq_p.append(ts)
            pin_totals[pin] = prior_p + 1

        if pin and branch:
            pi_key = (pin, branch)
            dq_pi = pin_ifsc_win.get(pi_key)
            if dq_pi is None:
                dq_pi = deque()
                pin_ifsc_win[pi_key] = dq_pi
            else:
                while dq_pi and (ts - dq_pi[0]) > _WINDOW_30M:
                    dq_pi.popleft()
            p_ifsc_30m[i] = float(len(dq_pi))
            dq_pi.append(ts)

    b_surprise = _vectorized_poisson_surprise(b_k, b_mu)
    p_surprise = _vectorized_poisson_surprise(p_k, p_mu)

    # --- Tier 2: 1-hop entity hub fan-out (skip blank canonical IDs!) ---
    dev_apps: dict[str, int] = defaultdict(int)
    dev_persons: dict[str, set[str]] = defaultdict(set)
    dev_sims: dict[str, set[str]] = defaultdict(set)
    dev_accts: dict[str, set[str]] = defaultdict(set)

    sim_apps: dict[str, int] = defaultdict(int)
    sim_devs: dict[str, set[str]] = defaultdict(set)
    sim_persons: dict[str, set[str]] = defaultdict(set)
    sim_pins: dict[str, set[str]] = defaultdict(set)

    acct_apps: dict[str, int] = defaultdict(int)
    acct_persons: dict[str, set[str]] = defaultdict(set)
    acct_devs: dict[str, set[str]] = defaultdict(set)

    per_apps: dict[str, int] = defaultdict(int)
    per_devs: dict[str, set[str]] = defaultdict(set)
    per_accts: dict[str, set[str]] = defaultdict(set)
    per_sims: dict[str, set[str]] = defaultdict(set)

    for _, _, row in parsed_items:
        d = row["res_device_id"]
        s = row["res_sim_id"]
        a = row["res_account_id"]
        p = row["res_person_id"]
        pin = row["pin_code"]

        if d:
            dev_apps[d] += 1
            if p:
                dev_persons[d].add(p)
            if s:
                dev_sims[d].add(s)
            if a:
                dev_accts[d].add(a)
        if s:
            sim_apps[s] += 1
            if d:
                sim_devs[s].add(d)
            if p:
                sim_persons[s].add(p)
            if pin:
                sim_pins[s].add(pin)
        if a:
            acct_apps[a] += 1
            if p:
                acct_persons[a].add(p)
            if d:
                acct_devs[a].add(d)
        if p:
            per_apps[p] += 1
            if d:
                per_devs[p].add(d)
            if a:
                per_accts[p].add(a)
            if s:
                per_sims[p].add(s)

    # --- Tier 3: Component & 2-hop structure on pruned_graph ---
    node_comp_stats: dict[str, tuple[float, ...]] = {}
    visited_g: set[str] = set()
    for node in sorted(pruned_graph.nodes()):
        if node in visited_g:
            continue
        comp: list[str] = []
        q: deque[str] = deque([node])
        visited_g.add(node)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in sorted(pruned_graph.neighbors(u)):
                if v not in visited_g:
                    visited_g.add(v)
                    q.append(v)
        c_size = len(comp)
        if c_size == 1:
            u = comp[0]
            r = id_to_row.get(u)
            odd = 1.0 if (r is not None and 0 <= r["ts_obj"].hour <= 5) else 0.0
            node_comp_stats[u] = (
                1.0,              # comp_size
                0.0,              # comp_edge_type_count
                SENTINEL_DT_MINS, # comp_min_dt_mins
                SENTINEL_DT_MINS, # comp_median_dt_mins
                0.0,              # comp_amount_std
                0.0,              # comp_same_branch_ratio
                0.0,              # comp_same_pin_ratio
                odd,              # comp_odd_hour_ratio
                0.0,              # comp_max_degree
                0.0,              # comp_avg_degree
                0.0,              # comp_2hop_density
            )
            continue

        comp_set = set(comp)
        edge_types: set[str] = set()
        edge_dts: list[float] = []
        m_edges = 0
        deg_sum = 0
        max_deg = 0
        amts: list[float] = []
        branch_counter: Counter[str] = Counter()
        pin_counter: Counter[str] = Counter()
        odd_sum = 0

        for u in comp:
            r = id_to_row.get(u)
            if r is not None:
                amts.append(r["amount"])
                if r["res_branch_id"]:
                    branch_counter[r["res_branch_id"]] += 1
                if r["pin_code"]:
                    pin_counter[r["pin_code"]] += 1
                if 0 <= r["ts_obj"].hour <= 5:
                    odd_sum += 1
            deg_u = 0
            for v in pruned_graph.neighbors(u):
                if v in comp_set:
                    deg_u += 1
                    if u < v:
                        edata = pruned_graph[u][v]
                        edge_types.update(edata["anchor_types"])
                        edge_dts.append(float(edata["dt_mins"]))
                        m_edges += 1
            deg_sum += deg_u
            if deg_u > max_deg:
                max_deg = deg_u

        min_dt = float(min(edge_dts)) if edge_dts else SENTINEL_DT_MINS
        med_dt = float(np.median(edge_dts)) if edge_dts else SENTINEL_DT_MINS
        amt_std = float(np.std(amts, ddof=0)) if amts else 0.0
        same_branch = (
            float(max(branch_counter.values())) / c_size if branch_counter else 0.0
        )
        same_pin = (
            float(max(pin_counter.values())) / c_size if pin_counter else 0.0
        )
        odd_ratio = float(odd_sum) / c_size
        avg_deg = float(deg_sum) / c_size
        density = float(2 * m_edges) / float(c_size * (c_size - 1))

        tup = (
            float(c_size),
            float(len(edge_types)),
            min_dt,
            med_dt,
            amt_std,
            same_branch,
            same_pin,
            odd_ratio,
            float(max_deg),
            avg_deg,
            density,
        )
        for u in comp:
            node_comp_stats[u] = tup

    # Map causal index arrays back by application_id.
    causal_idx_by_id: dict[str, int] = {
        app_id: i for i, (_, app_id, _) in enumerate(parsed_items)
    }

    b_surp_list = b_surprise.tolist()
    p_surp_list = p_surprise.tolist()
    b_k_list = b_k.tolist()
    p_k_list = p_k.tolist()
    b_mu_list = b_mu.tolist()
    p_mu_list = p_mu.tolist()
    b_same_list = b_same_amt.tolist()
    p_ifsc_list = p_ifsc_30m.tolist()
    sess_list = sess_cnt_arr.tolist()
    adj = pruned_graph._adj
    _log1p = math.log1p

    rows_mat: list[tuple[float, ...]] = []
    rows_append = rows_mat.append
    diagnostics: dict[str, dict[str, Any]] = {}

    for app_id in input_app_ids:
        ci = causal_idx_by_id[app_id]
        row = id_to_row[app_id]
        amt = row["amount"]
        ch = row["channel"]
        is_odd = 1.0 if 0 <= row["ts_obj"].hour <= 5 else 0.0
        is_round = 1.0 if (amt > 0.0 and abs(amt % 5000.0) < 1e-9) else 0.0
        is_max = 1.0 if amt >= 45000.0 else 0.0

        d = row["res_device_id"]
        s = row["res_sim_id"]
        a = row["res_account_id"]
        p = row["res_person_id"]

        nbr_map = adj.get(app_id)
        if nbr_map:
            node_deg = len(nbr_map)
            w_deg = 0.0
            min_edge_dt = SENTINEL_DT_MINS
            has_per = has_acc = has_sim = has_dev = 0.0
            two_hop_nodes: set[str] = set()
            for v, edata in nbr_map.items():
                w_deg += edata["weight"]
                dt_e = edata["dt_mins"]
                if dt_e < min_edge_dt:
                    min_edge_dt = dt_e
                atypes = edata["anchor_types"]
                if "person" in atypes:
                    has_per = 1.0
                if "account" in atypes:
                    has_acc = 1.0
                if "sim" in atypes:
                    has_sim = 1.0
                if "device" in atypes:
                    has_dev = 1.0
                two_hop_nodes.add(v)
                v_nbrs = adj.get(v)
                if v_nbrs:
                    for v2 in v_nbrs:
                        if v2 != app_id:
                            two_hop_nodes.add(v2)
            two_hop_cnt = float(len(two_hop_nodes))
        else:
            node_deg = 0
            w_deg = 0.0
            min_edge_dt = SENTINEL_DT_MINS
            has_per = has_acc = has_sim = has_dev = 0.0
            two_hop_cnt = 0.0

        cstats = node_comp_stats.get(
            app_id,
            (
                1.0,
                0.0,
                SENTINEL_DT_MINS,
                SENTINEL_DT_MINS,
                0.0,
                0.0,
                0.0,
                is_odd,
                0.0,
                0.0,
                0.0,
            ),
        )

        bs_v = b_surp_list[ci]
        ps_v = p_surp_list[ci]

        rows_append(
            (
                # Tier 1
                row["er_max_name_sim"],
                row["er_branch_15m_count"],
                row["er_branch_60m_count"],
                row["er_pin_15m_count"],
                row["er_pin_60m_count"],
                sess_list[ci],
                amt,
                _log1p(amt),
                is_odd,
                is_round,
                is_max,
                1.0 if ch == "android" else 0.0,
                1.0 if ch == "ios" else 0.0,
                1.0 if ch == "web" else 0.0,
                bs_v,
                ps_v,
                b_same_list[ci],
                p_ifsc_list[ci],
                # Tier 2
                float(dev_apps[d]) if d else 0.0,
                float(len(dev_persons[d])) if d else 0.0,
                float(len(dev_sims[d])) if d else 0.0,
                float(len(dev_accts[d])) if d else 0.0,
                float(sim_apps[s]) if s else 0.0,
                float(len(sim_devs[s])) if s else 0.0,
                float(len(sim_persons[s])) if s else 0.0,
                float(len(sim_pins[s])) if s else 0.0,
                float(acct_apps[a]) if a else 0.0,
                float(len(acct_persons[a])) if a else 0.0,
                float(len(acct_devs[a])) if a else 0.0,
                float(per_apps[p]) if p else 0.0,
                float(len(per_devs[p])) if p else 0.0,
                float(len(per_accts[p])) if p else 0.0,
                float(len(per_sims[p])) if p else 0.0,
                # Tier 3
                cstats[0],
                cstats[1],
                cstats[2],
                cstats[3],
                cstats[4],
                cstats[5],
                cstats[6],
                cstats[7],
                cstats[8],
                cstats[9],
                cstats[10],
                float(node_deg),
                w_deg,
                two_hop_cnt,
                min_edge_dt,
                has_per,
                has_acc,
                has_sim,
                has_dev,
                1.0 if app_id in hairball_set else 0.0,
            )
        )

        diagnostics[app_id] = {
            "ts": row["ts_str"],
            "branch_burst": {
                "surprise": round(bs_v, 4),
                "observed": b_k_list[ci],
                "expected": round(b_mu_list[ci], 5),
            },
            "pin_burst": {
                "surprise": round(ps_v, 4),
                "observed": p_k_list[ci],
                "expected": round(p_mu_list[ci], 5),
            },
            "res_device_id": d,
            "res_sim_id": s,
            "res_account_id": a,
            "res_person_id": p,
            "res_branch_id": row["res_branch_id"],
            "pin_code": row["pin_code"],
            "amount": amt,
        }

    # Final NaN/inf sanitization guarantee.
    mat = np.asarray(rows_mat, dtype=np.float64)
    np.nan_to_num(mat, copy=False, nan=0.0, posinf=SENTINEL_DT_MINS, neginf=0.0)
    df = pd.DataFrame(mat, index=input_app_ids, columns=list(FEATURE_COLUMNS))
    df.index.name = "application_id"
    return FeatureResult(features=df, diagnostics=diagnostics)


def extract_features(
    er_rows: Iterable[Mapping[str, Any]],
    pruned_graph: nx.Graph,
    *,
    pruned_hairball_nodes: set[str] | None = None,
    alpha_eb: float = 48.0,
    min_mu: float = 1e-4,
) -> pd.DataFrame:
    """Convenience wrapper returning only the feature ``DataFrame``."""
    return extract_feature_bundle(
        er_rows,
        pruned_graph,
        pruned_hairball_nodes=pruned_hairball_nodes,
        alpha_eb=alpha_eb,
        min_mu=min_mu,
    ).features
