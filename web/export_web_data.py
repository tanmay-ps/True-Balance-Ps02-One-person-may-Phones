"""Export real ps02_v3 inference, graph, latency, and evaluation data to public/data/.

Does NOT modify any file inside ps02_v3/ps02_v3/.
Run from anywhere:
    python ps02_v3/web/export_web_data.py
"""
import csv
import gc
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict

# Locate ps02_v3 project root (handles nested ps02_v3/ps02_v3/ layout or flat ps02_v3/)
WEB_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(WEB_DIR)
if os.path.exists(os.path.join(PARENT_DIR, "ps02_v3", "run.py")):
    PS02_ROOT = os.path.join(PARENT_DIR, "ps02_v3")
elif os.path.exists(os.path.join(PARENT_DIR, "run.py")):
    PS02_ROOT = PARENT_DIR
else:
    raise FileNotFoundError(f"Could not locate ps02_v3 run.py near {PARENT_DIR}")

sys.path.insert(0, PS02_ROOT)

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

import run as ps02_run
from src import train as T
from src.augment import augment
from src.ecod import _raw as ecod_raw, blend, forest_raw
from src.features import causal_order, extract_features
from src.generator import FAMILIES, HARD_NEGATIVES, generate_dataset
from src.propagation import diffuse_scores, propagate_scores
from src.resolver import INPUT_COLUMNS, normalize_pin, resolve_entities
from src.ring_clustering import BRANCH_WINDOW, CROSS_PIN_WINDOW, PIN_WINDOW, assign_rings

OUT_DIR = os.path.join(WEB_DIR, "public", "data")
DATASETS_DIR = os.path.join(OUT_DIR, "datasets")
SCORES_DIR = os.path.join(OUT_DIR, "scores")
os.makedirs(DATASETS_DIR, exist_ok=True)
os.makedirs(SCORES_DIR, exist_ok=True)

MAX_GRAPH_NODES = 40

ENTITY_KINDS = [
    ("res_device_id", "device", "Shared Device"),
    ("res_sim_id", "sim", "Shared SIM"),
    ("res_account_id", "account", "Shared Payout Account"),
    ("res_person_id", "person", "Resolved Person"),
]

# Plain-English metadata for all 61 model features (X1 + propagation)
FEATURE_LABELS = {
    "prior_apps_account": "Prior apps on payout account",
    "prior_apps_device": "Prior apps on device",
    "prior_apps_sim": "Prior apps on SIM",
    "prior_apps_person": "Prior apps by same person",
    "persons_per_account": "Distinct people using payout account",
    "persons_per_device": "Distinct people using device",
    "accounts_per_device": "Payout accounts linked to device",
    "accounts_per_person": "Payout accounts used by person",
    "sims_per_device": "SIM cards seen on device",
    "devices_per_sim": "Devices seen with SIM card",
    "comp_size": "Linked cluster size",
    "comp_unique_persons": "Unique people in cluster",
    "comp_unique_accounts": "Unique payout accounts in cluster",
    "comp_unique_devices": "Unique devices in cluster",
    "comp_unique_sims": "Unique SIMs in cluster",
    "comp_edge_density": "Cluster connection density",
    "comp_edges_per_node": "Average links per applicant",
    "comp_channel_mixed": "Uses both web and Android channels",
    "comp_min_gap_mins": "Shortest time gap in cluster",
    "comp_median_gap_mins": "Median time gap in cluster",
    "comp_span_mins": "Total time span of cluster",
    "mins_since_account": "Minutes since account last seen",
    "mins_since_device": "Minutes since device last seen",
    "mins_since_sim": "Minutes since SIM last seen",
    "mins_since_person": "Minutes since person last seen",
    "er_max_name_sim": "Closest fuzzy name match score",
    "er_branch_15m_count": "Bank branch volume (last 15 min)",
    "er_branch_60m_count": "Bank branch volume (last 60 min)",
    "er_pin_15m_count": "PIN code volume (last 15 min)",
    "er_pin_60m_count": "PIN code volume (last 60 min)",
    "session_prior_count": "Earlier apps in same rapid session",
    "same_amt_pin_1hr_count": "Exact same amount in PIN (last 1 hr)",
    "pin_unique_ifsc_15m": "Distinct bank branches in PIN (15 min)",
    "session_amt_std": "Amount variation within session",
    "session_interarrival_std": "Timing regularity within session",
    "amount": "Loan amount requested (INR)",
    "amount_high_flag": "High loan amount (≥ ₹40,000)",
    "is_night_ts": "Submitted overnight (midnight–5 AM)",
    "hour_sin": "Time-of-day cycle (sine)",
    "hour_cos": "Time-of-day cycle (cosine)",
    "is_web_channel": "Submitted via web browser",
    "same_person_rapid_1hr": "Same person applying rapidly (1 hr)",
    "comp_amt_max_min_ratio": "Largest-to-smallest loan ratio in cluster",
    "amt_vs_comp_min_ratio": "Amount vs. smallest cluster loan",
    "device_pin_prefix_count_1hr": "Distant PIN zones on one device (1 hr)",
    "device_pin_count_1hr": "Distinct PIN codes on one device (1 hr)",
    "node_edge_type_diversity": "Types of shared IDs on applicant",
    "comp_max_node_edge_diversity": "Max shared-ID types on any cluster member",
    "eb_branch_15m": "Branch spike surprise (15 min)",
    "eb_branch_60m": "Branch spike surprise (60 min)",
    "eb_pin_15m": "PIN code spike surprise (15 min)",
    "eb_pin_60m": "PIN code spike surprise (60 min)",
    "same_amt_branch_6h_count": "Same amount at bank branch (6 hrs)",
    "same_amt_pin_share_1h": "Share of PIN volume with same amount (1 hr)",
    "eb_same_amt_pin_1h": "Same-amount spike surprise in PIN (1 hr)",
    "p1": "Pass-1 initial fraud score",
    "max_1hop_p1": "Highest Pass-1 score among direct links",
    "mean_1hop_p1": "Average Pass-1 score among direct links",
    "sum_1hop_p1": "Total Pass-1 score of direct links",
    "max_2hop_p1": "Highest Pass-1 score 2 hops away",
    "mean_2hop_p1": "Average Pass-1 score 2 hops away",
}

FAMILY_NAMES = {
    "F01_shared_payout_funnel": "Shared Payout Funnel",
    "F02_device_farm_id_tweaks": "Device Farm (ID Tweaks)",
    "F03_recycled_burner_sim": "Recycled Burner SIM",
    "F04_identifier_rotation_chain": "Identifier Rotation Chain",
    "F05_coordinated_script_burst": "Coordinated Script Burst",
    "F06_agent_straw_borrowers": "Agent Straw Borrowers",
    "F07_slow_drip_sleeper": "Slow-Drip Sleeper Ring",
    "F08_pure_identity_reuse": "Pure Identity Reuse",
    "F09_cross_channel_mesh": "Cross-Channel Mesh",
    "F10_small_tight_pair": "Small Tight Pair",
    "F11_first_party_stacking": "First-Party Stacking",
    "F12_test_and_drain": "Test-and-Drain Probe",
    "F13_geo_teleport_device": "Geo-Teleporting Device",
    "F14_nocturnal_emulator_sweep": "Nocturnal Emulator Sweep",
    "F15_hub_spoke_broker": "Hub-and-Spoke Broker",
    "Z_zero_hardware_burst": "Zero-Hardware Burst (Augmented)",
}

FAMILY_DESCRIPTIONS = {
    "F01_shared_payout_funnel": "Different borrowers funnelling loan payouts into the same bank account.",
    "F02_device_farm_id_tweaks": "One identity tweaking names/DOBs repeatedly on the same device.",
    "F03_recycled_burner_sim": "One SIM reused across different borrowers and distant PIN codes.",
    "F04_identifier_rotation_chain": "Sequential chain rotating device → SIM → payout account at each hop.",
    "F05_coordinated_script_burst": "Web burst in one PIN with identical loan amounts across different banks (no shared ID).",
    "F06_agent_straw_borrowers": "Agent-assisted high-value loans at one branch within hours (no shared ID).",
    "F07_slow_drip_sleeper": "Shared account or SIM spaced slowly across 20–85 days.",
    "F08_pure_identity_reuse": "Same person applying repeatedly with fresh devices, SIMs, and accounts.",
    "F09_cross_channel_mesh": "Two people cycling combos of devices, SIMs, and accounts across web and Android.",
    "F10_small_tight_pair": "Pair of applications minutes apart sharing device plus account or SIM.",
    "F11_first_party_stacking": "One person stacking identical loans rapidly across web and Android.",
    "F12_test_and_drain": "Tiny probe loan (₹1k–₹2k) followed by high-value drains (₹40k–₹50k).",
    "F13_geo_teleport_device": "Single device submitting from 3 distant PIN zones inside 30 minutes.",
    "F14_nocturnal_emulator_sweep": "Midnight–4 AM Android burst from one PIN and bank branch (no shared ID).",
    "F15_hub_spoke_broker": "Central broker connected to 3 spokes and 3 outer leaves via mixed IDs.",
    "Z_zero_hardware_burst": "Augmented zero-hardware bursts across single or neighbouring PIN codes.",
}


def fmt_inr(value):
    n = int(round(float(value)))
    s = str(abs(n))
    if len(s) > 3:
        last3 = s[-3:]
        rest = s[:-3]
        parts = []
        while len(rest) > 2:
            parts.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.append(rest)
        s = ",".join(reversed(parts)) + "," + last3
    return ("-" if n < 0 else "") + "₹" + s


def fmt_duration(mins):
    if mins < 1:
        return f"{int(round(mins * 60))} sec"
    if mins < 120:
        return f"{mins:.1f} min"
    if mins < 2880:
        return f"{mins / 60:.1f} hr"
    return f"{mins / 1440:.1f} days"


def safe_float(val, digits=6):
    v = float(val)
    if math.isnan(v) or math.isinf(v):
        return 0.0
    return round(v, digits)


def write_scores_csv_string(app_ids, scores, rings):
    buf = io.StringIO()
    buf.write(",".join(ps02_run.OUTPUT_HEADER) + "\n")
    for app_id, score, ring in zip(app_ids, scores, rings):
        aid = str(app_id)
        if any(c in aid for c in ',"\r\n'):
            aid = '"%s"' % aid.replace('"', '""')
        buf.write("%s,%.6f,%s\n" % (aid, float(score), ring or '""'))
    return buf.getvalue()


def score_with_timings(apps, models):
    """Run ps02_v3 pipeline with exact stage-by-stage CPU timing."""
    config = models["config"]
    t0 = time.perf_counter()
    notes = []
    sanitized = ps02_run.sanitize_input(apps, notes=notes)
    t1 = time.perf_counter()
    resolved = resolve_entities(sanitized)
    t2 = time.perf_counter()
    X1 = extract_features(resolved)[config["x1_columns"]]
    t3 = time.perf_counter()
    X1_np = X1.to_numpy()
    p1 = models["pass1"].predict(X1_np, num_threads=1)
    t4 = time.perf_counter()
    X2 = propagate_scores(resolved, X1, p1)[config["x2_columns"]]
    t5 = time.perf_counter()
    p2_raw = models["pass2"].predict(X2.to_numpy(), num_threads=1)
    t6 = time.perf_counter()
    ecod_score = np.minimum(ecod_raw(models["ecod"], X1) / models["ecod"]["scale"], 1.0)
    iso_raw = forest_raw(models["iso_forest"], X1_np)
    iso_score = np.clip(
        (iso_raw - models["iso_forest"]["lo"]) / (models["iso_forest"]["hi"] - models["iso_forest"]["lo"]),
        0.0, 1.0,
    )
    w = config["w"]
    p2_blended = blend(p2_raw, models, X1, w)
    t7 = time.perf_counter()
    scores_diffused = np.round(diffuse_scores(resolved, p2_blended), 6)
    scores_causal = np.round(p2_blended, 6)
    t8 = time.perf_counter()
    rings_diff_backfill = assign_rings(resolved, scores_diffused, config["tau"], "backfill")
    rings_diff_strict = assign_rings(resolved, scores_diffused, config["tau"], "strict")
    rings_diff_nobackstop = assign_rings(resolved, scores_diffused, config["tau"], "backfill", backstop=False)
    rings_causal_backfill = assign_rings(resolved, scores_causal, config["tau_causal"], "backfill")
    rings_causal_strict = assign_rings(resolved, scores_causal, config["tau_causal"], "strict")
    t9 = time.perf_counter()

    timings_ms = [
        {"stage": "Input Repair & Parsing", "ms": round((t1 - t0) * 1000, 1)},
        {"stage": "Entity Resolution (ER V4)", "ms": round((t2 - t1) * 1000, 1)},
        {"stage": "Causal Features (55 signals)", "ms": round((t3 - t2) * 1000, 1)},
        {"stage": "Pass-1 LightGBM", "ms": round((t4 - t3) * 1000, 1)},
        {"stage": "1-Hop / 2-Hop Propagation", "ms": round((t5 - t4) * 1000, 1)},
        {"stage": "Pass-2 LightGBM", "ms": round((t6 - t5) * 1000, 1)},
        {"stage": "ECOD + IsolationForest Blend", "ms": round((t7 - t6) * 1000, 1)},
        {"stage": "Batch Score Diffusion", "ms": round((t8 - t7) * 1000, 1)},
        {"stage": "Ring Clustering (Backfill)", "ms": round((t9 - t8) * 1000, 1)},
    ]
    total_warm_ms = round((t9 - t0) * 1000, 1)

    return {
        "resolved": resolved,
        "X1": X1,
        "X2": X2,
        "p1": p1,
        "p2_raw": p2_raw,
        "ecod_score": ecod_score,
        "iso_score": iso_score,
        "scores_diffused": scores_diffused,
        "scores_causal": scores_causal,
        "rings": {
            "diffused_backfill": rings_diff_backfill,
            "diffused_strict": rings_diff_strict,
            "diffused_nobackstop": rings_diff_nobackstop,
            "causal_backfill": rings_causal_backfill,
            "causal_strict": rings_causal_strict,
        },
        "timings_ms": timings_ms,
        "total_warm_ms": total_warm_ms,
        "notes": notes,
    }


def build_burst_edges(g_df, subset_indices, score_col):
    """Reconstruct exact zero-hardware burst proximity links matching src/ring_clustering.py."""
    edges = []
    seen = set()
    rows = g_df.loc[subset_indices].copy()
    stamps = pd.to_datetime(rows["ts"], format="ISO8601")
    secs = (stamps.to_numpy().astype("datetime64[s]").astype(np.int64)).tolist()
    idxs = rows.index.tolist()
    pins = [normalize_pin(v) for v in rows["pin_code"].tolist()]
    branches = rows["res_branch_id"].astype(str).tolist()
    amounts = rows["amount"].astype(str).tolist()
    channels = rows["channel"].astype(str).tolist()
    app_ids = rows["application_id"].astype(str).tolist()

    order = sorted(range(len(idxs)), key=lambda k: (secs[k], app_ids[k]))
    first_ts = secs[order[0]] if order else 0

    for a_pos in range(len(order)):
        i = order[a_pos]
        if not pins[i]:
            continue
        for b_pos in range(a_pos + 1, len(order)):
            j = order[b_pos]
            dt = secs[j] - secs[i]
            if dt > BRANCH_WINDOW:
                break
            link_type = None
            label = None
            if pins[i] == pins[j] and branches[i] and branches[i] == branches[j]:
                link_type = "burst_branch"
                label = f"Same PIN & branch ({int(round(dt/60))}m apart)"
            elif pins[i] == pins[j] and dt <= PIN_WINDOW:
                link_type = "burst_pin"
                label = f"Same PIN ({int(round(dt/60))}m apart)"
            elif (
                amounts[i] and amounts[i] == amounts[j]
                and channels[i] == channels[j]
                and pins[j] and pins[i][:3] == pins[j][:3]
                and dt <= CROSS_PIN_WINDOW
            ):
                link_type = "burst_cross_pin"
                label = f"Cross-PIN {pins[i][:3]}xxx same ₹ & channel ({int(round(dt/60))}m)"
            if link_type:
                pair = (app_ids[i], app_ids[j]) if app_ids[i] < app_ids[j] else (app_ids[j], app_ids[i])
                if pair not in seen:
                    seen.add(pair)
                    edges.append({
                        "id": f"b_{pair[0]}_{pair[1]}",
                        "source": app_ids[i],
                        "target": app_ids[j],
                        "kind": link_type,
                        "label": label,
                        "deltaMins": round(dt / 60.0, 1),
                    })
    # Keep graph crisp: cap burst edges per node if very dense
    if len(edges) > 65:
        edges = sorted(edges, key=lambda e: e["deltaMins"])[:65]
    return edges


def build_ring_reasons_and_verdict(g, X_ring, tau, backstop_count, has_shared_ids, cross_pin_flag, burst_span_mins):
    """Build plain-English verdict + ranked risk drivers strictly from ps02_v3 features."""
    n = len(g)
    people = int(g["res_person_id"][g["res_person_id"] != ""].nunique())
    flagged_n = int((g["fraud_score"] >= tau).sum())
    total_amt = float(g["money"].sum())
    max_score = float(g["fraud_score"].max())
    avg_score = float(g["fraud_score"].mean())

    drivers = []
    # Shared strong entities
    shared_summary = []
    for col, short_key, label in ENTITY_KINDS:
        if col == "res_person_id":
            continue
        vc = g[col][g[col] != ""].value_counts()
        if len(vc) and int(vc.iloc[0]) >= 2:
            cnt = int(vc.iloc[0])
            n_shared = int((vc >= 2).sum())
            shared_summary.append((cnt, short_key, label.lower(), n_shared))
            drivers.append({
                "priority": 100 + cnt * 2,
                "signal": f"Shared {short_key}",
                "metric": f"{cnt}/{n} apps",
                "detail": f"{cnt} of {n} applications share one {short_key.upper() if short_key == 'sim' else short_key} ({people} resolved {'person' if people == 1 else 'people'} in this ring).",
                "severity": "critical" if cnt >= 3 else "high",
            })

    if people > 0 and people < n:
        drivers.append({
            "priority": 96 + (n - people),
            "signal": "Identity reuse",
            "metric": f"{n} → {people} {'person' if people == 1 else 'people'}",
            "detail": f"Entity resolution collapsed {n} applications into only {people} unique {'person' if people == 1 else 'people'} (catching typos, honorifics, or DOB tweaks).",
            "severity": "critical",
        })

    zones = float(X_ring["device_pin_prefix_count_1hr"].max())
    if zones >= 3:
        drivers.append({
            "priority": 135,
            "signal": "Geo-teleportation",
            "metric": f"{int(zones)} zones / 1 hr",
            "detail": f"One device submitted applications across {int(zones)} distant PIN zones within a single hour.",
            "severity": "critical",
        })

    ratio_val = float(X_ring["comp_amt_max_min_ratio"].max())
    if ratio_val >= 10:
        min_amt = float(g["money"].min())
        max_amt = float(g["money"].max())
        drivers.append({
            "priority": 108,
            "signal": "Test-and-drain amounts",
            "metric": f"{ratio_val:.0f}× spread",
            "detail": f"A small probe loan ({fmt_inr(min_amt)}) sits alongside much larger loans ({fmt_inr(max_amt)} — {ratio_val:.0f}× larger).",
            "severity": "critical",
        })

    if burst_span_mins <= 60:
        drivers.append({
            "priority": 92,
            "signal": "Rapid burst velocity",
            "metric": fmt_duration(burst_span_mins),
            "detail": f"All {n} applications arrived within {fmt_duration(burst_span_mins)}.",
            "severity": "high",
        })
    elif burst_span_mins >= 20 * 1440 and has_shared_ids:
        drivers.append({
            "priority": 74,
            "signal": "Slow-drip sleeper span",
            "metric": fmt_duration(burst_span_mins),
            "detail": f"Linked applications were deliberately spaced out across {fmt_duration(burst_span_mins)} to slip past short-window rules.",
            "severity": "high",
        })

    same_amt_vc = g["money"].value_counts()
    if len(same_amt_vc) and int(same_amt_vc.iloc[0]) >= 3:
        c = int(same_amt_vc.iloc[0])
        amt = float(same_amt_vc.index[0])
        drivers.append({
            "priority": 86,
            "signal": "Identical loan amounts",
            "metric": f"{c}× {fmt_inr(amt)}",
            "detail": f"{c} applications request the exact same loan amount ({fmt_inr(amt)}).",
            "severity": "high",
        })

    night_share = float(X_ring["is_night_ts"].mean())
    if night_share >= 0.5:
        drivers.append({
            "priority": 78,
            "signal": "Overnight sweep",
            "metric": f"{int(round(night_share * 100))}% night",
            "detail": f"{int(round(night_share * 100))}% of applications arrived between midnight and 5:00 AM.",
            "severity": "high",
        })

    surprise = max(float(X_ring["eb_branch_60m"].max()), float(X_ring["eb_pin_15m"].max()), float(X_ring["eb_same_amt_pin_1h"].max()))
    if surprise >= 3.0:
        drivers.append({
            "priority": 68,
            "signal": "Unusual volume spike",
            "metric": f"{surprise:.1f} surprise",
            "detail": f"Local branch or PIN activity surged sharply above its own causal baseline (Empirical-Bayes surprise {surprise:.1f}).",
            "severity": "moderate" if surprise < 6 else "high",
        })

    channel_mixed = int((g["channel"].nunique() > 1))
    if channel_mixed:
        drivers.append({
            "priority": 52,
            "signal": "Cross-channel activity",
            "metric": "Android + Web",
            "detail": "Applications switch between Android app and web browser inside the same cluster.",
            "severity": "moderate",
        })

    if cross_pin_flag:
        drivers.append({
            "priority": 82,
            "signal": "Cross-PIN burst match",
            "metric": f"{g['pin_code'].nunique()} PINs",
            "detail": "No shared hardware ID; grouped across neighbouring PINs (same 3-digit prefix, amount, and channel within 10 min).",
            "severity": "high",
        })
    elif not has_shared_ids:
        drivers.append({
            "priority": 80,
            "signal": "Zero-hardware burst",
            "metric": "No shared IDs",
            "detail": "Clean devices, SIMs, and payout accounts — linked strictly by tight time, PIN/branch, and amount coordination (≤ 6 hr cap).",
            "severity": "high",
        })

    if backstop_count > 0:
        drivers.append({
            "priority": 48,
            "signal": "Backstop recovery",
            "metric": f"+{backstop_count} row{'s' if backstop_count > 1 else ''}",
            "detail": f"{backstop_count} borderline member{'s' if backstop_count > 1 else ''} (score ≥ τ/2) attached via the 1%-capped same-PIN/branch/amount backstop.",
            "severity": "moderate",
        })

    hop1_max = float(X_ring["max_1hop_p1"].max())
    if hop1_max >= tau:
        drivers.append({
            "priority": 45,
            "signal": "Neighbor risk spillover",
            "metric": f"{hop1_max * 100:.0f}% max",
            "detail": f"Directly linked earlier applications reached a Pass-1 score of {hop1_max:.3f}, amplifying downstream risk.",
            "severity": "moderate",
        })

    # Always include model summary driver
    drivers.append({
        "priority": 10,
        "signal": "Peak score vs. threshold",
        "metric": f"{max_score:.3f} / {tau:.3f}",
        "detail": f"{flagged_n} of {n} members exceed the decision threshold ({tau:.3f}), totaling {fmt_inr(total_amt)} in requested credit.",
        "severity": "info",
    })

    drivers.sort(key=lambda d: -d["priority"])

    # Determine ring archetype label (purely from observed features, NO ground truth!)
    if zones >= 3:
        pattern_tag = "Geo-Teleporting Device"
    elif ratio_val >= 10:
        pattern_tag = "Test-and-Drain Pattern"
    elif not has_shared_ids and night_share >= 0.5:
        pattern_tag = "Overnight Burst Ring"
    elif not has_shared_ids and cross_pin_flag:
        pattern_tag = "Cross-PIN Burst Ring"
    elif not has_shared_ids:
        pattern_tag = "Zero-Hardware Burst"
    elif people == 1 and n >= 2:
        pattern_tag = "Single-Identity Reuse"
    elif shared_summary:
        # Sort by count desc
        shared_summary.sort(key=lambda t: -t[0])
        top_types = {t[1] for t in shared_summary}
        if len(top_types) >= 3:
            pattern_tag = "Multi-ID Broker Mesh"
        elif "account" in top_types and "device" not in top_types and "sim" not in top_types:
            pattern_tag = "Shared Payout Funnel"
        elif "sim" in top_types and "device" not in top_types and "account" not in top_types:
            pattern_tag = "Shared SIM Ring"
        elif "device" in top_types and "account" in top_types:
            pattern_tag = "Tight Device + Account Link"
        elif "device" in top_types:
            pattern_tag = "Shared Device Cluster"
        else:
            pattern_tag = "Linked Entity Ring"
    else:
        pattern_tag = "Coordinated Cluster"

    # Build crisp one-sentence plain-English verdict
    who = f"{n} loan applications"
    if people == 1:
        who += " (all resolving to 1 person)"
    elif people < n:
        who += f" ({people} distinct people)"
    else:
        who += f" ({people} separate names)"

    if zones >= 3:
        how = f"using one device across {int(zones)} distant PIN zones in {fmt_duration(burst_span_mins)}"
    elif shared_summary:
        parts = []
        for cnt, short_key, lbl, n_sh in shared_summary[:3]:
            nice = "SIM" if short_key == "sim" else ("payout account" if short_key == "account" else "device")
            if n_sh == 1:
                parts.append(f"1 shared {nice}")
            else:
                parts.append(f"{n_sh} shared {nice}s")
        if len(parts) == 1:
            how = f"linked by {parts[0]}"
        elif len(parts) == 2:
            how = f"linked by {parts[0]} and {parts[1]}"
        else:
            how = f"linked by {', '.join(parts[:-1])}, and {parts[-1]}"
    elif people < n:
        how = "linked strictly by matching identity resolution despite fresh hardware"
    elif cross_pin_flag:
        how = f"with no shared IDs but matching ₹ amount and channel across {g['pin_code'].nunique()} nearby PIN codes"
    else:
        how = f"with no shared hardware, clustered inside {fmt_duration(burst_span_mins)} at the same PIN/branch"

    if ratio_val >= 10:
        why = f"with a {ratio_val:.0f}× test-and-drain loan jump totaling {fmt_inr(total_amt)}"
    elif night_share >= 0.5:
        why = f"mostly submitted between midnight and 5 AM ({fmt_inr(total_amt)} exposure)"
    elif same_amt_vc.iloc[0] >= 3:
        why = f"including {int(same_amt_vc.iloc[0])} identical {fmt_inr(same_amt_vc.index[0])} requests ({fmt_inr(total_amt)} total)"
    elif burst_span_mins <= 60:
        why = f"arriving within {fmt_duration(burst_span_mins)} ({fmt_inr(total_amt)} exposure)"
    else:
        why = f"spanning {fmt_duration(burst_span_mins)} ({fmt_inr(total_amt)} total exposure)"

    verdict = f"{who} {how} — flagged {why}."
    return verdict, pattern_tag, drivers[:6]


def build_dataset_payload(dataset_id, label, short_label, description, source_kind, apps, models):
    """Build strictly production-like inference payload with ZERO ground-truth labels."""
    res = score_with_timings(apps, models)
    config = models["config"]
    resolved = res["resolved"]
    X1 = res["X1"].reset_index(drop=True)
    X2 = res["X2"].reset_index(drop=True)

    # Save exact byte-identical scores.csv files (default diffused+backfill & causal+backfill)
    app_ids = ps02_run.raw_ids(apps)
    diff_csv = write_scores_csv_string(app_ids, res["scores_diffused"], res["rings"]["diffused_backfill"])
    causal_csv = write_scores_csv_string(app_ids, res["scores_causal"], res["rings"]["causal_backfill"])
    with open(os.path.join(SCORES_DIR, f"{dataset_id}.csv"), "w", encoding="utf-8", newline="") as f:
        f.write(diff_csv)
    with open(os.path.join(SCORES_DIR, f"{dataset_id}_causal.csv"), "w", encoding="utf-8", newline="") as f:
        f.write(causal_csv)

    base_frame = resolved[
        ["application_id", "ts", "name", "dob", "pin_code", "device_id", "sim_hash",
         "payout_account_hash", "ifsc", "amount", "channel",
         "res_person_id", "res_device_id", "res_sim_id", "res_account_id", "res_branch_id"]
    ].reset_index(drop=True).copy()
    base_frame["application_id"] = app_ids
    base_frame["time"] = pd.to_datetime(resolved["ts"], format="ISO8601").to_numpy()
    base_frame["money"] = pd.to_numeric(resolved["amount"], errors="coerce").fillna(0.0).to_numpy()
    base_frame["p1"] = np.round(res["p1"], 6)
    base_frame["p2_raw"] = np.round(res["p2_raw"], 6)
    base_frame["ecod"] = np.round(res["ecod_score"], 6)
    base_frame["iso"] = np.round(res["iso_score"], 6)

    modes_out = {}
    mode_specs = [
        ("diffused_backfill", "scores_diffused", config["tau"], "diffused_nobackstop"),
        ("diffused_strict", "scores_diffused", config["tau"], None),
        ("causal_backfill", "scores_causal", config["tau_causal"], None),
    ]

    for mode_key, score_key, tau_val, nobackstop_key in mode_specs:
        tau = float(tau_val)
        scores = res[score_key]
        ring_arr = res["rings"][mode_key]
        nobackstop_arr = res["rings"][nobackstop_key] if nobackstop_key else None

        frame = base_frame.copy()
        frame["fraud_score"] = scores
        frame["ring_id"] = ring_arr
        frame["flag"] = scores >= tau
        frame["backstop_added"] = (
            ((ring_arr != "") & (nobackstop_arr == "")) if nobackstop_arr is not None else False
        )

        # Build ring objects
        rings_list = []
        ring_groups = frame[frame["ring_id"] != ""].groupby("ring_id")
        for ring_id, g in ring_groups:
            member_pos = g.index.to_numpy()
            X_ring = X2.iloc[member_pos]
            span_mins = (g["time"].max() - g["time"].min()).total_seconds() / 60.0
            n_members = len(g)
            n_flagged = int(g["flag"].sum())
            max_score = float(g["fraud_score"].max())
            mean_score = float(g["fraud_score"].mean())
            total_exposure = float(g["money"].sum())
            backstop_n = int(g["backstop_added"].sum())

            unique_persons = int(g["res_person_id"][g["res_person_id"] != ""].nunique())
            unique_devices = int(g["res_device_id"][g["res_device_id"] != ""].nunique())
            unique_sims = int(g["res_sim_id"][g["res_sim_id"] != ""].nunique())
            unique_accounts = int(g["res_account_id"][g["res_account_id"] != ""].nunique())

            # Graph nodes (cap at MAX_GRAPH_NODES highest scoring)
            g_sorted = g.sort_values(["fraud_score", "application_id"], ascending=[False, True])
            g_graph = g_sorted.head(MAX_GRAPH_NODES)

            shared_entities = []
            edges = []
            for col, short_key, kind_label in ENTITY_KINDS:
                if col == "res_person_id":
                    continue
                for ent_val, ent_members in g_graph[g_graph[col] != ""].groupby(col):
                    if len(ent_members) >= 2:
                        ent_id = f"{short_key}:{ent_val[:12]}"
                        shared_entities.append({
                            "id": ent_id,
                            "kind": short_key,
                            "label": kind_label,
                            "rawValue": str(ent_val),
                            "count": int(len(ent_members)),
                        })
                        for m_idx, m_row in ent_members.iterrows():
                            edges.append({
                                "id": f"e_{ent_id}_{m_row['application_id']}",
                                "source": ent_id,
                                "target": str(m_row["application_id"]),
                                "kind": short_key,
                                "label": kind_label,
                            })

            # Also emit resolved-person hubs when >=2 apps collapse to one person
            for p_val, p_members in g_graph[g_graph["res_person_id"] != ""].groupby("res_person_id"):
                if len(p_members) >= 2:
                    ent_id = f"person:{p_val}"
                    shared_entities.append({
                        "id": ent_id,
                        "kind": "person",
                        "label": "Resolved Person",
                        "rawValue": str(p_val),
                        "count": int(len(p_members)),
                    })
                    for _, m_row in p_members.iterrows():
                        edges.append({
                            "id": f"e_{ent_id}_{m_row['application_id']}",
                            "source": ent_id,
                            "target": str(m_row["application_id"]),
                            "kind": "person",
                            "label": "Same Resolved Person",
                        })

            has_shared_ids = any(e["kind"] in ("device", "sim", "account") for e in edges)
            burst_edges = []
            cross_pin_flag = False
            if not has_shared_ids:
                burst_edges = build_burst_edges(frame, g_graph.index.tolist(), "fraud_score")
                cross_pin_flag = any(e["kind"] == "burst_cross_pin" for e in burst_edges) or g["pin_code"].nunique() > 1

            # Check shared counts across ALL ring members (not just graph cap)
            shared_device_cnt = int((g["res_device_id"][g["res_device_id"] != ""].value_counts() >= 2).sum())
            shared_sim_cnt = int((g["res_sim_id"][g["res_sim_id"] != ""].value_counts() >= 2).sum())
            shared_account_cnt = int((g["res_account_id"][g["res_account_id"] != ""].value_counts() >= 2).sum())
            shared_person_cnt = int((g["res_person_id"][g["res_person_id"] != ""].value_counts() >= 2).sum())

            verdict, pattern_tag, drivers = build_ring_reasons_and_verdict(
                g, X_ring, tau, backstop_n,
                has_shared_ids=(shared_device_cnt + shared_sim_cnt + shared_account_cnt) > 0,
                cross_pin_flag=cross_pin_flag,
                burst_span_mins=span_mins,
            )

            # Member rows (all members for the pull-out table, sorted by time or score)
            members_out = []
            for m_idx, m_row in g.sort_values(["time", "application_id"]).iterrows():
                score_val = float(m_row["fraud_score"])
                members_out.append({
                    "application_id": str(m_row["application_id"]),
                    "ts": str(m_row["ts"]),
                    "name": str(m_row["name"]),
                    "dob": str(m_row["dob"]),
                    "pin_code": str(m_row["pin_code"]),
                    "ifsc": str(m_row["ifsc"]),
                    "channel": str(m_row["channel"]),
                    "amount": int(round(float(m_row["money"]))),
                    "device_id": str(m_row["device_id"]),
                    "sim_hash": str(m_row["sim_hash"]),
                    "payout_account_hash": str(m_row["payout_account_hash"]),
                    "res_person_id": str(m_row["res_person_id"]),
                    "fraud_score": round(score_val, 6),
                    "p1_score": round(float(m_row["p1"]), 6),
                    "ecod_score": round(float(m_row["ecod"]), 6),
                    "iso_score": round(float(m_row["iso"]), 6),
                    "flagged": bool(score_val >= tau),
                    "backstop": bool(m_row["backstop_added"]),
                    "in_graph": str(m_row["application_id"]) in set(g_graph["application_id"].astype(str)),
                })

            # Risk tier purely from model score vs tau
            if max_score >= 0.75:
                risk_tier = "critical"
            elif max_score >= 0.45:
                risk_tier = "high"
            else:
                risk_tier = "elevated"

            # Model score composition (at peak-scoring row)
            peak_row = g_sorted.iloc[0]
            w = config["w"]
            score_mix = {
                "lgbm": round(float(peak_row["p2_raw"] * w[0]), 4),
                "ecod": round(float(peak_row["ecod"] * w[1]), 4),
                "iso": round(float(peak_row["iso"] * w[2]), 4),
                "diffusion_boost": round(max(0.0, float(peak_row["fraud_score"]) - float(peak_row["p2_raw"] * w[0] + peak_row["ecod"] * w[1] + peak_row["iso"] * w[2])), 4),
                "p1_peak": round(float(peak_row["p1"]), 4),
                "final_peak": round(float(peak_row["fraud_score"]), 4),
            }

            # Timing & velocity readouts
            ordered_times = sorted(g["time"].tolist())
            gaps_mins = [(b - a).total_seconds() / 60.0 for a, b in zip(ordered_times, ordered_times[1:])]
            min_gap = round(min(gaps_mins), 1) if gaps_mins else 0.0
            median_gap = round(float(np.median(gaps_mins)), 1) if gaps_mins else 0.0

            rings_list.append({
                "ring_id": str(ring_id),
                "pattern_tag": pattern_tag,
                "risk_tier": risk_tier,
                "verdict": verdict,
                "members_count": n_members,
                "flagged_count": n_flagged,
                "backstop_count": backstop_n,
                "max_score": round(max_score, 6),
                "mean_score": round(mean_score, 6),
                "total_exposure": int(round(total_exposure)),
                "span_mins": round(span_mins, 1),
                "span_label": fmt_duration(span_mins),
                "min_gap_mins": min_gap,
                "median_gap_mins": median_gap,
                "first_ts": ordered_times[0].strftime("%Y-%m-%dT%H:%M:%S"),
                "last_ts": ordered_times[-1].strftime("%Y-%m-%dT%H:%M:%S"),
                "night_share": round(float(X_ring["is_night_ts"].mean()), 3),
                "channels": sorted(g["channel"].unique().tolist()),
                "unique_persons": unique_persons,
                "unique_devices": unique_devices,
                "unique_sims": unique_sims,
                "unique_accounts": unique_accounts,
                "unique_pins": int(g["pin_code"].nunique()),
                "shared_device_count": shared_device_cnt,
                "shared_sim_count": shared_sim_cnt,
                "shared_account_count": shared_account_cnt,
                "shared_person_count": shared_person_cnt,
                "max_branch_surprise": round(float(X_ring["eb_branch_60m"].max()), 2),
                "max_pin_surprise": round(float(X_ring["eb_pin_15m"].max()), 2),
                "max_amt_ratio": round(float(X_ring["comp_amt_max_min_ratio"].max()), 2),
                "geo_zones_1hr": int(X_ring["device_pin_prefix_count_1hr"].max()),
                "graph_capped": n_members > MAX_GRAPH_NODES,
                "drivers": drivers,
                "score_mix": score_mix,
                "graph": {
                    "entities": shared_entities,
                    "edges": edges + burst_edges,
                },
                "members": members_out,
            })

        rings_list.sort(key=lambda r: (-r["max_score"], -r["total_exposure"], -r["members_count"]))

        flagged_mask = frame["flag"]
        total_exposure_blocked = int(round(float(frame.loc[flagged_mask, "money"].sum())))
        ring_exposure = int(round(float(frame.loc[frame["ring_id"] != "", "money"].sum())))
        total_amount = int(round(float(frame["money"].sum())))
        high_risk_count = int(flagged_mask.sum())
        singleton_flagged = int((flagged_mask & (frame["ring_id"] == "")).sum())

        # Score histogram for live scorer console (no ground truth!)
        hist_counts, hist_edges = np.histogram(scores, bins=20, range=(0.0, 1.0))
        score_histogram = [
            {
                "bin": f"{hist_edges[i]:.2f}–{hist_edges[i+1]:.2f}",
                "mid": round((hist_edges[i] + hist_edges[i + 1]) / 2, 3),
                "count": int(hist_counts[i]),
                "aboveTau": bool(hist_edges[i + 1] > tau),
            }
            for i in range(len(hist_counts))
        ]

        modes_out[mode_key] = {
            "tau": round(tau, 6),
            "summary": {
                "total_applications": int(len(frame)),
                "rings_flagged": int(len(rings_list)),
                "high_risk_applications": high_risk_count,
                "flagged_rate_pct": round(100.0 * high_risk_count / len(frame), 2),
                "singleton_flagged": singleton_flagged,
                "exposure_blocked": total_exposure_blocked,
                "ring_exposure": ring_exposure,
                "total_portfolio_amount": total_amount,
                "backstop_rows": int(frame["backstop_added"].sum()),
                "avg_ring_size": round(float(np.mean([r["members_count"] for r in rings_list])), 2) if rings_list else 0.0,
                "max_ring_size": int(max([r["members_count"] for r in rings_list])) if rings_list else 0,
            },
            "score_histogram": score_histogram,
            "rings": rings_list,
        }

    # Preview top 30 rows by default score (production view, NO ground truth)
    top_preview = base_frame.assign(
        fraud_score=res["scores_diffused"],
        ring_id=res["rings"]["diffused_backfill"],
    ).sort_values("fraud_score", ascending=False).head(30)
    preview_rows = [
        {
            "application_id": str(r["application_id"]),
            "ts": str(r["ts"]),
            "name": str(r["name"]),
            "pin_code": str(r["pin_code"]),
            "channel": str(r["channel"]),
            "amount": int(round(float(r["money"]))),
            "fraud_score": round(float(r["fraud_score"]), 6),
            "ring_id": str(r["ring_id"]),
        }
        for _, r in top_preview.iterrows()
    ]

    payload = {
        "id": dataset_id,
        "label": label,
        "short_label": short_label,
        "description": description,
        "source_kind": source_kind,
        "rows_count": int(len(apps)),
        "schema_columns": list(INPUT_COLUMNS),
        "repair_notes": res["notes"],
        "timings_ms": res["timings_ms"],
        "total_warm_ms": res["total_warm_ms"],
        "runtime_limit_ms": int(ps02_run.RUNTIME_LIMIT * 1000),
        "scores_csv_url": f"/data/scores/{dataset_id}.csv",
        "scores_causal_csv_url": f"/data/scores/{dataset_id}_causal.csv",
        "preview_top30": preview_rows,
        "modes": modes_out,
    }

    out_path = os.path.join(DATASETS_DIR, f"{dataset_id}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"wrote {out_path} ({size_kb:.1f} KB) — {payload['modes']['diffused_backfill']['summary']['rings_flagged']} rings, {payload['total_warm_ms']:.1f} ms")
    return payload, res


def measure_cold_start(csv_path, runs=3):
    """Measure real cold-start CLI runtime matching run.py --verify."""
    timings = []
    with tempfile.TemporaryDirectory() as folder:
        for _ in range(runs):
            target = os.path.join(folder, "s.csv")
            started = time.perf_counter()
            subprocess.run(
                [sys.executable, os.path.join(PS02_ROOT, "run.py"), "--input", csv_path, "--output", target],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            timings.append(round((time.perf_counter() - started) * 1000, 1))
    return timings


def parse_v3_report():
    """Extract verified comparison, unseen/stress, ER, malformed, and scale tables from v3_report.txt."""
    report_path = os.path.join(PS02_ROOT, "v3_report.txt")
    with open(report_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    # 1. Side-by-side table
    side_by_side = []
    m = re.search(r"######## SIDE BY SIDE\n(.*?)\n\n########", text, re.S)
    if m:
        for line in m.group(1).splitlines()[2:]:
            if line.startswith("|"):
                parts = [p.strip() for p in line.strip("|").split("|")]
                if len(parts) == 3:
                    side_by_side.append({"metric": parts[0], "v2": parts[1], "v3": parts[2]})

    # 2. Unseen & stress table
    unseen_stress = []
    section = re.search(r"UNSEEN AND STRESS SETS.*?\n(.*?)\n  V3 worst", text, re.S)
    if section:
        block = section.group(1)
        pattern = re.compile(
            r"^\s+(V[23])\s+(.+?)\s+PS=\s*([0-9.]+)\s+honest=([0-9.]+)%\s+\[(PASS|FAIL)\]\s+recall=([0-9.]+)\s+precision=([0-9.]+)\s+ringF1=([0-9.]+)",
            re.M,
        )
        stress_detail_pat = re.compile(r"^\s+flagged honest:\s+(.+)$")
        lines = block.splitlines()
        i = 0
        while i < len(lines):
            match = pattern.match(lines[i])
            if match:
                entry = {
                    "version": match.group(1),
                    "dataset": match.group(2).strip(),
                    "ps": float(match.group(3)),
                    "honest_pct": float(match.group(4)),
                    "status": match.group(5),
                    "recall": float(match.group(6)),
                    "precision": float(match.group(7)),
                    "ring_f1": float(match.group(8)),
                    "is_stress": "outliers" in match.group(2),
                    "honest_breakdown": None,
                }
                if i + 1 < len(lines):
                    dm = stress_detail_pat.match(lines[i + 1])
                    if dm:
                        bd = {}
                        for tok in dm.group(1).split(","):
                            k, v = tok.strip().split()
                            c, tot = map(int, v.split("/"))
                            bd[k] = {"flagged": c, "total": tot}
                        entry["honest_breakdown"] = bd
                        i += 1
                unseen_stress.append(entry)
            i += 1

    # 3. Malformed input 25/25 suite
    malformed_cases = []
    m_mal = re.search(r"######## MALFORMED INPUT\n(.*?)\nmalformed input:", text, re.S)
    if m_mal:
        for line in m_mal.group(1).splitlines():
            mm = re.match(r"^\s*\[(PASS|FAIL)\]\s+(\d+)\s+(.*)$", line)
            if mm:
                malformed_cases.append({"id": int(mm.group(2)), "status": mm.group(1), "case": mm.group(3).strip()})

    # 4. Honest limits bullets
    honest_limits = []
    m_lim = re.search(r"## Honest limits\n(.*?)\n\n########", text, re.S)
    if m_lim:
        for line in m_lim.group(1).splitlines():
            if line.startswith("* "):
                honest_limits.append(line[2:].strip())

    # 5. Twin merge table
    twins = []
    m_tw = re.search(r"twin \(same DOB\) false-merge rate:.*?\n(.*?)\n\s+relatives", text, re.S)
    if m_tw:
        for line in m_tw.group(1).splitlines():
            tm = re.match(r"^\s+(\S+)\s+(\d+)/(\d+)\s+merged", line)
            if tm:
                twins.append({"pair": tm.group(1), "merged": int(tm.group(2)), "total": int(tm.group(3))})

    # 6. CLI verify checks
    verify_checks = []
    m_ver = re.search(r"######## CLI VERIFY\n(.*?)\nverification:", text, re.S)
    if m_ver:
        for line in m_ver.group(1).splitlines():
            vm = re.match(r"^\s*\[(PASS|FAIL)\]\s+(.*)$", line)
            if vm:
                verify_checks.append({"status": vm.group(1), "check": vm.group(2).strip()})

    # 7. Scale 0.5 vs 1.0 LOFO from report
    scale1_lofo = {}
    m_s1 = re.search(r"######## SCALE 1\.0 TRAINING \+ LOFO.*?LEAVE-ONE-FAMILY-OUT.*?\n(.*?)\n\s+mean LOFO recall", text, re.S)
    if m_s1:
        for line in m_s1.group(1).splitlines():
            sm = re.match(r"^\s+([A-Z0-9_a-z]+)\s+([0-9.]+)\s+\((\d+)/(\d+)\)", line)
            if sm:
                scale1_lofo[sm.group(1)] = float(sm.group(2))

    # 8. V2 vs V3 LOFO summary
    v3_lofo_path = os.path.join(PS02_ROOT, "models", "lofo.json")
    with open(v3_lofo_path, "r", encoding="utf-8") as f:
        v3_lofo = json.load(f)

    # 9. ER summary numbers
    er_metrics = {
        "pairwise_precision": 0.9673,
        "pairwise_recall": 0.9366,
        "pairwise_f1": 0.9517,
        "exact_cluster_all": "4,749 / 4,777 (99.41%)",
        "exact_cluster_multi": "140 / 146 (95.89%)",
        "tier_a_recall": 1.0,
        "tier_a_precision": 1.0,
        "tier_b_recall": 0.8590,
        "tier_b_precision": 0.9241,
        "sim_split_tp": 30,
        "sim_split_precision": 1.0,
        "sim_split_recall": 1.0,
        "family_phone_false_merge": "11 / 40 (27.50%)",
        "twin_false_merge": "11 / 26 (42.31%)",
        "er_merged_twins_flagged": "0 / 11",
        "runtime_5k_s": 0.347,
        "unit_edge_cases": "29 / 29 passed",
        "twins_breakdown": twins,
    }

    return {
        "side_by_side": side_by_side,
        "unseen_stress": unseen_stress,
        "malformed_cases": malformed_cases,
        "verify_checks": verify_checks,
        "honest_limits": honest_limits,
        "scale1_lofo": scale1_lofo,
        "v3_lofo": v3_lofo,
        "er_metrics": er_metrics,
    }


def compute_seed42_eval(seed42_res, apps, models):
    """Compute exact Seed-42 evaluation curves, confusion matrices, family & hard-negative tables."""
    labels = ps02_run.read_applications(os.path.join(PS02_ROOT, "data", "labels.csv"))
    truth = ps02_run.read_applications(os.path.join(PS02_ROOT, "data", "er_ground_truth.csv"))
    meta = apps[["application_id", "ts"]].merge(labels, on="application_id", how="left").merge(truth, on="application_id", how="left")
    y = meta["is_fraud"].astype(int).to_numpy()
    config = models["config"]

    fraud_meta = meta[y == 1].sort_values(["ts", "application_id"])
    first_idx = fraud_meta.index[~fraud_meta["ring_id"].duplicated()]
    later_idx = fraud_meta.index.difference(first_idx)

    mode_metrics = {}
    for label_key, score_key, tau_val, ring_key in [
        ("diffused_backfill", "scores_diffused", config["tau"], "diffused_backfill"),
        ("diffused_strict", "scores_diffused", config["tau"], "diffused_strict"),
        ("causal_backfill", "scores_causal", config["tau_causal"], "causal_backfill"),
        ("causal_strict", "scores_causal", config["tau_causal"], "causal_strict"),
    ]:
        scores = seed42_res[score_key]
        rings = seed42_res["rings"][ring_key]
        tau = float(tau_val)
        flag = scores >= tau
        tp = int((flag & (y == 1)).sum())
        fp = int((flag & (y == 0)).sum())
        fn = int((~flag & (y == 1)).sum())
        tn = int((~flag & (y == 0)).sum())
        precision = T.ratio(tp, tp + fp)
        recall = T.ratio(tp, tp + fn)
        fpr = T.ratio(fp, fp + tn)
        f1 = T.ratio(2 * precision * recall, precision + recall)
        roc_auc = float(roc_auc_score(y, scores))
        pr_auc = float(average_precision_score(y, scores))
        rm = T.ring_metrics(meta["ring_id"].tolist(), list(rings), y)
        # PS score matching eval_v3.py
        _, true_r = T.ring_pairs(meta["ring_id"].tolist())
        _, pred_r = T.ring_pairs(list(rings))
        t_sets = [set(v) for v in true_r.values()]
        p_sets = [set(v) for v in pred_r.values()]
        hit = lambda a, others: any(len(a & b) >= 0.5 * len(a | b) for b in others)
        jp = T.ratio(sum(hit(p, t_sets) for p in p_sets), len(p_sets))
        jr = T.ratio(sum(hit(t, p_sets) for t in t_sets), len(t_sets))
        at2 = float((scores[y == 1] >= T.calibrate(scores, y, 0.02)).mean())
        ps_score = 50 * at2 + 25 * (0.0 if math.isnan(jp) else jp) + 25 * (0.0 if math.isnan(jr) else jr)

        mode_metrics[label_key] = {
            "tau": round(tau, 6),
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "recall": round(recall, 4),
            "precision": round(precision, 4),
            "f1": round(f1, 4),
            "fpr": round(fpr, 4),
            "ps_score": round(ps_score, 1),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "first_caught": int(flag[first_idx].sum()),
            "first_total": int(len(first_idx)),
            "later_caught": int(flag[later_idx].sum()),
            "later_total": int(len(later_idx)),
            "ring_precision": round(rm["precision"], 4),
            "ring_recall": round(rm["recall"], 4),
            "ring_f1": round(rm["f1"], 4),
            "n_true_rings": int(rm["n_true"]),
            "n_pred_rings": int(rm["n_pred"]),
            "det_any_pct": round(100 * rm["any"], 1),
            "det_half_pct": round(100 * rm["half"], 1),
            "pure_rings_pct": round(100 * rm["pure"], 1),
            "clean_in_ring_pct": round(100 * rm["false_row"], 2),
        }

    # Subsampled ROC & PR curves (diffused vs causal)
    def sample_roc(scores):
        fpr_arr, tpr_arr, _ = roc_curve(y, scores)
        idxs = np.unique(np.linspace(0, len(fpr_arr) - 1, 60, dtype=int))
        return [{"fpr": round(float(fpr_arr[i]), 4), "tpr": round(float(tpr_arr[i]), 4)} for i in idxs]

    def sample_pr(scores):
        p_arr, r_arr, _ = precision_recall_curve(y, scores)
        idxs = np.unique(np.linspace(0, len(p_arr) - 1, 60, dtype=int))
        return [{"recall": round(float(r_arr[i]), 4), "precision": round(float(p_arr[i]), 4)} for i in idxs]

    # Per-family breakdown on Seed-42 diffused
    scores_d = seed42_res["scores_diffused"]
    scores_c = seed42_res["scores_causal"]
    tau_d = float(config["tau"])
    tau_c = float(config["tau_causal"])
    flag_d = scores_d >= tau_d
    flag_c = scores_c >= tau_c
    rings_d = seed42_res["rings"]["diffused_backfill"]

    report_data = parse_v3_report()
    family_rows = []
    for fam in FAMILIES:
        member = (meta["attack_family"] == fam).to_numpy()
        ids = set(meta["ring_id"][member])
        hit = set(meta["ring_id"][rings_d != ""]) & ids
        caught_d = int(flag_d[member].sum())
        caught_c = int(flag_c[member].sum())
        total = int(member.sum())
        lofo_v3 = report_data["v3_lofo"].get(fam)
        lofo_s1 = report_data["scale1_lofo"].get(fam)
        family_rows.append({
            "family_id": fam,
            "code": fam[:3],
            "name": FAMILY_NAMES.get(fam, fam),
            "description": FAMILY_DESCRIPTIONS.get(fam, ""),
            "rows": total,
            "caught_diffused": caught_d,
            "recall_diffused": round(caught_d / total, 4) if total else 0.0,
            "caught_causal": caught_c,
            "recall_causal": round(caught_c / total, 4) if total else 0.0,
            "rings_hit": len(hit),
            "rings_total": len(ids),
            "lofo_v3": round(float(lofo_v3), 4) if lofo_v3 is not None else None,
            "lofo_scale1": round(float(lofo_s1), 4) if lofo_s1 is not None else None,
        })

    # Add zero-hardware burst LOFO entry for completeness
    if "Z_zero_hardware_burst" in report_data["v3_lofo"]:
        family_rows.append({
            "family_id": "Z_zero_hardware_burst",
            "code": "Z01",
            "name": FAMILY_NAMES["Z_zero_hardware_burst"],
            "description": FAMILY_DESCRIPTIONS["Z_zero_hardware_burst"],
            "rows": 258,
            "caught_diffused": None,
            "recall_diffused": None,
            "caught_causal": None,
            "recall_causal": None,
            "rings_hit": None,
            "rings_total": None,
            "lofo_v3": round(float(report_data["v3_lofo"]["Z_zero_hardware_burst"]), 4),
            "lofo_scale1": round(float(report_data["scale1_lofo"].get("Z_zero_hardware_burst", 0.0)), 4),
        })

    # Hard negatives breakdown
    hn_labels = {
        "honest_repeat_borrower": "Honest Repeat Borrowers",
        "family_shared_phone": "Family Shared Phone (incl. twins)",
        "busy_daytime_branch": "Busy Daytime Branch Rush",
        "recycled_sim": "Recycled SIM (> 90 days)",
        "honest_commuter": "Honest Commuters (home/work PIN)",
    }
    hard_negatives = []
    for hn in HARD_NEGATIVES:
        mask = (meta["hard_negative_type"] == hn) & (y == 0)
        tot = int(mask.sum())
        fp_d = int(flag_d[mask].sum())
        fp_c = int(flag_c[mask].sum())
        hard_negatives.append({
            "id": hn,
            "label": hn_labels.get(hn, hn),
            "total": tot,
            "fp_diffused": fp_d,
            "fp_rate_diffused_pct": round(100 * fp_d / tot, 2) if tot else 0.0,
            "fp_causal": fp_c,
            "fp_rate_causal_pct": round(100 * fp_c / tot, 2) if tot else 0.0,
        })

    # Backstop delta
    backstop_added = int(
        (rings_d != "").sum() - (seed42_res["rings"]["diffused_nobackstop"] != "").sum()
    )

    # Top LightGBM Pass-2 feature importances (gain)
    booster = models["pass2"]
    gains = booster.feature_importance(importance_type="gain")
    feat_cols = config["x2_columns"]
    total_gain = float(np.sum(gains)) or 1.0
    fi = sorted(
        [
            {
                "raw": col,
                "label": FEATURE_LABELS.get(col, col),
                "gain_pct": round(100.0 * float(g) / total_gain, 2),
                "group": "Propagation" if col in ("p1", "max_1hop_p1", "mean_1hop_p1", "sum_1hop_p1", "max_2hop_p1", "mean_2hop_p1")
                else ("Empirical-Bayes" if col.startswith("eb_") else ("Graph & Component" if col.startswith("comp_") or "_per_" in col else "Velocity & Behaviour")),
            }
            for col, g in zip(feat_cols, gains)
        ],
        key=lambda x: -x["gain_pct"],
    )

    # Score separation buckets (Fraud vs Clean on Seed-42 diffused)
    edges = np.linspace(0, 1, 21)
    c_clean, _ = np.histogram(scores_d[y == 0], bins=edges)
    c_fraud, _ = np.histogram(scores_d[y == 1], bins=edges)
    separation = [
        {
            "bin": f"{edges[i]:.2f}",
            "clean": int(c_clean[i]),
            "fraud": int(c_fraud[i]),
            "clean_pct": round(100.0 * float(c_clean[i]) / max(1, int((y == 0).sum())), 2),
            "fraud_pct": round(100.0 * float(c_fraud[i]) / max(1, int((y == 1).sum())), 2),
        }
        for i in range(len(c_clean))
    ]

    return {
        "seed42_modes": mode_metrics,
        "backstop_rows_seed42": backstop_added,
        "roc_curves": {
            "diffused": sample_roc(scores_d),
            "causal": sample_roc(scores_c),
        },
        "pr_curves": {
            "diffused": sample_pr(scores_d),
            "causal": sample_pr(scores_c),
        },
        "score_separation": separation,
        "families": family_rows,
        "hard_negatives": hard_negatives,
        "feature_importance_top15": fi[:15],
        "report": report_data,
    }


def main():
    print(f"PS02_ROOT = {PS02_ROOT}")
    print(f"OUT_DIR   = {OUT_DIR}")
    models = ps02_run.load_models()
    config = models["config"]

    # 1. Seed-42 Holdout (the actual bundled data/applications.csv in ps02_v3)
    seed42_path = os.path.join(PS02_ROOT, "data", "applications.csv")
    apps_42 = ps02_run.read_applications(seed42_path)
    p42, res42 = build_dataset_payload(
        "seed42",
        "Seed-42 Holdout (data/applications.csv)",
        "Seed-42",
        "Bundled 5,000-row holdout dataset covering all 15 fraud families and 5 hard-negative cohorts (never used in training or threshold selection).",
        "Bundled CSV",
        apps_42,
        models,
    )

    # 2. Unseen batch (seed 201, default regime) — from eval_v3.py
    apps_201, _, _ = generate_dataset(5000, seed=201, randomize_regime=False)
    p201, _ = build_dataset_payload(
        "unseen201",
        "Unseen Batch 201 (Default Regime)",
        "Unseen 201",
        "Fresh 5,000-row batch generated by ps02_v3/src/generator.py (seed 201) to mirror unseen production traffic.",
        "Generator (eval_v3)",
        apps_201,
        models,
    )

    # 3. Unseen randomized regime (seed 202) — from eval_v3.py
    apps_202, _, _ = generate_dataset(5000, seed=202, randomize_regime=True)
    p202, _ = build_dataset_payload(
        "rand202",
        "Randomized Regime 202",
        "Rand 202",
        "5,000-row shifted-regime batch (seed 202) with randomized fraud rate, time window, typo rate, and ring sizes.",
        "Generator (eval_v3)",
        apps_202,
        models,
    )

    # 4. Stress test V2+outliers 301 — from eval_v3.py + src/augment.py
    frames_301 = augment(generate_dataset(5000, seed=301, randomize_regime=False), 301, 1.0, stress=True)
    apps_301 = frames_301[0]
    p301, _ = build_dataset_payload(
        "stress301",
        "Outlier Stress 301 (Cafes & Crowds)",
        "Stress 301",
        "Stress batch combining standard traffic with cafe/shop phones, scheme-day rushes, family phones, blank device IDs, and zero-hardware burst rings.",
        "Stress (eval_v3)",
        apps_301,
        models,
    )

    # Cold-start runtime benchmark on bundled data/applications.csv
    print("Benchmarking 3 cold-start CLI runs on data/applications.csv...")
    cold_ms = measure_cold_start(seed42_path, runs=3)
    print(f"Cold-start timings (ms): {cold_ms}")

    # Manifest (metadata + compliance + dataset index, NO ground truth!)
    manifest = {
        "version": config["version"],
        "lightgbm_version": config["lightgbm_version"],
        "tau": round(float(config["tau"]), 6),
        "tau_causal": round(float(config["tau_causal"]), 6),
        "ring_mode_default": config["ring_mode"],
        "honest_shared_phone_scale": config["HONEST_SHARED_PHONE_SCALE"],
        "ensemble_weights": {
            "lightgbm": round(float(config["w"][0]), 4),
            "ecod": round(float(config["w"][1]), 4),
            "isolation_forest": round(float(config["w"][2]), 4),
        },
        "train_seeds": config["train_seeds"],
        "feature_count_x1": len(config["x1_columns"]),
        "feature_count_x2": len(config["x2_columns"]),
        "input_columns": list(INPUT_COLUMNS),
        "output_columns": list(ps02_run.OUTPUT_HEADER),
        "runtime_limit_ms": int(ps02_run.RUNTIME_LIMIT * 1000),
        "cold_start_ms": cold_ms,
        "cold_start_worst_ms": max(cold_ms),
        "cold_start_best_ms": min(cold_ms),
        "compliance": {
            "regulation": "RBI Digital Lending Directions, 2025",
            "allowed_inputs_count": len(INPUT_COLUMNS),
            "forbidden_data_used": False,
            "raw_ids_as_model_features": False,
            "graph_edges_policy": "Resolved device, SIM, payout account, and person IDs only — never blank, PIN, IFSC, or session.",
            "fpr_ceiling_pct": 2.0,
            "oof_target_fpr_pct": 0.8,
        },
        "datasets": [
            {
                "id": p["id"],
                "label": p["label"],
                "short_label": p["short_label"],
                "description": p["description"],
                "source_kind": p["source_kind"],
                "rows_count": p["rows_count"],
                "rings_default": p["modes"]["diffused_backfill"]["summary"]["rings_flagged"],
                "flagged_default": p["modes"]["diffused_backfill"]["summary"]["high_risk_applications"],
                "exposure_blocked": p["modes"]["diffused_backfill"]["summary"]["exposure_blocked"],
                "total_warm_ms": p["total_warm_ms"],
                "url": f"/data/datasets/{p['id']}.json",
                "scores_csv_url": p["scores_csv_url"],
                "scores_causal_csv_url": p["scores_causal_csv_url"],
            }
            for p in (p42, p201, p202, p301)
        ],
    }

    manifest_path = os.path.join(OUT_DIR, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote {manifest_path}")

    # Evaluation data strictly for Tab 3 (ground truth isolated here only!)
    evaluation = compute_seed42_eval(res42, apps_42, models)
    evaluation["cold_start_ms"] = cold_ms
    evaluation["runtime_limit_ms"] = int(ps02_run.RUNTIME_LIMIT * 1000)
    eval_path = os.path.join(OUT_DIR, "evaluation.json")
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)
    print(f"wrote {eval_path} ({os.path.getsize(eval_path)/1024:.1f} KB)")

    # Feature dictionary for System Overview tab
    feature_dict = [
        {"raw": col, "label": FEATURE_LABELS.get(col, col), "stage": "Pass 2 (Propagation)" if i >= len(config["x1_columns"]) else "Pass 1 (Causal X1)"}
        for i, col in enumerate(config["x2_columns"])
    ]
    with open(os.path.join(OUT_DIR, "schema.json"), "w", encoding="utf-8") as f:
        json.dump({
            "input_columns": list(INPUT_COLUMNS),
            "output_columns": list(ps02_run.OUTPUT_HEADER),
            "features": feature_dict,
        }, f, indent=2)
    print("Done! All real ps02_v3 exports written cleanly.")


if __name__ == "__main__":
    main()
