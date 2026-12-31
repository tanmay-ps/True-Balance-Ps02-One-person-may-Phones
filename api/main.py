"""Standalone FastAPI live scoring & evaluation service for PS-02 V3.

Designed to run independently of ps02_v3/web/ (keeping Vercel Next.js builds lean).
Does NOT modify any core detector, model, or dataset files inside ps02_v3/ps02_v3/.

Local start (from workspace root):
    pip install -r ps02_v3/api/requirements.txt
    uvicorn main:app --app-dir ps02_v3/api --host 0.0.0.0 --port 8000 --reload

Docker (built from ps02_v3/ context for Render / Hugging Face Spaces):
    docker build -f api/Dockerfile -t ps02-v3-api ps02_v3
    docker run -p 8000:8000 ps02-v3-api
"""
import io
import math
import os
import sys
import tempfile
import time
import uuid
from typing import Any, Optional

# Resolve ps02_v3 detector root without touching web/
API_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(API_DIR)


def _find_ps02_root() -> str:
    env_dir = os.environ.get("PS02_DIR")
    candidates = [
        env_dir,
        os.path.join(PARENT_DIR, "ps02_v3"),
        PARENT_DIR,
    ]
    for path in candidates:
        if path and os.path.exists(os.path.join(path, "run.py")) and os.path.exists(
            os.path.join(path, "models", "config.json")
        ):
            return os.path.abspath(path)
    raise FileNotFoundError(
        f"Could not locate ps02_v3 run.py + models/config.json. Checked: {candidates}"
    )


PS02_ROOT = _find_ps02_root()
if PS02_ROOT not in sys.path:
    sys.path.insert(0, PS02_ROOT)

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sklearn.metrics import average_precision_score, roc_auc_score

import run as ps02_run
from src import train as T
from src.ecod import _raw as ecod_raw, blend, forest_raw
from src.features import extract_features
from src.propagation import diffuse_scores, propagate_scores
from src.resolver import INPUT_COLUMNS, normalize_pin, resolve_entities
from src.ring_clustering import BRANCH_WINDOW, CROSS_PIN_WINDOW, PIN_WINDOW, assign_rings

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "15"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_GRAPH_NODES = 40

ENTITY_KINDS = [
    ("res_device_id", "device", "Shared Device"),
    ("res_sim_id", "sim", "Shared SIM"),
    ("res_account_id", "account", "Shared Payout Account"),
    ("res_person_id", "person", "Resolved Person"),
]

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
    "Z_zero_hardware_burst": "Zero-Hardware Burst",
}

# Load models once at startup
MODELS = ps02_run.load_models()
CONFIG = MODELS["config"]

# pandas 3.x defaults to PyArrow RE2 strings, which reject literal "\u20b9" in run.CURRENCY.
# Override in-memory inside the API process (never modifying ps02_v3/ps02_v3/run.py).
ps02_run.CURRENCY = "(?i)\u20b9|inr|rs\\.?|,|\\s"

# Configure CORS via ALLOWED_ORIGINS env var (default "*")
raw_origins = os.environ.get("ALLOWED_ORIGINS", "*").strip()
if raw_origins == "*" or not raw_origins:
    allow_origins = ["*"]
else:
    allow_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

app = FastAPI(
    title="PS-02 V3 Live Scoring API",
    version="3.0.0",
    description="Standalone FastAPI service wrapping ps02_v3 pre-disbursal fraud-ring detection.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def fmt_inr(value: float) -> str:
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


def fmt_duration(mins: float) -> str:
    if mins < 1:
        return f"{int(round(mins * 60))} sec"
    if mins < 120:
        return f"{mins:.1f} min"
    if mins < 2880:
        return f"{mins / 60:.1f} hr"
    return f"{mins / 1440:.1f} days"


def safe_num(value: Any, digits: int = 4) -> Optional[float]:
    v = float(value)
    if math.isnan(v) or math.isinf(v):
        return None
    return round(v, digits)


def write_scores_csv_string(app_ids, scores, rings) -> str:
    buf = io.StringIO()
    buf.write(",".join(ps02_run.OUTPUT_HEADER) + "\n")
    for app_id, score, ring in zip(app_ids, scores, rings):
        aid = str(app_id)
        if any(c in aid for c in ',"\r\n'):
            aid = '"%s"' % aid.replace('"', '""')
        buf.write("%s,%.6f,%s\n" % (aid, float(score), ring or '""'))
    return buf.getvalue()


def build_burst_edges(g_df: pd.DataFrame, subset_indices: list) -> list:
    edges = []
    seen = set()
    rows = g_df.loc[subset_indices].copy()
    stamps = pd.to_datetime(rows["ts"], format="ISO8601")
    secs = stamps.to_numpy().astype("datetime64[s]").astype(np.int64).tolist()
    idxs = rows.index.tolist()
    pins = [normalize_pin(v) for v in rows["pin_code"].tolist()]
    branches = rows["res_branch_id"].astype(str).tolist()
    amounts = rows["amount"].astype(str).tolist()
    channels = rows["channel"].astype(str).tolist()
    app_ids = rows["application_id"].astype(str).tolist()

    order = sorted(range(len(idxs)), key=lambda k: (secs[k], app_ids[k]))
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
                label = f"Same PIN & branch ({int(round(dt / 60))}m apart)"
            elif pins[i] == pins[j] and dt <= PIN_WINDOW:
                link_type = "burst_pin"
                label = f"Same PIN ({int(round(dt / 60))}m apart)"
            elif (
                amounts[i]
                and amounts[i] == amounts[j]
                and channels[i] == channels[j]
                and pins[j]
                and pins[i][:3] == pins[j][:3]
                and dt <= CROSS_PIN_WINDOW
            ):
                link_type = "burst_cross_pin"
                label = f"Cross-PIN {pins[i][:3]}xxx same ₹ & channel ({int(round(dt / 60))}m)"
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
    if len(edges) > 65:
        edges = sorted(edges, key=lambda e: e["deltaMins"])[:65]
    return edges


def build_ring_reasons_and_verdict(
    g: pd.DataFrame,
    X_ring: pd.DataFrame,
    tau: float,
    backstop_count: int,
    has_shared_ids: bool,
    cross_pin_flag: bool,
    burst_span_mins: float,
):
    n = len(g)
    people = int(g["res_person_id"][g["res_person_id"] != ""].nunique())
    flagged_n = int((g["fraud_score"] >= tau).sum())
    total_amt = float(g["money"].sum())
    max_score = float(g["fraud_score"].max())

    drivers = []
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
        drivers.append({
            "priority": 108,
            "signal": "Test-and-drain amounts",
            "metric": f"{ratio_val:.0f}× spread",
            "detail": f"A small probe loan ({fmt_inr(g['money'].min())}) sits alongside much larger loans ({fmt_inr(g['money'].max())} — {ratio_val:.0f}× larger).",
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

    surprise = max(
        float(X_ring["eb_branch_60m"].max()),
        float(X_ring["eb_pin_15m"].max()),
        float(X_ring["eb_same_amt_pin_1h"].max()),
    )
    if surprise >= 3.0:
        drivers.append({
            "priority": 68,
            "signal": "Unusual volume spike",
            "metric": f"{surprise:.1f} surprise",
            "detail": f"Local branch or PIN activity surged sharply above its own causal baseline (Empirical-Bayes surprise {surprise:.1f}).",
            "severity": "moderate" if surprise < 6 else "high",
        })

    if int(g["channel"].nunique()) > 1:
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

    drivers.append({
        "priority": 10,
        "signal": "Peak score vs. threshold",
        "metric": f"{max_score:.3f} / {tau:.3f}",
        "detail": f"{flagged_n} of {n} members exceed the decision threshold ({tau:.3f}), totaling {fmt_inr(total_amt)} in requested credit.",
        "severity": "info",
    })
    drivers.sort(key=lambda d: -d["priority"])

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
        for _, short_key, _, n_sh in shared_summary[:3]:
            nice = "SIM" if short_key == "sim" else ("payout account" if short_key == "account" else "device")
            parts.append(f"1 shared {nice}" if n_sh == 1 else f"{n_sh} shared {nice}s")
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
    elif len(same_amt_vc) and int(same_amt_vc.iloc[0]) >= 3:
        why = f"including {int(same_amt_vc.iloc[0])} identical {fmt_inr(same_amt_vc.index[0])} requests ({fmt_inr(total_amt)} total)"
    elif burst_span_mins <= 60:
        why = f"arriving within {fmt_duration(burst_span_mins)} ({fmt_inr(total_amt)} exposure)"
    else:
        why = f"spanning {fmt_duration(burst_span_mins)} ({fmt_inr(total_amt)} total exposure)"

    return f"{who} {how} — flagged {why}.", pattern_tag, drivers[:6]


def score_pipeline(apps: pd.DataFrame) -> dict[str, Any]:
    """Run real ps02_v3 pipeline with stage-by-stage CPU timing."""
    t0 = time.perf_counter()
    notes: list[str] = []
    sanitized = ps02_run.sanitize_input(apps, notes=notes)
    t1 = time.perf_counter()
    resolved = resolve_entities(sanitized)
    t2 = time.perf_counter()
    X1 = extract_features(resolved)[CONFIG["x1_columns"]]
    t3 = time.perf_counter()
    X1_np = X1.to_numpy()
    p1 = MODELS["pass1"].predict(X1_np, num_threads=1)
    t4 = time.perf_counter()
    X2 = propagate_scores(resolved, X1, p1)[CONFIG["x2_columns"]]
    t5 = time.perf_counter()
    p2_raw = MODELS["pass2"].predict(X2.to_numpy(), num_threads=1)
    t6 = time.perf_counter()
    ecod_score = np.minimum(ecod_raw(MODELS["ecod"], X1) / MODELS["ecod"]["scale"], 1.0)
    iso_raw_val = forest_raw(MODELS["iso_forest"], X1_np)
    iso_score = np.clip(
        (iso_raw_val - MODELS["iso_forest"]["lo"]) / (MODELS["iso_forest"]["hi"] - MODELS["iso_forest"]["lo"]),
        0.0, 1.0,
    )
    p2_blended = blend(p2_raw, MODELS, X1, CONFIG["w"])
    t7 = time.perf_counter()
    scores_diffused = np.round(diffuse_scores(resolved, p2_blended), 6)
    scores_causal = np.round(p2_blended, 6)
    t8 = time.perf_counter()
    rings_diff_backfill = assign_rings(resolved, scores_diffused, CONFIG["tau"], "backfill")
    rings_diff_strict = assign_rings(resolved, scores_diffused, CONFIG["tau"], "strict")
    rings_diff_nobackstop = assign_rings(resolved, scores_diffused, CONFIG["tau"], "backfill", backstop=False)
    rings_causal_backfill = assign_rings(resolved, scores_causal, CONFIG["tau_causal"], "backfill")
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

    return {
        "resolved": resolved,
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
        },
        "timings_ms": timings_ms,
        "total_warm_ms": round((t9 - t0) * 1000, 1),
        "notes": notes,
    }


def _jaccard_match(truth, predicted):
    _, true_rings = T.ring_pairs(truth)
    _, pred_rings = T.ring_pairs(predicted)
    true_sets = [set(v) for v in true_rings.values()]
    pred_sets = [set(v) for v in pred_rings.values()]
    if not true_sets or not pred_sets:
        return (0.0, 0.0)
    hit = lambda a, others: any(len(a & b) >= 0.5 * len(a | b) for b in others)
    return (
        T.ratio(sum(hit(p, true_sets) for p in pred_sets), len(pred_sets)),
        T.ratio(sum(hit(t, pred_sets) for t in true_sets), len(true_sets)),
    )


def _discover_known_ground_truths() -> list[dict[str, Any]]:
    """Index known (applications.csv, labels.csv) pairs available locally for optional auto-match."""
    workspace_root = os.path.dirname(PARENT_DIR)
    candidates = [
        (
            "ps02_v3 Seed-42 Holdout (ps02_v3/data/labels.csv)",
            os.path.join(PS02_ROOT, "data", "applications.csv"),
            os.path.join(PS02_ROOT, "data", "labels.csv"),
        ),
        (
            "Official Test Set (testcases/labels.csv)",
            os.path.join(workspace_root, "testcases", "applications.csv"),
            os.path.join(workspace_root, "testcases", "labels.csv"),
        ),
        (
            "200-Row Sample (sample/labels.csv)",
            os.path.join(workspace_root, "sample", "applications.csv"),
            os.path.join(workspace_root, "sample", "labels.csv"),
        ),
    ]
    indexed = []
    for name, apps_p, lbl_p in candidates:
        if os.path.exists(apps_p) and os.path.exists(lbl_p):
            try:
                ref_df = ps02_run.read_applications(apps_p)
                if len(ref_df) == 0 or not {"application_id", "ts", "amount", "name"} <= set(ref_df.columns):
                    continue
                sig_set = set(
                    zip(
                        ref_df["application_id"].astype(str).str.strip(),
                        ref_df["ts"].astype(str).str.strip(),
                        ref_df["amount"].astype(str).str.strip(),
                        ref_df["name"].astype(str).str.strip(),
                    )
                )
                indexed.append({
                    "name": name,
                    "apps_path": apps_p,
                    "labels_path": lbl_p,
                    "row_count": len(ref_df),
                    "signatures": sig_set,
                })
            except Exception:
                continue
    return indexed


KNOWN_GROUND_TRUTHS = _discover_known_ground_truths()


def _try_auto_match_labels(apps_df: pd.DataFrame) -> Optional[tuple[str, pd.DataFrame]]:
    """Match uploaded applications.csv against local ground-truth sets by row signature overlap."""
    if not KNOWN_GROUND_TRUTHS or len(apps_df) == 0:
        return None
    if not {"application_id", "ts", "amount", "name"} <= set(apps_df.columns):
        return None
    up_sigs = set(
        zip(
            apps_df["application_id"].astype(str).str.strip(),
            apps_df["ts"].astype(str).str.strip(),
            apps_df["amount"].astype(str).str.strip(),
            apps_df["name"].astype(str).str.strip(),
        )
    )
    if not up_sigs:
        return None
    for entry in KNOWN_GROUND_TRUTHS:
        overlap = len(up_sigs & entry["signatures"])
        if overlap / max(1, len(up_sigs)) >= 0.95 and overlap / max(1, entry["row_count"]) >= 0.95:
            lbl_df = ps02_run.read_applications(entry["labels_path"])
            return (entry["name"], lbl_df)
    return None


def evaluate_live(
    apps: pd.DataFrame,
    res: dict[str, Any],
    labels: pd.DataFrame,
    ground_truth_source: str = "Uploaded labels.csv",
) -> dict[str, Any]:
    """Validate and compute live evaluation metrics for BOTH sparse fraud-only and full labels.csv.

    Supported formats:
      1. Sparse fraud-only (e.g. testcases/labels.csv, sample/labels.csv):
         columns = [application_id, ring_id] (optional attack_family).
         Lists ONLY fraudulent ring members; honest applications are omitted (treated as is_fraud=0).
      2. Full table (e.g. ps02_v3/data/labels.csv):
         columns = [application_id, is_fraud, optional ring_id, optional attack_family].
         Subset rows are also allowed — omitted applications default to is_fraud=0.
    """
    lbl_cols = set(labels.columns)
    has_id = "application_id" in lbl_cols
    has_ring_col = "ring_id" in lbl_cols
    has_is_fraud_col = "is_fraud" in lbl_cols

    if not has_id or (not has_ring_col and not has_is_fraud_col):
        raise HTTPException(
            status_code=400,
            detail=(
                "labels.csv must include 'application_id' and 'ring_id' "
                "(fraud-only ring format) or 'application_id' and 'is_fraud'."
            ),
        )

    app_ids_raw = pd.Series(ps02_run.raw_ids(apps), dtype=str).str.strip()
    app_id_set = set(app_ids_raw)

    lbl_ids = labels["application_id"].astype(str).str.strip()
    if (lbl_ids == "").any():
        raise HTTPException(status_code=400, detail="labels.csv contains blank application_id values.")
    if lbl_ids.duplicated().any():
        dup_count = int(lbl_ids.duplicated().sum())
        raise HTTPException(
            status_code=400,
            detail=f"labels.csv contains {dup_count} duplicate application_id(s).",
        )

    lbl_id_set = set(lbl_ids)
    overlap_count = len(lbl_id_set & app_id_set)
    if overlap_count == 0:
        raise HTTPException(
            status_code=400,
            detail=(
                "labels.csv has zero application_id overlap with applications.csv. "
                "Verify you uploaded the matching labels file for this dataset."
            ),
        )

    unknown_ids = lbl_id_set - app_id_set
    if unknown_ids:
        raise HTTPException(
            status_code=400,
            detail=(
                f"labels.csv contains {len(unknown_ids)} application_id(s) not present in applications.csv "
                f"(expected a subset of applications.csv IDs; example: {sorted(unknown_ids)[0]})."
            ),
        )

    # Validate & normalize labels frame (supports both fraud-only & full-table formats)
    lbl_clean = pd.DataFrame({"application_id": lbl_ids})
    if has_is_fraud_col:
        y_vals = labels["is_fraud"].astype(str).str.strip()
        if not y_vals.isin(["0", "1"]).all():
            raise HTTPException(
                status_code=400,
                detail="labels.csv column 'is_fraud' must contain only 0 or 1 values.",
            )
        lbl_clean["is_fraud"] = y_vals.astype(int)
        is_sparse_format = len(lbl_clean) < len(app_ids_raw)
    else:
        # Fraud-only ring file: listed rows with non-blank ring_id are fraud (1)
        ring_vals = labels["ring_id"].fillna("").astype(str).str.strip()
        lbl_clean["is_fraud"] = (ring_vals != "").astype(int)
        is_sparse_format = True

    if has_ring_col:
        lbl_clean["true_ring"] = labels["ring_id"].fillna("").astype(str).str.strip()
    else:
        lbl_clean["true_ring"] = ""

    if "attack_family" in lbl_cols:
        lbl_clean["attack_family"] = labels["attack_family"].fillna("").astype(str).str.strip()
    else:
        lbl_clean["attack_family"] = ""

    resolved = res["resolved"]
    meta = pd.DataFrame({
        "application_id": app_ids_raw.to_numpy(),
        "time": pd.to_datetime(resolved["ts"], format="ISO8601").to_numpy(),
        "name": resolved["name"].to_numpy(),
        "pin_code": resolved["pin_code"].to_numpy(),
        "ifsc": resolved["ifsc"].to_numpy(),
        "amount": pd.to_numeric(resolved["amount"], errors="coerce").fillna(0).to_numpy(),
    })

    # Left-join onto all applications; omitted rows default to honest (is_fraud=0, true_ring="")
    d = meta.merge(lbl_clean, on="application_id", how="left")
    d["is_fraud"] = d["is_fraud"].fillna(0).astype(int)
    d["true_ring"] = d["true_ring"].fillna("").astype(str)
    d["attack_family"] = d["attack_family"].fillna("").astype(str)

    y = d["is_fraud"].to_numpy(dtype=int)
    has_both_classes = 0 < int(y.sum()) < len(y)
    has_ring_labels = bool((d["true_ring"] != "").any())
    has_family_labels = bool((d["attack_family"] != "").any())

    modes_eval = {}
    for key, score_key, tau_val, ring_key in (
        ("diffused_backfill", "scores_diffused", CONFIG["tau"], "diffused_backfill"),
        ("causal_backfill", "scores_causal", CONFIG["tau_causal"], "causal_backfill"),
    ):
        scores = res[score_key]
        pred_rings = res["rings"][ring_key]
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
        roc_auc = safe_num(roc_auc_score(y, scores), 4) if has_both_classes else None
        pr_auc = safe_num(average_precision_score(y, scores), 4) if has_both_classes else None

        ring_stats = None
        ps_score = None
        first_caught = first_total = later_caught = later_total = None
        if has_ring_labels:
            rm = T.ring_metrics(d["true_ring"].tolist(), list(pred_rings), y)
            jp, jr = _jaccard_match(d["true_ring"].tolist(), list(pred_rings))
            if has_both_classes:
                at2 = float((scores[y == 1] >= T.calibrate(scores, y, 0.02)).mean())
                ps_score = safe_num(
                    50 * at2 + 25 * (0.0 if math.isnan(jp) else jp) + 25 * (0.0 if math.isnan(jr) else jr),
                    1,
                )
            fraud_rows = d[(y == 1) & (d["true_ring"] != "")].sort_values(["time", "application_id"])
            if len(fraud_rows):
                first_mask = ~fraud_rows["true_ring"].duplicated()
                first_idx = fraud_rows.index[first_mask]
                later_idx = fraud_rows.index[~first_mask]
                first_caught = int(flag[first_idx].sum())
                first_total = int(len(first_idx))
                later_caught = int(flag[later_idx].sum())
                later_total = int(len(later_idx))
            ring_stats = {
                "precision": safe_num(rm["precision"], 4),
                "recall": safe_num(rm["recall"], 4),
                "f1": safe_num(rm["f1"], 4),
                "n_true_rings": int(rm["n_true"]),
                "n_pred_rings": int(rm["n_pred"]),
                "det_any_pct": safe_num(100 * rm["any"], 1),
                "det_half_pct": safe_num(100 * rm["half"], 1),
                "pure_rings_pct": safe_num(100 * rm["pure"], 1),
                "clean_in_ring_pct": safe_num(100 * rm["false_row"], 2),
                "first_caught": first_caught,
                "first_total": first_total,
                "later_caught": later_caught,
                "later_total": later_total,
            }

        modes_eval[key] = {
            "tau": round(tau, 6),
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "recall": safe_num(recall, 4),
            "precision": safe_num(precision, 4),
            "f1": safe_num(f1, 4),
            "fpr": safe_num(fpr, 4),
            "fpr_pass": bool(fpr < T.FPR_CEILING) if (fp + tn) > 0 else None,
            "ps_score": ps_score,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "ring_stats": ring_stats,
        }

    # Per-family breakdown (diffused default)
    family_breakdown = []
    if has_family_labels:
        flag_d = res["scores_diffused"] >= float(CONFIG["tau"])
        rings_d = res["rings"]["diffused_backfill"]
        fraud_df = d[(y == 1) & (d["attack_family"] != "")]
        for fam, grp in fraud_df.groupby("attack_family"):
            caught = int(flag_d[grp.index].sum())
            total = int(len(grp))
            rings_hit = rings_total = None
            if has_ring_labels:
                true_set = set(grp["true_ring"]) - {""}
                hit_set = set(d["true_ring"][rings_d != ""]) & true_set
                rings_hit = len(hit_set)
                rings_total = len(true_set)
            family_breakdown.append({
                "family_id": str(fam),
                "name": FAMILY_NAMES.get(str(fam), str(fam)),
                "caught": caught,
                "total": total,
                "recall": safe_num(caught / total, 4) if total else 0.0,
                "rings_hit": rings_hit,
                "rings_total": rings_total,
            })
        family_breakdown.sort(key=lambda r: r["family_id"])

    # Top false positives (diffused default)
    flag_d = res["scores_diffused"] >= float(CONFIG["tau"])
    rings_d = res["rings"]["diffused_backfill"]
    fp_df = d.assign(fraud_score=res["scores_diffused"], pred_ring=rings_d)
    fp_df = fp_df[flag_d & (y == 0)].sort_values("fraud_score", ascending=False).head(20)
    false_positives = [
        {
            "application_id": str(r["application_id"]),
            "name": str(r["name"]),
            "pin_code": str(r["pin_code"]),
            "ifsc": str(r["ifsc"]),
            "amount": int(round(float(r["amount"]))),
            "fraud_score": round(float(r["fraud_score"]), 6),
            "ring_id": str(r["pred_ring"]),
        }
        for _, r in fp_df.iterrows()
    ]

    return {
        "ground_truth_source": ground_truth_source,
        "format": "fraud_only_sparse" if is_sparse_format else "full_table",
        "label_rows_supplied": int(len(lbl_clean)),
        "rows_evaluated": int(len(d)),
        "fraud_rows": int(y.sum()),
        "clean_rows": int((y == 0).sum()),
        "has_ring_labels": has_ring_labels,
        "has_family_labels": has_family_labels,
        "modes": modes_eval,
        "family_breakdown": family_breakdown,
        "false_positives": false_positives,
    }


def build_response_payload(
    dataset_id: str,
    label: str,
    short_label: str,
    apps: pd.DataFrame,
    res: dict[str, Any],
    read_ms: float,
    evaluation: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    resolved = res["resolved"]
    X2 = res["X2"].reset_index(drop=True)
    app_ids = ps02_run.raw_ids(apps)

    diff_csv = write_scores_csv_string(app_ids, res["scores_diffused"], res["rings"]["diffused_backfill"])
    causal_csv = write_scores_csv_string(app_ids, res["scores_causal"], res["rings"]["causal_backfill"])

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
        ("diffused_backfill", "scores_diffused", CONFIG["tau"], "diffused_nobackstop"),
        ("diffused_strict", "scores_diffused", CONFIG["tau"], None),
        ("causal_backfill", "scores_causal", CONFIG["tau_causal"], None),
    ]

    w = CONFIG["w"]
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

        rings_list = []
        for ring_id, g in frame[frame["ring_id"] != ""].groupby("ring_id"):
            X_ring = X2.iloc[g.index.to_numpy()]
            span_mins = (g["time"].max() - g["time"].min()).total_seconds() / 60.0
            n_members = len(g)
            n_flagged = int(g["flag"].sum())
            max_score = float(g["fraud_score"].max())
            mean_score = float(g["fraud_score"].mean())
            total_exposure = float(g["money"].sum())
            backstop_n = int(g["backstop_added"].sum())

            g_sorted = g.sort_values(["fraud_score", "application_id"], ascending=[False, True])
            g_graph = g_sorted.head(MAX_GRAPH_NODES)

            shared_entities = []
            edges = []
            for col, short_key, kind_label in ENTITY_KINDS:
                if col == "res_person_id":
                    continue
                for ent_val, ent_members in g_graph[g_graph[col] != ""].groupby(col):
                    if len(ent_members) >= 2:
                        ent_id = f"{short_key}:{str(ent_val)[:12]}"
                        shared_entities.append({
                            "id": ent_id,
                            "kind": short_key,
                            "label": kind_label,
                            "rawValue": str(ent_val),
                            "count": int(len(ent_members)),
                        })
                        for _, m_row in ent_members.iterrows():
                            edges.append({
                                "id": f"e_{ent_id}_{m_row['application_id']}",
                                "source": ent_id,
                                "target": str(m_row["application_id"]),
                                "kind": short_key,
                                "label": kind_label,
                            })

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
                burst_edges = build_burst_edges(frame, g_graph.index.tolist())
                cross_pin_flag = any(e["kind"] == "burst_cross_pin" for e in burst_edges) or g["pin_code"].nunique() > 1

            shared_device_cnt = int((g["res_device_id"][g["res_device_id"] != ""].value_counts() >= 2).sum())
            shared_sim_cnt = int((g["res_sim_id"][g["res_sim_id"] != ""].value_counts() >= 2).sum())
            shared_account_cnt = int((g["res_account_id"][g["res_account_id"] != ""].value_counts() >= 2).sum())
            shared_person_cnt = int((g["res_person_id"][g["res_person_id"] != ""].value_counts() >= 2).sum())

            verdict, pattern_tag, drivers = build_ring_reasons_and_verdict(
                g,
                X_ring,
                tau,
                backstop_n,
                has_shared_ids=(shared_device_cnt + shared_sim_cnt + shared_account_cnt) > 0,
                cross_pin_flag=cross_pin_flag,
                burst_span_mins=span_mins,
            )

            graph_id_set = set(g_graph["application_id"].astype(str))
            members_out = [
                {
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
                    "fraud_score": round(float(m_row["fraud_score"]), 6),
                    "p1_score": round(float(m_row["p1"]), 6),
                    "ecod_score": round(float(m_row["ecod"]), 6),
                    "iso_score": round(float(m_row["iso"]), 6),
                    "flagged": bool(m_row["fraud_score"] >= tau),
                    "backstop": bool(m_row["backstop_added"]),
                    "in_graph": str(m_row["application_id"]) in graph_id_set,
                }
                for _, m_row in g.sort_values(["time", "application_id"]).iterrows()
            ]

            peak_row = g_sorted.iloc[0]
            ordered_times = sorted(g["time"].tolist())
            gaps_mins = [(b - a).total_seconds() / 60.0 for a, b in zip(ordered_times, ordered_times[1:])]
            base_blend = float(peak_row["p2_raw"] * w[0] + peak_row["ecod"] * w[1] + peak_row["iso"] * w[2])

            rings_list.append({
                "ring_id": str(ring_id),
                "pattern_tag": pattern_tag,
                "risk_tier": "critical" if max_score >= 0.75 else ("high" if max_score >= 0.45 else "elevated"),
                "verdict": verdict,
                "members_count": n_members,
                "flagged_count": n_flagged,
                "backstop_count": backstop_n,
                "max_score": round(max_score, 6),
                "mean_score": round(mean_score, 6),
                "total_exposure": int(round(total_exposure)),
                "span_mins": round(span_mins, 1),
                "span_label": fmt_duration(span_mins),
                "min_gap_mins": round(min(gaps_mins), 1) if gaps_mins else 0.0,
                "median_gap_mins": round(float(np.median(gaps_mins)), 1) if gaps_mins else 0.0,
                "first_ts": ordered_times[0].strftime("%Y-%m-%dT%H:%M:%S"),
                "last_ts": ordered_times[-1].strftime("%Y-%m-%dT%H:%M:%S"),
                "night_share": round(float(X_ring["is_night_ts"].mean()), 3),
                "channels": sorted(g["channel"].unique().tolist()),
                "unique_persons": int(g["res_person_id"][g["res_person_id"] != ""].nunique()),
                "unique_devices": int(g["res_device_id"][g["res_device_id"] != ""].nunique()),
                "unique_sims": int(g["res_sim_id"][g["res_sim_id"] != ""].nunique()),
                "unique_accounts": int(g["res_account_id"][g["res_account_id"] != ""].nunique()),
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
                "score_mix": {
                    "lgbm": round(float(peak_row["p2_raw"] * w[0]), 4),
                    "ecod": round(float(peak_row["ecod"] * w[1]), 4),
                    "iso": round(float(peak_row["iso"] * w[2]), 4),
                    "diffusion_boost": round(max(0.0, float(peak_row["fraud_score"]) - base_blend), 4),
                    "p1_peak": round(float(peak_row["p1"]), 4),
                    "final_peak": round(float(peak_row["fraud_score"]), 4),
                },
                "graph": {
                    "entities": shared_entities,
                    "edges": edges + burst_edges,
                },
                "members": members_out,
            })

        rings_list.sort(key=lambda r: (-r["max_score"], -r["total_exposure"], -r["members_count"]))
        flagged_mask = frame["flag"]
        hist_counts, hist_edges = np.histogram(scores, bins=20, range=(0.0, 1.0))

        modes_out[mode_key] = {
            "tau": round(tau, 6),
            "summary": {
                "total_applications": int(len(frame)),
                "rings_flagged": int(len(rings_list)),
                "high_risk_applications": int(flagged_mask.sum()),
                "flagged_rate_pct": round(100.0 * float(flagged_mask.sum()) / len(frame), 2),
                "singleton_flagged": int((flagged_mask & (frame["ring_id"] == "")).sum()),
                "exposure_blocked": int(round(float(frame.loc[flagged_mask, "money"].sum()))),
                "ring_exposure": int(round(float(frame.loc[frame["ring_id"] != "", "money"].sum()))),
                "total_portfolio_amount": int(round(float(frame["money"].sum()))),
                "backstop_rows": int(frame["backstop_added"].sum()),
                "avg_ring_size": round(float(np.mean([r["members_count"] for r in rings_list])), 2) if rings_list else 0.0,
                "max_ring_size": int(max([r["members_count"] for r in rings_list])) if rings_list else 0,
            },
            "score_histogram": [
                {
                    "bin": f"{hist_edges[i]:.2f}–{hist_edges[i + 1]:.2f}",
                    "mid": round(float((hist_edges[i] + hist_edges[i + 1]) / 2), 3),
                    "count": int(hist_counts[i]),
                    "aboveTau": bool(hist_edges[i + 1] > tau),
                }
                for i in range(len(hist_counts))
            ],
            "rings": rings_list,
        }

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

    timings_ms = [{"stage": "CSV Decode & Read", "ms": round(read_ms, 1)}] + res["timings_ms"]

    ts_series = resolved["ts"].astype(str)
    date_start = str(ts_series.min())[:10] if len(ts_series) else ""
    date_end = str(ts_series.max())[:10] if len(ts_series) else ""

    return {
        "id": dataset_id,
        "label": label,
        "short_label": short_label,
        "description": f"Live-scored upload ({len(apps)} rows) executed by ps02_v3 via FastAPI.",
        "source_kind": "Live Upload",
        "source_path": label.replace("Live Upload: ", "Uploaded CSV — "),
        "date_start": date_start,
        "date_end": date_end,
        "has_ground_truth": evaluation is not None,
        "is_live_upload": True,
        "rows_count": int(len(apps)),
        "schema_columns": list(INPUT_COLUMNS),
        "repair_notes": res["notes"],
        "timings_ms": timings_ms,
        "total_warm_ms": round(res["total_warm_ms"] + read_ms, 1),
        "runtime_limit_ms": int(ps02_run.RUNTIME_LIMIT * 1000),
        "scores_csv_url": None,
        "scores_causal_csv_url": None,
        "scores_csv_inline": diff_csv,
        "scores_causal_csv_inline": causal_csv,
        "preview_top30": preview_rows,
        "modes": modes_out,
        "evaluation": evaluation,
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "version": CONFIG["version"],
        "lightgbm_version": CONFIG["lightgbm_version"],
        "required_columns": list(INPUT_COLUMNS),
        "label_formats": [
            "application_id,ring_id (fraud-only ring members; honest rows omitted)",
            "application_id,is_fraud[,ring_id,attack_family] (full table or fraud-only subset)",
        ],
        "known_ground_truth_count": len(KNOWN_GROUND_TRUTHS),
        "max_upload_mb": MAX_UPLOAD_MB,
        "tau": float(CONFIG["tau"]),
        "tau_causal": float(CONFIG["tau_causal"]),
        "ring_mode_default": CONFIG["ring_mode"],
        "runtime_limit_ms": int(ps02_run.RUNTIME_LIMIT * 1000),
    }


@app.post("/api/score")
async def score_upload(
    applications: UploadFile = File(..., description="applications.csv containing the 11 required columns"),
    labels: Optional[UploadFile] = File(
        None,
        description="Optional labels.csv (fraud-only [application_id, ring_id] or full table [application_id, is_fraud, ...])",
    ),
    auto_match_labels: bool = Form(
        False,
        description="When true and no labels.csv is uploaded, auto-match against local ground-truth datasets by row fingerprint.",
    ),
):
    raw_apps = await applications.read()
    if not raw_apps:
        raise HTTPException(status_code=400, detail="Uploaded applications.csv is empty.")
    if len(raw_apps) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"applications.csv exceeds the {MAX_UPLOAD_MB} MB upload limit ({len(raw_apps) / (1024 * 1024):.1f} MB received).",
        )

    raw_labels: Optional[bytes] = None
    if labels is not None and labels.filename:
        raw_labels = await labels.read()
        if raw_labels and len(raw_labels) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=400,
                detail=f"labels.csv exceeds the {MAX_UPLOAD_MB} MB upload limit ({len(raw_labels) / (1024 * 1024):.1f} MB received).",
            )

    tmp_dir = tempfile.mkdtemp(prefix="ps02_api_")
    try:
        apps_path = os.path.join(tmp_dir, "applications.csv")
        with open(apps_path, "wb") as handle:
            handle.write(raw_apps)

        t_read_0 = time.perf_counter()
        apps_df = ps02_run.read_applications(apps_path)
        read_ms = (time.perf_counter() - t_read_0) * 1000

        if len(apps_df) == 0:
            raise HTTPException(status_code=400, detail="applications.csv contains 0 data rows.")

        missing_cols = [c for c in INPUT_COLUMNS if c not in apps_df.columns]
        if missing_cols:
            raise HTTPException(
                status_code=400,
                detail=f"applications.csv is missing required column(s): {', '.join(missing_cols)}.",
            )

        res = score_pipeline(apps_df)

        evaluation = None
        if raw_labels:
            labels_path = os.path.join(tmp_dir, "labels.csv")
            with open(labels_path, "wb") as handle:
                handle.write(raw_labels)
            labels_df = ps02_run.read_applications(labels_path)
            if len(labels_df) == 0:
                raise HTTPException(status_code=400, detail="labels.csv contains 0 data rows.")
            safe_lbl_name = os.path.basename(labels.filename or "labels.csv")
            evaluation = evaluate_live(apps_df, res, labels_df, ground_truth_source=f"Uploaded: {safe_lbl_name}")
        elif auto_match_labels:
            matched = _try_auto_match_labels(apps_df)
            if matched is not None:
                match_name, matched_df = matched
                evaluation = evaluate_live(apps_df, res, matched_df, ground_truth_source=f"Auto-matched: {match_name}")

        safe_name = os.path.basename(applications.filename or "uploaded.csv")
        stem = os.path.splitext(safe_name)[0][:16] or "upload"
        dataset_id = f"live_{uuid.uuid4().hex[:8]}"

        payload = build_response_payload(
            dataset_id=dataset_id,
            label=f"Live Upload: {safe_name}",
            short_label=f"Live: {stem}",
            apps=apps_df,
            res=res,
            read_ms=read_ms,
            evaluation=evaluation,
        )
        return JSONResponse(content=payload)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Scoring failed: {exc}")
    finally:
        # Always clean up isolated temporary directory
        for fname in os.listdir(tmp_dir):
            fpath = os.path.join(tmp_dir, fname)
            if os.path.isfile(fpath):
                try:
                    os.remove(fpath)
                except OSError:
                    pass
        try:
            os.rmdir(tmp_dir)
        except OSError:
            pass


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
