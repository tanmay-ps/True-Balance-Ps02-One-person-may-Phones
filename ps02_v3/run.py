"""PS-02 inference: resolver -> features -> Pass 1 -> propagation -> Pass 2 -> rings.

  python run.py --input data/applications.csv --output data/scores.csv
  python run.py --verify        # also write scores, then check invariance and runtime
  python run.py --causal-only   # no batch diffusion: each score uses only earlier rows

Default scores are batch-diffused: a score may rise because of LATER applications.

The default ring mode comes from models/config.json (backfill).
"""
import argparse
import csv
import gc
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time

if __name__ == "__main__":
    # LightGBM imports scikit-learn if it can (~0.4 s). Inference does not need it.
    sys.modules["sklearn"] = None
    gc.disable()            # short-lived process: skip cyclic GC passes

import joblib
import numpy as np
import pandas as pd

from src.ecod import blend
from src.features import causal_order, extract_features
from src.propagation import diffuse_scores, propagate_scores
from src.resolver import INPUT_COLUMNS, resolve_entities
from src.ring_clustering import MODES, assign_rings

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT, "models")
RUNTIME_LIMIT = 2.5


def load_models(model_dir=MODEL_DIR):
    with open(os.path.join(model_dir, "config.json")) as handle:
        config = json.load(handle)
    models = {name: joblib.load(os.path.join(model_dir, name + ".joblib"))
              for name in ("pass1", "pass2", "ecod", "iso_forest")}
    models["config"] = config
    return models


def read_applications(path):
    """Read any CSV-like file as strings. Never drops rows because of bad quoting or bytes."""
    with open(path, "rb") as handle:
        raw = handle.read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16", errors="replace")
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", errors="replace")
    text = text.replace("\x00", "")
    if not text.strip():
        return pd.DataFrame(columns=INPUT_COLUMNS)
    options = {"dtype": str, "keep_default_na": False, "index_col": False}
    try:
        df = pd.read_csv(io.StringIO(text), **options)
    except pd.errors.ParserError:
        width = len(text.splitlines()[0].split(","))
        print("warning: broken CSV rows; quotes ignored and extra fields cut", file=sys.stderr)
        df = pd.read_csv(io.StringIO(text), engine="python", quoting=csv.QUOTE_NONE,
                         on_bad_lines=lambda fields: fields[:width], **options)
    df.columns = [str(c).strip().strip('"').lower() for c in df.columns]
    return df.loc[:, ~df.columns.duplicated()].fillna("")


PLACEHOLDERS = ["", "unknown", "none", "null", "na", "n/a", "nan", "nil", "-", "--"]
ID_COLUMNS = ["device_id", "sim_hash", "payout_account_hash", "ifsc", "pin_code"]
CURRENCY = "(?i)\\u20b9|inr|rs\\.?|,|\\s"
HAS_OFFSET = r"\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?\s*(?:[Zz]|[+-]\d{2}(?::?\d{2})?)$"
PLAIN_TS = r"(?:19[9]\d|20\d\d)-\d\d-\d\d[T ]\d\d:\d\d(?::\d\d)?"
OUTPUT_HEADER = ["application_id", "fraud_score", "ring_id"]


def _parse_stamp(value):
    """India wall-clock time, or None when the value cannot be trusted."""
    try:
        iso = value[:4].isdigit()
        stamp = pd.Timestamp(value) if iso else pd.to_datetime(value, dayfirst=True)
        if pd.isna(stamp) or not 1990 <= stamp.year <= 2100:
            return None
        if stamp.tzinfo is not None:
            stamp = stamp.tz_convert("Asia/Kolkata").tz_localize(None)
        return stamp
    except (ValueError, TypeError, OverflowError):
        return None


def _repair_ts(text, ids, note):
    plain = text.str.fullmatch(PLAIN_TS)
    if plain.all() and pd.to_datetime(text, format="ISO8601", errors="coerce").notna().all():
        return text
    parsed = [_parse_stamp(v) if re.match(r"\s*\d", v) else None for v in text]
    good = [p for p in parsed if p is not None]
    bad = sorted((i for i, p in enumerate(parsed) if p is None), key=lambda i: ids[i])
    if bad:
        # placed after every trusted row, a day apart: no fake bursts, no effect on
        # earlier rows, and independent of file order
        base = max(good).normalize() if good else pd.Timestamp("2000-01-01")
        for k, i in enumerate(bad, start=1):
            parsed[i] = base + pd.Timedelta(days=k, hours=12)
        note("%d blank or unreadable ts imputed" % len(bad))
    return pd.Series([p.strftime("%Y-%m-%dT%H:%M:%S") for p in parsed], index=text.index)


def _unique_ids(values):
    seen, out = set(), []
    for value in values:
        key, k = value, 1
        while key in seen:
            k += 1
            key = "%s~dup%d" % (value, k)
        seen.add(key)
        out.append(key)
    return out


def sanitize_input(df, notes=None):
    """Repair malformed input before the frozen resolver sees it."""
    def note(message):
        if notes is None:
            print("warning: " + message, file=sys.stderr)
        else:
            notes.append(message)

    out = df.copy().reset_index(drop=True)
    missing = [c for c in INPUT_COLUMNS if c not in out.columns]
    if missing:
        note("missing column(s) added as blank: %s" % ", ".join(missing))
    for column in INPUT_COLUMNS:
        out[column] = "" if column in missing else out[column].fillna("").astype(str).str.strip()
    ids = out["application_id"].tolist()
    unique = _unique_ids(ids)
    if unique != ids:
        note("%d duplicate or blank application_id(s) disambiguated internally"
             % sum(a != b for a, b in zip(ids, unique)))
        out["application_id"] = unique
    for column in ID_COLUMNS:
        out[column] = out[column].mask(out[column].str.lower().isin(PLACEHOLDERS), "")
    text = out["amount"].str.replace(CURRENCY, "", regex=True)
    values = pd.to_numeric(text, errors="coerce")
    bad = ~(values.between(0, 1e12))
    if bad.any():
        note("%d unreadable, negative or infinite amount(s) set to 0" % bad.sum())
    out["amount"] = text.mask(bad, "0")
    out["dob"] = out["dob"].str.replace("/", "-")
    stamps = out["ts"]
    aware = stamps.str.contains(HAS_OFFSET, regex=True)
    if aware.any():
        converted = [_parse_stamp(v) for v in stamps[aware]]
        stamps = stamps.copy()
        stamps.loc[aware] = ["" if p is None else p.strftime("%Y-%m-%dT%H:%M:%S")
                             for p in converted]
    out["ts"] = _repair_ts(stamps, unique, note)
    out.index = df.index
    return out


def raw_ids(apps):
    """application_id exactly as supplied; blank when the column is missing."""
    if "application_id" in apps.columns:
        return apps["application_id"].to_numpy()
    return np.full(len(apps), "", dtype=object)


def score_applications(apps, models):
    """Return (resolved, X1, X2, pass1_scores, pass2_scores), all in input order."""
    config = models["config"]
    resolved = resolve_entities(sanitize_input(apps))
    if len(resolved) == 0:
        raise ValueError("no rows")
    X1 = extract_features(resolved)[config["x1_columns"]]
    p1 = models["pass1"].predict(X1.to_numpy(), num_threads=1)
    X2 = propagate_scores(resolved, X1, p1)[config["x2_columns"]]
    p2 = models["pass2"].predict(X2.to_numpy(), num_threads=1)
    p2 = blend(p2, models, X1, config["w"])
    return resolved, X1, X2, p1, p2


def final_scores(resolved, causal, config, causal_only=False):
    """(scores rounded to 6 decimals, matching tau)."""
    if causal_only:
        return np.round(causal, 6), config["tau_causal"]
    return np.round(diffuse_scores(resolved, causal), 6), config["tau"]


def make_scores(apps, models, mode, causal_only=False):
    resolved, _, _, _, p2 = score_applications(apps, models)
    # round first, so ring decisions agree with the 6-decimal values that are written
    scores, tau = final_scores(resolved, p2, models["config"], causal_only)
    rings = assign_rings(resolved, scores, tau, mode)
    return pd.DataFrame({"application_id": raw_ids(apps),
                         "fraud_score": scores, "ring_id": rings})


def write_scores(scores, path):
    """6-decimal scores; a blank ring_id is written as a literal pair of quotes."""
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(",".join(OUTPUT_HEADER) + "\n")
        for app_id, score, ring in scores[OUTPUT_HEADER].itertuples(index=False):
            app_id = str(app_id)
            if any(c in app_id for c in ',"\r\n'):
                app_id = '"%s"' % app_id.replace('"', '""')
            handle.write('%s,%.6f,%s\n' % (app_id, score, ring or '""'))


def verify(path, mode, models):
    apps = read_applications(path)
    results = []

    _, X1, X2, _, _ = score_applications(apps, models)
    order, _ = causal_order(sanitize_input(apps))
    head = order[:len(apps) // 2]
    prefix = apps.iloc[head]
    _, P1, P2, _, _ = score_applications(prefix, models)
    for label, part, full in (("X1", P1, X1), ("X2", P2, X2)):
        same = part.equals(full.loc[prefix.index])
        results.append(("causal prefix invariance on %s (first %d rows, %d columns)"
                        % (label, len(prefix), part.shape[1]), same))

    for checked in MODES:
        base = make_scores(apps, models, checked).set_index("application_id").sort_index()
        same = True
        for seed in (1, 2, 3):
            shuffled = apps.sample(frac=1.0, random_state=seed)
            again = make_scores(shuffled, models, checked)
            same = same and again.set_index("application_id").sort_index().equals(base)
        results.append(("shuffle determinism: fraud_score and ring_id (3 shuffles, %s%s)"
                        % (checked, ", default" if checked == mode else ""), same))

    timings = []
    with tempfile.TemporaryDirectory() as folder:
        for _ in range(3):
            command = [sys.executable, os.path.join(ROOT, "run.py"), "--input", path,
                       "--output", os.path.join(folder, "s.csv"), "--ring-mode", mode]
            started = time.perf_counter()
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
            timings.append(time.perf_counter() - started)
    results.append(("end-to-end runtime, %d rows: worst %.2fs of 3 cold processes "
                    "(best %.2fs, limit %.1fs)"
                    % (len(apps), max(timings), min(timings), RUNTIME_LIMIT),
                    max(timings) < RUNTIME_LIMIT))
    for label, ok in results:
        print("  [%s] %s" % ("PASS" if ok else "FAIL", label))
    edge = subprocess.run([sys.executable, os.path.join(ROOT, "test_phase2.py")],
                          capture_output=True, text=True)
    print(edge.stdout.rstrip())
    results.append(("rival-CSV and burst-bound edge cases", edge.returncode == 0))
    passed = sum(ok for _, ok in results)
    print("verification: %d passed, %d failed" % (passed, len(results) - passed))
    return 0 if passed == len(results) else 1


def main():
    parser = argparse.ArgumentParser(description="PS-02 fraud scoring")
    parser.add_argument("--input", default=os.path.join(ROOT, "data", "applications.csv"))
    parser.add_argument("--output", default=os.path.join(ROOT, "data", "scores.csv"))
    parser.add_argument("--ring-mode", choices=MODES, default=None)
    parser.add_argument("--causal-only", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    started = time.perf_counter()
    apps = read_applications(args.input)
    if len(apps) == 0:
        write_scores(pd.DataFrame(columns=OUTPUT_HEADER), args.output)
        print("rows=0: wrote header-only %s" % args.output)
        return
    if not os.path.exists(os.path.join(MODEL_DIR, "config.json")):
        sys.exit("models/ not found: run  python src/train.py  first")
    models = load_models()
    mode = args.ring_mode or models["config"]["ring_mode"]
    scores = make_scores(apps, models, mode, args.causal_only)
    write_scores(scores, args.output)
    tau = models["config"]["tau_causal" if args.causal_only else "tau"]
    flagged = int((scores["fraud_score"] >= tau).sum())
    print("rows=%d flagged=%d rings=%d mode=%s tau=%.6f time=%.2fs (excluding imports)"
          % (len(scores), flagged, scores["ring_id"].replace("", np.nan).nunique(), mode,
             tau, time.perf_counter() - started))
    print("wrote %s" % args.output)
    if args.verify:
        sys.exit(verify(args.input, mode, models))


if __name__ == "__main__":
    main()
