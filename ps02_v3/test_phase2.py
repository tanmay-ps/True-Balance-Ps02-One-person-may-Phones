"""Phase 2 edge-case tests: input sanitising and bounded burst clustering.

  python test_phase2.py      (needs models/ and data/; exit code 1 on any failure)
"""
import os
import subprocess
import sys
import tempfile
import time

import pandas as pd

from run import (ROOT, load_models, make_scores, read_applications, sanitize_input)
from src.resolver import parse_dob
from src.ring_clustering import assign_rings

MODELS = load_models()
TAU = MODELS["config"]["tau"]
APPS = read_applications(os.path.join(ROOT, "data", "applications.csv"))
BASE = make_scores(APPS, MODELS, "backfill")


def same_as_base(changed):
    return make_scores(changed, MODELS, "backfill").equals(BASE)


def test_amount_formats():
    forms = ["{:,}", "Rs. {:,}", "Rs {}", "INR {:,}", "\u20b9{:,}", "  {}  "]
    values = [forms[i % len(forms)].format(int(a)) for i, a in enumerate(APPS["amount"])]
    changed = APPS.assign(amount=values)
    cleaned = pd.to_numeric(sanitize_input(changed)["amount"])
    return (cleaned == APPS["amount"].astype(int)).all() and same_as_base(changed), ""


def test_slash_dob():
    changed = APPS.assign(dob=APPS["dob"].str.replace("-", "/"))
    parsed = sanitize_input(changed)["dob"].map(parse_dob)
    return parsed.notna().all() and same_as_base(changed), ""


def test_timezone():
    local = same_as_base(APPS.assign(ts=APPS["ts"] + "+05:30"))
    utc = pd.to_datetime(APPS["ts"]) - pd.Timedelta("05:30:00")
    as_utc = same_as_base(APPS.assign(ts=utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ")))
    one = sanitize_input(APPS.head(1).assign(ts="2026-05-01T02:00:00+05:30"))["ts"].iloc[0]
    return local and as_utc and one == "2026-05-01T02:00:00", "+05:30 and Z inputs"


def test_placeholders():
    labels = read_applications(os.path.join(ROOT, "data", "labels.csv"))
    truth = read_applications(os.path.join(ROOT, "data", "er_ground_truth.csv"))
    clean = labels["application_id"][(labels["is_fraud"] == "0")
                                     & (truth["hard_negative_type"] == "")]
    rows = APPS[APPS["application_id"].isin(set(clean))].head(2000)
    ids = ["device_id", "sim_hash", "payout_account_hash"]
    words = ["unknown", " UNKNOWN ", "N/A", "null", "--", "nil"]
    fill = [words[i % len(words)] for i in range(len(rows))]
    junk = rows.assign(**{c: fill for c in ids})
    started = time.perf_counter()
    got = make_scores(junk, MODELS, "backfill")
    seconds = time.perf_counter() - started
    blank = make_scores(rows.assign(**{c: "" for c in ids}), MODELS, "backfill")
    flagged = int((got["fraud_score"] >= TAU).sum())
    rings = int((got["ring_id"] != "").sum())
    ok = (got.equals(blank) and seconds < 2.5 and flagged < 0.02 * len(rows))
    return ok, "%d rows in %.2fs, flagged=%d, rows with ring_id=%d" % (
        len(rows), seconds, flagged, rings)


def test_zero_rows():
    notes = []
    with tempfile.TemporaryDirectory() as folder:
        for text in (",".join(APPS.columns) + "\n", ""):
            source, target = os.path.join(folder, "in.csv"), os.path.join(folder, "out.csv")
            with open(source, "w") as handle:
                handle.write(text)
            done = subprocess.run([sys.executable, os.path.join(ROOT, "run.py"), "--input",
                                   source, "--output", target], capture_output=True)
            with open(target) as handle:
                notes.append(done.returncode == 0 and
                             handle.read() == "application_id,fraud_score,ring_id\n")
    return all(notes), "header-only file and empty file"


def burst_spans(minutes_between, count, branches):
    """Ring spans in hours for flagged rows with no shared strong ID, one PIN."""
    start = pd.Timestamp("2026-05-01T00:00:00")
    stamps = [start + pd.Timedelta(minutes=minutes_between * i) for i in range(count)]
    frame = pd.DataFrame({
        "application_id": ["A%05d" % i for i in range(count)],
        "ts": [s.strftime("%Y-%m-%dT%H:%M:%S") for s in stamps],
        "pin_code": "781039",
        "res_branch_id": [branches[i % len(branches)] for i in range(count)],
        "res_account_id": "", "res_device_id": "", "res_sim_id": "", "res_person_id": "",
    })
    rings = assign_rings(frame, [1.0] * count, 0.5, "strict")
    ts = pd.Series(stamps)
    return [(g.max() - g.min()).total_seconds() / 3600 for r, g in ts.groupby(rings) if r]


def test_burst_bound():
    cases = [burst_spans(60, 24, ["SBIN0000001"]),                      # branch rule
             burst_spans(15, 96, ["SBIN0000001"]),                      # branch + PIN rule
             burst_spans(15, 96, ["SBIN0000001", "HDFC0000002"])]       # PIN rule
    ok = all(len(c) >= 3 and max(c) <= 6.0 for c in cases)
    return ok, "longest ring %.2fh across 3 all-day streams" % max(max(c) for c in cases)


TESTS = [
    ("amount with commas and currency symbols", test_amount_formats),
    ("DD/MM/YYYY dob", test_slash_dob),
    ("timezone-aware ts converted to Asia/Kolkata", test_timezone),
    ("2,000 placeholder IDs: fast, same as blank, under 2% flagged", test_placeholders),
    ("0-row input", test_zero_rows),
    ("burst clusters bounded to 6 hours", test_burst_bound),
]


def main():
    passed = 0
    for label, test in TESTS:
        ok, note = test()
        passed += bool(ok)
        print("  [%s] %s%s" % ("PASS" if ok else "FAIL", label, " (%s)" % note if note else ""))
    print("edge cases: %d passed, %d failed" % (passed, len(TESTS) - passed))
    return 0 if passed == len(TESTS) else 1


if __name__ == "__main__":
    sys.exit(main())
