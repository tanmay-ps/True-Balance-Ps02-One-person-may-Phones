"""PS-02 ER evaluation: dataset summary, accuracy, unit edge cases and guarantees.

Usage: python eval_er.py [--data-dir data]     (exit code 1 if any hard check fails)
"""
import argparse
import os
import re
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations

import pandas as pd

from src.generator import (APPLICATION_COLUMNS, FAMILIES, HARD_NEGATIVES,
                           generate_dataset, write_dataset)
from src.resolver import (OUTPUT_COLUMNS, clear_caches, is_default_dob, is_initial_only,
                          normalize_name, parse_dob, resolve_entities)

SEED, N_ROWS, PREFIX_ROWS, RUNTIME_LIMIT = 42, 5000, 2500, 2.0


def section(title):
    print("\n" + "=" * 72 + "\n" + title + "\n" + "=" * 72)


# ---------------------------------------------------------------------------
# Unit edge cases
# ---------------------------------------------------------------------------
def make_frame(rows):
    """Each row gets unique identifiers unless a test overrides them."""
    out = []
    for i, row in enumerate(rows):
        base = {
            "application_id": "A%05d" % (i + 1),
            "ts": (pd.Timestamp("2026-05-01T10:00:00")
                   + pd.Timedelta(days=i)).strftime("%Y-%m-%dT%H:%M:%S"),
            "name": "Test Person", "dob": "15-06-1990", "pin_code": "781039",
            "device_id": "d_%016x" % (i + 1), "sim_hash": "%016x" % (1000 + i),
            "payout_account_hash": "%016x" % (2000 + i), "ifsc": "SBIN0123456",
            "amount": 5000, "channel": "android",
        }
        base.update(row)
        out.append(base)
    return pd.DataFrame(out, columns=APPLICATION_COLUMNS)


def person_ids(*rows):
    return resolve_entities(make_frame(rows))["res_person_id"].tolist()


def merged(a, b, anchor=True, dob_a="15-06-1990", dob_b="15-06-1990", account=False):
    first, second = {"name": a, "dob": dob_a}, {"name": b, "dob": dob_b}
    if anchor:
        first["device_id"] = second["device_id"] = "d_shared"
    if account:
        first["payout_account_hash"] = second["payout_account_hash"] = "acc_shared"
    ids = person_ids(first, second)
    return ids[0] == ids[1]


def check_non_chaining():
    anchor = {"device_id": "d_fam"}
    ids = person_ids(dict(anchor, name="Ramesh Kalita"), dict(anchor, name="R. Kalita"),
                     dict(anchor, name="Ravi Kalita"))
    return ids[0] == ids[1] and ids[2] != ids[0]


def check_ambiguous_initial():
    anchor = {"device_id": "d_fam"}
    ids = person_ids(dict(anchor, name="Ramesh Kalita"), dict(anchor, name="Ravi Kalita"),
                     dict(anchor, name="R. Kalita"))
    return len(set(ids)) == 3


def check_initial_cluster_needs_account():
    without = merged("R. Kalita", "Ramesh Kalita")
    with_account = merged("R. Kalita", "Ramesh Kalita", account=True)
    return (not without) and with_account


def check_blank_ids():
    blank = {"device_id": "  ", "sim_hash": "", "payout_account_hash": None}
    out = resolve_entities(make_frame([dict(blank, name="Saurabh Jain"),
                                       dict(blank, name="Sourabh Jain")]))
    empty = all((out[c] == "").all()
                for c in ("res_device_id", "res_sim_id", "res_account_id"))
    return empty and out["res_person_id"].nunique() == 2


def sim_sessions(second_ts, **second):
    first = {"ts": "2026-01-01T10:00:00", "name": "Amit Das", "sim_hash": "abc",
             "device_id": "d_one", "payout_account_hash": "acc_one"}
    other = {"ts": second_ts, "name": "Kavita Rao", "dob": "02-03-1985", "sim_hash": "abc"}
    other.update(second)
    return resolve_entities(make_frame([first, other]))["res_sim_id"].tolist()


def check_session_wide_retention():
    """The shared device was seen two uses ago, not on the immediately preceding one."""
    rows = [{"ts": "2026-01-01T10:00:00", "sim_hash": "abc", "device_id": "d_one"},
            {"ts": "2026-01-05T10:00:00", "sim_hash": "abc", "name": "Kavita Rao"},
            {"ts": "2026-06-01T10:00:00", "sim_hash": "abc", "device_id": "d_one",
             "name": "Nitin Jha"}]
    out = resolve_entities(make_frame(rows))
    return out["res_sim_id"].tolist() == ["abc_s0"] * 3


def check_sessions_and_windows():
    times = ["10:00:00", "10:14:00", "10:28:00", "10:31:00", "11:14:30", "11:20:00"]
    out = resolve_entities(make_frame([{"ts": "2026-05-01T" + t} for t in times]))
    s = out["res_session_id"].tolist()
    return (s[0] == s[1] == s[2] and s[3] != s[2] and s[4] != s[3] and s[4] == s[5]
            and out["er_branch_15m_count"].tolist() == [0, 1, 1, 1, 0, 1]
            and out["er_branch_60m_count"].tolist() == [0, 1, 2, 3, 2, 3]
            and out["er_pin_60m_count"].tolist() == [0, 1, 2, 3, 2, 3])


def check_km_prefix():
    return (normalize_name("Km. Priya Devi") == ("km", "priya", "devi")
            and not is_initial_only(normalize_name("Km. Priya Devi"))
            and merged("Km. Priya Devi", "Km Priya Devi", anchor=False))


UNIT_TESTS = [
    ("Neha/Sneha on family phone stay apart",
     lambda: not merged("Neha Singh", "Sneha Singh")),
    ("Priya/Riya on family phone stay apart",
     lambda: not merged("Priya Das", "Riya Das")),
    ("Ravi/Rani on family phone stay apart",
     lambda: not merged("Ravi Kumar", "Rani Kumar")),
    ("Neha/Sneha sharing an account merge",
     lambda: merged("Neha Singh", "Sneha Singh", account=True)),
    ("Saurabh/Sourabh anchored merge",
     lambda: merged("Saurabh Gupta", "Sourabh Gupta")),
    ("Amit/Aimt transposition merge", lambda: merged("Amit Sharma", "Aimt Sharma")),
    ("Verma/Varma anchored merge", lambda: merged("Suresh Verma", "Suresh Varma")),
    ("Priya Kumari vs Priya Kumari Sharma (anchored only)",
     lambda: merged("Priya Kumari", "Priya Kumari Sharma")
     and not merged("Priya Kumari", "Priya Kumari Sharma", anchor=False)),
    ("Km. Priya Devi is not split into initials", check_km_prefix),
    ("SK Sharma is initial-only and joins anchored full name",
     lambda: normalize_name("SK Sharma") == ("s", "k", "sharma")
     and merged("Suresh Kumar Sharma", "SK Sharma")
     and not merged("Suresh Kumar Sharma", "SK Sharma", anchor=False)),
    ("Nair K. reordered and joins anchored full name",
     lambda: normalize_name("Nair K.") == ("k", "nair")
     and merged("Karthik Nair", "Nair K.")),
    ("Ramesh -> R. Kalita -> Ravi does not chain", check_non_chaining),
    ("Initial with two candidate clusters stays apart", check_ambiguous_initial),
    ("Initial-only cluster needs shared account", check_initial_cluster_needs_account),
    ("Dec 31 <-> Jan 1 DOB merge",
     lambda: merged("Manoj Jain", "Manoj Jain", dob_a="31-12-1989", dob_b="01-01-1990")),
    ("YYYY-01-01 blocked from Tier A, allowed anchored",
     lambda: not merged("Manoj Jain", "Manoj Jain", anchor=False, dob_a="01-01-1990",
                        dob_b="01-01-1990")
     and merged("Manoj Jain", "Manoj Jain", dob_a="01-01-1990", dob_b="01-01-1990")),
    ("Tier A exact anchor-free merge",
     lambda: merged("Shri Manoj Jain", "Manoj Jain", anchor=False)),
    ("Month/day swapped DOB anchored merge",
     lambda: merged("Manoj Jain", "Manoj Jain", dob_a="05-06-1984", dob_b="06-05-1984")),
    ("Md./Mohd. expansion",
     lambda: merged("Md. Irfan Khan", "Mohd Irfan Khan", anchor=False)),
    ("Middle-name gate",
     lambda: merged("Rahul Kumar Singh Sharma", "Rahul Singh Sharma")
     and not merged("Rahul Kumar Sharma", "Rahul Singh Sharma")),
    ("Two-token reversal", lambda: merged("Kalita Ramesh", "Ramesh Kalitaa")),
    ("ISO and DD-MM-YYYY DOBs parse identically",
     lambda: parse_dob("1984-06-05") == parse_dob("05-06-1984") is not None),
    ("Blank IDs never anchor", check_blank_ids),
    ("SIM > 90 days with nothing shared splits",
     lambda: sim_sessions("2026-04-15T10:00:00") == ["abc_s0", "abc_s1"]),
    ("SIM > 90 days with shared device is retained",
     lambda: sim_sessions("2026-04-15T10:00:00", device_id="d_one")
     == ["abc_s0", "abc_s0"]),
    ("SIM exactly 90 days is retained",
     lambda: sim_sessions("2026-04-01T10:00:00") == ["abc_s0", "abc_s0"]),
    ("SIM retention checks the whole session", check_session_wide_retention),
    ("Session 15/30 bounds and sliding windows", check_sessions_and_windows),
    ("KNOWN LIMIT: Anil/Anila twins merge under Tier B (per V4)",
     lambda: merged("Anil Nair", "Anila Nair")),
]


def run_unit_tests():
    passed = 0
    for label, test in UNIT_TESTS:
        try:
            ok = bool(test())
        except Exception as exc:  # a crashing case is a failed case
            ok = False
            label = "%s (%r)" % (label, exc)
        passed += ok
        print("  [%s] %s" % ("PASS" if ok else "FAIL", label))
    print("  unit edge cases: %d passed, %d failed" % (passed, len(UNIT_TESTS) - passed))
    return passed == len(UNIT_TESTS)


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def dataset_summary(data):
    print("  total rows: %d" % len(data))
    print("  fraud rows: %d (%.2f%%)" % (data["is_fraud"].sum(),
                                         100 * data["is_fraud"].mean()))
    print("\n  %-34s %6s %6s %9s" % ("attack family", "rows", "rings", "sizes"))
    for family in FAMILIES:
        part = data[data["attack_family"] == family]
        sizes = part.groupby("ring_id").size()
        span = "%d-%d" % (sizes.min(), sizes.max()) if len(sizes) else "-"
        print("  %-34s %6d %6d %9s" % (family, len(part), len(sizes), span))
    print("\n  %-34s %6s" % ("hard-negative group", "rows"))
    for group in HARD_NEGATIVES:
        print("  %-34s %6d" % (group, (data["hard_negative_type"] == group).sum()))


def cluster_pairs(labels):
    groups = defaultdict(list)
    for index, label in enumerate(labels):
        groups[label].append(index)
    pairs = set()
    for members in groups.values():
        pairs.update(combinations(members, 2))
    return pairs, groups


def ratio(num, den):
    return num / den if den else float("nan")


def person_accuracy(data):
    keys = [(normalize_name(n), parse_dob(d)) for n, d in zip(data["name"], data["dob"])]

    def tier(pair):
        a, b = keys[pair[0]], keys[pair[1]]
        exact = (a == b and len(a[0]) >= 2 and not is_initial_only(a[0])
                 and a[1] is not None and not is_default_dob(a[1]))
        return "A" if exact else "B"

    true_pairs, true_groups = cluster_pairs(data["true_person_id"].tolist())
    pred_pairs, pred_groups = cluster_pairs(data["res_person_id"].tolist())
    hits = true_pairs & pred_pairs
    precision, recall = ratio(len(hits), len(pred_pairs)), ratio(len(hits), len(true_pairs))
    print("  pairs: true=%d predicted=%d correct=%d"
          % (len(true_pairs), len(pred_pairs), len(hits)))
    print("  pairwise precision=%.4f recall=%.4f F1=%.4f"
          % (precision, recall, ratio(2 * precision * recall, precision + recall)))

    predicted = {frozenset(v) for v in pred_groups.values()}
    every = [frozenset(v) for v in true_groups.values()]
    multi = [c for c in every if len(c) > 1]
    for label, clusters in (("all persons", every), ("persons with 2+ rows", multi)):
        exact = sum(c in predicted for c in clusters)
        print("  exact cluster match, %-21s %d/%d = %.4f"
              % (label + ":", exact, len(clusters), ratio(exact, len(clusters))))

    for name, label in (("A", "Tier A (anchor-free exact reuse)"),
                        ("B", "Tier B (typos / disguises)      ")):
        truth = {p for p in true_pairs if tier(p) == name}
        guess = {p for p in pred_pairs if tier(p) == name}
        print("  %s recall=%d/%d=%.4f precision=%d/%d=%.4f"
              % (label, len(truth & pred_pairs), len(truth),
                 ratio(len(truth & pred_pairs), len(truth)),
                 len(guess & true_pairs), len(guess), ratio(len(guess & true_pairs), len(guess))))

    strong = [data[c].tolist() for c in ("res_device_id", "res_sim_id", "res_account_id")]
    missed = true_pairs - pred_pairs
    unanchored = sum(not any(c[i] and c[i] == c[j] for c in strong) for i, j in missed)
    print("  missed true pairs: %d (%d share no device/SIM/account directly)"
          % (len(missed), unanchored))


def family_false_merges(data):
    homes = data[data["hard_negative_type"] == "family_shared_phone"]
    stats = defaultdict(lambda: [0, 0])
    for _, home in homes.groupby("res_device_id"):
        members = list(home.groupby("true_person_id"))
        for (_, a), (_, b) in combinations(members, 2):
            given = sorted([normalize_name(a["name"].iloc[0])[0],
                            normalize_name(b["name"].iloc[0])[0]])
            named = {"neha", "sneha", "priya", "riya", "ravi", "rani", "anil", "anila",
                     "ankit", "ankita", "kiran", "karan", "ramesh", "rajesh"}
            twins = a["dob"].iloc[0] == b["dob"].iloc[0] and set(given) <= named
            key = "/".join(given) if twins else "relatives, different DOB"
            stats[key][0] += bool(set(a["res_person_id"]) & set(b["res_person_id"]))
            stats[key][1] += 1
    merged_total = sum(v[0] for v in stats.values())
    total = sum(v[1] for v in stats.values())
    twin_merged = sum(v[0] for k, v in stats.items() if "/" in k)
    twin_total = sum(v[1] for k, v in stats.items() if "/" in k)
    print("  family-phone false-merge rate: %d/%d = %.2f%%"
          % (merged_total, total, 100 * ratio(merged_total, total)))
    print("  twin (same DOB) false-merge rate: %d/%d = %.2f%%"
          % (twin_merged, twin_total, 100 * ratio(twin_merged, twin_total)))
    for key in sorted(stats):
        print("    %-26s %d/%d merged" % (key, stats[key][0], stats[key][1]))

    print("\n  every predicted cluster that mixes true persons:")
    found = 0
    for person, part in data.groupby("res_person_id"):
        if part["true_person_id"].nunique() > 1:
            found += 1
            seen = part.drop_duplicates(["true_person_id"])
            print("    %s: %s" % (person, " | ".join(
                "%s (%s, %s)" % (r.name_, r.dob, r.hard_negative_type or r.attack_family
                                 or "background")
                for r in seen.rename(columns={"name": "name_"}).itertuples())))
    if not found:
        print("    none")


def sim_accuracy(data):
    ordered = data.sort_values(["ts", "application_id"])
    tp = fp = fn = kept = retained = sleeper = sleeper_kept = 0
    for _, part in ordered.groupby("sim_hash", sort=False):
        rows = list(part.itertuples())
        for a, b in zip(rows, rows[1:]):
            truth = a.true_sim_session_id != b.true_sim_session_id
            guess = a.res_sim_id != b.res_sim_id
            tp += truth and guess
            fp += guess and not truth
            fn += truth and not guess
            if not truth:
                kept += 1
                retained += not guess
                if b.attack_family == "F07_slow_drip_sleeper":
                    sleeper += 1
                    sleeper_kept += not guess
    print("  > 90-day recycled splits: true=%d tp=%d fp=%d fn=%d" % (tp + fn, tp, fp, fn))
    print("  split precision=%.4f recall=%.4f" % (ratio(tp, tp + fp), ratio(tp, tp + fn)))
    print("  non-split reuse pairs retained: %d/%d" % (retained, kept))
    print("  sleeper-ring SIM links retained: %d/%d" % (sleeper_kept, sleeper))
    print("  note: synthetic recycled SIMs are clean strangers; real telecom data is not.")


def contract_checks(apps, labels, truth, out):
    patterns = {
        "application_id": r"A\d{5}", "ts": r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}",
        "dob": r"\d{2}-\d{2}-\d{4}", "pin_code": r"\d{6}", "device_id": r"d_[0-9a-f]+",
        "sim_hash": r"[0-9a-f]{16}", "payout_account_hash": r"[0-9a-f]{16}",
        "ifsc": r"[A-Z]{4}0\d{6}", "amount": r"\d+", "channel": r"android|web",
    }
    bad = [c for c, p in patterns.items()
           if not all(re.fullmatch(p, v) for v in apps[c])]
    amounts = apps["amount"].astype(int)
    return [
        ("applications.csv has exactly the 11 columns in order",
         list(apps.columns) == APPLICATION_COLUMNS),
        ("field formats match starter kit%s" % (" (bad: %s)" % bad if bad else ""), not bad),
        ("amounts within 1000..50000", amounts.between(1000, 50000).all()),
        ("raw CSV order is not sorted by ts", not apps["ts"].is_monotonic_increasing),
        ("all 15 families present", set(FAMILIES) <= set(labels["attack_family"])),
        ("all 5 hard-negative groups present",
         set(HARD_NEGATIVES) <= set(truth["hard_negative_type"])),
        ("input columns preserved, 11 ER columns appended",
         list(out.columns) == APPLICATION_COLUMNS + OUTPUT_COLUMNS
         and out[APPLICATION_COLUMNS].equals(apps)),
    ]


def determinism_check(apps, full):
    base = full.set_index("application_id")[OUTPUT_COLUMNS].sort_index()
    for seed in (1, 2, 3):
        shuffled = apps.sample(frac=1.0, random_state=seed)
        again = resolve_entities(shuffled).set_index("application_id")[OUTPUT_COLUMNS]
        if not again.sort_index().equals(base):
            return False
    return True


def prefix_check(apps, full):
    prefix = apps.sort_values(["ts", "application_id"]).head(PREFIX_ROWS)
    part = resolve_entities(prefix)[OUTPUT_COLUMNS]
    return part.equals(full.loc[part.index, OUTPUT_COLUMNS])


def velocity_brute_check(out):
    """Independent quadratic recount of the four window columns (test code only)."""
    ordered = out.sort_values(["ts", "application_id"])
    stamps = pd.to_datetime(ordered["ts"])
    for keys, prefix in ((["pin_code", "ifsc", "channel"], "er_branch"),
                         (["pin_code"], "er_pin")):
        for _, part in ordered.groupby(keys, sort=False):
            times = stamps.loc[part.index].tolist()
            for minutes in (15, 60):
                expected = [sum((t - u).total_seconds() <= minutes * 60 for u in times[:k])
                            for k, t in enumerate(times)]
                if part["%s_%dm_count" % (prefix, minutes)].tolist() != expected:
                    return False
    return True


def main():
    parser = argparse.ArgumentParser(description="PS-02 ER evaluation report")
    parser.add_argument("--data-dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data"))
    args = parser.parse_args()

    paths = write_dataset(generate_dataset(N_ROWS, seed=SEED), args.data_dir)
    apps, labels, truth = (pd.read_csv(p, dtype=str, keep_default_na=False) for p in paths)
    labels["is_fraud"] = labels["is_fraud"].astype(int)

    clear_caches()
    started = time.perf_counter()
    out = resolve_entities(apps)
    runtime = time.perf_counter() - started

    data = out.merge(labels, on="application_id").merge(truth, on="application_id")

    section("1. DATASET SUMMARY (seed=%d)" % SEED)
    dataset_summary(data)
    section("2. PERSON RESOLUTION ACCURACY")
    person_accuracy(data)
    print()
    family_false_merges(data)
    section("3. SIM 90-DAY SPLIT ACCURACY")
    sim_accuracy(data)

    section("4. HARD GUARANTEE CHECKS")
    units_ok = run_unit_tests()
    print()
    checks = contract_checks(apps, labels, truth, out)
    checks.append(("velocity counts equal brute-force recount (all rows)",
                   velocity_brute_check(out)))
    checks.append(("shuffle determinism (3 shuffles, 11 ER columns identical)",
                   determinism_check(apps, out)))
    checks.append(("causal prefix invariance (first %d rows)" % PREFIX_ROWS,
                   prefix_check(apps, out)))
    checks.append(("runtime %.3fs for %d rows (limit %.1fs)"
                   % (runtime, len(apps), RUNTIME_LIMIT), runtime < RUNTIME_LIMIT))
    for label, ok in checks:
        print("  [%s] %s" % ("PASS" if ok else "FAIL", label))

    failures = sum(not ok for _, ok in checks) + (not units_ok)
    print("\nRESULT: %s" % ("ALL HARD CHECKS PASSED" if not failures else "FAILURES PRESENT"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
