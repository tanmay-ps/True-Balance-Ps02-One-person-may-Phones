"""Holdout, unseen and stress-set evaluation. Nothing here is used for fitting or tuning.

  python eval_v3.py [--models DIR] [--v2 PATH_TO_V2_PROJECT] [--quick]
Stress sets reuse src/augment.py with wider ranges and another seed, so they are NOT an
independent generator.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from run import MODEL_DIR, final_scores, load_models, read_applications, score_applications
from src import train as T
from src.augment import augment
from src.generator import FAMILIES, HARD_NEGATIVES, generate_dataset
from src.ring_clustering import assign_rings

ROOT = os.path.dirname(os.path.abspath(__file__))


def jaccard_match(truth, predicted):
    _, true_rings = T.ring_pairs(truth)
    _, pred_rings = T.ring_pairs(predicted)
    true_sets = [set(v) for v in true_rings.values()]
    pred_sets = [set(v) for v in pred_rings.values()]
    hit = lambda a, others: any(len(a & b) >= 0.5 * len(a | b) for b in others)
    return (T.ratio(sum(hit(p, true_sets) for p in pred_sets), len(pred_sets)),
            T.ratio(sum(hit(t, pred_sets) for t in true_sets), len(true_sets)))


def measure(labels, score, rings, tau):
    y = labels["is_fraud"].astype(int).to_numpy()
    out = T.classification(y, score, tau)
    out.update({"ring_" + k: v for k, v in
                T.ring_metrics(labels["ring_id"].tolist(), list(rings), y).items()})
    precision, recall = jaccard_match(labels["ring_id"].tolist(), list(rings))
    at2 = (score[y == 1] >= T.calibrate(score, y, 0.02)).mean()
    out["ps"] = 50 * at2 + 25 * np.nan_to_num(precision) + 25 * np.nan_to_num(recall)
    return out


def line(name, m):
    return ("  %-24s PS=%5.1f honest=%.2f%% [%s] recall=%.4f precision=%.4f ringF1=%.4f"
            % (name, m["ps"], 100 * m["fpr"], "PASS" if m["fpr"] < 0.02 else "FAIL",
               m["recall"], m["precision"], m["ring_f1"]))


def v3_run(apps, models):
    resolved, _, _, _, p = score_applications(apps, models)
    out = {}
    for name, causal in (("diffused", False), ("causal", True)):
        score, tau = final_scores(resolved, p, models["config"], causal)
        out[name] = (score, tau, {m: assign_rings(resolved, score, tau, m)
                                  for m in ("backfill", "strict")})
    score, tau, rings = out["diffused"]
    out["backstop_rows"] = int((rings["backfill"] != "").sum() - (assign_rings(
        resolved, score, tau, "backfill", backstop=False) != "").sum())
    out["resolved"] = resolved
    return out


def v2_run(apps, v2):
    import json
    tau = json.load(open(os.path.join(v2, "models", "config.json")))
    out = {}
    with tempfile.TemporaryDirectory() as folder:
        source = os.path.join(folder, "in.csv")
        apps.to_csv(source, index=False)
        for name, mode, extra in (("diffused", "backfill", []), ("diffused", "strict", []),
                                  ("causal", "backfill", ["--causal-only"])):
            target = os.path.join(folder, "out.csv")
            subprocess.run([sys.executable, os.path.join(v2, "run.py"), "--input", source,
                            "--output", target, "--ring-mode", mode] + extra,
                           check=True, capture_output=True)
            s = read_applications(target)
            entry = out.setdefault(name, (s["fraud_score"].astype(float).to_numpy(),
                                          tau["tau_causal" if extra else "tau"], {}))
            entry[2][mode] = s["ring_id"].to_numpy()
    return out


def seed42(label, run, meta, apps):
    print("\n" + "-" * 76 + "\nSEED-42 HOLDOUT : %s" % label)
    y = meta["is_fraud"].astype(int).to_numpy()
    fraud = meta[y == 1].sort_values(["ts", "application_id"])
    first = fraud.index[~fraud["ring_id"].duplicated()]
    later = fraud.index.difference(first)
    for kind in ("diffused", "causal"):
        score, tau, rings = run[kind]
        flag = score >= tau
        m = measure(meta, score, rings["backfill"], tau)
        print(" %s tau=%.6f ROC-AUC=%.4f PR-AUC=%.4f recall=%.4f precision=%.4f F1=%.4f"
              % (kind, tau, m["auc"], m["ap"], m["recall"], m["precision"], m["f1"]))
        print("   FPR=%.2f%% (%d FP)  first applicants %d/%d  later %d/%d  PS=%.1f"
              % (100 * m["fpr"], m["fp"], flag[first].sum(), len(first), flag[later].sum(),
                 len(later), m["ps"]))
        for mode in [k for k in ("backfill", "strict") if k in rings]:
            r = measure(meta, score, rings[mode], tau)
            print("   rings %-8s P=%.4f R=%.4f F1=%.4f true=%d pred=%d det>=1 %.1f%% "
                  "det>=50%% %.1f%% pure=%.1f%% clean-in-ring=%.2f%%"
                  % (mode, r["ring_precision"], r["ring_recall"], r["ring_f1"],
                     r["ring_n_true"], r["ring_n_pred"], 100 * r["ring_any"],
                     100 * r["ring_half"], 100 * r["ring_pure"], 100 * r["ring_false_row"]))
    score, tau, rings = run["diffused"]
    flag = score >= tau
    print("  hard negatives flagged: " + ", ".join("%s %d/%d" % (
        g, flag[(meta["hard_negative_type"] == g) & (y == 0)].sum(),
        ((meta["hard_negative_type"] == g) & (y == 0)).sum()) for g in HARD_NEGATIVES))
    if "resolved" in run:
        person = meta["true_person_id"].to_numpy()
        homes = run["resolved"][(meta["hard_negative_type"] == "family_shared_phone").to_numpy()]
        twins = [apps.index.get_indexer(h.index) for _, h in homes.groupby("res_device_id")
                 if h["res_person_id"].nunique() == 1
                 and len(set(person[apps.index.get_indexer(h.index)])) == 2]
        print("  ER-merged twin pairs flagged: %d/%d   backstop-added ring rows: %d"
              % (sum(flag[t].any() for t in twins), len(twins), run["backstop_rows"]))
    print("  %-32s %8s %6s" % ("family", "caught", "rings"))
    for family in FAMILIES:
        member = (meta["attack_family"] == family).to_numpy()
        ids = set(meta["ring_id"][member])
        hit = set(meta["ring_id"][rings["backfill"] != ""]) & ids
        print("  %-32s %8s %6s%s" % (family, "%d/%d" % (flag[member].sum(), member.sum()),
              "%d/%d" % (len(hit), len(ids)), "   <--" if family[:3] == "F06" else ""))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=MODEL_DIR)
    parser.add_argument("--v2", default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    models = load_models(args.models)
    data = os.path.join(ROOT, "data")
    apps, labels, truth = (read_applications(os.path.join(data, n)) for n in
                           ("applications.csv", "labels.csv", "er_ground_truth.csv"))
    meta = apps[["application_id", "ts"]].merge(labels, how="left").merge(truth, how="left")
    seed42("V3", v3_run(apps, models), meta, apps)
    if args.v2:
        seed42("V2", v2_run(apps, args.v2), meta, apps)

    sets = []
    if not args.quick:
        sets += [("seed %d default" % s, s, False, False) for s in (201, 202, 203)]
        sets += [("seed %d randomized" % s, s, True, False) for s in (201, 202, 203)]
        sets += [("seed %d default" % s, s, False, False) for s in (301, 302)]
    sets += [("V2+outliers %d" % s, s, False, True) for s in (301, 302)]
    print("\n" + "-" * 76 + "\nUNSEEN AND STRESS SETS (diffused, backfill; not used for tuning)")
    worst = {}
    for name, seed, randomized, stress in sets:
        frames = generate_dataset(5000, seed=seed, randomize_regime=randomized)
        if stress:
            frames = augment(frames, seed, 1.0, stress=True)
        a, l, t = frames
        for label in ("V3",) + (("V2",) if args.v2 else ()):
            run = v3_run(a, models) if label == "V3" else v2_run(a, args.v2)
            score, tau, rings = run["diffused"]
            m = measure(l, score, rings["backfill"], tau)
            print(line("%s %s" % (label, name), m))
            if stress:
                flag, kinds = score >= tau, t["hard_negative_type"]
                print("      flagged honest: " + ", ".join("%s %d/%d" % (
                    k[4:], flag[kinds == k].sum(), (kinds == k).sum())
                    for k in sorted(set(kinds)) if str(k).startswith("aug_")))
            elif seed < 300:
                worst[label] = max(worst.get(label, 0), m["fpr"])
    for label, value in worst.items():
        print("  %s worst honest-flagged over the 6 unseen batches: %.2f%%" % (label, 100 * value))


if __name__ == "__main__":
    main()
