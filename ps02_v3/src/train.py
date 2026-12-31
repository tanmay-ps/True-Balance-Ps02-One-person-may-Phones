"""V3: binary LightGBM (two passes) blended with ECOD and IsolationForest.

  python src/train.py                                  # primary run, writes models/
  python src/train.py --scale 0.5 --model-dir DIR      # scratch comparison
Seeds 101-110 only. seed 42 is never read here. tau targets 0.8% FPR on OOF.
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from itertools import combinations

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from src.augment import ZERO_HW, augment
from src.ecod import blend, export_forest, fit_ecod
from src.features import extract_features
from src.generator import FAMILIES, generate_dataset
from src.propagation import diffuse_scores, propagate_scores
from src.resolver import resolve_entities

TRAIN_SEEDS = list(range(101, 111))
LOFO_FIT, LOFO_EVAL = 5, 5             # first 5 batches fit, last 5 evaluate
TARGET_FPR, FPR_CEILING = 0.008, 0.02
ROUNDS, LOFO_ROUNDS = 300, 120
PARAMS = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 31,
          "min_data_in_leaf": 30, "feature_fraction": 0.8, "bagging_fraction": 0.8,
          "bagging_freq": 1, "lambda_l2": 2.0, "seed": 42, "deterministic": True,
          "force_row_wise": True, "num_threads": 1, "verbosity": -1}


def section(title):
    print("\n" + "=" * 76 + "\n" + title + "\n" + "=" * 76, flush=True)


def ratio(num, den):
    return num / den if den else float("nan")


def booster(X, y, rounds):
    return lgb.train(PARAMS, lgb.Dataset(X, label=y, free_raw_data=True), rounds)


def out_of_fold(X, y, groups, keep, rounds):
    pred = np.zeros(len(y))
    for fit, hold in GroupKFold(n_splits=5).split(X, y, groups):
        fit = fit[keep[fit]]
        pred[hold] = booster(X[fit], y[fit], rounds).predict(X[hold])
    return pred


def calibrate(scores, y, target=TARGET_FPR):
    """Smallest threshold whose FPR on these rows does not exceed target."""
    negatives = np.sort(scores[y == 0])[::-1]
    return float(np.nextafter(negatives[int(np.floor(target * len(negatives)))], 2.0))


def classification(y, scores, tau):
    flag = scores >= tau
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    precision, recall = ratio(tp, tp + fp), ratio(tp, int((y == 1).sum()))
    return {"auc": roc_auc_score(y, scores), "ap": average_precision_score(y, scores),
            "recall": recall, "precision": precision,
            "f1": ratio(2 * precision * recall, precision + recall),
            "fpr": ratio(fp, int((y == 0).sum())), "tp": tp, "fp": fp}


def ring_pairs(labels):
    groups = defaultdict(list)
    for i, label in enumerate(labels):
        if label:
            groups[label].append(i)
    return {p for members in groups.values() for p in combinations(members, 2)}, groups


def ring_metrics(truth, predicted, y):
    true_pairs, true_rings = ring_pairs(truth)
    pred_pairs, pred_rings = ring_pairs(predicted)
    hits = len(true_pairs & pred_pairs)
    precision, recall = ratio(hits, len(pred_pairs)), ratio(hits, len(true_pairs))
    caught = [sum(predicted[i] != "" for i in m) / float(len(m)) for m in true_rings.values()]
    return {"precision": precision, "recall": recall,
            "f1": ratio(2 * precision * recall, precision + recall),
            "any": ratio(sum(c > 0 for c in caught), len(caught)),
            "half": ratio(sum(c >= 0.5 for c in caught), len(caught)),
            "n_true": len(true_rings), "n_pred": len(pred_rings),
            "false_row": ratio(sum(predicted[i] != "" for i in np.where(y == 0)[0]),
                               int((y == 0).sum())),
            "pure": ratio(sum(all(y[i] == 1 for i in m) for m in pred_rings.values()),
                          len(pred_rings))}


# 1.0 was the starting value; 0.5 won on LOFO and the stress sets (see v3_report.txt)
HONEST_SHARED_PHONE_SCALE = 0.5
WEIGHTS = [(1 - e - i, e, i) for e in (0.0, 0.03, 0.07, 0.15) for i in (0.0, 0.03, 0.07)]


def make_batch(seed, scale):
    apps, labels, truth = augment(generate_dataset(5000, seed=seed, randomize_regime=True),
                                  seed, scale)
    resolved = resolve_entities(apps)
    return {"seed": seed, "resolved": resolved, "base": extract_features(resolved),
            "y": labels["is_fraud"].to_numpy(), "family": labels["attack_family"].to_numpy()}


def novelty(batches, drop_family=None):
    X = pd.concat([b["base"][b["family"] != drop_family] for b in batches])
    forest = IsolationForest(n_estimators=100, max_samples=512, random_state=42).fit(X.to_numpy())
    return {"ecod": fit_ecod(X), "iso_forest": export_forest(forest, X.to_numpy())}


def two_stage(batches, rounds, drop_family=None):
    X1s = [b["base"] for b in batches]
    X1 = np.vstack([x.to_numpy() for x in X1s])
    y = np.concatenate([b["y"] for b in batches])
    groups = np.concatenate([[b["seed"]] * len(b["y"]) for b in batches])
    keep = np.concatenate([b["family"] for b in batches]) != drop_family
    p1 = out_of_fold(X1, y, groups, keep, rounds)
    X2s, start = [], 0
    for batch, x in zip(batches, X1s):
        X2s.append(propagate_scores(batch["resolved"], x, p1[start:start + len(x)]))
        start += len(x)
    X2 = np.vstack([x.to_numpy() for x in X2s])
    return {"pass1": booster(X1[keep], y[keep], rounds), "y": y,
            "pass2": booster(X2[keep], y[keep], rounds),
            "oof": out_of_fold(X2, y, groups, keep, rounds),
            "novelty": novelty(batches, drop_family),
            "x1_columns": list(X1s[0].columns), "x2_columns": list(X2s[0].columns)}


def oof_scores(batches, model, weights):
    """(causal blended, diffused) out-of-fold scores."""
    causal, diffused, start = [], [], 0
    for batch in batches:
        p = model["oof"][start:start + len(batch["y"])]
        start += len(batch["y"])
        causal.append(blend(p, model["novelty"], batch["base"], weights))
        diffused.append(diffuse_scores(batch["resolved"], causal[-1]))
    return np.concatenate(causal), np.concatenate(diffused)


def run_lofo(batches, weights):
    fit, hold = batches[:LOFO_FIT], batches[-LOFO_EVAL:]
    table = {}
    for family in FAMILIES + [ZERO_HW]:
        model = two_stage(fit, LOFO_ROUNDS, family)
        tau = calibrate(oof_scores(fit, model, weights)[1], model["y"])
        caught = total = false = clean = 0
        for batch in hold:
            p1 = model["pass1"].predict(batch["base"].to_numpy())
            X2 = propagate_scores(batch["resolved"], batch["base"], p1)
            p = blend(model["pass2"].predict(X2.to_numpy()), model["novelty"], batch["base"],
                      weights)
            flag = diffuse_scores(batch["resolved"], p) >= tau
            member = batch["family"] == family
            caught += int(flag[member].sum())
            total += int(member.sum())
            false += int(flag[batch["y"] == 0].sum())
            clean += int((batch["y"] == 0).sum())
        table[family] = ratio(caught, total)
        print("  %-32s %.4f (%d/%d) honest flagged %.2f%%"
              % (family, table[family], caught, total, 100 * false / clean), flush=True)
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=float, default=HONEST_SHARED_PHONE_SCALE)
    parser.add_argument("--model-dir", default=os.path.join(ROOT, "models"))
    args = parser.parse_args()
    started = time.time()
    section("TRAINING  lightgbm %s  HONEST_SHARED_PHONE_SCALE=%.2f" % (lgb.__version__, args.scale))
    batches = [make_batch(seed, args.scale) for seed in TRAIN_SEEDS]
    print("  10 augmented batches, %d rows, fraud %.2f%%"
          % (sum(len(b["y"]) for b in batches),
             100 * np.concatenate([b["y"] for b in batches]).mean()))
    model = two_stage(batches, ROUNDS)
    y = model["y"]
    curve = []
    for w in WEIGHTS:
        d = oof_scores(batches, model, w)[1]
        curve.append((float((d[y == 1] >= calibrate(d, y)).mean()), w))
    best = max(curve, key=lambda c: (round(c[0], 4), c[1][0]))
    weights = list(best[1])
    print("  OOF recall@0.8%% FPR: LightGBM alone %.4f, best %.4f at w=[lgb %.2f, ecod %.2f, "
          "iso %.2f]" % ((curve[0][0], best[0]) + best[1]))
    causal, diffused = oof_scores(batches, model, weights)
    tau, tau_causal = calibrate(diffused, y), calibrate(causal, y)
    for label, s, t in (("diffused", diffused, tau), ("causal", causal, tau_causal)):
        m = classification(y, s, t)
        print("  OOF %-9s recall=%.4f precision=%.4f FPR=%.2f%% tau=%.6f"
              % (label, m["recall"], m["precision"], 100 * m["fpr"], t))
    os.makedirs(args.model_dir, exist_ok=True)
    for name, artifact in (("pass1", model["pass1"]), ("pass2", model["pass2"]),
                           ("ecod", model["novelty"]["ecod"]),
                           ("iso_forest", model["novelty"]["iso_forest"])):
        joblib.dump(artifact, os.path.join(args.model_dir, name + ".joblib"))
    config = {"version": "v3", "lightgbm_version": lgb.__version__, "w": weights,
              "w_order": ["lightgbm", "ecod", "isolation_forest"], "tau": tau,
              "tau_causal": tau_causal, "ring_mode": "backfill",
              "HONEST_SHARED_PHONE_SCALE": args.scale, "feature_cols": model["x2_columns"],
              "x1_columns": model["x1_columns"], "x2_columns": model["x2_columns"],
              "train_seeds": TRAIN_SEEDS}
    with open(os.path.join(args.model_dir, "config.json"), "w") as handle:
        json.dump(config, handle, indent=1)
    section("LEAVE-ONE-FAMILY-OUT (fit 101-105, evaluate 106-110, diffused)")
    table = run_lofo(batches, weights)
    print("  mean LOFO recall F01-F15: %.4f" % np.mean([table[f] for f in FAMILIES]))
    with open(os.path.join(args.model_dir, "lofo.json"), "w") as handle:
        json.dump(table, handle)
    print("  total %.0fs" % (time.time() - started))


if __name__ == "__main__":
    main()
