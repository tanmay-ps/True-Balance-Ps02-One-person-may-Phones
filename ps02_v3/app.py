"""PS-02 scoring console.   pip install gradio   then   python app.py"""
import html
import math
import os
import tempfile
import time

import gradio as gr
import numpy as np
import pandas as pd

from run import (ROOT, load_models, read_applications, sanitize_input,
                 score_applications, final_scores, raw_ids, write_scores, OUTPUT_HEADER)
from src import train as T
from src.resolver import INPUT_COLUMNS, parse_dob
from src.ring_clustering import assign_rings

MODELS = load_models()
SAVED_TAU = float(MODELS["config"]["tau"])
SAVED_MODE = MODELS["config"]["ring_mode"]
TAUS = {"batch_diffused": SAVED_TAU, "causal_only": float(MODELS["config"]["tau_causal"])}
HOLDOUT = [os.path.join(ROOT, "data", n) for n in ("applications.csv", "labels.csv")]
NO_LABELS = "Upload labels.csv to view classification and ring-ID accuracy metrics."


def read_csv(path, what):
    try:
        return read_applications(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    except Exception as exc:
        raise gr.Error("Could not read %s as CSV: %s" % (what, str(exc)[:200]))


def ring_table(frame):
    rows = []
    for ring, g in frame[frame["ring_id"] != ""].groupby("ring_id"):
        mins = (g["time"].max() - g["time"].min()).total_seconds() / 60
        distinct = [g[c][g[c] != ""].nunique() for c in
                    ("res_person_id", "res_device_id", "res_sim_id", "res_account_id")]
        rows.append([ring, len(g), int(g["flag"].sum()), round(g["fraud_score"].max(), 6),
                     round(g["fraud_score"].mean(), 6), int(g["money"].sum())] + distinct
                    + ["%.1f min" % mins if mins < 120 else "%.1f h" % (mins / 60)])
    cols = ["ring_id", "members", "flagged", "max score", "mean score", "total amount (INR)",
            "persons", "devices", "sims", "accounts", "time span"]
    return pd.DataFrame(rows, columns=cols).sort_values(
        ["max score", "members"], ascending=False)


KINDS = [("res_device_id", "Device", "#e8833a"), ("res_sim_id", "SIM", "#7a5cc7"),
         ("res_account_id", "Payout account", "#2f9e6e")]
MAX_NODES = 40


def reasons(g, X, tau):
    """Three plain-English facts about one ring, strongest first."""
    n, found = len(g), []
    people = g["res_person_id"].nunique()
    for column, label, _ in KINDS:
        counts = g[column][g[column] != ""].value_counts()
        if len(counts) and counts.iloc[0] >= 2:
            found.append((100 + counts.iloc[0], "%d of %d applications share one %s (%d "
                          "different people in the ring)." % (counts.iloc[0], n, label.lower(), people)))
    if people < n:
        found.append((95, "%d applications resolve to only %d person(s)." % (n, people)))
    ratio = X["comp_amt_max_min_ratio"].max()
    if ratio >= 10:
        found.append((99, "A small probe loan sits beside large ones (largest is %.0f times the smallest)." % ratio))
    zones = X["device_pin_prefix_count_1hr"].max()
    if zones >= 3:
        found.append((130, "One device appears in %d distant PIN zones within an hour." % zones))
    mins = (g["time"].max() - g["time"].min()).total_seconds() / 60
    if mins <= 60:
        found.append((90, "%d applications arrived within %.0f minutes." % (n, mins)))
    same = g["money"].value_counts()
    if same.iloc[0] >= 3:
        found.append((80, "%d applications ask for exactly INR %d." % (same.iloc[0], same.index[0])))
    if X["is_night_ts"].mean() >= 0.5:
        found.append((70, "Most of these applications were made between midnight and 5 am."))
    surprise = max(X["eb_branch_60m"].max(), X["eb_pin_15m"].max())
    if surprise >= 3:
        found.append((60, "Application volume here is far above this branch or PIN's own history."))
    found.append((2, "Highest model score is %.3f against a threshold of %.3f." % (g["fraud_score"].max(), tau)))
    found.append((1, "INR %d requested in total." % g["money"].sum()))
    found.append((0, "%d of %d members are above the threshold." % (g["flag"].sum(), n)))
    return [text for _, text in sorted(found, key=lambda f: -f[0])[:3]]


def ring_graph(g):
    """Self-contained SVG: applicants outside, shared identifiers inside. Hover for detail."""
    g = g.sort_values("fraud_score", ascending=False).head(MAX_NODES)
    spot = lambda i, total, r: (380 + r * math.cos(2 * math.pi * i / max(total, 1)),
                                320 + r * math.sin(2 * math.pi * i / max(total, 1)))
    shared = [(c, label, colour, value, members.index) for c, label, colour in KINDS
              for value, members in g[g[c] != ""].groupby(c) if len(members) >= 2]
    where = {idx: spot(k, len(g), 260) for k, idx in enumerate(g.index)}
    lines, nodes = [], []
    for k, (column, label, colour, value, members) in enumerate(shared):
        x, y = spot(k + 0.5, len(shared), 120 if len(shared) > 1 else 0)
        lines += ['<line x1="%.0f" y1="%.0f" x2="%.0f" y2="%.0f" stroke="%s" stroke-width="2"/>'
                  % (x, y, *where[i], colour) for i in members]
        nodes.append('<rect x="%.0f" y="%.0f" width="22" height="22" fill="%s"><title>%s %s</title></rect>'
                     % (x - 11, y - 11, colour, label, html.escape(str(value)[:16])))
    for idx, row in g.iterrows():
        x, y = where[idx]
        nodes.append('<circle cx="%.0f" cy="%.0f" r="14" fill="%s"><title>%s | %s | INR %d | score %.3f</title></circle>'
                     '<text x="%.0f" y="%.0f" font-size="11" text-anchor="middle" fill="currentColor">%s</text>'
                     % (x, y, "#d64545" if row["flag"] else "#8a94a6", html.escape(str(row["application_id"])),
                        html.escape(str(row["name"])), row["money"], row["fraud_score"], x, y + 27,
                        html.escape(str(row["application_id"]))))
    key = "".join('<span style="color:%s">&#9632;</span> %s &nbsp; ' % (c, l) for _, l, c in KINDS)
    note = "" if shared else " No shared identifier: grouped by time and place."
    return ('<div><p><span style="color:#d64545">&#9679;</span> Applicant above threshold &nbsp; '
            '<span style="color:#8a94a6">&#9679;</span> Applicant below &nbsp; %s%s</p>'
            '<svg viewBox="0 0 760 660" width="100%%" style="max-height:660px">%s%s</svg></div>'
            % (key, note, "".join(lines), "".join(nodes)))


def show_ring(state, ring):
    if not state or not ring:
        return "", "Score a file, then pick a ring."
    frame, X, tau = state
    member = (frame["ring_id"] == ring).to_numpy()
    g = frame[member]
    note = "" if len(g) <= MAX_NODES else " (graph shows the %d highest-scoring)" % MAX_NODES
    return ring_graph(g), "### %s: %d applications%s\n" % (ring, len(g), note) + "\n".join(
        "- " + r for r in reasons(g, X[member], tau))


def evaluate(frame, labels):
    """Return (markdown, per-family table, false-positive table)."""
    if not {"application_id", "is_fraud"} <= set(labels.columns):
        raise gr.Error("labels.csv needs application_id and is_fraud columns")
    ids = labels["application_id"]
    if ids.duplicated().any() or set(ids) != set(frame["application_id"]):
        extra = len(set(ids) - set(frame["application_id"]))
        missing = len(set(frame["application_id"]) - set(ids))
        raise gr.Error("application_id mismatch: %d missing from labels, %d unknown in "
                       "labels, %d duplicates" % (missing, extra, ids.duplicated().sum()))
    if not labels["is_fraud"].isin(["0", "1"]).all():
        raise gr.Error("is_fraud must be 0 or 1")
    keep = [c for c in ("application_id", "is_fraud", "ring_id", "attack_family")
            if c in labels.columns]
    d = frame.merge(labels[keep].rename(columns={"ring_id": "true_ring"}),
                    on="application_id", how="left")
    y = d["is_fraud"].astype(int).to_numpy()
    flag, score = d["flag"].to_numpy(), d["fraud_score"].to_numpy()
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn, tn = int((~flag & (y == 1)).sum()), int((~flag & (y == 0)).sum())
    precision, recall, fpr = (T.ratio(tp, tp + fp), T.ratio(tp, tp + fn),
                              T.ratio(fp, fp + tn))
    both = 0 < y.sum() < len(y)
    auc = T.roc_auc_score(y, score) if both else float("nan")
    ap = T.average_precision_score(y, score) if both else float("nan")
    status = ("n/a (no clean rows)" if not fp + tn else
              "PASS (< 2.0%)" if fpr < T.FPR_CEILING else "FAIL (>= 2.0%)")
    text = ["### Classification", "**FPR %.2f%% - %s**" % (100 * fpr, status),
            "ROC-AUC %.4f | PR-AUC %.4f | Recall %.4f | Precision %.4f | F1 %.4f"
            % (auc, ap, recall, precision,
               T.ratio(2 * precision * recall, precision + recall)),
            "TP %d | FP %d | TN %d | FN %d" % (tp, fp, tn, fn)]
    family = pd.DataFrame()
    if "true_ring" in d.columns:
        fraud = d[(y == 1) & (d["true_ring"] != "")].sort_values(["time", "application_id"])
        first = ~fraud["true_ring"].duplicated()
        text.append("Recall on first applicants %d/%d | later applicants %d/%d"
                    % (fraud["flag"][first].sum(), first.sum(),
                       fraud["flag"][~first].sum(), (~first).sum()))
        m = T.ring_metrics(d["true_ring"].tolist(), d["ring_id"].tolist(), y)
        text += ["### Rings",
                 "Pairwise precision %.4f | recall %.4f | F1 %.4f"
                 % (m["precision"], m["recall"], m["f1"]),
                 "True rings %d | predicted %d | detected (>=1 member) %.1f%% | "
                 "detected (>=50%%) %.1f%%" % (m["n_true"], m["n_pred"], 100 * m["any"],
                                               100 * m["half"]),
                 "Clean rows given a ring_id %.2f%% | pure predicted rings %.1f%%"
                 % (100 * m["false_row"], 100 * m["pure"])]
    else:
        text.append("Ring metrics need a ring_id column in labels.csv.")
    if "attack_family" in d.columns:
        rows = []
        for name, g in d[(y == 1) & (d["attack_family"] != "")].groupby("attack_family"):
            rings = "n/a"
            if "true_ring" in d.columns:
                true = set(g["true_ring"]) - {""}
                hit = set(d["true_ring"][d["ring_id"] != ""]) & true
                rings = "%d/%d" % (len(hit), len(true))
            rows.append([name, "%d/%d" % (g["flag"].sum(), len(g)),
                         round(float(g["flag"].mean()), 3), rings])
        family = pd.DataFrame(rows, columns=["attack_family", "rows caught", "row recall",
                                             "rings detected"])
    wrong = d[flag & (y == 0)].sort_values("fraud_score", ascending=False)
    cols = ["application_id", "name", "pin_code", "ifsc", "amount", "fraud_score", "ring_id"]
    return "\n\n".join(text), family, wrong[cols]


def repair_notes(apps):
    notes = []
    clean = sanitize_input(apps, notes)
    changed = {c: int((apps[c] != clean[c]).sum()) for c in apps.columns if c in clean.columns}
    notes += ["%s: %d value(s) cleaned" % (c, k) for c, k in changed.items() if k]
    return "; ".join(notes) or "none"


def score_and_report(apps_path, labels_path, mode, tau, scoring="batch_diffused"):
    """Backend: returns the seven UI outputs."""
    if not apps_path:
        raise gr.Error("Upload applications.csv first")
    if tau is None or not 0 <= tau <= 1:
        raise gr.Error("tau must be between 0 and 1")
    started = time.perf_counter()
    apps = read_csv(apps_path, "applications.csv")
    out_path = os.path.join(tempfile.mkdtemp(prefix="ps02_"), "scores.csv")
    empty = pd.DataFrame()
    if len(apps) == 0:
        write_scores(pd.DataFrame(columns=OUTPUT_HEADER), out_path)
        return ("0 rows: wrote a header-only scores.csv.", out_path, empty, empty,
                "No rows to evaluate.", empty, empty, None)
    try:
        # same steps as run.make_scores, keeping the resolved frame for diagnostics
        resolved, X1, _, _, p2 = score_applications(apps, MODELS)
        scores, _ = final_scores(resolved, p2, MODELS["config"], scoring == "causal_only")
        rings = assign_rings(resolved, scores, tau, mode)
    except Exception as exc:
        raise gr.Error("Scoring failed: %s" % str(exc)[:300])
    result = pd.DataFrame({"application_id": raw_ids(apps),
                           "fraud_score": scores, "ring_id": rings})
    write_scores(result, out_path)
    seconds = time.perf_counter() - started

    frame = resolved[["application_id", "ts", "name", "pin_code", "ifsc", "amount",
                      "channel"]].reset_index(drop=True).assign(application_id=raw_ids(apps))
    res_cols = ["res_person_id", "res_device_id", "res_sim_id", "res_account_id"]
    frame = frame.assign(
        fraud_score=scores, ring_id=rings, flag=scores >= tau,
        time=pd.to_datetime(resolved["ts"], format="ISO8601").to_numpy(),
        money=pd.to_numeric(resolved["amount"], errors="coerce").fillna(0).to_numpy(),
        **{c: resolved[c].to_numpy() for c in res_cols})
    sizes = frame[frame["ring_id"] != ""].groupby("ring_id").size()
    summary = "\n".join([
        "| Metric | Value |", "|---|---|",
        "| Total rows | %d |" % len(frame),
        "| Runtime | %.2f s |" % seconds,
        "| tau used | %.6f%s |" % (tau, "" if abs(tau - TAUS[scoring]) < 5e-7 else " (custom)"),
        "| Scoring mode | %s |" % scoring,
        "| Ring mode | %s |" % mode,
        "| Flagged rows | %d (%.2f%%) |" % (frame["flag"].sum(), 100 * frame["flag"].mean()),
        "| Rings | %d |" % len(sizes),
        "| Ring size avg / max | %.2f / %d |" % (sizes.mean() if len(sizes) else 0,
                                                sizes.max() if len(sizes) else 0),
        "", "**Input repair notes:** " + repair_notes(apps)])
    preview = frame.sort_values("fraud_score", ascending=False).head(50)[
        ["application_id", "ts", "name", "amount", "channel", "fraud_score", "ring_id"]]
    accuracy, family, wrong = NO_LABELS, empty, empty
    if labels_path:
        try:
            accuracy, family, wrong = evaluate(frame, read_csv(labels_path, "labels.csv"))
        except gr.Error as exc:     # keep the scores, report the label problem
            accuracy = "**Evaluation skipped:** %s" % exc.message
            summary += "\n\n**Labels problem:** %s" % exc.message
    return (summary, out_path, preview, ring_table(frame), accuracy, family, wrong,
            (frame, X1.reset_index(drop=True), tau))


def run_holdout(mode, tau, scoring="batch_diffused"):
    if not all(os.path.exists(p) for p in HOLDOUT):
        raise gr.Error("data/applications.csv and data/labels.csv were not found")
    return score_and_report(HOLDOUT[0], HOLDOUT[1], mode, tau, scoring)


def fill_queue(table):
    ids = [] if table is None or "ring_id" not in table else [r for r in table["ring_id"] if r]
    return table, gr.update(choices=ids, value=ids[0] if ids else None)


def build_ui():
    with gr.Blocks(title="PS-02 Fraud Scoring", analytics_enabled=False) as demo:
        gr.Markdown("## PS-02 pre-disbursal fraud scoring")
        with gr.Row():
            apps = gr.File(label="Test Dataset (applications.csv)", file_types=[".csv"])
            labels = gr.File(label="Ground-Truth Labels (labels.csv, optional)",
                             file_types=[".csv"])
        with gr.Row():
            mode = gr.Radio(["backfill", "strict"], value=SAVED_MODE, label="Ring Mode")
            scoring = gr.Radio(list(TAUS), value="batch_diffused", label="Scoring Mode")
            tau = gr.Number(value=SAVED_TAU, label="Decision Threshold (tau)",
                            minimum=0, maximum=1, step=0.000001)
            reset = gr.Button("Reset to saved tau")
        with gr.Row():
            go = gr.Button("Score uploaded files", variant="primary")
            holdout = gr.Button("Run on Seed-42 Holdout")
        with gr.Tab("Summary & Download"):
            summary = gr.Markdown()
            download = gr.File(label="scores.csv")
            preview = gr.Dataframe(label="Top 50 by fraud_score", interactive=False)
        with gr.Tab("Detected Rings"):
            rings = gr.Dataframe(label="Predicted rings", interactive=False)
        with gr.Tab("Accuracy & Evaluation"):
            accuracy = gr.Markdown(NO_LABELS)
            family = gr.Dataframe(label="Per-family breakdown", interactive=False)
            wrong = gr.Dataframe(label="False positive inspector", interactive=False)
        with gr.Tab("Ring View"):
            queue = gr.Dataframe(label="Ranked queue (highest score first)", interactive=False)
            picked = gr.Dropdown(label="Ring", choices=[], interactive=True)
            why = gr.Markdown("Score a file, then pick a ring.")
            graph = gr.HTML()
        state = gr.State()
        outputs = [summary, download, preview, rings, accuracy, family, wrong, state]
        picked.change(show_ring, [state, picked], [graph, why])
        reset.click(lambda s: TAUS[s], scoring, tau)
        scoring.change(lambda s: TAUS[s], scoring, tau)
        for button, fn, inputs, name in ((go, score_and_report, [apps, labels, mode, tau, scoring],
                                          "score"),
                                         (holdout, run_holdout, [mode, tau, scoring], "holdout")):
            # clear first, so a failed run never leaves an old scores.csv on screen
            button.click(lambda: [None] * 8, None, outputs).then(
                fn, inputs, outputs, api_name=name).then(
                fill_queue, rings, [queue, picked])
    return demo


if __name__ == "__main__":
    build_ui().launch()
