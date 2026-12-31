"use client";

import React, { useMemo, useState } from "react";
import {
  ArrowRight,
  Cpu,
  Database,
  FileCode2,
  GitBranch,
  Lock,
  Network,
  Search,
  ShieldCheck,
  Sparkles,
  Wrench,
} from "lucide-react";
import { DatasetPayload, ManifestData, SchemaData } from "@/lib/types";
import { INPUT_FIELD_LABELS } from "@/lib/format";
import { LedDot } from "./HardwarePrimitives";

interface SystemOverviewTabProps {
  manifest: ManifestData;
  dataset: DatasetPayload;
  schema: SchemaData;
}

interface PipelineStage {
  step: number;
  id: string;
  shortTitle: string;
  title: string;
  sourceFile: string;
  causality: "Causal" | "Retrospective Batch" | "Sanitizer";
  timingKey: string;
  summary: string;
  inputs: string;
  outputs: string;
  guardrails: string[];
  icon: React.ComponentType<{ className?: string }>;
}

const STAGES: PipelineStage[] = [
  {
    step: 1,
    id: "repair",
    shortTitle: "Input Repair",
    title: "CSV Decoding & Input Sanitization",
    sourceFile: "run.py · sanitize_input()",
    causality: "Sanitizer",
    timingKey: "Input Repair & Parsing",
    summary:
      "Reads UTF-8, BOM, UTF-16, or cp1252 CSVs without dropping rows. Fixes currency formatting, DD/MM/YYYY dates, timezone offsets (to IST), placeholder IDs (\"unknown\", \"N/A\", \"null\"), and unreadable amounts or timestamps with explicit warnings.",
    inputs: "Raw applications.csv (11 RBI-compliant columns)",
    outputs: "Clean, disambiguated table preserving original output IDs and row order",
    guardrails: [
      "Unreadable timestamps are placed after the last valid date, 1 day apart (zero fake bursts).",
      "Duplicate application_ids are suffixed internally only; output keeps original values.",
      "Passed 25/25 malformed-input cases with 0 crashes.",
    ],
    icon: Wrench,
  },
  {
    step: 2,
    id: "er",
    shortTitle: "Entity Res. V4",
    title: "Causal Entity Resolution (Frozen ER V4)",
    sourceFile: "src/resolver.py",
    causality: "Causal",
    timingKey: "Entity Resolution (ER V4)",
    summary:
      "Resolves people, devices, SIMs, payout accounts, branches, and 15/30-min sessions strictly against earlier (ts, application_id) applications. Handles Indic phonetic matching, honorifics, transpositions, Md./Mohd. expansion, and DOB swaps.",
    inputs: "Sanitized 11 application columns",
    outputs: "Original 11 columns + 11 resolved ER columns (res_person_id, res_device_id, etc.)",
    guardrails: [
      "Frozen module: existing person clusters never merge retroactively.",
      "SIM cards reused >90 days apart with no shared anchor automatically split (30/30 accuracy).",
      "Blank IDs, PIN, IFSC, or session IDs never form identity graph edges.",
    ],
    icon: Database,
  },
  {
    step: 3,
    id: "features",
    shortTitle: "55 Features",
    title: "Causal Feature Extraction (X1)",
    sourceFile: "src/features.py",
    causality: "Causal",
    timingKey: "Causal Features (55 signals)",
    summary:
      "Builds 55 point-in-time behavioral, graph-component, timing, and Empirical-Bayes Poisson surprise features. Captures device geo-teleportation, probe-and-drain amount ratios, night activity, and same-amount crowd spikes.",
    inputs: "ER V4 output sorted in (ts, application_id) order",
    outputs: "55 numeric features (X1 matrix) — zero raw IDs or PIN values",
    guardrails: [
      "100% prefix-invariant: row i reads only strictly earlier applications.",
      "Unseen gaps encoded consistently as -1; no target leakage.",
      "Same-amount features use counts/shares/surprise rates only, never raw PIN numbers.",
    ],
    icon: FileCode2,
  },
  {
    step: 4,
    id: "pass1",
    shortTitle: "Pass 1 LGB",
    title: "Real LightGBM Pass-1 Model",
    sourceFile: "models/pass1.joblib",
    causality: "Causal",
    timingKey: "Pass-1 LightGBM",
    summary:
      "First-stage binary gradient-boosted tree model (real LightGBM 4.7.0, 300 rounds, num_leaves=31) scoring each application strictly from its own 55 causal signals before looking at neighbors.",
    inputs: "55 causal X1 features",
    outputs: "Initial fraud probability p1 per application",
    guardrails: [
      "Trained on seeds 101–110 augmented at HONEST_SHARED_PHONE_SCALE=0.5 (53,292 rows).",
      "Seed 42 is strictly held out and never seen during fitting.",
      "Single-thread inference with sklearn bypassed for fast startup.",
    ],
    icon: Cpu,
  },
  {
    step: 5,
    id: "prop",
    shortTitle: "1/2-Hop Prop.",
    title: "Causal 1-Hop & 2-Hop Score Propagation",
    sourceFile: "src/propagation.py · propagate_scores()",
    causality: "Causal",
    timingKey: "1-Hop / 2-Hop Propagation",
    summary:
      "Looks up earlier applications sharing a strong ID (account, device, SIM, or resolved person) and summarizes their Pass-1 scores at 1 hop (max, mean, sum) and 2 hops (max, mean) using exact math.fsum ordering.",
    inputs: "X1 matrix + Pass-1 scores + strong-ID graph",
    outputs: "61-column X2 matrix (55 X1 + 6 causal propagation features)",
    guardrails: [
      "Strictly causal: future neighbors are invisible during this step.",
      "Uses exact floating-point summation (math.fsum) so input CSV row order cannot affect scores.",
      "Verified prefix-invariant on X2 across all 61 columns.",
    ],
    icon: GitBranch,
  },
  {
    step: 6,
    id: "pass2",
    shortTitle: "Pass 2 LGB",
    title: "Real LightGBM Pass-2 Model",
    sourceFile: "models/pass2.joblib",
    causality: "Causal",
    timingKey: "Pass-2 LightGBM",
    summary:
      "Second-stage LightGBM classifier combining the original 55 signals with the 6 neighbor-risk propagation signals. Catches late-arriving accomplices and rotating identifier chains whose own raw fields look clean.",
    inputs: "61 causal X2 features",
    outputs: "Refined causal LightGBM fraud probability",
    guardrails: [
      "Binary target only (fraud / not fraud) — attack_family is never a feature.",
      "Trained via out-of-fold Pass-1 predictions (5-fold GroupKFold by seed) to prevent overfitting.",
    ],
    icon: Cpu,
  },
  {
    step: 7,
    id: "blend",
    shortTitle: "Novelty Blend",
    title: "ECOD + IsolationForest Ensemble Blend",
    sourceFile: "src/ecod.py · blend()",
    causality: "Causal",
    timingKey: "ECOD + IsolationForest Blend",
    summary:
      "Blends supervised Pass-2 LightGBM with two unsupervised tail/anomaly detectors compiled to pure NumPy arrays: right-tail ECOD (18 burst/component signals) and an exported IsolationForest — catching novel rings outside the training families.",
    inputs: "Pass-2 score + 55 X1 signals",
    outputs: "Causal-only final score: 0.90 LGB + 0.07 ECOD + 0.03 IsoForest",
    guardrails: [
      "Both novelty models fit offline — zero test-batch distribution leakage.",
      "Zero sklearn import required at inference time (exported plain NumPy tree arrays).",
      "Under --causal-only, scoring stops here with τ_causal = 0.188810.",
    ],
    icon: Sparkles,
  },
  {
    step: 8,
    id: "diffusion",
    shortTitle: "Diffusion",
    title: "Batch Score Diffusion (Retrospective)",
    sourceFile: "src/propagation.py · diffuse_scores()",
    causality: "Retrospective Batch",
    timingKey: "Batch Score Diffusion",
    summary:
      "Runs 2 smoothing passes (α = 0.30) over strong-ID links so early ring members inherit risk from later accomplices (never lowering a score). High-degree hubs above 25 links are attenuated by 25/degree to prevent hairball spillover.",
    inputs: "Blended causal scores + full-batch strong-ID graph",
    outputs: "Final fraud_score (6 decimals) compared against τ = 0.211124",
    guardrails: [
      "Retrospective by design (reads later rows); NOT used in --causal-only pre-disbursal mode.",
      "Lifts first-applicant recall on Seed-42 from 0/80 (causal) to 65/80 (diffused).",
      "Hub degree cap (25) stops cafe/family phones from flooding clean neighbors.",
    ],
    icon: Network,
  },
  {
    step: 9,
    id: "rings",
    shortTitle: "Ring Cluster",
    title: "Bounded Ring Clustering & 1% Backstop",
    sourceFile: "src/ring_clustering.py · assign_rings()",
    causality: "Retrospective Batch",
    timingKey: "Ring Clustering (Backfill)",
    summary:
      "Groups flagged rows via direct strong-ID edges, single unflagged bridge nodes, and zero-hardware burst links (same PIN/branch ≤ 6 hr, same PIN ≤ 20 min, or cross-PIN 3-digit prefix + same amount/channel ≤ 10 min). Default backfill mode attaches earlier component members plus a 1%-capped backstop.",
    inputs: "Resolved frame + rounded 6-decimal scores + τ + mode",
    outputs: "Deterministic ring_id labels (R1, R2, … or \"\")",
    guardrails: [
      "Strict 6-hour hard ceiling on all burst clusters (prevents all-day chaining).",
      "Conservative backstop (backfill only, ≤1% of batch, score ≥ τ/2) recovered 2 real F06 rows on Seed 42.",
      "Shuffle-deterministic across 3 random input permutations.",
    ],
    icon: ShieldCheck,
  },
];

export function SystemOverviewTab({ manifest, dataset, schema }: SystemOverviewTabProps) {
  const [selectedId, setSelectedId] = useState<string>("er");
  const [featSearch, setFeatSearch] = useState("");
  const [showAllFeatures, setShowAllFeatures] = useState(false);

  const activeStage = STAGES.find((s) => s.id === selectedId) ?? STAGES[0];
  const timingMap = useMemo(() => {
    const m = new Map<string, number>();
    dataset.timings_ms.forEach((t) => m.set(t.stage, t.ms));
    return m;
  }, [dataset.timings_ms]);

  const filteredFeatures = useMemo(() => {
    const q = featSearch.trim().toLowerCase();
    const list = q
      ? schema.features.filter(
          (f) =>
            f.raw.toLowerCase().includes(q) ||
            f.label.toLowerCase().includes(q) ||
            f.stage.toLowerCase().includes(q)
        )
      : schema.features;
    return showAllFeatures ? list : list.slice(0, 12);
  }, [schema.features, featSearch, showAllFeatures]);

  const causalityBadge = (c: PipelineStage["causality"]) => {
    if (c === "Causal") return "bg-emerald-500/15 text-emerald-300 border-emerald-400/40";
    if (c === "Sanitizer") return "bg-sky-500/15 text-sky-300 border-sky-400/40";
    return "bg-amber-500/15 text-amber-300 border-amber-400/40";
  };

  return (
    <div className="space-y-6">
      {/* Clear Page Header + Source Context */}
      <div>
        <h2 className="text-[1.25rem] font-bold tracking-tight text-stone-900">
          System Overview &amp; Pipeline Schematic
        </h2>
        <p className="mt-0.5 text-[13px] text-stone-600">
          Interactive blueprint of the 9-stage detection engine built from{" "}
          <code className="font-mono-tech rounded bg-stone-200 px-1 text-[11.5px]">ps02_v3/run.py</code>,{" "}
          <code className="font-mono-tech rounded bg-stone-200 px-1 text-[11.5px]">ps02_v3/src/</code>, and{" "}
          <code className="font-mono-tech rounded bg-stone-200 px-1 text-[11.5px]">ps02_v3/models/config.json</code>.
        </p>
      </div>

      {/* Interactive 9-Stage Schematic */}
      <div className="oled-screen rounded-2xl p-6">
        <div className="oled-glass-sheen absolute inset-0" />
        <div className="relative flex flex-wrap items-center justify-between gap-2 pb-3">
          <div>
            <span className="oled-label">Interactive Pipeline Schematic · PS-02 V3</span>
            <p className="mt-0.5 text-[11.5px] text-slate-300">
              Click any hardware stage module below to inspect its exact role, causality guarantee, guardrails, and source file.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3 text-[10.5px] text-slate-300">
            <span className="inline-flex items-center gap-1.5">
              <LedDot color="emerald" size="xs" /> Causal (no lookahead)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <LedDot color="amber" size="xs" /> Retrospective batch
            </span>
          </div>
        </div>

        {/* Clickable Stage Deck */}
        <div className="relative grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-9">
          {STAGES.map((stage, idx) => {
            const Icon = stage.icon;
            const active = stage.id === activeStage.id;
            const ms = timingMap.get(stage.timingKey);
            const ledColor =
              stage.causality === "Causal"
                ? "emerald"
                : stage.causality === "Sanitizer"
                ? "cyan"
                : "amber";

            return (
              <div key={stage.id} className="relative flex items-stretch">
                <button
                  type="button"
                  onClick={() => setSelectedId(stage.id)}
                  className={`flex w-full cursor-pointer flex-col justify-between rounded-xl border p-2.5 text-left transition-all ${
                    active
                      ? "border-amber-400 bg-gradient-to-b from-[#253042] to-[#171f2b] shadow-[0_0_20px_rgba(245,158,11,0.22),inset_0_1px_0_rgba(255,255,255,0.22)]"
                      : "border-white/12 bg-gradient-to-b from-[#171e29] to-[#10151d] hover:border-white/28 hover:bg-[#1c2432]"
                  }`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="font-mono-tech text-[10px] font-bold text-slate-400">
                      0{stage.step}
                    </span>
                    <LedDot color={active ? ledColor : "off"} size="xs" pulse={active} />
                  </div>
                  <div className="my-2 flex h-7 w-7 items-center justify-center rounded-lg border border-white/10 bg-white/5 text-slate-200">
                    <Icon className="h-3.5 w-3.5" />
                  </div>
                  <div>
                    <div className="text-[11px] font-bold leading-tight text-slate-100">
                      {stage.shortTitle}
                    </div>
                    <div className="font-mono-tech mt-0.5 text-[9.5px] text-slate-400">
                      {ms !== undefined ? `${ms.toFixed(0)} ms` : "—"}
                    </div>
                  </div>
                </button>
                {idx < STAGES.length - 1 ? (
                  <ArrowRight className="pointer-events-none hidden h-3 w-3 shrink-0 self-center text-slate-500/70 lg:block lg:-mr-1.5 lg:ml-0.5" />
                ) : null}
              </div>
            );
          })}
        </div>

        {/* Selected Stage Explanation Dossier */}
        <div className="relative mt-4 rounded-xl border border-amber-400/30 bg-[#0d121a]/90 p-4">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono-tech rounded bg-white/10 px-2 py-0.5 text-[10.5px] font-bold text-amber-300">
                  STAGE 0{activeStage.step}
                </span>
                <h3 className="text-[15px] font-bold text-white">{activeStage.title}</h3>
                <span className={`rounded border px-2 py-0.5 text-[10px] font-semibold ${causalityBadge(activeStage.causality)}`}>
                  {activeStage.causality}
                </span>
              </div>
              <div className="font-mono-tech mt-1 text-[11px] text-slate-400">
                Source: <span className="text-sky-300">{activeStage.sourceFile}</span>
                {timingMap.get(activeStage.timingKey) !== undefined ? (
                  <span>
                    {" "}
                    · Measured ({dataset.short_label}):{" "}
                    <span className="text-emerald-300">
                      {timingMap.get(activeStage.timingKey)!.toFixed(1)} ms
                    </span>
                  </span>
                ) : null}
              </div>
            </div>
            <div className="font-mono-tech rounded-lg border border-white/10 bg-white/5 px-2.5 py-1.5 text-[10.5px] text-slate-200">
              Model: LightGBM {manifest.lightgbm_version} · w=[0.90, 0.07, 0.03]
            </div>
          </div>

          <p className="mt-3 text-[12.5px] leading-relaxed text-slate-200">{activeStage.summary}</p>

          <div className="mt-3 grid grid-cols-1 gap-2.5 md:grid-cols-2">
            <div className="rounded-lg border border-white/10 bg-white/[0.03] p-2.5 text-[11.5px]">
              <div className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Inputs</div>
              <div className="mt-0.5 text-slate-200">{activeStage.inputs}</div>
            </div>
            <div className="rounded-lg border border-white/10 bg-white/[0.03] p-2.5 text-[11.5px]">
              <div className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Outputs</div>
              <div className="mt-0.5 text-slate-200">{activeStage.outputs}</div>
            </div>
          </div>

          <ul className="mt-3 space-y-1 text-[11.5px] text-slate-300">
            {activeStage.guardrails.map((g, i) => (
              <li key={i} className="flex gap-2">
                <span className="text-emerald-400">▸</span>
                <span>{g}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>

      {/* Compliance Matrix + Configuration Card */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="dossier-card rounded-2xl p-4 lg:col-span-8">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5">
            <div className="flex items-center gap-2">
              <Lock className="h-4 w-4 text-emerald-800" />
              <span className="text-[12px] font-bold uppercase tracking-wider text-stone-700">
                11 Allowed Input Fields ({manifest.compliance.regulation})
              </span>
            </div>
            <span className="rounded border border-emerald-700/30 bg-emerald-100 px-2 py-0.5 font-mono-tech text-[10px] font-bold text-emerald-900">
              NO CONTACTS · NO SMS · NO CALL LOGS
            </span>
          </div>
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 md:grid-cols-3">
            {manifest.input_columns.map((col, idx) => {
              const meta = INPUT_FIELD_LABELS[col];
              return (
                <div key={col} className="rounded-lg border border-stone-300 bg-white/75 px-2.5 py-2">
                  <div className="flex items-center justify-between gap-1">
                    <span className="text-[11.5px] font-bold text-stone-900">
                      {meta?.label ?? col}
                    </span>
                    <span className="font-mono-tech text-[9.5px] text-stone-500">#{idx + 1}</span>
                  </div>
                  <div className="font-mono-tech text-[10px] text-amber-900">{col}</div>
                  <div className="mt-0.5 text-[10.5px] text-stone-600">{meta?.note ?? ""}</div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="chassis-module rounded-2xl p-4 lg:col-span-4">
          <div className="etched-label mb-2.5">Shipped Configuration (models/config.json)</div>
          <div className="space-y-1.5 text-[11.5px]">
            {[
              ["Decision τ (diffused)", manifest.tau.toFixed(6)],
              ["Decision τ (causal-only)", manifest.tau_causal.toFixed(6)],
              ["Default ring mode", manifest.ring_mode_default],
              ["Shared-phone scale", `${manifest.honest_shared_phone_scale}`],
              ["Blend weights (L/E/I)", `${manifest.ensemble_weights.lightgbm} / ${manifest.ensemble_weights.ecod} / ${manifest.ensemble_weights.isolation_forest}`],
              ["OOF FPR target / ceiling", `${manifest.compliance.oof_target_fpr_pct}% / ${manifest.compliance.fpr_ceiling_pct}%`],
              ["Training seeds", `${manifest.train_seeds[0]}–${manifest.train_seeds[manifest.train_seeds.length - 1]} (never 42)`],
              ["Runtime limit (5k rows)", `${manifest.runtime_limit_ms / 1000} s`],
            ].map(([k, v]) => (
              <div
                key={k}
                className="flex items-center justify-between rounded-lg border border-stone-300 bg-[#faf7f0] px-2.5 py-1.5"
              >
                <span className="text-stone-600">{k}</span>
                <span className="font-mono-tech font-bold text-slate-900">{v}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Plain-English 61-Feature Dictionary */}
      <div className="chassis-module rounded-2xl p-4">
        <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
          <div>
            <span className="etched-label">Plain-English Feature Dictionary ({schema.features.length} Signals)</span>
            <p className="text-[11px] text-stone-600">
              Every raw internal column mapped cleanly to analyst-readable language.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <div className="relative">
              <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-stone-500" />
              <input
                type="text"
                value={featSearch}
                onChange={(e) => setFeatSearch(e.target.value)}
                placeholder="Search signal…"
                className="chassis-well rounded-lg py-1 pr-2.5 pl-8 text-[11.5px] text-slate-900 placeholder:text-stone-600"
              />
            </div>
            <button
              type="button"
              onClick={() => setShowAllFeatures((s) => !s)}
              className="tactile-btn rounded-lg px-2.5 py-1 text-[11px]"
            >
              {showAllFeatures ? "Show Top 12" : `Show All ${schema.features.length}`}
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
          {filteredFeatures.map((f) => (
            <div
              key={f.raw}
              className="flex items-start justify-between gap-2 rounded-lg border border-stone-300 bg-[#faf7f0] px-2.5 py-2"
            >
              <div className="min-w-0">
                <div className="text-[11.5px] font-semibold text-stone-900">{f.label}</div>
                <div className="font-mono-tech truncate text-[10px] text-stone-500">{f.raw}</div>
              </div>
              <span
                className={`shrink-0 rounded border px-1.5 py-0.5 text-[9.5px] font-semibold ${
                  f.stage.includes("Pass 2")
                    ? "border-violet-300 bg-violet-50 text-violet-800"
                    : "border-emerald-300 bg-emerald-50 text-emerald-800"
                }`}
              >
                {f.stage.includes("Pass 2") ? "Pass 2" : "X1"}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
