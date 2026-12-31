"use client";

import React, { useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  AlertTriangle,
  CheckCircle2,
  GitCompare,
  ShieldAlert,
  ShieldCheck,
  Target,
  XCircle,
} from "lucide-react";
import { EvaluationData } from "@/lib/types";
import { HARD_NEG_DISPLAY } from "@/lib/format";
import { LcdReadout, LedDot } from "./HardwarePrimitives";

interface EvaluationTabProps {
  evaluation: EvaluationData;
}

type EvalModeKey = "diffused_backfill" | "diffused_strict" | "causal_backfill";

const EVAL_MODE_OPTIONS: { id: EvalModeKey; label: string }[] = [
  { id: "diffused_backfill", label: "Batch + Backfill" },
  { id: "diffused_strict", label: "Batch + Strict" },
  { id: "causal_backfill", label: "Causal Only" },
];

const SHORT_SIGNAL_LABELS: Record<string, string> = {
  p1: "Pass-1 Fraud Score",
  max_1hop_p1: "Max 1-Hop Link Score",
  mean_1hop_p1: "Mean 1-Hop Link Score",
  sum_1hop_p1: "Sum 1-Hop Link Score",
  max_2hop_p1: "Max 2-Hop Link Score",
  mean_2hop_p1: "Mean 2-Hop Link Score",
  eb_branch_15m: "Branch Surprise (15m)",
  eb_branch_60m: "Branch Surprise (60m)",
  eb_pin_15m: "PIN Surprise (15m)",
  eb_pin_60m: "PIN Surprise (60m)",
  eb_same_amt_pin_1h: "Same-₹ PIN Surprise (1h)",
  same_amt_pin_1hr_count: "Same-₹ in PIN (1h)",
  same_amt_pin_share_1h: "Same-₹ PIN Share (1h)",
  same_amt_branch_6h_count: "Same-₹ at Branch (6h)",
  comp_size: "Cluster Size",
  comp_unique_persons: "Cluster Unique People",
  comp_unique_accounts: "Cluster Unique Accts",
  comp_unique_devices: "Cluster Unique Devices",
  comp_unique_sims: "Cluster Unique SIMs",
  comp_span_mins: "Cluster Time Span",
  comp_min_gap_mins: "Cluster Min Gap",
  comp_median_gap_mins: "Cluster Median Gap",
  comp_edge_density: "Cluster Edge Density",
  comp_edges_per_node: "Links per Applicant",
  comp_amt_max_min_ratio: "Cluster Max/Min ₹ Ratio",
  device_pin_prefix_count_1hr: "Device PIN Zones (1h)",
  device_pin_count_1hr: "Device PINs (1h)",
  session_prior_count: "Rapid Session Count",
  pin_unique_ifsc_15m: "PIN Branches (15m)",
  er_branch_15m_count: "Branch Apps (15m)",
  er_branch_60m_count: "Branch Apps (60m)",
  er_pin_15m_count: "PIN Apps (15m)",
  er_pin_60m_count: "PIN Apps (60m)",
  er_max_name_sim: "Closest Name Match",
  prior_apps_account: "Prior Apps (Account)",
  prior_apps_device: "Prior Apps (Device)",
  prior_apps_sim: "Prior Apps (SIM)",
  prior_apps_person: "Prior Apps (Person)",
  persons_per_account: "People per Account",
  persons_per_device: "People per Device",
  accounts_per_device: "Accounts per Device",
  accounts_per_person: "Accounts per Person",
  sims_per_device: "SIMs per Device",
  devices_per_sim: "Devices per SIM",
  node_edge_type_diversity: "Shared-ID Diversity",
  comp_max_node_edge_diversity: "Max ID Diversity",
  is_night_ts: "Overnight Flag (0–5 AM)",
  is_web_channel: "Web Channel Flag",
  same_person_rapid_1hr: "Same Person Rapid (1h)",
  amount: "Loan Amount (₹)",
  amount_high_flag: "High Amount (≥ ₹40k)",
  mins_since_account: "Mins Since Account",
  mins_since_device: "Mins Since Device",
  mins_since_sim: "Mins Since SIM",
  mins_since_person: "Mins Since Person",
};

export function EvaluationTab({ evaluation }: EvaluationTabProps) {
  const [evalMode, setEvalMode] = useState<EvalModeKey>("diffused_backfill");
  const [showStressOnly, setShowStressOnly] = useState(false);

  const m = evaluation.seed42_modes[evalMode];
  const lofoChart = evaluation.families
    .filter((f) => f.lofo_v3 !== null)
    .map((f) => ({
      code: f.code,
      name: f.name,
      v3: Number(((f.lofo_v3 ?? 0) * 100).toFixed(1)),
      scale1: Number(((f.lofo_scale1 ?? 0) * 100).toFixed(1)),
    }));

  const unseenRows = showStressOnly
    ? evaluation.report.unseen_stress.filter((r) => r.is_stress)
    : evaluation.report.unseen_stress;

  const stressV3_301 = evaluation.report.unseen_stress.find(
    (r) => r.version === "V3" && r.dataset === "V2+outliers 301"
  );
  const stressV2_301 = evaluation.report.unseen_stress.find(
    (r) => r.version === "V2" && r.dataset === "V2+outliers 301"
  );

  const er = evaluation.report.er_metrics;

  return (
    <div className="space-y-6">
      {/* Clear Page Header + Source Context */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h2 className="text-[1.25rem] font-bold tracking-tight text-stone-900">
            Evaluation &amp; Held-Out Report
          </h2>
          <p className="mt-0.5 text-[13px] text-stone-600">
            Verified accuracy on the held-out Seed-42 dataset and cross-version stress tests. Source files:{" "}
            <code className="font-mono-tech rounded bg-stone-200 px-1 text-[11.5px]">ps02_v3/v3_report.txt</code>,{" "}
            <code className="font-mono-tech rounded bg-stone-200 px-1 text-[11.5px]">models/lofo.json</code>, and{" "}
            <code className="font-mono-tech rounded bg-stone-200 px-1 text-[11.5px]">data/labels.csv</code>.
          </p>
        </div>

        <div className="chassis-well inline-flex shrink-0 flex-wrap gap-1 self-start rounded-xl p-1 sm:self-auto">
          {EVAL_MODE_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              data-active={evalMode === opt.id}
              onClick={() => setEvalMode(opt.id)}
              className="tactile-btn rounded-lg px-3 py-1.5 text-[11.5px]"
            >
              <LedDot
                color={evalMode === opt.id ? (opt.id === "causal_backfill" ? "cyan" : "emerald") : "off"}
                size="xs"
              />
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {/* Mode selector + KPI Strip */}
      <div className="chassis-module rounded-2xl p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Target className="h-4 w-4 text-slate-700" />
            <span className="etched-label">Seed-42 Holdout Metrics (5,000 rows · never used for training or τ tuning)</span>
          </div>
          <span className="text-[11.5px] text-stone-600">
            FPR ceiling is 2.0% — lower is fewer honest customers falsely flagged.
          </span>
        </div>

        <div className="grid grid-cols-2 gap-3 md:grid-cols-3 lg:grid-cols-6">
          <LcdReadout label="ROC-AUC" value={m.roc_auc.toFixed(4)} sublabel={`PR-AUC ${m.pr_auc.toFixed(4)}`} tone="cyan" />
          <LcdReadout label="Recall" value={`${(m.recall * 100).toFixed(2)}%`} sublabel={`${m.tp}/${m.tp + m.fn} fraud`} tone="emerald" />
          <LcdReadout label="Precision" value={`${(m.precision * 100).toFixed(2)}%`} sublabel={`F1 ${m.f1.toFixed(4)}`} tone="neutral" />
          <LcdReadout
            label="FPR (Ceiling 2%)"
            value={`${(m.fpr * 100).toFixed(2)}%`}
            sublabel={`${m.fp} false pos · ${m.fpr < 0.02 ? "PASS" : "FAIL"}`}
            tone={m.fpr < 0.02 ? "emerald" : "crimson"}
          />
          <LcdReadout label="Ring F1" value={m.ring_f1.toFixed(4)} sublabel={`${m.det_half_pct}% det (≥50%)`} tone="amber" />
          <LcdReadout label="PS-Style Score" value={m.ps_score.toFixed(1)} sublabel={`τ = ${m.tau.toFixed(4)}`} tone="emerald" />
        </div>
      </div>

      {/* What We Catch vs. What We Miss Dossier Cards */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="dossier-card rounded-2xl p-4 sm:p-5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <div className="flex h-8 w-8 items-center justify-center rounded-full border border-emerald-600/30 bg-emerald-100 text-emerald-800">
                <ShieldCheck className="h-4.5 w-4.5" />
              </div>
              <div>
                <h3 className="text-[14px] font-bold text-stone-900">What We Catch Reliably</h3>
                <p className="text-[11px] text-stone-600">Verified strengths from ps02_v3/v3_report.txt</p>
              </div>
            </div>
            <span className="rounded border border-emerald-700/30 bg-emerald-100 px-2 py-0.5 font-mono-tech text-[10px] font-bold text-emerald-900">
              VERIFIED
            </span>
          </div>
          <ul className="stitched-divider mt-3 space-y-2 pt-3 text-[12px] leading-relaxed text-stone-800">
            <li className="flex gap-2">
              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-700" />
              <span><b>12 of 15 attack families at 100% row recall</b> on Seed-42 diffused (including shared payout funnels, device farms, burner SIMs, sleepers, geo-teleporters, and broker hubs).</span>
            </li>
            <li className="flex gap-2">
              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-700" />
              <span><b>100% of true rings detected</b> (80/80 at ≥1 and ≥50% member overlap in backfill mode) with <b>95.2% pure rings</b> and only <b>0.17%</b> clean rows in any ring.</span>
            </li>
            <li className="flex gap-2">
              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-700" />
              <span><b>Crowd &amp; shared-phone stress resilience:</b> V3 stays under 2% FPR on <i>V2+outliers 301/302</i> (<b>0.83% / 0.71% PASS</b>, 0/150 cafe phones flagged) where V2 failed badly (<b>7.61% / 6.83% FAIL</b>, 149/150 cafe phones).</span>
            </li>
            <li className="flex gap-2">
              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-700" />
              <span><b>Bulletproof input repair:</b> <b>25/25</b> malformed-input suite cases passed with 0 crashes (V2 crashed on 19 of these cases).</span>
            </li>
            <li className="flex gap-2">
              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-700" />
              <span><b>Hard negatives largely spared:</b> 0/189 repeat borrowers, 0/60 recycled SIMs (&gt;90 days), 0/80 commuters, 1/80 family phones, and <b>0/11 ER-merged twin pairs</b> flagged.</span>
            </li>
          </ul>
        </div>

        <div className="dossier-card rounded-2xl p-4 sm:p-5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <div className="flex h-8 w-8 items-center justify-center rounded-full border border-red-600/30 bg-red-100 text-red-800">
                <ShieldAlert className="h-4.5 w-4.5" />
              </div>
              <div>
                <h3 className="text-[14px] font-bold text-stone-900">What We Miss &amp; Honest Blind Spots</h3>
                <p className="text-[11px] text-stone-600">Known trade-offs disclosed in v3_report.txt</p>
              </div>
            </div>
            <span className="rounded border border-amber-700/30 bg-amber-100 px-2 py-0.5 font-mono-tech text-[10px] font-bold text-amber-900">
              TRANSPARENT
            </span>
          </div>
          <ul className="stitched-divider mt-3 space-y-2 pt-3 text-[12px] leading-relaxed text-stone-800">
            <li className="flex gap-2">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-red-700" />
              <span><b>Unseen Device Farms (F02 LOFO):</b> Recall drops to <b>5.7%</b> (vs V2 70.5%) when F02 is left out of training, because honest shared-phone examples teach that sharing a device can be benign. Caught 25/25 when trained on.</span>
            </li>
            <li className="flex gap-2">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-700" />
              <span><b>Seed-42 vs. V2 trade-off:</b> Choosing <code className="font-mono-tech">HONEST_SHARED_PHONE_SCALE=0.5</code> traded Seed-42 F06 recall (<b>15/25</b> vs V2 18/25) and overall recall (94.31% vs 96.21%) to gain lower FPR and F13 LOFO (0.114 → 0.867).</span>
            </li>
            <li className="flex gap-2">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-700" />
              <span><b>Zero-hardware &amp; busy-branch overlap:</b> 14/153 busy daytime branch rows trigger false positives (indistinguishable from agent straw-borrower bursts without external data).</span>
            </li>
            <li className="flex gap-2">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-700" />
              <span><b>Pre-disbursal (causal-only) limit:</b> First applicants in a ring score <b>0/80</b> without lookahead diffusion (vs 65/80 with batch diffusion). Diffusion is retrospective, not real-time disbursal.</span>
            </li>
            <li className="flex gap-2">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-700" />
              <span><b>ER V4 twin-name merges:</b> <b>11/26</b> same-DOB twins merge under Tier B (Anil/Anila 5/5, Ankit/Ankita 2/2, Karan/Kiran 2/2, Rajesh/Ramesh 2/2). Stress sets also reuse the training augmentation recipe.</span>
            </li>
          </ul>
        </div>
      </div>

      {/* Backlit OLED Charts Row 1: ROC + PR + Score Separation */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="oled-screen rounded-2xl p-4">
          <div className="oled-glass-sheen absolute inset-0" />
          <div className="relative flex items-center justify-between">
            <span className="oled-label">ROC Curve (Seed-42)</span>
            <span className="font-mono-tech text-[10px] text-emerald-300">
              Diff {evaluation.seed42_modes.diffused_backfill.roc_auc.toFixed(4)}
            </span>
          </div>
          <div className="relative mt-2 h-[220px]">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="fpr" type="number" domain={[0, 1]} stroke="#94a3b8" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                <YAxis dataKey="tpr" type="number" domain={[0, 1]} stroke="#94a3b8" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                <Tooltip contentStyle={{ background: "#0d1219", border: "1px solid rgba(255,255,255,0.15)", borderRadius: 8, fontSize: 11 }} />
                <Legend wrapperStyle={{ fontSize: 10.5 }} />
                <Line data={evaluation.roc_curves.diffused} type="monotone" dataKey="tpr" name="Diffused" stroke="#10b981" strokeWidth={2.2} dot={false} />
                <Line data={evaluation.roc_curves.causal} type="monotone" dataKey="tpr" name="Causal-only" stroke="#38bdf8" strokeWidth={2} strokeDasharray="5 3" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="oled-screen rounded-2xl p-4">
          <div className="oled-glass-sheen absolute inset-0" />
          <div className="relative flex items-center justify-between">
            <span className="oled-label">Precision-Recall Curve</span>
            <span className="font-mono-tech text-[10px] text-amber-300">
              AP {evaluation.seed42_modes.diffused_backfill.pr_auc.toFixed(4)}
            </span>
          </div>
          <div className="relative mt-2 h-[220px]">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="recall" type="number" domain={[0, 1]} stroke="#94a3b8" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                <YAxis dataKey="precision" type="number" domain={[0, 1]} stroke="#94a3b8" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                <Tooltip contentStyle={{ background: "#0d1219", border: "1px solid rgba(255,255,255,0.15)", borderRadius: 8, fontSize: 11 }} />
                <Legend wrapperStyle={{ fontSize: 10.5 }} />
                <Line data={evaluation.pr_curves.diffused} type="monotone" dataKey="precision" name="Diffused" stroke="#f59e0b" strokeWidth={2.2} dot={false} />
                <Line data={evaluation.pr_curves.causal} type="monotone" dataKey="precision" name="Causal-only" stroke="#38bdf8" strokeWidth={2} strokeDasharray="5 3" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="oled-screen rounded-2xl p-4">
          <div className="oled-glass-sheen absolute inset-0" />
          <div className="relative flex items-center justify-between">
            <span className="oled-label">Fraud vs. Clean Separation</span>
            <span className="font-mono-tech text-[10px] text-slate-400">% of class</span>
          </div>
          <div className="relative mt-2 h-[220px]">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={evaluation.score_separation} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="bin" stroke="#94a3b8" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                <YAxis stroke="#94a3b8" tick={{ fill: "#94a3b8", fontSize: 10 }} unit="%" />
                <Tooltip contentStyle={{ background: "#0d1219", border: "1px solid rgba(255,255,255,0.15)", borderRadius: 8, fontSize: 11 }} />
                <Legend wrapperStyle={{ fontSize: 10.5 }} />
                <Area type="monotone" dataKey="clean_pct" name="Clean" stroke="#10b981" fill="#10b981" fillOpacity={0.22} />
                <Area type="monotone" dataKey="fraud_pct" name="Fraud" stroke="#ef4444" fill="#ef4444" fillOpacity={0.28} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Charts Row 2: LOFO Recall + Top Feature Importances */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="oled-screen min-w-0 rounded-2xl p-4 lg:col-span-7">
          <div className="oled-glass-sheen absolute inset-0" />
          <div className="relative flex flex-wrap items-center justify-between gap-2">
            <div>
              <span className="oled-label">Leave-One-Family-Out (LOFO) Recall</span>
              <p className="mt-0.5 text-[10.5px] text-slate-400">
                Why V3 ships <code className="font-mono-tech text-amber-300">scale = 0.5</code>: F13 rose 11.4% → 86.7%; mean F01–F15 rose 0.772 → 0.821.
              </p>
            </div>
          </div>
          <div className="relative mt-3 h-[268px] w-full min-w-0">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={lofoChart}
                margin={{ top: 8, right: 12, left: -14, bottom: 2 }}
                barGap={2}
                barCategoryGap="20%"
              >
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" vertical={false} />
                <XAxis
                  dataKey="code"
                  interval={0}
                  padding={{ left: 4, right: 4 }}
                  stroke="#94a3b8"
                  tick={{ fill: "#cbd5e1", fontSize: 9.5 }}
                />
                <YAxis stroke="#94a3b8" tick={{ fill: "#94a3b8", fontSize: 10 }} domain={[0, 100]} unit="%" />
                <Tooltip
                  contentStyle={{ background: "#0d1219", border: "1px solid rgba(255,255,255,0.16)", borderRadius: 8, fontSize: 11 }}
                  labelFormatter={(_, payload) => payload?.[0]?.payload?.name ?? ""}
                  formatter={(v: number, name: string) => [`${v}%`, name]}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="v3" name="V3 (shipped, scale 0.5)" fill="#10b981" radius={[3, 3, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="scale1" name="Scale 1.0 (baseline)" fill="#64748b" radius={[3, 3, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="oled-screen min-w-0 rounded-2xl p-4 lg:col-span-5">
          <div className="oled-glass-sheen absolute inset-0" />
          <div className="relative flex items-center justify-between">
            <span className="oled-label">Top Pass-2 Signals (Gain %)</span>
            <span className="font-mono-tech text-[10px] text-slate-400">LightGBM 4.7.0</span>
          </div>
          <div className="relative mt-3 h-[268px] w-full min-w-0">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={evaluation.feature_importance_top15.slice(0, 10).map((f) => ({
                  ...f,
                  shortLabel: SHORT_SIGNAL_LABELS[f.raw] ?? f.label,
                }))}
                layout="vertical"
                margin={{ top: 4, right: 16, left: 4, bottom: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" horizontal={false} />
                <XAxis type="number" stroke="#94a3b8" tick={{ fill: "#94a3b8", fontSize: 10 }} unit="%" />
                <YAxis
                  type="category"
                  dataKey="shortLabel"
                  width={154}
                  interval={0}
                  stroke="#94a3b8"
                  tick={{ fill: "#e2e8f0", fontSize: 10 }}
                />
                <Tooltip
                  contentStyle={{ background: "#0d1219", border: "1px solid rgba(255,255,255,0.16)", borderRadius: 8, fontSize: 11 }}
                  labelFormatter={(_, payload) => payload?.[0]?.payload?.label ?? ""}
                  formatter={(v: number) => [`${v}%`, "Gain share"]}
                />
                <Bar dataKey="gain_pct" radius={[0, 4, 4, 0]} isAnimationActive={false}>
                  {evaluation.feature_importance_top15.slice(0, 10).map((f) => (
                    <Cell
                      key={f.raw}
                      fill={
                        f.group === "Propagation"
                          ? "#a78bfa"
                          : f.group === "Empirical-Bayes"
                          ? "#f59e0b"
                          : f.group === "Graph & Component"
                          ? "#10b981"
                          : "#38bdf8"
                      }
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Hard Negatives & Confusion Matrix */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="chassis-module rounded-2xl p-4 lg:col-span-7">
          <div className="etched-label mb-2.5">Hard-Negative False Positives (Clean Borrowers)</div>
          <div className="space-y-2">
            {evaluation.hard_negatives.map((hn) => {
              const fp = evalMode === "causal_backfill" ? hn.fp_causal : hn.fp_diffused;
              const rate = evalMode === "causal_backfill" ? hn.fp_rate_causal_pct : hn.fp_rate_diffused_pct;
              return (
                <div key={hn.id} className="rounded-xl border border-stone-300 bg-[#faf7f0] px-3 py-2">
                  <div className="flex items-center justify-between text-[12px]">
                    <span className="font-semibold text-stone-900">{hn.label}</span>
                    <span className={`font-mono-tech font-bold ${fp === 0 ? "text-emerald-700" : rate > 5 ? "text-amber-700" : "text-stone-800"}`}>
                      {fp} / {hn.total} ({rate.toFixed(1)}%)
                    </span>
                  </div>
                  <div className="mt-1.5 h-2 overflow-hidden rounded-full bg-stone-200 shadow-inner">
                    <div
                      className={`h-full rounded-full ${fp === 0 ? "bg-emerald-500" : rate > 5 ? "bg-amber-500" : "bg-sky-500"}`}
                      style={{ width: `${Math.max(fp === 0 ? 0 : 2, Math.min(100, rate))}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="chassis-module rounded-2xl p-4 lg:col-span-5">
          <div className="etched-label mb-2.5">Seed-42 Confusion Matrix & Ring Stats</div>
          <div className="grid grid-cols-2 gap-2 text-center">
            <div className="rounded-xl border border-emerald-400/50 bg-emerald-50 p-3">
              <div className="text-[10px] font-bold uppercase tracking-wider text-emerald-800">True Positive</div>
              <div className="font-mono-tech mt-0.5 text-2xl font-bold text-emerald-900">{m.tp}</div>
              <div className="text-[10.5px] text-emerald-700">Fraud caught</div>
            </div>
            <div className="rounded-xl border border-amber-400/50 bg-amber-50 p-3">
              <div className="text-[10px] font-bold uppercase tracking-wider text-amber-800">False Positive</div>
              <div className="font-mono-tech mt-0.5 text-2xl font-bold text-amber-900">{m.fp}</div>
              <div className="text-[10.5px] text-amber-700">Clean flagged</div>
            </div>
            <div className="rounded-xl border border-red-400/50 bg-red-50 p-3">
              <div className="text-[10px] font-bold uppercase tracking-wider text-red-800">False Negative</div>
              <div className="font-mono-tech mt-0.5 text-2xl font-bold text-red-900">{m.fn}</div>
              <div className="text-[10.5px] text-red-700">Fraud missed</div>
            </div>
            <div className="rounded-xl border border-stone-300 bg-[#faf7f0] p-3">
              <div className="text-[10px] font-bold uppercase tracking-wider text-stone-600">True Negative</div>
              <div className="font-mono-tech mt-0.5 text-2xl font-bold text-slate-900">{m.tn}</div>
              <div className="text-[10.5px] text-stone-600">Clean cleared</div>
            </div>
          </div>
          <div className="mt-3 space-y-1 rounded-xl border border-stone-300 bg-[#faf7f0] p-2.5 text-[11.5px] text-stone-800">
            <div className="flex justify-between">
              <span>First applicants caught</span>
              <b className="font-mono-tech">{m.first_caught} / {m.first_total}</b>
            </div>
            <div className="flex justify-between">
              <span>Later applicants caught</span>
              <b className="font-mono-tech">{m.later_caught} / {m.later_total}</b>
            </div>
            <div className="flex justify-between">
              <span>True vs. predicted rings</span>
              <b className="font-mono-tech">{m.n_true_rings} vs. {m.n_pred_rings}</b>
            </div>
            <div className="flex justify-between">
              <span>Pure predicted rings</span>
              <b className="font-mono-tech">{m.pure_rings_pct.toFixed(1)}%</b>
            </div>
            <div className="flex justify-between">
              <span>Clean rows given a ring ID</span>
              <b className="font-mono-tech">{m.clean_in_ring_pct.toFixed(2)}%</b>
            </div>
            <div className="flex justify-between">
              <span>Backstop-added rows (Seed-42)</span>
              <b className="font-mono-tech">{evaluation.backstop_rows_seed42} (all real F06 fraud)</b>
            </div>
          </div>
        </div>
      </div>

      {/* V2 vs V3 Side-by-Side + Unseen & Stress Sets */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="chassis-module rounded-2xl p-4 lg:col-span-5">
          <div className="mb-2.5 flex items-center gap-1.5">
            <GitCompare className="h-4 w-4 text-slate-700" />
            <span className="etched-label">V2 vs. V3 Side-by-Side (v3_report.txt)</span>
          </div>
          <div className="console-scroll max-h-[380px] overflow-auto rounded-xl border border-stone-300 bg-[#faf7f0]">
            <table className="w-full border-collapse text-left text-[11px]">
              <thead className="sticky top-0 bg-stone-200 text-[9.5px] uppercase tracking-wider text-stone-700">
                <tr>
                  <th className="px-2.5 py-2">Metric</th>
                  <th className="px-2.5 py-2">V2</th>
                  <th className="px-2.5 py-2">V3</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-stone-200">
                {evaluation.report.side_by_side.map((row) => (
                  <tr key={row.metric} className="hover:bg-stone-100">
                    <td className="px-2.5 py-1.5 font-medium text-stone-800">{row.metric}</td>
                    <td className={`font-mono-tech px-2.5 py-1.5 ${row.v2.includes("FAIL") ? "font-bold text-red-700" : "text-stone-600"}`}>
                      {row.v2}
                    </td>
                    <td className={`font-mono-tech px-2.5 py-1.5 font-semibold ${row.v3.includes("PASS") ? "text-emerald-700" : "text-slate-900"}`}>
                      {row.v3}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="chassis-module rounded-2xl p-4 lg:col-span-7">
          <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
            <span className="etched-label">Unseen &amp; Outlier Stress Benchmarks</span>
            <button
              type="button"
              data-active={showStressOnly}
              onClick={() => setShowStressOnly((s) => !s)}
              className="tactile-btn rounded-lg px-2.5 py-1 text-[10.5px]"
            >
              <LedDot color={showStressOnly ? "amber" : "off"} size="xs" />
              {showStressOnly ? "Showing Stress Only" : "Filter Stress Sets"}
            </button>
          </div>
          <div className="console-scroll max-h-[300px] overflow-auto rounded-xl border border-stone-300 bg-[#faf7f0]">
            <table className="w-full border-collapse text-left text-[11px]">
              <thead className="sticky top-0 bg-stone-200 text-[9.5px] uppercase tracking-wider text-stone-700">
                <tr>
                  <th className="px-2.5 py-2">Ver</th>
                  <th className="px-2.5 py-2">Dataset</th>
                  <th className="px-2.5 py-2 text-right">PS</th>
                  <th className="px-2.5 py-2 text-right">Honest Flagged</th>
                  <th className="px-2.5 py-2 text-right">Recall</th>
                  <th className="px-2.5 py-2 text-right">Ring F1</th>
                  <th className="px-2.5 py-2">Gate</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-stone-200">
                {unseenRows.map((row, idx) => (
                  <tr key={`${row.version}-${row.dataset}-${idx}`} className={row.status === "FAIL" ? "bg-red-50/80" : "hover:bg-stone-100"}>
                    <td className="font-mono-tech px-2.5 py-1.5 font-bold">{row.version}</td>
                    <td className="px-2.5 py-1.5 font-medium text-stone-800">{row.dataset}</td>
                    <td className="font-mono-tech px-2.5 py-1.5 text-right">{row.ps.toFixed(1)}</td>
                    <td className={`font-mono-tech px-2.5 py-1.5 text-right font-semibold ${row.status === "FAIL" ? "text-red-700" : "text-emerald-800"}`}>
                      {row.honest_pct.toFixed(2)}%
                    </td>
                    <td className="font-mono-tech px-2.5 py-1.5 text-right">{(row.recall * 100).toFixed(1)}%</td>
                    <td className="font-mono-tech px-2.5 py-1.5 text-right">{row.ring_f1.toFixed(4)}</td>
                    <td className="px-2.5 py-1.5">
                      <span
                        className={`rounded px-1.5 py-0.5 font-mono-tech text-[9.5px] font-bold ${
                          row.status === "PASS"
                            ? "bg-emerald-100 text-emerald-800 border border-emerald-300"
                            : "bg-red-100 text-red-800 border border-red-300"
                        }`}
                      >
                        {row.status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {stressV3_301?.honest_breakdown && stressV2_301?.honest_breakdown ? (
            <div className="mt-2.5 grid grid-cols-2 gap-2 sm:grid-cols-4">
              {Object.keys(stressV3_301.honest_breakdown).map((k) => {
                const v3 = stressV3_301.honest_breakdown![k];
                const v2 = stressV2_301.honest_breakdown![k];
                return (
                  <div key={k} className="rounded-lg border border-stone-300 bg-white/75 px-2.5 py-1.5 text-[10.5px]">
                    <div className="font-semibold text-stone-700">{HARD_NEG_DISPLAY[k] ?? k}</div>
                    <div className="font-mono-tech mt-0.5">
                      <span className="font-bold text-emerald-800">V3 {v3.flagged}/{v3.total}</span>
                      <span className="ml-1.5 text-red-700">vs V2 {v2.flagged}/{v2.total}</span>
                    </div>
                  </div>
                );
              })}
            </div>
          ) : null}
        </div>
      </div>

      {/* Per-Family Breakdown + ER V4 Summary & Malformed Suite */}
      <div className="chassis-module rounded-2xl p-4">
        <div className="etched-label mb-2.5">Per-Family Detection Breakdown (Seed-42 + LOFO)</div>
        <div className="console-scroll max-h-[340px] overflow-auto rounded-xl border border-stone-300 bg-[#faf7f0]">
          <table className="w-full border-collapse text-left text-[11.5px]">
            <thead className="sticky top-0 bg-stone-200 text-[10px] uppercase tracking-wider text-stone-700">
              <tr>
                <th className="px-3 py-2">Code</th>
                <th className="px-3 py-2">Attack Family</th>
                <th className="px-3 py-2 text-right">Diffused Caught</th>
                <th className="px-3 py-2 text-right">Causal Caught</th>
                <th className="px-3 py-2 text-right">Rings Hit</th>
                <th className="px-3 py-2 text-right">LOFO (V3)</th>
                <th className="px-3 py-2 text-right">LOFO (Scale 1.0)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-stone-200">
              {evaluation.families.map((f) => (
                <tr key={f.family_id} className={f.code === "F02" || f.code === "F06" ? "bg-amber-50/70" : "hover:bg-stone-100"}>
                  <td className="font-mono-tech px-3 py-1.5 font-bold text-slate-900">{f.code}</td>
                  <td className="px-3 py-1.5">
                    <div className="font-semibold text-stone-900">{f.name}</div>
                    <div className="text-[10.5px] text-stone-600">{f.description}</div>
                  </td>
                  <td className="font-mono-tech px-3 py-1.5 text-right font-semibold">
                    {f.caught_diffused !== null ? `${f.caught_diffused}/${f.rows}` : "Aug only"}
                  </td>
                  <td className="font-mono-tech px-3 py-1.5 text-right text-stone-600">
                    {f.caught_causal !== null ? `${f.caught_causal}/${f.rows}` : "—"}
                  </td>
                  <td className="font-mono-tech px-3 py-1.5 text-right text-emerald-800 font-semibold">
                    {f.rings_hit !== null ? `${f.rings_hit}/${f.rings_total}` : "—"}
                  </td>
                  <td className={`font-mono-tech px-3 py-1.5 text-right font-bold ${(f.lofo_v3 ?? 1) < 0.4 ? "text-red-700" : "text-slate-900"}`}>
                    {f.lofo_v3 !== null ? `${(f.lofo_v3 * 100).toFixed(1)}%` : "—"}
                  </td>
                  <td className="font-mono-tech px-3 py-1.5 text-right text-stone-600">
                    {f.lofo_scale1 !== null ? `${(f.lofo_scale1 * 100).toFixed(1)}%` : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* ER V4 & 25/25 Malformed Input Verification */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="dossier-card rounded-2xl p-4 lg:col-span-5">
          <div className="text-[11px] font-bold uppercase tracking-wider text-stone-600">
            Frozen Entity Resolution (ER V4)
          </div>
          <div className="mt-2.5 grid grid-cols-2 gap-2 text-[11.5px]">
            <div className="rounded-lg border border-stone-300 bg-white/70 p-2">
              <div className="text-[10px] text-stone-500">Pairwise F1</div>
              <div className="font-mono-tech text-base font-bold text-stone-900">{er.pairwise_f1.toFixed(4)}</div>
              <div className="text-[10px] text-stone-600">P {er.pairwise_precision.toFixed(3)} · R {er.pairwise_recall.toFixed(3)}</div>
            </div>
            <div className="rounded-lg border border-stone-300 bg-white/70 p-2">
              <div className="text-[10px] text-stone-500">90-Day SIM Split</div>
              <div className="font-mono-tech text-base font-bold text-emerald-800">{er.sim_split_tp}/30</div>
              <div className="text-[10px] text-stone-600">P 1.000 · R 1.000</div>
            </div>
            <div className="rounded-lg border border-stone-300 bg-white/70 p-2">
              <div className="text-[10px] text-stone-500">Tier A / Tier B</div>
              <div className="font-mono-tech text-[12px] font-bold text-stone-900">100% / {(er.tier_b_recall * 100).toFixed(1)}%</div>
              <div className="text-[10px] text-stone-600">Exact vs. typo/disguise</div>
            </div>
            <div className="rounded-lg border border-stone-300 bg-white/70 p-2">
              <div className="text-[10px] text-stone-500">Merged Twins Flagged</div>
              <div className="font-mono-tech text-base font-bold text-emerald-800">{er.er_merged_twins_flagged}</div>
              <div className="text-[10px] text-stone-600">{er.twin_false_merge} merged</div>
            </div>
          </div>
          <div className="mt-2.5 flex flex-wrap gap-1.5">
            {er.twins_breakdown.map((tw) => (
              <span
                key={tw.pair}
                className={`font-mono-tech rounded border px-1.5 py-0.5 text-[10px] ${
                  tw.merged > 0
                    ? "border-amber-300 bg-amber-100 text-amber-900"
                    : "border-emerald-300 bg-emerald-50 text-emerald-800"
                }`}
              >
                {tw.pair} {tw.merged}/{tw.total}
              </span>
            ))}
          </div>
        </div>

        <div className="chassis-module rounded-2xl p-4 lg:col-span-7">
          <div className="mb-2 flex items-center justify-between">
            <span className="etched-label">Malformed Input Resilience Suite (25/25 Passed · 0 Crashes)</span>
            <span className="font-mono-tech rounded border border-emerald-400/60 bg-emerald-100 px-2 py-0.5 text-[10px] font-bold text-emerald-900">
              V3: 0 crashes · V2: 19 crashes
            </span>
          </div>
          <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2 lg:grid-cols-3">
            {evaluation.report.malformed_cases.map((c) => (
              <div
                key={c.id}
                className="flex items-center gap-1.5 rounded-lg border border-stone-300 bg-[#faf7f0] px-2 py-1 text-[10.5px] text-stone-800"
              >
                {c.status === "PASS" ? (
                  <CheckCircle2 className="h-3 w-3 shrink-0 text-emerald-600" />
                ) : (
                  <XCircle className="h-3 w-3 shrink-0 text-red-600" />
                )}
                <span className="truncate">
                  <span className="font-mono-tech text-stone-500">{c.id}.</span> {c.case}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
