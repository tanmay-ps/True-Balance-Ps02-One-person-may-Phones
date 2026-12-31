"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  Calendar,
  Cpu,
  Database,
  Radar,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";
import {
  DatasetIndexItem,
  DatasetPayload,
  EvaluationData,
  InferenceMode,
  ManifestData,
  SchemaData,
} from "@/lib/types";
import { formatINR, formatNumber } from "@/lib/format";
import { CornerScrew, LedDot } from "@/components/HardwarePrimitives";
import { RingViewTab } from "@/components/RingViewTab";
import { LiveScorerTab } from "@/components/LiveScorerTab";
import { EvaluationTab } from "@/components/EvaluationTab";
import { SystemOverviewTab } from "@/components/SystemOverviewTab";

type TabId = "ring-view" | "live-scorer" | "evaluation" | "overview";

const TABS: {
  id: TabId;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}[] = [
  { id: "ring-view", label: "Analyst Ring View", icon: Radar },
  { id: "live-scorer", label: "Live Scorer", icon: Activity },
  { id: "evaluation", label: "Evaluation Report", icon: BarChart3 },
  { id: "overview", label: "System Overview", icon: Cpu },
];

function fmtDateShort(iso?: string): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleDateString("en-IN", { day: "numeric", month: "short", year: "numeric" });
}

export default function SentinelConsolePage() {
  const [activeTab, setActiveTab] = useState<TabId>("ring-view");
  const [manifest, setManifest] = useState<ManifestData | null>(null);
  const [evaluation, setEvaluation] = useState<EvaluationData | null>(null);
  const [schema, setSchema] = useState<SchemaData | null>(null);
  const [datasetCache, setDatasetCache] = useState<Record<string, DatasetPayload>>({});
  const [uploadedItems, setUploadedItems] = useState<DatasetIndexItem[]>([]);
  const [activeDatasetId, setActiveDatasetId] = useState<string>("seed42");
  const [mode, setMode] = useState<InferenceMode>("diffused_backfill");
  const [loadingDataset, setLoadingDataset] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    async function boot() {
      try {
        const [mRes, dRes, eRes, sRes] = await Promise.all([
          fetch("/data/manifest.json"),
          fetch("/data/datasets/seed42.json"),
          fetch("/data/evaluation.json"),
          fetch("/data/schema.json"),
        ]);
        if (!mRes.ok || !dRes.ok || !eRes.ok || !sRes.ok) {
          throw new Error("Could not load exported ps02_v3 JSON files from /data/.");
        }
        const [mData, dData, eData, sData] = await Promise.all([
          mRes.json() as Promise<ManifestData>,
          dRes.json() as Promise<DatasetPayload>,
          eRes.json() as Promise<EvaluationData>,
          sRes.json() as Promise<SchemaData>,
        ]);
        if (cancelled) return;
        setManifest(mData);
        setEvaluation(eData);
        setSchema(sData);
        setDatasetCache({ [dData.id]: dData });
        setActiveDatasetId(dData.id);
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to initialize console.");
        }
      }
    }
    void boot();
    return () => {
      cancelled = true;
    };
  }, []);

  const handleSelectDataset = useCallback(
    async (id: string) => {
      if (datasetCache[id]) {
        setActiveDatasetId(id);
        return;
      }
      const meta = manifest?.datasets.find((d) => d.id === id);
      if (!meta) return;
      setLoadingDataset(true);
      try {
        const res = await fetch(meta.url);
        if (!res.ok) throw new Error(`Failed to fetch dataset ${id}`);
        const payload = (await res.json()) as DatasetPayload;
        setDatasetCache((prev) => ({ ...prev, [id]: payload }));
        setActiveDatasetId(id);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Dataset load error.");
      } finally {
        setLoadingDataset(false);
      }
    },
    [datasetCache, manifest]
  );

  const handleCustomScoredDataset = useCallback((payload: DatasetPayload) => {
    setDatasetCache((prev) => ({ ...prev, [payload.id]: payload }));
    const item: DatasetIndexItem = {
      id: payload.id,
      label: payload.label,
      short_label: payload.short_label,
      description: payload.description,
      source_kind: "Live Upload",
      source_path: payload.source_path,
      date_start: payload.date_start,
      date_end: payload.date_end,
      has_ground_truth: Boolean(payload.evaluation),
      is_live: true,
      rows_count: payload.rows_count,
      rings_default: payload.modes.diffused_backfill.summary.rings_flagged,
      flagged_default: payload.modes.diffused_backfill.summary.high_risk_applications,
      exposure_blocked: payload.modes.diffused_backfill.summary.exposure_blocked,
      total_warm_ms: payload.total_warm_ms,
      url: "",
      scores_csv_url: null,
      scores_causal_csv_url: null,
    };
    setUploadedItems((prev) => [item, ...prev.filter((d) => d.id !== payload.id)]);
    setActiveDatasetId(payload.id);
  }, []);

  const handleInspectInRingView = useCallback((datasetId: string) => {
    setActiveDatasetId(datasetId);
    setActiveTab("ring-view");
  }, []);

  const allDatasetItems: DatasetIndexItem[] = [
    ...uploadedItems,
    ...(manifest?.datasets ?? []),
  ];

  const activeDataset = datasetCache[activeDatasetId] ?? null;

  if (error) {
    return (
      <main className="mx-auto flex min-h-screen max-w-2xl items-center justify-center p-8">
        <div className="chassis-deck w-full rounded-2xl p-8 text-center">
          <div className="mx-auto mb-3 flex justify-center">
            <LedDot color="crimson" size="md" pulse />
          </div>
          <h1 className="text-lg font-bold text-slate-900">Console Data Missing</h1>
          <p className="mt-2 text-sm text-stone-700">{error}</p>
        </div>
      </main>
    );
  }

  if (!manifest || !activeDataset || !evaluation || !schema) {
    return (
      <main className="mx-auto flex min-h-screen max-w-xl items-center justify-center p-8">
        <div className="oled-screen w-full rounded-2xl p-10 text-center">
          <div className="oled-glass-sheen absolute inset-0" />
          <div className="relative flex flex-col items-center gap-3">
            <RefreshCw className="h-6 w-6 animate-spin text-amber-400" />
            <div className="font-mono-tech text-sm font-semibold text-slate-200">
              LOADING PS-02 V3 SENTINEL CONSOLE…
            </div>
          </div>
        </div>
      </main>
    );
  }

  const activeSummary = activeDataset.modes[mode].summary;
  const activeTau = activeDataset.modes[mode].tau;
  const hasGroundTruth = activeDataset.is_live_upload
    ? Boolean(activeDataset.evaluation)
    : Boolean(activeDataset.has_ground_truth);

  return (
    <div className="mx-auto min-h-screen max-w-[1520px] px-4 py-5 sm:px-6 sm:py-6">
      {/* Clean Single-Row Nameplate Header */}
      <header className="mb-4 flex flex-col gap-3 px-1 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-center gap-3.5">
          <div
            className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl border border-stone-900/60"
            style={{
              background: "linear-gradient(160deg, #2a3342 0%, #141922 65%, #0b0e13 100%)",
              boxShadow: "inset 0 1px 0 rgba(255,255,255,0.2), 0 4px 10px rgba(0,0,0,0.22)",
            }}
          >
            <Radar className="h-5 w-5 text-amber-400" />
          </div>
          <div>
            <h1 className="text-[1.3rem] font-bold tracking-tight text-stone-900">
              PS-02 V3 <span className="font-normal text-stone-600">Fraud Ring Console</span>
            </h1>
            <p className="text-[12.5px] text-stone-700">
              Pre-disbursal loan fraud and coordinated ring detection workstation
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 text-[11.5px]">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-800/30 bg-[#10241d] px-3 py-1 font-medium text-emerald-300 shadow-inner">
            <ShieldCheck className="h-3.5 w-3.5" />
            RBI 2025 · 11 fields only
          </span>
          <span className="inline-flex items-center gap-1.5 rounded-full border border-stone-400/70 bg-stone-200/80 px-3 py-1 font-mono-tech font-semibold text-stone-800">
            <LedDot color="emerald" size="xs" pulse />
            LightGBM {manifest.lightgbm_version} · τ={activeTau.toFixed(3)}
          </span>
        </div>
      </header>

      {/* Physical Folder Tabs */}
      <nav aria-label="Console views" className="relative z-10 flex flex-wrap items-end gap-1.5 px-3">
        {TABS.map((tab) => {
          const Icon = tab.icon;
          const active = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              data-active={active}
              onClick={() => setActiveTab(tab.id)}
              className="folder-tab"
            >
              <LedDot color={active ? "amber" : "off"} size="xs" />
              <Icon className="h-3.5 w-3.5" />
              <span>{tab.label}</span>
            </button>
          );
        })}
      </nav>

      {/* Main Anodized Aluminum Deck */}
      <main className="chassis-deck space-y-6 rounded-2xl rounded-tl-md p-5 sm:p-7">
        <CornerScrew className="absolute top-3 right-3" />
        <CornerScrew className="absolute bottom-3 left-3" />
        <CornerScrew className="absolute right-3 bottom-3" />

        {/* Crystal-Clear Active Dataset Context Banner (visible across every tab) */}
        <section
          aria-label="Active dataset context"
          className="chassis-module rounded-2xl px-5 py-4"
        >
          <div className="flex flex-col gap-4 xl:flex-row xl:items-center xl:justify-between">
            <div className="min-w-0 space-y-1.5">
              <div className="flex flex-wrap items-center gap-2">
                <Database className="h-4 w-4 shrink-0 text-stone-600" />
                <span className="text-[11px] font-bold uppercase tracking-wider text-stone-500">
                  Active Dataset
                </span>
                <span
                  className={`rounded-full border px-2 py-0.5 text-[10.5px] font-semibold ${
                    activeDataset.is_live_upload
                      ? "border-sky-600/35 bg-sky-100 text-sky-900"
                      : "border-stone-400/70 bg-stone-200/80 text-stone-800"
                  }`}
                >
                  {activeDataset.is_live_upload ? "Live API Run" : "Pre-Scored Bundle"}
                </span>
                <span
                  className={`rounded-full border px-2 py-0.5 text-[10.5px] font-semibold ${
                    hasGroundTruth
                      ? "border-emerald-700/30 bg-emerald-100 text-emerald-900"
                      : "border-amber-700/30 bg-amber-100 text-amber-900"
                  }`}
                >
                  {hasGroundTruth
                    ? activeDataset.is_live_upload
                      ? "Ground Truth Attached"
                      : "Labels Available (Eval Tab)"
                    : "Blind Inference Mode"}
                </span>
              </div>
              <div className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5">
                <h2 className="text-[1.12rem] font-bold text-stone-900">
                  {activeDataset.label}
                </h2>
                <span className="font-mono-tech text-[11.5px] text-stone-600">
                  {activeDataset.source_path ?? activeDataset.source_kind}
                </span>
              </div>
            </div>

            {/* Unmistakable Dataset Switcher Pills with Row Counts */}
            <div className="flex flex-wrap items-center gap-1.5">
              {allDatasetItems.map((ds) => {
                const active = activeDataset.id === ds.id;
                return (
                  <button
                    key={ds.id}
                    type="button"
                    data-active={active}
                    disabled={loadingDataset}
                    onClick={() => handleSelectDataset(ds.id)}
                    className="tactile-btn rounded-xl px-3 py-1.5 text-[11.5px]"
                  >
                    <LedDot
                      color={active ? (ds.is_live ? "cyan" : "emerald") : "off"}
                      size="xs"
                    />
                    <span>{ds.short_label}</span>
                    <span className="font-mono-tech text-[10px] font-normal text-stone-500">
                      {formatNumber(ds.rows_count)}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Clean Single-Row Dataset Profile Summary */}
          <div className="mt-4 grid grid-cols-2 gap-x-6 gap-y-3 border-t border-stone-300/80 pt-3.5 sm:grid-cols-3 lg:grid-cols-5">
            <div>
              <div className="text-[10.5px] font-semibold uppercase tracking-wider text-stone-500">
                Applications
              </div>
              <div className="font-mono-tech mt-0.5 text-[1.15rem] font-bold text-stone-900">
                {formatNumber(activeSummary.total_applications)}
              </div>
            </div>
            <div>
              <div className="text-[10.5px] font-semibold uppercase tracking-wider text-stone-500">
                Date Range
              </div>
              <div className="mt-1 flex items-center gap-1.5 text-[12.5px] font-semibold text-stone-800">
                <Calendar className="h-3.5 w-3.5 text-stone-500" />
                <span>
                  {activeDataset.date_start && activeDataset.date_end
                    ? `${fmtDateShort(activeDataset.date_start)} → ${fmtDateShort(activeDataset.date_end)}`
                    : "See CSV"}
                </span>
              </div>
            </div>
            <div>
              <div className="text-[10.5px] font-semibold uppercase tracking-wider text-stone-500">
                Rings Flagged
              </div>
              <div className="font-mono-tech mt-0.5 text-[1.15rem] font-bold text-amber-800">
                {formatNumber(activeSummary.rings_flagged)}
                <span className="ml-1.5 text-[11px] font-normal text-stone-500">
                  avg {activeSummary.avg_ring_size} apps
                </span>
              </div>
            </div>
            <div>
              <div className="text-[10.5px] font-semibold uppercase tracking-wider text-stone-500">
                Flagged Apps (≥ τ)
              </div>
              <div className="font-mono-tech mt-0.5 text-[1.15rem] font-bold text-red-700">
                {formatNumber(activeSummary.high_risk_applications)}
                <span className="ml-1.5 text-[11px] font-normal text-stone-500">
                  {activeSummary.flagged_rate_pct.toFixed(2)}%
                </span>
              </div>
            </div>
            <div>
              <div className="text-[10.5px] font-semibold uppercase tracking-wider text-stone-500">
                Total ₹ Exposure
              </div>
              <div className="font-mono-tech mt-0.5 text-[1.15rem] font-bold text-emerald-800">
                {formatINR(activeSummary.exposure_blocked, true)}
              </div>
            </div>
          </div>
        </section>

        {activeTab === "ring-view" ? (
          <RingViewTab
            dataset={activeDataset}
            mode={mode}
            onSelectMode={setMode}
          />
        ) : null}

        {activeTab === "live-scorer" ? (
          <LiveScorerTab
            manifest={manifest}
            dataset={activeDataset}
            onCustomScoredDataset={handleCustomScoredDataset}
            onInspectInRingView={handleInspectInRingView}
            mode={mode}
          />
        ) : null}

        {activeTab === "evaluation" ? <EvaluationTab evaluation={evaluation} /> : null}

        {activeTab === "overview" ? (
          <SystemOverviewTab manifest={manifest} dataset={activeDataset} schema={schema} />
        ) : null}
      </main>

      <footer className="mt-4 flex flex-wrap items-center justify-between gap-2 px-2 text-[11px] text-stone-700">
        <span>
          Real <code className="font-mono-tech">ps02_v3</code> inference outputs (ER V4 → 55 causal features → 2-pass LightGBM + ECOD + IsolationForest).
        </span>
        <span className="font-mono-tech text-[10.5px] text-stone-600">
          Vercel Static Frontend + Optional FastAPI Live Scoring Backend
        </span>
      </footer>
    </div>
  );
}
