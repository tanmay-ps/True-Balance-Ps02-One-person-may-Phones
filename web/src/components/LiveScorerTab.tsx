"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Download,
  FileSpreadsheet,
  Gauge,
  Loader2,
  Play,
  Radar,
  RefreshCw,
  Server,
  ShieldCheck,
  Tag,
  Upload,
  X,
  XCircle,
} from "lucide-react";
import { DatasetPayload, InferenceMode, ManifestData } from "@/lib/types";
import { formatINR, formatNumber, formatTimestamp } from "@/lib/format";
import {
  CsvValidationReport,
  EXPECTED_INPUT_COLUMNS,
  LabelsValidationReport,
  MAX_UPLOAD_MB,
  validateApplicationCsv,
  validateLabelsCsv,
} from "@/lib/csvValidator";
import { LcdReadout, LedColor, LedDot, ToggleSwitch } from "./HardwarePrimitives";

interface LiveScorerTabProps {
  manifest: ManifestData;
  dataset: DatasetPayload;
  onCustomScoredDataset: (payload: DatasetPayload) => void;
  onInspectInRingView: (datasetId: string) => void;
  mode: InferenceMode;
}

type EngineState = "checking" | "online" | "waking" | "offline";

const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "").trim().replace(/\/$/, "");

const RUN_STAGES = [
  "Uploading CSV to FastAPI scoring engine…",
  "Validating schema & repairing malformed fields…",
  "Running causal Entity Resolution (ER V4)…",
  "Extracting 55 signals & scoring 2-pass LightGBM…",
  "Clustering fraud rings & generating graphs…",
];

export function LiveScorerTab({
  manifest,
  dataset,
  onCustomScoredDataset,
  onInspectInRingView,
  mode,
}: LiveScorerTabProps) {
  const appsInputRef = useRef<HTMLInputElement | null>(null);
  const labelsInputRef = useRef<HTMLInputElement | null>(null);

  const [engineState, setEngineState] = useState<EngineState>(API_URL ? "checking" : "offline");
  const [engineDetail, setEngineDetail] = useState<string>(
    API_URL
      ? "Checking FastAPI health endpoint…"
      : "NEXT_PUBLIC_API_URL not set — demo datasets remain fully usable"
  );

  const [appsDrag, setAppsDrag] = useState(false);
  const [labelsDrag, setLabelsDrag] = useState(false);
  const [appsFile, setAppsFile] = useState<File | null>(null);
  const [appsValidation, setAppsValidation] = useState<CsvValidationReport | null>(null);

  const [labelsFile, setLabelsFile] = useState<File | null>(null);
  const [labelsValidation, setLabelsValidation] = useState<LabelsValidationReport | null>(null);
  const [autoMatchGt, setAutoMatchGt] = useState(true);

  const [scoringLive, setScoringLive] = useState(false);
  const [stageIdx, setStageIdx] = useState(0);
  const [apiError, setApiError] = useState<string | null>(null);
  const [showPreviewTable, setShowPreviewTable] = useState(false);

  const checkHealth = useCallback(async () => {
    if (!API_URL) {
      setEngineState("offline");
      setEngineDetail("NEXT_PUBLIC_API_URL not set — running bundled datasets in Demo Mode");
      return;
    }
    setEngineState("checking");
    setEngineDetail(`Pinging ${API_URL}/api/health…`);
    const wakingTimer = window.setTimeout(() => {
      setEngineState("waking");
      setEngineDetail("Container is waking up (Render / HF Spaces cold start may take 20–45s)…");
    }, 1800);

    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 12000);
    try {
      const res = await fetch(`${API_URL}/api/health`, {
        method: "GET",
        signal: controller.signal,
        cache: "no-store",
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const info = (await res.json()) as {
        status?: string;
        version?: string;
        lightgbm_version?: string;
        max_upload_mb?: number;
      };
      if (info.status === "ok") {
        setEngineState("online");
        setEngineDetail(
          `ps02_${info.version ?? "v3"} ready · LightGBM ${info.lightgbm_version ?? "4.7.0"} · up to ${info.max_upload_mb ?? MAX_UPLOAD_MB} MB`
        );
      } else {
        throw new Error("Unexpected response");
      }
    } catch {
      setEngineState("offline");
      setEngineDetail(`API unreachable at ${API_URL} — client validation & demo datasets remain active`);
    } finally {
      window.clearTimeout(wakingTimer);
      window.clearTimeout(timeout);
    }
  }, []);

  useEffect(() => {
    void checkHealth();
  }, [checkHealth]);

  useEffect(() => {
    if (!scoringLive) {
      setStageIdx(0);
      return;
    }
    const timer = window.setInterval(() => {
      setStageIdx((prev) => (prev < RUN_STAGES.length - 1 ? prev + 1 : prev));
    }, 1100);
    return () => window.clearInterval(timer);
  }, [scoringLive]);

  const handleAppsFile = useCallback(
    async (file: File) => {
      setApiError(null);
      const text = await file.text();
      const report = validateApplicationCsv(file.name, file.size, text);
      setAppsFile(file);
      setAppsValidation(report);
      // Re-validate optional labels against the new applications IDs (subset check, NEVER equal row-count check!)
      if (labelsFile) {
        const lText = await labelsFile.text();
        setLabelsValidation(
          validateLabelsCsv(labelsFile.name, labelsFile.size, lText, report.applicationIds)
        );
      }
    },
    [labelsFile]
  );

  const handleLabelsFile = useCallback(
    async (file: File) => {
      setApiError(null);
      const text = await file.text();
      setLabelsFile(file);
      setLabelsValidation(
        validateLabelsCsv(file.name, file.size, text, appsValidation?.applicationIds ?? null)
      );
    },
    [appsValidation?.applicationIds]
  );

  const clearAppsFile = () => {
    setAppsFile(null);
    setAppsValidation(null);
    setApiError(null);
    if (appsInputRef.current) appsInputRef.current.value = "";
  };

  const clearLabelsFile = () => {
    setLabelsFile(null);
    setLabelsValidation(null);
    setApiError(null);
    if (labelsInputRef.current) labelsInputRef.current.value = "";
  };

  const handleRunDetector = async () => {
    if (!appsFile || !appsValidation?.isValid) return;
    if (!API_URL || engineState === "offline") {
      setApiError(
        API_URL
          ? `Cannot reach ${API_URL}. Click "Ping API" once your FastAPI server is running.`
          : "Set NEXT_PUBLIC_API_URL to your FastAPI backend URL to run live inference."
      );
      return;
    }
    if (labelsFile && labelsValidation && !labelsValidation.isValid) {
      setApiError("Fix the validation error in labels.csv — or clear it to run in Blind Inference Mode.");
      return;
    }

    setScoringLive(true);
    setApiError(null);
    try {
      const formData = new FormData();
      formData.append("applications", appsFile);
      formData.append("auto_match_labels", autoMatchGt ? "true" : "false");
      if (labelsFile) {
        formData.append("labels", labelsFile);
      }
      const res = await fetch(`${API_URL}/api/score`, {
        method: "POST",
        body: formData,
      });
      const body = await res.json().catch(() => ({ detail: res.statusText }));
      if (!res.ok) {
        throw new Error(body.detail || `Server returned HTTP ${res.status}`);
      }
      const payload = body as DatasetPayload;
      onCustomScoredDataset(payload);
      setEngineState("online");
    } catch (err) {
      setApiError(err instanceof Error ? err.message : "Failed to score uploaded CSV.");
    } finally {
      setScoringLive(false);
    }
  };

  const downloadCsv = (kind: "diffused" | "causal") => {
    const inline =
      kind === "causal" ? dataset.scores_causal_csv_inline : dataset.scores_csv_inline;
    const url = kind === "causal" ? dataset.scores_causal_csv_url : dataset.scores_csv_url;
    const outName =
      kind === "causal" ? `scores_${dataset.id}_causal.csv` : `scores_${dataset.id}.csv`;
    if (inline) {
      const blob = new Blob([inline], { type: "text/csv;charset=utf-8" });
      const blobUrl = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = blobUrl;
      a.download = outName;
      a.click();
      URL.revokeObjectURL(blobUrl);
      return;
    }
    if (url) {
      const a = document.createElement("a");
      a.href = url;
      a.download = outName;
      a.click();
    }
  };

  const modeData = dataset.modes[mode];
  const budgetPct = Math.min(100, (dataset.total_warm_ms / dataset.runtime_limit_ms) * 100);
  const referenceColdMs = 1130;
  const refColdPct = Math.min(100, (referenceColdMs / dataset.runtime_limit_ms) * 100);
  const tauBinMid = modeData.score_histogram.reduce(
    (best, b) =>
      Math.abs(b.mid - modeData.tau) < Math.abs(best.mid - modeData.tau) ? b : best,
    modeData.score_histogram[0]
  )?.mid;

  const engineLed: LedColor =
    engineState === "online"
      ? "emerald"
      : engineState === "waking" || engineState === "checking"
      ? "amber"
      : "crimson";

  const engineBadgeText =
    engineState === "online"
      ? "Engine Online"
      : engineState === "waking"
      ? "Waking Up…"
      : engineState === "checking"
      ? "Checking…"
      : "Offline — Demo Mode";

  const canRun =
    Boolean(appsFile && appsValidation?.isValid) &&
    (!labelsFile || Boolean(labelsValidation?.isValid)) &&
    engineState === "online" &&
    !scoringLive;

  const activeEval = dataset.evaluation ?? null;

  return (
    <div className="space-y-6">
      {/* Tab Header + Engine Status */}
      <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <h2 className="text-[1.25rem] font-bold tracking-tight text-stone-900">
            Live Scorer &amp; Latency Console
          </h2>
          <p className="mt-0.5 text-[13px] text-stone-600">
            Upload your own <code className="font-mono-tech rounded bg-stone-200 px-1">applications.csv</code> (with optional fraud-only <code className="font-mono-tech rounded bg-stone-200 px-1">labels.csv</code>) to score live via FastAPI, then inspect flagged rings in Ring View.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="inline-flex items-center gap-2 rounded-full border border-stone-800/35 bg-gradient-to-b from-[#1e2632] to-[#12171f] px-3.5 py-1.5 text-[11.5px] font-semibold text-slate-100">
            <LedDot
              color={engineLed}
              size="xs"
              pulse={engineState === "online" || engineState === "waking" || engineState === "checking"}
            />
            <Server className="h-3.5 w-3.5 text-slate-300" />
            <span>{engineBadgeText}</span>
          </div>
          <button
            type="button"
            onClick={() => void checkHealth()}
            className="tactile-btn rounded-xl px-3 py-1.5 text-[11.5px]"
          >
            <RefreshCw className={`h-3 w-3 ${engineState === "checking" ? "animate-spin" : ""}`} />
            Ping API
          </button>
        </div>
      </div>

      {/* Step 1: Spacious Upload Card */}
      <section className="chassis-module space-y-5 rounded-2xl p-6">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-center gap-2.5">
            <span className="inline-flex h-6 w-6 items-center justify-center rounded-full bg-stone-800 font-mono-tech text-[11px] font-bold text-amber-300">
              1
            </span>
            <h3 className="text-[14.5px] font-bold text-stone-900">
              Upload CSV Files
            </h3>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <a
              href="/data/samples/sample_applications.csv"
              download="sample_applications.csv"
              className="tactile-btn rounded-xl px-3 py-1.5 text-[11.5px] no-underline"
            >
              <Download className="h-3.5 w-3.5" />
              Sample Apps CSV (5,000)
            </a>
            <a
              href="/data/samples/sample_labels.csv"
              download="sample_labels.csv"
              className="tactile-btn rounded-xl px-3 py-1.5 text-[11.5px] no-underline"
              title="Fraud-only sample labels (369 rows matching sample_applications.csv)"
            >
              <Tag className="h-3.5 w-3.5" />
              Sample Labels (369 fraud rows)
            </a>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
          {/* Required applications.csv bay */}
          <div className="space-y-2">
            <div className="flex items-center justify-between text-[11.5px] font-semibold text-stone-700">
              <span className="flex items-center gap-1.5">
                <FileSpreadsheet className="h-3.5 w-3.5 text-stone-600" />
                applications.csv <span className="text-red-700">(Required)</span>
              </span>
              {appsFile ? (
                <button
                  type="button"
                  onClick={clearAppsFile}
                  className="inline-flex cursor-pointer items-center gap-0.5 text-[11px] text-red-700 hover:underline"
                >
                  <X className="h-3 w-3" /> Clear
                </button>
              ) : null}
            </div>
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setAppsDrag(true);
              }}
              onDragLeave={() => setAppsDrag(false)}
              onDrop={(e) => {
                e.preventDefault();
                setAppsDrag(false);
                const f = e.dataTransfer.files?.[0];
                if (f) void handleAppsFile(f);
              }}
              onClick={() => appsInputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") appsInputRef.current?.click();
              }}
              className={`chassis-well flex min-h-[150px] cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-5 text-center transition-all ${
                appsDrag
                  ? "border-amber-600 bg-amber-100/50"
                  : appsValidation?.isValid
                  ? "border-emerald-700/65 bg-emerald-50/45"
                  : appsValidation && !appsValidation.isValid
                  ? "border-red-600/70 bg-red-50/45"
                  : "border-stone-500/55 hover:border-amber-700/70"
              }`}
            >
              <input
                ref={appsInputRef}
                type="file"
                accept=".csv,text/csv"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void handleAppsFile(f);
                }}
              />
              <Upload className="mb-2 h-5 w-5 text-stone-700" />
              {appsFile && appsValidation ? (
                <>
                  <div className="flex items-center gap-2 font-mono-tech text-[12.5px] font-bold text-stone-900">
                    <LedDot color={appsValidation.isValid ? "emerald" : "crimson"} size="xs" />
                    {appsFile.name}
                  </div>
                  <div className="mt-1 text-[11.5px] text-stone-700">
                    {formatNumber(appsValidation.rowCount)} rows · {(appsValidation.fileSizeBytes / 1024).toFixed(1)} KB
                  </div>
                </>
              ) : (
                <>
                  <div className="text-[13px] font-bold text-stone-900">
                    Drop applications.csv here or click to browse
                  </div>
                  <div className="mt-1 text-[11.5px] text-stone-600">
                    Requires all 11 loan columns · Max {MAX_UPLOAD_MB} MB
                  </div>
                </>
              )}
            </div>
          </div>

          {/* Optional labels.csv bay */}
          <div className="space-y-2">
            <div className="flex items-center justify-between text-[11.5px] font-semibold text-stone-700">
              <span className="flex items-center gap-1.5">
                <Tag className="h-3.5 w-3.5 text-stone-600" />
                labels.csv <span className="font-normal text-stone-500">(Optional)</span>
              </span>
              {labelsFile ? (
                <button
                  type="button"
                  onClick={clearLabelsFile}
                  className="inline-flex cursor-pointer items-center gap-0.5 text-[11px] text-red-700 hover:underline"
                >
                  <X className="h-3 w-3" /> Clear
                </button>
              ) : null}
            </div>
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setLabelsDrag(true);
              }}
              onDragLeave={() => setLabelsDrag(false)}
              onDrop={(e) => {
                e.preventDefault();
                setLabelsDrag(false);
                const f = e.dataTransfer.files?.[0];
                if (f) void handleLabelsFile(f);
              }}
              onClick={() => labelsInputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") labelsInputRef.current?.click();
              }}
              className={`chassis-well flex min-h-[150px] cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-5 text-center transition-all ${
                labelsDrag
                  ? "border-amber-600 bg-amber-100/50"
                  : labelsValidation?.isValid
                  ? "border-emerald-700/65 bg-emerald-50/45"
                  : labelsValidation && !labelsValidation.isValid
                  ? "border-red-600/70 bg-red-50/45"
                  : "border-stone-500/45 hover:border-amber-700/65"
              }`}
            >
              <input
                ref={labelsInputRef}
                type="file"
                accept=".csv,text/csv"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void handleLabelsFile(f);
                }}
              />
              <Tag className="mb-2 h-5 w-5 text-stone-700" />
              {labelsFile && labelsValidation ? (
                <>
                  <div className="flex items-center gap-2 font-mono-tech text-[12.5px] font-bold text-stone-900">
                    <LedDot color={labelsValidation.isValid ? "emerald" : "crimson"} size="xs" />
                    {labelsFile.name}
                  </div>
                  <div className="mt-1 text-[11.5px] text-stone-700">
                    {formatNumber(labelsValidation.rowCount)} rows · {labelsValidation.formatLabel}
                    {labelsValidation.overlapCount !== null
                      ? ` · ${formatNumber(labelsValidation.overlapCount)} IDs matched`
                      : ""}
                  </div>
                </>
              ) : (
                <>
                  <div className="text-[13px] font-bold text-stone-900">
                    Drop labels.csv (optional)
                  </div>
                  <div className="mt-1 text-[11.5px] text-stone-600">
                    Accepts fraud-only ring lists (<code className="font-mono-tech">application_id, ring_id</code>) — fewer rows than applications.csv is expected
                  </div>
                </>
              )}
            </div>
          </div>
        </div>

        {/* Auto-match toggle */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-stone-300/80 pt-4">
          <ToggleSwitch
            label="Auto-match ground truth from ps02_v3/ if available"
            checked={autoMatchGt}
            onChange={setAutoMatchGt}
            ledColor="emerald"
          />
          <span className="text-[11.5px] text-stone-600">
            {engineDetail}
          </span>
        </div>

        {/* Instant Schema Validator Feedback */}
        {appsValidation ? (
          <div className="dossier-card rounded-xl p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="inline-flex items-center gap-2 text-[12.5px] font-bold text-stone-900">
                <LedDot color={appsValidation.isValid ? "emerald" : "crimson"} size="sm" />
                {appsValidation.isValid
                  ? `applications.csv passed (${formatNumber(appsValidation.rowCount)} rows, all 11 columns present)`
                  : "applications.csv needs fixes before running"}
              </span>
              {!appsValidation.isValid ? (
                <span className="font-mono-tech text-[11px] font-semibold text-red-700">
                  {appsValidation.missingColumns.length} missing column(s)
                </span>
              ) : null}
            </div>
            {!appsValidation.isValid ? (
              <>
                <div className="mt-2.5 flex flex-wrap gap-1.5">
                  {EXPECTED_INPUT_COLUMNS.map((col) => {
                    const missing = appsValidation.missingColumns.includes(col);
                    return (
                      <span
                        key={col}
                        className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 font-mono-tech text-[10.5px] font-semibold ${
                          missing
                            ? "border-red-400 bg-red-100 text-red-900"
                            : "border-emerald-300 bg-emerald-50 text-emerald-900"
                        }`}
                      >
                        <LedDot color={missing ? "crimson" : "emerald"} size="xs" />
                        {col}
                      </span>
                    );
                  })}
                </div>
                <ul className="mt-2.5 space-y-1 text-[11.5px] text-red-900">
                  {appsValidation.fixInstructions.map((msg, i) => (
                    <li key={i}>• {msg}</li>
                  ))}
                </ul>
              </>
            ) : appsValidation.repairNotes.length > 0 ? (
              <ul className="mt-2 space-y-0.5 text-[11.5px] text-amber-900">
                {appsValidation.repairNotes.map((n, i) => (
                  <li key={i}>• Auto-repair note: {n}</li>
                ))}
              </ul>
            ) : null}
          </div>
        ) : null}

        {labelsValidation ? (
          <div
            className={`rounded-xl border px-4 py-3 text-[12px] ${
              labelsValidation.isValid
                ? "border-emerald-300 bg-emerald-50/80 text-emerald-950"
                : "border-red-300 bg-red-50/90 text-red-950"
            }`}
          >
            <div className="flex items-center gap-2 font-semibold">
              {labelsValidation.isValid ? (
                <CheckCircle2 className="h-4 w-4 text-emerald-700" />
              ) : (
                <XCircle className="h-4 w-4 text-red-700" />
              )}
              <span>
                {labelsValidation.isValid
                  ? `labels.csv valid — ${labelsValidation.formatLabel} (${formatNumber(labelsValidation.rowCount)} rows${
                      labelsValidation.overlapCount !== null
                        ? `, ${formatNumber(labelsValidation.overlapCount)} matching IDs`
                        : ""
                    })`
                  : "labels.csv validation issue"}
              </span>
            </div>
            {labelsValidation.issues.length > 0 ? (
              <ul className="mt-1.5 space-y-0.5 pl-6 text-[11.5px]">
                {labelsValidation.issues.map((msg, i) => (
                  <li key={i}>• {msg}</li>
                ))}
              </ul>
            ) : null}
          </div>
        ) : null}

        {/* Step 2: Run Detector Bar */}
        <div className="flex flex-col gap-3 border-t border-stone-300/80 pt-5 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-center gap-3">
            <span className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-stone-800 font-mono-tech text-[11px] font-bold text-amber-300">
              2
            </span>
            <button
              type="button"
              disabled={!canRun}
              onClick={() => void handleRunDetector()}
              className="tactile-btn tactile-btn-emerald rounded-xl px-6 py-2.5 text-[13.5px] font-bold"
            >
              {scoringLive ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Scoring…
                </>
              ) : (
                <>
                  <Play className="h-4 w-4 fill-current" />
                  Run Detector
                </>
              )}
            </button>
          </div>

          {scoringLive ? (
            <div className="oled-screen flex flex-1 items-center gap-3 rounded-xl px-4 py-2.5 sm:max-w-md">
              <Loader2 className="h-4 w-4 shrink-0 animate-spin text-amber-400" />
              <div className="min-w-0 flex-1">
                <div className="truncate font-mono-tech text-[11px] text-amber-300">
                  {RUN_STAGES[stageIdx]}
                </div>
                <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-amber-500 to-emerald-400 transition-all duration-700"
                    style={{ width: `${((stageIdx + 1) / RUN_STAGES.length) * 100}%` }}
                  />
                </div>
              </div>
            </div>
          ) : (
            <span className="text-[12px] text-stone-600">
              {engineState !== "online"
                ? "Demo Mode: set NEXT_PUBLIC_API_URL to score custom uploads live."
                : !appsFile
                ? "Select applications.csv above to enable Run Detector."
                : labelsFile && labelsValidation?.isValid
                ? "Will score live & evaluate against your uploaded labels.csv."
                : autoMatchGt
                ? "Will score live & auto-match ground truth if recognized (otherwise Blind Inference)."
                : "Will run in Blind Inference Mode (no ground truth)."}
            </span>
          )}
        </div>

        {apiError ? (
          <div className="flex items-start gap-2 rounded-xl border border-red-400/70 bg-red-50 px-4 py-3 text-[12px] text-red-950">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-700" />
            <span>{apiError}</span>
          </div>
        ) : null}
      </section>

      {/* Spacious Active / Live Results Card */}
      <section className="dossier-card space-y-5 rounded-2xl p-6">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="text-[1.08rem] font-bold text-stone-900">
                Results — {dataset.label}
              </h3>
              <span
                className={`rounded-full border px-2.5 py-0.5 text-[10.5px] font-semibold ${
                  activeEval
                    ? "border-emerald-700/30 bg-emerald-100 text-emerald-900"
                    : "border-amber-700/30 bg-amber-100 text-amber-900"
                }`}
              >
                {activeEval
                  ? "Ground Truth Evaluated"
                  : dataset.is_live_upload
                  ? "Blind Inference Mode (No Ground Truth)"
                  : "Pre-Scored Production View"}
              </span>
            </div>
            <p className="mt-0.5 text-[12px] text-stone-600">
              {activeEval
                ? `Ground truth source: ${activeEval.ground_truth_source ?? "labels.csv"} (${
                    activeEval.format === "fraud_only_sparse" ? "fraud-only ring list" : "full table"
                  } · ${formatNumber(activeEval.label_rows_supplied ?? activeEval.fraud_rows)} label rows).`
                : `Scored ${formatNumber(dataset.rows_count)} applications in ${(dataset.total_warm_ms / 1000).toFixed(2)}s. Ready to inspect rings or export scores.csv.`}
            </p>
          </div>

          <div className="flex flex-wrap gap-2.5">
            <button
              type="button"
              onClick={() => downloadCsv("diffused")}
              className="tactile-btn tactile-btn-primary rounded-xl px-4 py-2 text-[12px]"
            >
              <Download className="h-4 w-4" />
              Download scores.csv
            </button>
            <button
              type="button"
              onClick={() => downloadCsv("causal")}
              className="tactile-btn rounded-xl px-3 py-2 text-[11.5px]"
              title="Download causal-only pre-disbursal scores"
            >
              Causal CSV
            </button>
            <button
              type="button"
              onClick={() => onInspectInRingView(dataset.id)}
              className="tactile-btn tactile-btn-amber rounded-xl px-4 py-2 text-[12px]"
            >
              <Radar className="h-4 w-4" />
              Open in Ring View
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <LcdReadout label="Applications" value={formatNumber(dataset.rows_count)} tone="neutral" />
          <LcdReadout
            label="Rings Flagged"
            value={formatNumber(modeData.summary.rings_flagged)}
            sublabel={`Avg ${modeData.summary.avg_ring_size} · Max ${modeData.summary.max_ring_size}`}
            tone="amber"
          />
          <LcdReadout
            label="Flagged Apps (≥ τ)"
            value={formatNumber(modeData.summary.high_risk_applications)}
            sublabel={`${modeData.summary.flagged_rate_pct.toFixed(2)}% of batch`}
            tone="crimson"
          />
          <LcdReadout
            label="₹ Exposure Blocked"
            value={formatINR(modeData.summary.exposure_blocked, true)}
            sublabel={formatINR(modeData.summary.exposure_blocked)}
            tone="emerald"
          />
        </div>

        {/* Live Evaluation Scorecard (shown ONLY here when labels uploaded/auto-matched) */}
        {activeEval ? (() => {
          const ev =
            mode === "causal_backfill"
              ? activeEval.modes.causal_backfill
              : activeEval.modes.diffused_backfill;
          return (
            <div className="stitched-divider space-y-4 pt-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="inline-flex items-center gap-2 text-[12px] font-bold uppercase tracking-wider text-emerald-900">
                  <ShieldCheck className="h-4 w-4" />
                  Live Evaluation Metrics ({mode === "causal_backfill" ? "Causal Only" : "Batch + Backfill"})
                </span>
                <span className="font-mono-tech text-[11px] text-stone-600">
                  {activeEval.fraud_rows} fraud · {activeEval.clean_rows} honest
                </span>
              </div>
              <div className="grid grid-cols-2 gap-3 md:grid-cols-3 lg:grid-cols-6">
                <LcdReadout
                  label="ROC-AUC"
                  value={ev.roc_auc !== null ? ev.roc_auc.toFixed(4) : "n/a"}
                  sublabel={`PR-AUC ${ev.pr_auc !== null ? ev.pr_auc.toFixed(4) : "n/a"}`}
                  tone="cyan"
                />
                <LcdReadout
                  label="Recall"
                  value={ev.recall !== null ? `${(ev.recall * 100).toFixed(2)}%` : "n/a"}
                  sublabel={`${ev.tp}/${ev.tp + ev.fn} caught`}
                  tone="emerald"
                />
                <LcdReadout
                  label="Precision"
                  value={ev.precision !== null ? `${(ev.precision * 100).toFixed(2)}%` : "n/a"}
                  sublabel={`F1 ${ev.f1 !== null ? ev.f1.toFixed(4) : "n/a"}`}
                  tone="neutral"
                />
                <LcdReadout
                  label="FPR (< 2% Gate)"
                  value={ev.fpr !== null ? `${(ev.fpr * 100).toFixed(2)}%` : "n/a"}
                  sublabel={`${ev.fp} FP · ${ev.fpr_pass === null ? "n/a" : ev.fpr_pass ? "PASS" : "FAIL"}`}
                  tone={ev.fpr_pass ? "emerald" : "crimson"}
                />
                <LcdReadout
                  label="Ring F1"
                  value={
                    ev.ring_stats?.f1 !== null && ev.ring_stats?.f1 !== undefined
                      ? ev.ring_stats.f1.toFixed(4)
                      : "n/a"
                  }
                  sublabel={
                    ev.ring_stats
                      ? `${ev.ring_stats.det_half_pct ?? 0}% det ≥50%`
                      : "No ring_id col"
                  }
                  tone="amber"
                />
                <LcdReadout
                  label="PS Score"
                  value={ev.ps_score !== null ? ev.ps_score.toFixed(1) : "n/a"}
                  sublabel={
                    ev.ring_stats
                      ? `${ev.ring_stats.pure_rings_pct ?? 0}% pure`
                      : `τ ${ev.tau.toFixed(3)}`
                  }
                  tone="emerald"
                />
              </div>
              {activeEval.family_breakdown.length > 0 ? (
                <div className="console-scroll max-h-[220px] overflow-auto rounded-xl border border-stone-300 bg-white/80">
                  <table className="w-full border-collapse text-left text-[11.5px]">
                    <thead className="sticky top-0 bg-stone-200 text-[10px] uppercase tracking-wider text-stone-700">
                      <tr>
                        <th className="px-3.5 py-2">Attack Family</th>
                        <th className="px-3.5 py-2 text-right">Rows Caught</th>
                        <th className="px-3.5 py-2 text-right">Recall</th>
                        <th className="px-3.5 py-2 text-right">Rings Hit</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-stone-200">
                      {activeEval.family_breakdown.map((f) => (
                        <tr key={f.family_id} className="hover:bg-stone-100">
                          <td className="px-3.5 py-1.5 font-medium text-stone-900">
                            <span className="font-mono-tech mr-1.5 text-stone-500">{f.family_id.slice(0, 3)}</span>
                            {f.name}
                          </td>
                          <td className="font-mono-tech px-3.5 py-1.5 text-right">{f.caught}/{f.total}</td>
                          <td className="font-mono-tech px-3.5 py-1.5 text-right font-semibold">
                            {f.recall !== null ? `${(f.recall * 100).toFixed(1)}%` : "—"}
                          </td>
                          <td className="font-mono-tech px-3.5 py-1.5 text-right text-emerald-800">
                            {f.rings_hit !== null ? `${f.rings_hit}/${f.rings_total}` : "—"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : null}
            </div>
          );
        })() : null}
      </section>

      {/* Below-the-Fold Latency & Score Distribution */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="oled-screen min-w-0 rounded-2xl p-5 lg:col-span-7">
          <div className="oled-glass-sheen absolute inset-0" />
          <div className="relative flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="flex items-center gap-2">
                <Gauge className="h-4 w-4 text-amber-400" />
                <span className="oled-label">Stage-by-Stage CPU Runtime ({formatNumber(dataset.rows_count)} rows)</span>
              </div>
              <p className="mt-1 text-[11px] text-slate-400">
                Single-thread CPU time per pipeline stage vs. the {dataset.runtime_limit_ms / 1000}s runtime budget.
              </p>
            </div>
            <span className="font-mono-tech rounded-lg border border-white/15 bg-white/5 px-2.5 py-1 text-[11px] font-bold text-emerald-300">
              {(dataset.total_warm_ms / 1000).toFixed(2)}s local · 1.13s ref
            </span>
          </div>

          <div className="relative mt-4 h-[250px] w-full min-w-0">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={dataset.timings_ms}
                layout="vertical"
                margin={{ top: 4, right: 24, left: 10, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" horizontal={false} />
                <XAxis type="number" stroke="#94a3b8" tick={{ fill: "#94a3b8", fontSize: 10.5 }} unit=" ms" />
                <YAxis
                  type="category"
                  dataKey="stage"
                  width={176}
                  interval={0}
                  stroke="#94a3b8"
                  tick={{ fill: "#e2e8f0", fontSize: 11 }}
                />
                <Tooltip
                  cursor={{ fill: "rgba(255,255,255,0.05)" }}
                  contentStyle={{ background: "#0d1219", border: "1px solid rgba(255,255,255,0.16)", borderRadius: "10px", fontSize: "11.5px", color: "#f8fafc" }}
                  formatter={(v: number) => [`${v.toFixed(1)} ms`, "Measured CPU"]}
                />
                <Bar dataKey="ms" radius={[0, 6, 6, 0]} isAnimationActive={false}>
                  {dataset.timings_ms.map((entry) => (
                    <Cell
                      key={entry.stage}
                      fill={entry.ms >= 200 ? "#f59e0b" : entry.ms >= 100 ? "#38bdf8" : "#10b981"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="relative mt-3 grid grid-cols-1 gap-3 border-t border-white/10 pt-3 sm:grid-cols-2">
            <div>
              <div className="flex justify-between text-[10.5px] text-slate-300">
                <span>Ref. Cold-Start (<code className="font-mono-tech">v3_report.txt</code>)</span>
                <span className="font-mono-tech font-bold text-emerald-300">1.13s / 2.50s PASS</span>
              </div>
              <div className="mt-1 h-2 overflow-hidden rounded-full bg-slate-800">
                <div className="h-full rounded-full bg-gradient-to-r from-emerald-500 to-sky-400" style={{ width: `${refColdPct}%` }} />
              </div>
            </div>
            <div>
              <div className="flex justify-between text-[10.5px] text-slate-300">
                <span>This Run ({dataset.short_label})</span>
                <span className="font-mono-tech font-bold text-amber-300">{(dataset.total_warm_ms / 1000).toFixed(2)}s</span>
              </div>
              <div className="mt-1 h-2 overflow-hidden rounded-full bg-slate-800">
                <div className="h-full rounded-full bg-gradient-to-r from-amber-500 to-orange-400" style={{ width: `${budgetPct}%` }} />
              </div>
            </div>
          </div>
        </div>

        <div className="oled-screen flex min-w-0 flex-col rounded-2xl p-5 lg:col-span-5">
          <div className="oled-glass-sheen absolute inset-0" />
          <div className="relative flex items-center justify-between gap-2">
            <span className="oled-label">Score Distribution</span>
            <span className="font-mono-tech text-[10.5px] text-amber-300">τ = {modeData.tau.toFixed(3)}</span>
          </div>
          <p className="relative mt-1 text-[11px] text-slate-400">
            Bars to the right of the dashed τ line are flagged as high-risk applications.
          </p>
          <div className="relative mt-3 h-[250px] w-full min-w-0 flex-1">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={modeData.score_histogram} margin={{ top: 20, right: 10, left: -18, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" vertical={false} />
                <XAxis dataKey="mid" stroke="#94a3b8" tick={{ fill: "#94a3b8", fontSize: 10 }} tickFormatter={(v) => Number(v).toFixed(1)} />
                <YAxis stroke="#94a3b8" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                <Tooltip
                  contentStyle={{ background: "#0d1219", border: "1px solid rgba(255,255,255,0.16)", borderRadius: "10px", fontSize: "11px", color: "#f8fafc" }}
                  formatter={(v: number) => [formatNumber(v), "Applications"]}
                />
                {tauBinMid !== undefined ? (
                  <ReferenceLine
                    x={tauBinMid}
                    stroke="#fbbf24"
                    strokeDasharray="4 4"
                    label={{ value: `τ ${modeData.tau.toFixed(2)}`, fill: "#fcd34d", fontSize: 9.5, position: "top", offset: 5 }}
                  />
                ) : null}
                <Bar dataKey="count" radius={[3, 3, 0, 0]} isAnimationActive={false}>
                  {modeData.score_histogram.map((b) => (
                    <Cell key={b.bin} fill={b.aboveTau ? "#ef4444" : "#38bdf8"} fillOpacity={b.aboveTau ? 0.9 : 0.72} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="relative mt-2 flex justify-between text-[10.5px] text-slate-400">
            <span>Singletons: {modeData.summary.singleton_flagged} · Backstop: {modeData.summary.backstop_rows}</span>
            <span>Cold ref: {manifest.cold_start_ms.length} runs</span>
          </div>
        </div>
      </div>

      {/* Collapsible Top-30 Preview Table */}
      <div className="chassis-module overflow-hidden rounded-2xl">
        <button
          type="button"
          onClick={() => setShowPreviewTable((v) => !v)}
          className="flex w-full cursor-pointer items-center justify-between px-5 py-3.5 text-left transition-colors hover:bg-white/35"
        >
          <div className="flex flex-wrap items-center gap-2.5">
            <span className="text-[13px] font-bold text-stone-900">
              Top 30 Highest-Scoring Applications ({dataset.short_label})
            </span>
            <span className="text-[11.5px] text-stone-600">
              Repair notes: {dataset.repair_notes.length ? dataset.repair_notes.join("; ") : "None (clean CSV)"}
            </span>
          </div>
          {showPreviewTable ? (
            <ChevronUp className="h-4 w-4 text-stone-600" />
          ) : (
            <ChevronDown className="h-4 w-4 text-stone-600" />
          )}
        </button>

        {showPreviewTable ? (
          <div className="border-t border-stone-300/80 bg-[#f6f2e9] p-5">
            <div className="console-scroll max-h-[320px] overflow-auto rounded-xl border border-stone-300 bg-white/85">
              <table className="w-full border-collapse text-left text-[12px]">
                <thead className="sticky top-0 bg-stone-200 text-[10.5px] uppercase tracking-wider text-stone-700">
                  <tr>
                    <th className="px-3.5 py-2.5">App ID</th>
                    <th className="px-3.5 py-2.5">Time</th>
                    <th className="px-3.5 py-2.5">Applicant</th>
                    <th className="px-3.5 py-2.5">PIN</th>
                    <th className="px-3.5 py-2.5">Channel</th>
                    <th className="px-3.5 py-2.5 text-right">Amount</th>
                    <th className="px-3.5 py-2.5 text-right">Fraud Score</th>
                    <th className="px-3.5 py-2.5">Ring ID</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-stone-200">
                  {dataset.preview_top30.map((row) => (
                    <tr key={row.application_id} className="hover:bg-stone-100">
                      <td className="font-mono-tech px-3.5 py-2 font-semibold text-slate-900">{row.application_id}</td>
                      <td className="font-mono-tech px-3.5 py-2 text-stone-600">{formatTimestamp(row.ts)}</td>
                      <td className="px-3.5 py-2 text-slate-900">{row.name}</td>
                      <td className="font-mono-tech px-3.5 py-2 text-stone-600">{row.pin_code}</td>
                      <td className="px-3.5 py-2 capitalize text-stone-700">{row.channel}</td>
                      <td className="font-mono-tech px-3.5 py-2 text-right text-slate-900">{formatINR(row.amount)}</td>
                      <td className="font-mono-tech px-3.5 py-2 text-right font-bold text-red-700">{row.fraud_score.toFixed(6)}</td>
                      <td className="font-mono-tech px-3.5 py-2">
                        {row.ring_id ? (
                          <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[10.5px] font-bold text-amber-950">
                            {row.ring_id}
                          </span>
                        ) : (
                          <span className="text-stone-400">&quot;&quot;</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : null}
      </div>
    </div>
  );
}
