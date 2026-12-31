"use client";

import React, { useMemo, useState } from "react";
import dynamic from "next/dynamic";
import {
  AlertTriangle,
  ArrowUpDown,
  ChevronDown,
  ChevronUp,
  FileText,
  Search,
} from "lucide-react";
import { DatasetPayload, InferenceMode } from "@/lib/types";
import { formatINR, formatTimestamp, MODE_LABELS } from "@/lib/format";
import { AnalogRiskGauge } from "./AnalogRiskGauge";
import { CopyHash, LedDot } from "./HardwarePrimitives";

const RingGraph = dynamic(() => import("./RingGraph"), {
  ssr: false,
  loading: () => (
    <div className="oled-screen flex min-h-[420px] items-center justify-center rounded-xl text-sm text-slate-400">
      Initializing graph optics…
    </div>
  ),
});

interface RingViewTabProps {
  dataset: DatasetPayload;
  mode: InferenceMode;
  onSelectMode: (mode: InferenceMode) => void;
}

type SortKey = "max_score" | "total_exposure" | "members_count" | "span_mins";

export function RingViewTab({ dataset, mode, onSelectMode }: RingViewTabProps) {
  const modeData = dataset.modes[mode];
  const { tau, rings } = modeData;

  const [sortKey, setSortKey] = useState<SortKey>("max_score");
  const [queueSearch, setQueueSearch] = useState("");
  const [selectedRingId, setSelectedRingId] = useState<string>("");
  const [selectedMemberId, setSelectedMemberId] = useState<string | null>(null);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [memberSearch, setMemberSearch] = useState("");

  const filteredRings = useMemo(() => {
    const q = queueSearch.trim().toLowerCase();
    const list = q
      ? rings.filter(
          (r) =>
            r.ring_id.toLowerCase().includes(q) ||
            r.pattern_tag.toLowerCase().includes(q) ||
            r.verdict.toLowerCase().includes(q) ||
            r.members.some((m) => m.name.toLowerCase().includes(q) || m.pin_code.includes(q))
        )
      : rings;
    return [...list].sort((a, b) => {
      if (sortKey === "span_mins") return a.span_mins - b.span_mins;
      return b[sortKey] - a[sortKey];
    });
  }, [rings, queueSearch, sortKey]);

  const activeRing = useMemo(
    () =>
      rings.find((r) => r.ring_id === selectedRingId) ??
      filteredRings[0] ??
      rings[0] ??
      null,
    [rings, filteredRings, selectedRingId]
  );

  const filteredMembers = useMemo(() => {
    if (!activeRing) return [];
    const q = memberSearch.trim().toLowerCase();
    if (!q) return activeRing.members;
    return activeRing.members.filter(
      (m) =>
        m.application_id.toLowerCase().includes(q) ||
        m.name.toLowerCase().includes(q) ||
        m.pin_code.includes(q) ||
        m.ifsc.toLowerCase().includes(q) ||
        m.channel.toLowerCase().includes(q)
    );
  }, [activeRing, memberSearch]);

  const tierLed = (tier: string) =>
    tier === "critical" ? "crimson" : tier === "high" ? "amber" : "cyan";

  const severityStyle = (sev: string) => {
    if (sev === "critical") return "border-red-300/90 bg-red-50/90 text-red-950";
    if (sev === "high") return "border-amber-300/90 bg-amber-50/90 text-amber-950";
    if (sev === "moderate") return "border-sky-300/90 bg-sky-50/90 text-sky-950";
    return "border-stone-300 bg-stone-100/80 text-slate-800";
  };

  return (
    <div className="space-y-6">
      {/* Tab Header + Mode Switcher */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h2 className="text-[1.25rem] font-bold tracking-tight text-stone-900">
            Analyst Ring View
          </h2>
          <p className="mt-0.5 text-[13px] text-stone-600">
            Pick any flagged ring to see who is involved, how they connect, and the top 3 reasons it was flagged. Ground-truth labels are never shown here.
          </p>
        </div>

        <div className="chassis-well inline-flex shrink-0 flex-wrap gap-1 self-start rounded-xl p-1 sm:self-auto">
          {(["diffused_backfill", "diffused_strict", "causal_backfill"] as InferenceMode[]).map(
            (m) => {
              const active = mode === m;
              return (
                <button
                  key={m}
                  type="button"
                  data-active={active}
                  title={MODE_LABELS[m].detail}
                  onClick={() => {
                    setSelectedMemberId(null);
                    setSelectedRingId("");
                    onSelectMode(m);
                  }}
                  className="tactile-btn rounded-lg px-3 py-1.5 text-[11.5px]"
                >
                  <LedDot
                    color={active ? (m === "causal_backfill" ? "cyan" : "amber") : "off"}
                    size="xs"
                  />
                  <span>{MODE_LABELS[m].short}</span>
                </button>
              );
            }
          )}
        </div>
      </div>

      {activeRing ? (
        <>
          {/* Clean 3-Zone Analyst Layout */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Zone 1 (Left): Spacious Ring Queue */}
            <aside className="chassis-module flex max-h-[680px] flex-col rounded-2xl p-4 lg:col-span-3">
              <div className="mb-3 flex items-center justify-between gap-2">
                <span className="etched-label">Ring Queue ({filteredRings.length})</span>
                <button
                  type="button"
                  onClick={() =>
                    setSortKey((prev) =>
                      prev === "max_score"
                        ? "total_exposure"
                        : prev === "total_exposure"
                        ? "members_count"
                        : prev === "members_count"
                        ? "span_mins"
                        : "max_score"
                    )
                  }
                  className="tactile-btn rounded-lg px-2 py-1 text-[10.5px]"
                  title="Cycle sort order"
                >
                  <ArrowUpDown className="h-3 w-3" />
                  {sortKey === "max_score"
                    ? "Risk"
                    : sortKey === "total_exposure"
                    ? "₹"
                    : sortKey === "members_count"
                    ? "Size"
                    : "Fastest"}
                </button>
              </div>

              <div className="relative mb-3">
                <Search className="pointer-events-none absolute top-1/2 left-3 h-3.5 w-3.5 -translate-y-1/2 text-stone-500" />
                <input
                  type="text"
                  value={queueSearch}
                  onChange={(e) => setQueueSearch(e.target.value)}
                  placeholder="Search ID, pattern, name…"
                  className="chassis-well w-full rounded-xl py-2 pr-3 pl-9 text-[12px] text-slate-900 placeholder:text-stone-600"
                />
              </div>

              <div className="console-scroll flex-1 space-y-2 overflow-y-auto pr-1">
                {filteredRings.map((r) => {
                  const selected = activeRing.ring_id === r.ring_id;
                  return (
                    <button
                      key={r.ring_id}
                      type="button"
                      data-selected={selected}
                      onClick={() => {
                        setSelectedRingId(r.ring_id);
                        setSelectedMemberId(null);
                      }}
                      className="queue-item w-full cursor-pointer rounded-xl px-3.5 py-2.5 text-left"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="flex items-center gap-2 font-mono-tech text-[12.5px] font-bold">
                          <LedDot color={tierLed(r.risk_tier)} size="xs" />
                          {r.ring_id}
                        </span>
                        <span
                          className={`font-mono-tech rounded-md px-1.5 py-0.5 text-[11px] font-semibold ${
                            selected
                              ? "bg-amber-400/20 text-amber-300"
                              : r.max_score >= 0.75
                              ? "bg-red-100 text-red-800"
                              : "bg-amber-100 text-amber-900"
                          }`}
                        >
                          {(r.max_score * 100).toFixed(0)}%
                        </span>
                      </div>
                      <div
                        className={`mt-1 truncate text-[12px] font-medium ${
                          selected ? "text-slate-100" : "text-stone-800"
                        }`}
                      >
                        {r.pattern_tag}
                      </div>
                      <div
                        className={`mt-1 flex items-center justify-between font-mono-tech text-[11px] ${
                          selected ? "text-slate-400" : "text-stone-500"
                        }`}
                      >
                        <span>{r.members_count} apps · {r.span_label}</span>
                        <span className={selected ? "text-emerald-300 font-semibold" : "text-stone-800 font-semibold"}>
                          {formatINR(r.total_exposure, true)}
                        </span>
                      </div>
                    </button>
                  );
                })}
                {filteredRings.length === 0 ? (
                  <div className="rounded-xl border border-dashed border-stone-400 p-5 text-center text-[12px] text-stone-600">
                    No rings match “{queueSearch}”.
                  </div>
                ) : null}
              </div>
            </aside>

            {/* Zone 2 (Center): Plain-English 1-Sentence Verdict + Interactive Graph */}
            <section className="flex flex-col gap-4 lg:col-span-6">
              <div className="dossier-card rounded-2xl p-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="inline-flex items-center gap-1.5 font-mono-tech text-[12.5px] font-bold text-stone-900">
                      <LedDot color={tierLed(activeRing.risk_tier)} size="xs" pulse={activeRing.risk_tier === "critical"} />
                      {activeRing.ring_id}
                    </span>
                    <span className="rounded-full bg-amber-100 px-2.5 py-0.5 text-[11px] font-semibold text-amber-950">
                      {activeRing.pattern_tag}
                    </span>
                    {activeRing.backstop_count > 0 ? (
                      <span className="rounded-full bg-sky-100 px-2 py-0.5 text-[10.5px] font-medium text-sky-900">
                        +{activeRing.backstop_count} backstop
                      </span>
                    ) : null}
                  </div>
                  <span className="font-mono-tech text-[11.5px] font-semibold text-stone-600">
                    {activeRing.flagged_count}/{activeRing.members_count} flagged · {activeRing.span_label} ·{" "}
                    <span className="text-red-800">{formatINR(activeRing.total_exposure, true)}</span>
                  </span>
                </div>
                <p className="mt-2.5 text-[1.02rem] leading-relaxed font-semibold text-stone-900">
                  {activeRing.verdict}
                </p>
              </div>

              <div className="flex-1">
                <RingGraph
                  ring={activeRing}
                  tau={tau}
                  selectedMemberId={selectedMemberId}
                  onSelectMember={setSelectedMemberId}
                />
              </div>
            </section>

            {/* Zone 3 (Right): Analog Risk Dial + Top 3 Plain-English Drivers */}
            <aside className="flex flex-col gap-5 lg:col-span-3">
              <AnalogRiskGauge score={activeRing.max_score} tau={tau} label="Peak Ring Risk" />

              <div className="dossier-card flex-1 rounded-2xl p-5">
                <div className="mb-3 flex items-center gap-2">
                  <AlertTriangle className="h-4 w-4 text-amber-700" />
                  <span className="text-[11px] font-bold uppercase tracking-wider text-stone-600">
                    Top 3 Risk Drivers
                  </span>
                </div>
                <div className="space-y-2.5">
                  {activeRing.drivers.slice(0, 3).map((d, idx) => (
                    <div
                      key={`${d.signal}-${idx}`}
                      className={`rounded-xl border px-3.5 py-2.5 ${severityStyle(d.severity)}`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[12px] font-bold">{d.signal}</span>
                        <span className="font-mono-tech text-[11px] font-semibold">
                          {d.metric}
                        </span>
                      </div>
                      <p className="mt-1 text-[11.5px] leading-snug opacity-85">{d.detail}</p>
                    </div>
                  ))}
                </div>

                {/* Compact Entity & Timing Footnote */}
                <div className="stitched-divider mt-4 pt-3 text-[11.5px] text-stone-700 space-y-1">
                  <div className="flex justify-between">
                    <span className="text-stone-500">Shared links</span>
                    <span className="font-mono-tech font-medium text-stone-800">
                      {activeRing.shared_device_count} dev · {activeRing.shared_sim_count} SIM · {activeRing.shared_account_count} acct
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-stone-500">Resolved people</span>
                    <span className="font-mono-tech font-medium text-stone-800">
                      {activeRing.unique_persons} of {activeRing.members_count} apps
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-stone-500">Min gap · Night share</span>
                    <span className="font-mono-tech font-medium text-stone-800">
                      {activeRing.min_gap_mins}m · {Math.round(activeRing.night_share * 100)}%
                    </span>
                  </div>
                </div>
              </div>
            </aside>
          </div>

          {/* Collapsible Member Applications Drawer */}
          <div className="chassis-module overflow-hidden rounded-2xl">
            <button
              type="button"
              onClick={() => setDrawerOpen((o) => !o)}
              className="flex w-full cursor-pointer items-center justify-between px-5 py-3.5 text-left transition-colors hover:bg-white/35"
            >
              <div className="flex flex-wrap items-center gap-2.5">
                <FileText className="h-4 w-4 text-slate-600" />
                <span className="text-[13px] font-bold text-slate-900">
                  Member Applications Table — {activeRing.ring_id} ({activeRing.members_count} rows)
                </span>
                <span className="text-[11.5px] text-stone-600">
                  Click any row to highlight that applicant on the graph
                </span>
              </div>
              {drawerOpen ? (
                <ChevronUp className="h-4 w-4 text-slate-600" />
              ) : (
                <ChevronDown className="h-4 w-4 text-slate-600" />
              )}
            </button>

            {drawerOpen ? (
              <div className="border-t border-stone-300/80 bg-[#f6f2e9] p-5">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
                  <div className="relative w-full max-w-xs">
                    <Search className="pointer-events-none absolute top-1/2 left-3 h-3.5 w-3.5 -translate-y-1/2 text-stone-500" />
                    <input
                      type="text"
                      value={memberSearch}
                      onChange={(e) => setMemberSearch(e.target.value)}
                      placeholder="Search name, ID, PIN, IFSC…"
                      className="chassis-well w-full rounded-xl py-1.5 pr-3 pl-9 text-[12px] text-slate-900 placeholder:text-stone-600"
                    />
                  </div>
                  <span className="font-mono-tech text-[11.5px] text-stone-600">
                    Showing {filteredMembers.length} of {activeRing.members_count} · Chronological order
                  </span>
                </div>

                <div className="console-scroll max-h-[340px] overflow-auto rounded-xl border border-stone-300 bg-white/85">
                  <table className="w-full border-collapse text-left text-[12px]">
                    <thead className="sticky top-0 z-10 bg-stone-200/95 text-[10.5px] uppercase tracking-wider text-stone-700">
                      <tr>
                        <th className="px-3.5 py-2.5">App ID</th>
                        <th className="px-3.5 py-2.5">Time</th>
                        <th className="px-3.5 py-2.5">Applicant</th>
                        <th className="px-3.5 py-2.5">PIN / IFSC</th>
                        <th className="px-3.5 py-2.5">Amount</th>
                        <th className="px-3.5 py-2.5">Device</th>
                        <th className="px-3.5 py-2.5">SIM</th>
                        <th className="px-3.5 py-2.5">Payout Acct</th>
                        <th className="px-3.5 py-2.5 text-right">Score</th>
                        <th className="px-3.5 py-2.5">Status</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-stone-200">
                      {filteredMembers.map((m) => {
                        const isFocused = selectedMemberId === m.application_id;
                        return (
                          <tr
                            key={m.application_id}
                            onClick={() => setSelectedMemberId(m.application_id)}
                            className={`cursor-pointer transition-colors ${
                              isFocused ? "bg-amber-100/90" : "hover:bg-stone-100/80"
                            }`}
                          >
                            <td className="font-mono-tech px-3.5 py-2 font-semibold text-slate-900">
                              {m.application_id}
                            </td>
                            <td className="font-mono-tech whitespace-nowrap px-3.5 py-2 text-stone-600">
                              {formatTimestamp(m.ts)}
                            </td>
                            <td className="px-3.5 py-2">
                              <div className="font-medium text-slate-900">{m.name}</div>
                              <div className="font-mono-tech text-[10.5px] text-stone-500">{m.dob} · {m.channel}</div>
                            </td>
                            <td className="font-mono-tech px-3.5 py-2 text-stone-700">
                              <div>{m.pin_code || "—"}</div>
                              <div className="text-[10.5px] text-stone-500">{m.ifsc || "—"}</div>
                            </td>
                            <td className="font-mono-tech whitespace-nowrap px-3.5 py-2 font-semibold text-slate-900">
                              {formatINR(m.amount)}
                            </td>
                            <td className="px-3.5 py-2"><CopyHash value={m.device_id} head={4} tail={3} /></td>
                            <td className="px-3.5 py-2"><CopyHash value={m.sim_hash} head={4} tail={3} /></td>
                            <td className="px-3.5 py-2"><CopyHash value={m.payout_account_hash} head={4} tail={3} /></td>
                            <td className="font-mono-tech px-3.5 py-2 text-right font-bold">
                              <span className={m.flagged ? "text-red-700" : "text-stone-600"}>
                                {(m.fraud_score * 100).toFixed(1)}%
                              </span>
                            </td>
                            <td className="px-3.5 py-2 whitespace-nowrap">
                              {m.flagged ? (
                                <span className="rounded-full bg-red-100 px-2 py-0.5 text-[10.5px] font-semibold text-red-800">
                                  Flagged
                                </span>
                              ) : m.backstop ? (
                                <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[10.5px] font-semibold text-amber-800">
                                  Backstop
                                </span>
                              ) : (
                                <span className="rounded-full bg-stone-200 px-2 py-0.5 text-[10.5px] font-medium text-stone-700">
                                  Backfilled
                                </span>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            ) : null}
          </div>
        </>
      ) : (
        <div className="dossier-card rounded-2xl p-10 text-center text-stone-700">
          No rings detected in this dataset under the selected mode.
        </div>
      )}
    </div>
  );
}
