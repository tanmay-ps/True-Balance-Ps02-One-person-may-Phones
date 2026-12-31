"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import cytoscape, { Core, ElementDefinition } from "cytoscape";
import { Crosshair, Maximize2, Minus, Network, Plus, RefreshCw, X } from "lucide-react";
import { GraphEdge, GraphEntityNode, RingMember, RingRecord } from "@/lib/types";
import { formatINR, formatTimestamp, truncateHash } from "@/lib/format";
import { CopyHash, ToggleSwitch } from "./HardwarePrimitives";

interface RingGraphProps {
  ring: RingRecord;
  tau: number;
  selectedMemberId: string | null;
  onSelectMember: (id: string | null) => void;
}

type InspectTarget =
  | { kind: "member"; data: RingMember }
  | { kind: "entity"; data: GraphEntityNode }
  | { kind: "edge"; data: GraphEdge }
  | null;

interface HoverInfo {
  x: number;
  y: number;
  title: string;
  subtitle: string;
  accent: string;
}

const ENTITY_COLORS: Record<string, string> = {
  device: "#f97316",
  sim: "#8b5cf6",
  account: "#10b981",
  person: "#38bdf8",
};

const EDGE_COLORS: Record<string, string> = {
  device: "#f97316",
  sim: "#a78bfa",
  account: "#34d399",
  person: "#38bdf8",
  burst_branch: "#fbbf24",
  burst_pin: "#f59e0b",
  burst_cross_pin: "#fb7185",
};

export default function RingGraph({
  ring,
  tau,
  selectedMemberId,
  onSelectMember,
}: RingGraphProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const cyRef = useRef<Core | null>(null);
  const [showDevice, setShowDevice] = useState(true);
  const [showSim, setShowSim] = useState(true);
  const [showAccount, setShowAccount] = useState(true);
  const [showPerson, setShowPerson] = useState(true);
  const [showBurst, setShowBurst] = useState(true);
  const [showEdgeLabels, setShowEdgeLabels] = useState(false);
  const [isolateMode, setIsolateMode] = useState(false);
  const [layoutMode, setLayoutMode] = useState<"cose" | "concentric">("concentric");
  const [inspect, setInspect] = useState<InspectTarget>(null);
  const [hover, setHover] = useState<HoverInfo | null>(null);

  const memberMap = useMemo(() => {
    const m = new Map<string, RingMember>();
    ring.members.forEach((mem) => m.set(mem.application_id, mem));
    return m;
  }, [ring.members]);

  const entityMap = useMemo(() => {
    const m = new Map<string, GraphEntityNode>();
    ring.graph.entities.forEach((e) => m.set(e.id, e));
    return m;
  }, [ring.graph.entities]);

  const edgeMap = useMemo(() => {
    const m = new Map<string, GraphEdge>();
    ring.graph.edges.forEach((e) => m.set(e.id, e));
    return m;
  }, [ring.graph.edges]);

  const elements = useMemo<ElementDefinition[]>(() => {
    const els: ElementDefinition[] = [];
    const graphMembers = ring.members.filter((m) => m.in_graph);

    for (const m of graphMembers) {
      els.push({
        data: {
          id: m.application_id,
          nodeType: "applicant",
          label: m.application_id,
          flagged: m.flagged ? "yes" : "no",
          backstop: m.backstop ? "yes" : "no",
          score: m.fraud_score,
          amount: m.amount,
          color: m.flagged ? "#ef4444" : m.backstop ? "#f59e0b" : "#94a3b8",
          borderColor: m.flagged ? "#fecaca" : m.backstop ? "#fde68a" : "#cbd5e1",
        },
      });
    }

    const visibleEntities = ring.graph.entities.filter((ent) => {
      if (ent.kind === "device") return showDevice;
      if (ent.kind === "sim") return showSim;
      if (ent.kind === "account") return showAccount;
      if (ent.kind === "person") return showPerson;
      return true;
    });
    const visibleEntityIds = new Set(visibleEntities.map((e) => e.id));

    for (const ent of visibleEntities) {
      const shortVal =
        ent.kind === "person" ? ent.rawValue : truncateHash(ent.rawValue, 4, 3);
      els.push({
        data: {
          id: ent.id,
          nodeType: ent.kind,
          label: `${ent.kind === "sim" ? "SIM" : ent.kind === "account" ? "ACCT" : ent.kind === "device" ? "DEV" : "ID"} ${shortVal}`,
          color: ENTITY_COLORS[ent.kind] ?? "#f97316",
          count: ent.count,
        },
      });
    }

    const memberIds = new Set(graphMembers.map((m) => m.application_id));
    for (const e of ring.graph.edges) {
      const isBurst = e.kind.startsWith("burst_");
      if (isBurst && !showBurst) continue;
      if (e.kind === "device" && !showDevice) continue;
      if (e.kind === "sim" && !showSim) continue;
      if (e.kind === "account" && !showAccount) continue;
      if (e.kind === "person" && !showPerson) continue;

      const srcOk = memberIds.has(e.source) || visibleEntityIds.has(e.source);
      const tgtOk = memberIds.has(e.target) || visibleEntityIds.has(e.target);
      if (!srcOk || !tgtOk) continue;

      els.push({
        data: {
          id: e.id,
          source: e.source,
          target: e.target,
          kind: e.kind,
          label: showEdgeLabels ? e.label : "",
          color: EDGE_COLORS[e.kind] ?? "#94a3b8",
          isBurst: isBurst ? "yes" : "no",
        },
      });
    }
    return els;
  }, [ring, showDevice, showSim, showAccount, showPerson, showBurst, showEdgeLabels]);

  // Reset inspection when switching rings
  useEffect(() => {
    setInspect(null);
    setHover(null);
  }, [ring.ring_id]);

  // Initialize / rebuild Cytoscape graph
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    if (cyRef.current) {
      cyRef.current.destroy();
      cyRef.current = null;
    }

    const cy = cytoscape({
      container,
      elements,
      minZoom: 0.35,
      maxZoom: 3.0,
      wheelSensitivity: 0.25,
      style: [
        {
          selector: "node",
          style: {
            "font-family": "IBM Plex Mono, monospace",
            "font-size": 9.5,
            "font-weight": 600,
            color: "#e2e8f0",
            "text-outline-color": "#090d12",
            "text-outline-width": 2.4,
            "text-valign": "bottom",
            "text-margin-y": 5,
            label: "data(label)",
            "transition-property": "opacity, border-width, width, height",
            "transition-duration": 180,
          },
        },
        {
          selector: 'node[nodeType = "applicant"]',
          style: {
            shape: "ellipse",
            width: 28,
            height: 28,
            "background-color": "data(color)",
            "border-width": 2.5,
            "border-color": "data(borderColor)",
            "overlay-padding": 5,
          },
        },
        {
          selector: 'node[nodeType = "device"]',
          style: {
            shape: "round-rectangle",
            width: 30,
            height: 30,
            "background-color": "#f97316",
            "border-width": 2,
            "border-color": "#fed7aa",
          },
        },
        {
          selector: 'node[nodeType = "sim"]',
          style: {
            shape: "diamond",
            width: 32,
            height: 32,
            "background-color": "#8b5cf6",
            "border-width": 2,
            "border-color": "#ddd6fe",
          },
        },
        {
          selector: 'node[nodeType = "account"]',
          style: {
            shape: "hexagon",
            width: 32,
            height: 32,
            "background-color": "#10b981",
            "border-width": 2,
            "border-color": "#a7f3d0",
          },
        },
        {
          selector: 'node[nodeType = "person"]',
          style: {
            shape: "tag",
            width: 34,
            height: 26,
            "background-color": "#0ea5e9",
            "border-width": 2,
            "border-color": "#bae6fd",
          },
        },
        {
          selector: "edge",
          style: {
            width: 2.1,
            "line-color": "data(color)",
            "curve-style": "bezier",
            opacity: 0.85,
            "font-family": "IBM Plex Sans, sans-serif",
            "font-size": 8.5,
            color: "#cbd5e1",
            "text-outline-color": "#0b0e13",
            "text-outline-width": 2,
            label: "data(label)",
            "text-rotation": "autorotate",
            "transition-property": "opacity, width",
            "transition-duration": 180,
          },
        },
        {
          selector: 'edge[isBurst = "yes"]',
          style: {
            "line-style": "dashed",
            "line-dash-pattern": [6, 4],
            width: 1.8,
            opacity: 0.72,
          },
        },
        {
          selector: ".dimmed",
          style: {
            opacity: 0.16,
          },
        },
        {
          selector: ".highlighted",
          style: {
            opacity: 1,
            "z-index": 20,
          },
        },
        {
          selector: "node:selected, node.focused-ring",
          style: {
            "border-width": 4,
            "border-color": "#fbbf24",
            width: 35,
            height: 35,
          },
        },
      ],
      layout:
        layoutMode === "concentric"
          ? {
              name: "concentric",
              padding: 36,
              animate: false,
              minNodeSpacing: 26,
              concentric: (node) =>
                node.data("nodeType") === "applicant" ? 1 : 2,
              levelWidth: () => 1,
            }
          : {
              name: "cose",
              padding: 36,
              animate: false,
              nodeRepulsion: () => 8000,
              idealEdgeLength: () => 90,
            },
    });

    cy.on("tap", "node", (evt) => {
      const id = evt.target.id();
      if (memberMap.has(id)) {
        const m = memberMap.get(id)!;
        setInspect({ kind: "member", data: m });
        onSelectMember(id);
      } else if (entityMap.has(id)) {
        setInspect({ kind: "entity", data: entityMap.get(id)! });
      }
    });

    cy.on("tap", "edge", (evt) => {
      const id = evt.target.id();
      if (edgeMap.has(id)) {
        setInspect({ kind: "edge", data: edgeMap.get(id)! });
      }
    });

    cy.on("tap", (evt) => {
      if (evt.target === cy) {
        setInspect(null);
        onSelectMember(null);
      }
    });

    cy.on("mouseover", "node", (evt) => {
      const node = evt.target;
      const id = node.id();
      const pos = evt.renderedPosition;
      if (memberMap.has(id)) {
        const m = memberMap.get(id)!;
        setHover({
          x: pos.x,
          y: pos.y,
          title: `${m.application_id} · ${m.name}`,
          subtitle: `${formatINR(m.amount)} · Score ${(m.fraud_score * 100).toFixed(1)}% · ${m.flagged ? "Flagged ≥ τ" : m.backstop ? "Backstop" : "Below τ"}`,
          accent: m.flagged ? "#ef4444" : m.backstop ? "#f59e0b" : "#94a3b8",
        });
      } else if (entityMap.has(id)) {
        const e = entityMap.get(id)!;
        setHover({
          x: pos.x,
          y: pos.y,
          title: e.label,
          subtitle: `${truncateHash(e.rawValue, 8, 6)} · Shared across ${e.count} apps`,
          accent: ENTITY_COLORS[e.kind] ?? "#f97316",
        });
      }
    });

    cy.on("mouseover", "edge", (evt) => {
      const e = edgeMap.get(evt.target.id());
      const pos = evt.renderedPosition;
      if (e) {
        setHover({
          x: pos.x,
          y: pos.y,
          title: e.label,
          subtitle: `${e.source} ↔ ${e.target}`,
          accent: EDGE_COLORS[e.kind] ?? "#94a3b8",
        });
      }
    });

    cy.on("mouseout", "node, edge", () => {
      setHover(null);
    });

    cy.fit(undefined, 32);
    cyRef.current = cy;

    return () => {
      cy.destroy();
      cyRef.current = null;
    };
  }, [elements, layoutMode, memberMap, entityMap, edgeMap, onSelectMember]);

  // Apply neighborhood isolation or external member focus
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;

    cy.elements().removeClass("dimmed highlighted focused-ring");
    const activeId =
      inspect?.kind === "member"
        ? inspect.data.application_id
        : inspect?.kind === "entity"
        ? inspect.data.id
        : selectedMemberId;

    if (!activeId) return;
    const target = cy.$id(activeId);
    if (!target || target.length === 0) return;

    target.addClass("focused-ring");
    if (isolateMode) {
      const hood = target.closedNeighborhood();
      cy.elements().not(hood).addClass("dimmed");
      hood.addClass("highlighted");
    }
  }, [inspect, selectedMemberId, isolateMode, elements]);

  // Also sync inspect card when selected from bottom drawer
  useEffect(() => {
    if (selectedMemberId && memberMap.has(selectedMemberId)) {
      const m = memberMap.get(selectedMemberId)!;
      setInspect({ kind: "member", data: m });
      const cy = cyRef.current;
      if (cy) {
        const node = cy.$id(selectedMemberId);
        if (node && node.length > 0) {
          cy.animate({ center: { eles: node }, duration: 280 });
        }
      }
    }
  }, [selectedMemberId, memberMap]);

  const hasBurstEdges = ring.graph.edges.some((e) => e.kind.startsWith("burst_"));
  const hasDevices = ring.graph.entities.some((e) => e.kind === "device");
  const hasSims = ring.graph.entities.some((e) => e.kind === "sim");
  const hasAccounts = ring.graph.entities.some((e) => e.kind === "account");
  const hasPersons = ring.graph.entities.some((e) => e.kind === "person");

  return (
    <div className="flex h-full flex-col gap-2.5">
      {/* Recessed Dark-Glass Graph Viewport */}
      <div className="oled-screen relative flex min-h-[430px] flex-1 flex-col overflow-hidden rounded-xl">
        <div className="oled-grid absolute inset-0 opacity-75" />
        <div className="oled-glass-sheen absolute inset-0" />

        {/* Viewport Top Overlay Bar */}
        <div className="relative z-10 flex flex-wrap items-center justify-between gap-2 border-b border-white/10 bg-[#0c1016]/80 px-3 py-2 backdrop-blur-sm">
          <div className="flex items-center gap-2">
            <Network className="h-3.5 w-3.5 text-amber-400" />
            <span className="oled-label">Link Topology · {ring.ring_id}</span>
            {ring.graph_capped ? (
              <span className="rounded border border-amber-400/40 bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-300">
                Top 40 of {ring.members_count} shown
              </span>
            ) : null}
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setLayoutMode((m) => (m === "concentric" ? "cose" : "concentric"))}
              title="Switch graph layout (Radial vs Force)"
              className="tactile-btn rounded-md px-2 py-1 text-[10.5px]"
            >
              <RefreshCw className="h-3 w-3" />
              {layoutMode === "concentric" ? "Force" : "Radial"}
            </button>
            <button
              type="button"
              onClick={() => cyRef.current?.zoom(Math.min(3, (cyRef.current?.zoom() ?? 1) * 1.25))}
              title="Zoom in"
              aria-label="Zoom in"
              className="tactile-btn rounded-md p-1.5"
            >
              <Plus className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => cyRef.current?.zoom(Math.max(0.35, (cyRef.current?.zoom() ?? 1) / 1.25))}
              title="Zoom out"
              aria-label="Zoom out"
              className="tactile-btn rounded-md p-1.5"
            >
              <Minus className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => cyRef.current?.fit(undefined, 32)}
              title="Fit ring to screen"
              aria-label="Fit to screen"
              className="tactile-btn rounded-md p-1.5"
            >
              <Maximize2 className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        {/* Cytoscape Canvas */}
        <div ref={containerRef} className="relative z-[1] min-h-[340px] w-full flex-1 cursor-grab active:cursor-grabbing" />

        {/* Hover Tooltip */}
        {hover ? (
          <div
            className="pointer-events-none absolute z-30 max-w-[240px] rounded-lg border border-white/20 bg-[#0d121a]/95 px-2.5 py-1.5 shadow-xl backdrop-blur-md"
            style={{
              left: Math.min(Math.max(12, hover.x + 14), 380),
              top: Math.max(54, hover.y - 12),
            }}
          >
            <div className="flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full" style={{ background: hover.accent }} />
              <span className="truncate text-[11.5px] font-semibold text-slate-100">{hover.title}</span>
            </div>
            <div className="font-mono-tech mt-0.5 text-[10.5px] text-slate-300">{hover.subtitle}</div>
          </div>
        ) : null}

        {/* Click-to-Inspect Overlay Card */}
        {inspect ? (
          <div className="absolute right-3 bottom-3 left-3 z-20 rounded-xl border border-amber-400/35 bg-[#0e141d]/95 p-3 shadow-2xl backdrop-blur-md sm:left-auto sm:w-[310px]">
            <div className="flex items-start justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <Crosshair className="h-3.5 w-3.5 text-amber-400" />
                <span className="oled-label text-amber-300">
                  {inspect.kind === "member"
                    ? "Selected Application"
                    : inspect.kind === "entity"
                    ? inspect.data.label
                    : "Link Detail"}
                </span>
              </div>
              <button
                type="button"
                onClick={() => {
                  setInspect(null);
                  onSelectMember(null);
                }}
                aria-label="Close inspector"
                className="cursor-pointer rounded p-0.5 text-slate-400 hover:bg-white/10 hover:text-white"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>

            {inspect.kind === "member" ? (
              <div className="mt-2 space-y-1.5 text-[11.5px]">
                <div className="flex items-baseline justify-between gap-2">
                  <span className="font-semibold text-white">{inspect.data.name}</span>
                  <span
                    className={`font-mono-tech rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                      inspect.data.flagged
                        ? "bg-red-500/20 text-red-300 border border-red-400/40"
                        : inspect.data.backstop
                        ? "bg-amber-500/20 text-amber-300 border border-amber-400/40"
                        : "bg-slate-600/30 text-slate-300 border border-slate-500/40"
                    }`}
                  >
                    {(inspect.data.fraud_score * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="font-mono-tech flex items-center justify-between text-[10.5px] text-slate-400">
                  <span>{inspect.data.application_id}</span>
                  <span>{formatTimestamp(inspect.data.ts)}</span>
                </div>
                <div className="grid grid-cols-2 gap-1.5 border-t border-white/10 pt-1.5 text-[10.5px]">
                  <div>
                    <div className="text-slate-400">Loan Amount</div>
                    <div className="font-mono-tech font-semibold text-slate-100">{formatINR(inspect.data.amount)}</div>
                  </div>
                  <div>
                    <div className="text-slate-400">Channel / PIN</div>
                    <div className="font-mono-tech text-slate-100">
                      {inspect.data.channel} · {inspect.data.pin_code || "—"}
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-400">Device</div>
                    <CopyHash value={inspect.data.device_id} head={5} tail={4} dark />
                  </div>
                  <div>
                    <div className="text-slate-400">Payout Acct</div>
                    <CopyHash value={inspect.data.payout_account_hash} head={5} tail={4} dark />
                  </div>
                </div>
                <div className="flex items-center justify-between border-t border-white/10 pt-1.5 text-[10px] text-slate-400">
                  <span>
                    Pass-1: <b className="font-mono-tech text-slate-200">{(inspect.data.p1_score * 100).toFixed(1)}%</b>
                  </span>
                  <span>
                    τ cutoff: <b className="font-mono-tech text-amber-300">{(tau * 100).toFixed(1)}%</b>
                  </span>
                </div>
              </div>
            ) : inspect.kind === "entity" ? (
              <div className="mt-2 space-y-1.5 text-[11.5px]">
                <div className="flex items-center justify-between">
                  <span className="text-slate-300">Linked applicants</span>
                  <span className="font-mono-tech font-semibold text-white">{inspect.data.count}</span>
                </div>
                <div>
                  <div className="mb-1 text-[10px] text-slate-400">Identifier (click to copy)</div>
                  <CopyHash value={inspect.data.rawValue} head={10} tail={6} dark />
                </div>
                <p className="text-[10.5px] leading-relaxed text-slate-400">
                  Toggle <b className="text-slate-200">Isolate Node</b> below to dim unrelated nodes and trace every applicant attached here.
                </p>
              </div>
            ) : (
              <div className="mt-2 space-y-1 text-[11.5px]">
                <div className="font-semibold text-white">{inspect.data.label}</div>
                <div className="font-mono-tech text-[10.5px] text-slate-300">
                  {inspect.data.source} ↔ {inspect.data.target}
                </div>
                {inspect.data.deltaMins !== undefined ? (
                  <div className="text-[10.5px] text-amber-300">
                    Arrived {inspect.data.deltaMins} min apart (within 6 hr burst cap)
                  </div>
                ) : null}
              </div>
            )}
          </div>
        ) : null}

        {/* Legend Strip Inside Viewport Bottom */}
        <div className="relative z-10 flex flex-wrap items-center gap-x-4 gap-y-1.5 border-t border-white/10 bg-[#0b0f15]/90 px-3 py-2 text-[10.5px] text-slate-300">
          <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
            <span className="h-2.5 w-2.5 shrink-0 rounded-full bg-red-500 ring-1 ring-red-200" />
            Flagged ≥ τ
          </span>
          <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
            <span className="h-2.5 w-2.5 shrink-0 rounded-full bg-slate-400 ring-1 ring-slate-200" />
            Linked (&lt; τ)
          </span>
          {hasDevices ? (
            <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
              <span className="h-2.5 w-2.5 shrink-0 rounded-[3px] bg-orange-500" />
              Device
            </span>
          ) : null}
          {hasSims ? (
            <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
              <span className="h-2.5 w-2.5 shrink-0 rotate-45 bg-violet-500" />
              SIM
            </span>
          ) : null}
          {hasAccounts ? (
            <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
              <span className="h-2.5 w-2.5 shrink-0 rounded-sm bg-emerald-500" />
              Account
            </span>
          ) : null}
          {hasPersons ? (
            <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
              <span className="h-2.5 w-2.5 shrink-0 rounded-sm bg-sky-400" />
              Person
            </span>
          ) : null}
          {hasBurstEdges ? (
            <span className="inline-flex items-center gap-1.5 whitespace-nowrap text-amber-300">
              <span className="w-3.5 shrink-0 border-t-2 border-dashed border-amber-400" />
              Time/PIN Burst
            </span>
          ) : null}
        </div>
      </div>

      {/* Physical Toggle Control Bank */}
      <div className="chassis-module flex flex-wrap items-center gap-x-4 gap-y-2 rounded-xl px-3.5 py-2">
        <span className="etched-label mr-1">Layers</span>
        {hasDevices ? (
          <ToggleSwitch label="Device" checked={showDevice} onChange={setShowDevice} ledColor="amber" size="xs" />
        ) : null}
        {hasSims ? (
          <ToggleSwitch label="SIM" checked={showSim} onChange={setShowSim} ledColor="violet" size="xs" />
        ) : null}
        {hasAccounts ? (
          <ToggleSwitch label="Account" checked={showAccount} onChange={setShowAccount} ledColor="emerald" size="xs" />
        ) : null}
        {hasPersons ? (
          <ToggleSwitch label="Person" checked={showPerson} onChange={setShowPerson} ledColor="cyan" size="xs" />
        ) : null}
        {hasBurstEdges ? (
          <ToggleSwitch label="Burst Links" checked={showBurst} onChange={setShowBurst} ledColor="amber" size="xs" />
        ) : null}
        <span className="h-4 w-px bg-stone-400/60" />
        <ToggleSwitch label="Edge Labels" checked={showEdgeLabels} onChange={setShowEdgeLabels} ledColor="cyan" size="xs" />
        <ToggleSwitch label="Isolate Node" checked={isolateMode} onChange={setIsolateMode} ledColor="crimson" size="xs" />
      </div>
    </div>
  );
}
