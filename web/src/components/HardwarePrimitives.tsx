"use client";

import React, { useState } from "react";
import { Check, Copy } from "lucide-react";
import { truncateHash } from "@/lib/format";

export function CornerScrew({ className = "" }: { className?: string }) {
  return (
    <span
      aria-hidden="true"
      className={`pointer-events-none inline-flex h-3.5 w-3.5 items-center justify-center rounded-full ${className}`}
      style={{
        background:
          "radial-gradient(circle at 32% 30%, #f1ede5 0%, #c0b9ac 58%, #8f887b 100%)",
        boxShadow:
          "inset 0 1px 1px rgba(255,255,255,0.75), inset 0 -1px 2px rgba(0,0,0,0.35), 0 1px 1px rgba(255,255,255,0.65)",
        border: "1px solid #8a8275",
      }}
    >
      <span
        className="h-[1.5px] w-2 rotate-[-32deg] rounded-full"
        style={{
          background: "#5c574d",
          boxShadow: "0 0.75px 0 rgba(255,255,255,0.45)",
        }}
      />
    </span>
  );
}

export type LedColor = "emerald" | "amber" | "crimson" | "cyan" | "violet" | "off";

const LED_STYLES: Record<LedColor, { core: string; glow: string; ring: string }> = {
  emerald: {
    core: "radial-gradient(circle at 35% 32%, #a7f3d0 0%, #10b981 55%, #047857 100%)",
    glow: "0 0 8px rgba(16, 185, 129, 0.85), 0 0 16px rgba(16, 185, 129, 0.4)",
    ring: "#065f46",
  },
  amber: {
    core: "radial-gradient(circle at 35% 32%, #fef08a 0%, #f59e0b 58%, #b45309 100%)",
    glow: "0 0 8px rgba(245, 158, 11, 0.85), 0 0 16px rgba(245, 158, 11, 0.4)",
    ring: "#92400e",
  },
  crimson: {
    core: "radial-gradient(circle at 35% 32%, #fecaca 0%, #ef4444 58%, #991b1b 100%)",
    glow: "0 0 9px rgba(239, 68, 68, 0.9), 0 0 18px rgba(239, 68, 68, 0.45)",
    ring: "#7f1d1d",
  },
  cyan: {
    core: "radial-gradient(circle at 35% 32%, #e0f2fe 0%, #38bdf8 58%, #0369a1 100%)",
    glow: "0 0 8px rgba(56, 189, 248, 0.85), 0 0 15px rgba(56, 189, 248, 0.35)",
    ring: "#075985",
  },
  violet: {
    core: "radial-gradient(circle at 35% 32%, #ede9fe 0%, #8b5cf6 58%, #5b21b6 100%)",
    glow: "0 0 8px rgba(139, 92, 246, 0.85), 0 0 15px rgba(139, 92, 246, 0.35)",
    ring: "#4c1d95",
  },
  off: {
    core: "radial-gradient(circle at 35% 32%, #525965 0%, #2d323a 70%, #1b1f25 100%)",
    glow: "none",
    ring: "#181c22",
  },
};

export function LedDot({
  color,
  size = "sm",
  pulse = false,
  title,
}: {
  color: LedColor;
  size?: "xs" | "sm" | "md";
  pulse?: boolean;
  title?: string;
}) {
  const s = LED_STYLES[color];
  const dim = size === "xs" ? "h-2 w-2" : size === "md" ? "h-3.5 w-3.5" : "h-2.5 w-2.5";
  return (
    <span
      title={title}
      className={`inline-flex shrink-0 items-center justify-center rounded-full p-[1.5px] ${pulse ? "led-pulse" : ""}`}
      style={{
        background: "linear-gradient(145deg, #2b3038 0%, #5b626c 100%)",
        boxShadow: "inset 0 1px 2px rgba(0,0,0,0.65), 0 1px 0 rgba(255,255,255,0.5)",
      }}
    >
      <span
        className={`block rounded-full ${dim}`}
        style={{
          background: s.core,
          boxShadow: `${s.glow}, inset 0 -1px 1px ${s.ring}`,
        }}
      />
    </span>
  );
}

export function LcdReadout({
  label,
  value,
  sublabel,
  tone = "neutral",
}: {
  label: string;
  value: string;
  sublabel?: string;
  tone?: "neutral" | "emerald" | "amber" | "crimson" | "cyan";
}) {
  const valueClass =
    tone === "emerald"
      ? "text-emerald-300"
      : tone === "amber"
      ? "text-amber-300"
      : tone === "crimson"
      ? "text-red-300"
      : tone === "cyan"
      ? "text-sky-300"
      : "text-slate-100";

  const ledColor: LedColor =
    tone === "emerald"
      ? "emerald"
      : tone === "amber"
      ? "amber"
      : tone === "crimson"
      ? "crimson"
      : tone === "cyan"
      ? "cyan"
      : "off";

  return (
    <div className="oled-screen overflow-hidden rounded-lg px-3 py-2.5">
      <div className="oled-glass-sheen absolute inset-0" />
      <div className="relative flex items-center justify-between gap-2">
        <span className="oled-label truncate">{label}</span>
        {tone !== "neutral" ? <LedDot color={ledColor} size="xs" /> : null}
      </div>
      <div
        className={`font-mono-tech relative mt-1 text-lg font-semibold leading-tight tracking-tight sm:text-[1.28rem] ${valueClass}`}
        style={{ textShadow: "0 0 12px rgba(148, 197, 255, 0.16)" }}
      >
        {value}
      </div>
      {sublabel ? (
        <div className="relative mt-0.5 truncate text-[11px] text-slate-400">{sublabel}</div>
      ) : null}
    </div>
  );
}

export function ToggleSwitch({
  label,
  checked,
  onChange,
  ledColor = "emerald",
  size = "sm",
}: {
  label: string;
  checked: boolean;
  onChange: (next: boolean) => void;
  ledColor?: LedColor;
  size?: "xs" | "sm";
}) {
  const trackW = size === "xs" ? "w-9 h-[19px]" : "w-10 h-[21px]";
  const knobSize = size === "xs" ? "h-[13px] w-[15px]" : "h-[15px] w-[17px]";
  const shift = checked ? (size === "xs" ? "translate-x-[17px]" : "translate-x-[19px]") : "translate-x-[2px]";

  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
      className="group inline-flex cursor-pointer items-center gap-2 select-none"
    >
      <span
        className={`relative inline-flex shrink-0 items-center rounded-full border transition-colors ${trackW}`}
        style={{
          background: checked
            ? "linear-gradient(180deg, #1b2430 0%, #2a3647 100%)"
            : "linear-gradient(180deg, #a69f92 0%, #bcb6a9 100%)",
          borderColor: checked ? "#10161e" : "#888072",
          boxShadow:
            "inset 0 2px 4px rgba(0,0,0,0.42), 0 1px 0 rgba(255,255,255,0.65)",
        }}
      >
        <span
          className={`pointer-events-none inline-flex items-center justify-center rounded-full transition-transform duration-150 ${knobSize} ${shift}`}
          style={{
            background: "linear-gradient(180deg, #fcfaf5 0%, #d8d1c2 100%)",
            boxShadow:
              "inset 0 1px 0 rgba(255,255,255,0.95), 0 1px 3px rgba(0,0,0,0.45)",
            border: "1px solid #8a8275",
          }}
        >
          <span
            className="h-1.5 w-1.5 rounded-full"
            style={{
              background: checked
                ? ledColor === "amber"
                  ? "#f59e0b"
                  : ledColor === "violet"
                  ? "#a78bfa"
                  : ledColor === "cyan"
                  ? "#38bdf8"
                  : ledColor === "crimson"
                  ? "#ef4444"
                  : "#10b981"
                : "#9ca3af",
              boxShadow: checked ? "0 0 5px currentColor" : "none",
            }}
          />
        </span>
      </span>
      <span className="text-[11.5px] font-medium text-slate-700 transition-colors group-hover:text-slate-950">
        {label}
      </span>
    </button>
  );
}

export function CopyHash({
  value,
  head = 6,
  tail = 4,
  dark = false,
}: {
  value: string;
  head?: number;
  tail?: number;
  dark?: boolean;
}) {
  const [copied, setCopied] = useState(false);
  if (!value) {
    return <span className={dark ? "text-slate-500" : "text-slate-400"}>—</span>;
  }

  const handleCopy = (e: React.MouseEvent) => {
    e.stopPropagation();
    navigator.clipboard?.writeText(value).catch(() => {});
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1200);
  };

  return (
    <button
      type="button"
      onClick={handleCopy}
      title={`${value} (click to copy)`}
      className={`font-mono-tech inline-flex cursor-pointer items-center gap-1 rounded px-1.5 py-0.5 text-[11px] transition-colors ${
        dark
          ? "bg-white/5 text-slate-200 hover:bg-white/12 border border-white/10"
          : "bg-stone-200/75 text-slate-700 hover:bg-stone-300/80 border border-stone-300"
      }`}
    >
      <span>{truncateHash(value, head, tail)}</span>
      {copied ? (
        <Check className="h-3 w-3 text-emerald-500" />
      ) : (
        <Copy className="h-2.5 w-2.5 opacity-60" />
      )}
    </button>
  );
}
