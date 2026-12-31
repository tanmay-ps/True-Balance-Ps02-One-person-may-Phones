"use client";

import React from "react";

interface AnalogRiskGaugeProps {
  score: number; // 0 to 1
  tau: number; // threshold 0 to 1
  label?: string;
}

const CX = 130;
const CY = 116;
const R = 84;
const START_ANGLE = -122; // degrees from 12 o'clock
const END_ANGLE = 122;

function polar(angleDeg: number, radius: number) {
  const rad = ((angleDeg - 90) * Math.PI) / 180;
  return {
    x: CX + radius * Math.cos(rad),
    y: CY + radius * Math.sin(rad),
  };
}

function arcPath(a0: number, a1: number, radius: number) {
  const p0 = polar(a0, radius);
  const p1 = polar(a1, radius);
  const largeArc = a1 - a0 > 180 ? 1 : 0;
  return `M ${p0.x.toFixed(1)} ${p0.y.toFixed(1)} A ${radius} ${radius} 0 ${largeArc} 1 ${p1.x.toFixed(1)} ${p1.y.toFixed(1)}`;
}

function valueToAngle(v: number) {
  const clamped = Math.max(0, Math.min(1, v));
  return START_ANGLE + clamped * (END_ANGLE - START_ANGLE);
}

export function AnalogRiskGauge({ score, tau, label = "Peak Ring Risk" }: AnalogRiskGaugeProps) {
  const clamped = Math.max(0, Math.min(1, score));
  const needleDeg = valueToAngle(clamped);
  const tauDeg = valueToAngle(tau);
  const tauOuter = polar(tauDeg, R + 12);
  const tauInner = polar(tauDeg, R - 11);

  const ticks = Array.from({ length: 21 }, (_, i) => {
    const val = i / 20;
    const deg = valueToAngle(val);
    const isMajor = i % 5 === 0;
    const outer = polar(deg, R + 3);
    const inner = polar(deg, isMajor ? R - 10 : R - 5);
    const lbl = isMajor ? polar(deg, R - 23) : null;
    return { val, deg, isMajor, outer, inner, lbl };
  });

  const statusText =
    clamped >= 0.75
      ? "CRITICAL RISK"
      : clamped >= 0.45
      ? "HIGH RISK"
      : clamped >= tau
      ? "FLAGGED ≥ τ"
      : "BELOW THRESHOLD";

  const statusColor =
    clamped >= 0.75
      ? "#f87171"
      : clamped >= 0.45
      ? "#fbbf24"
      : clamped >= tau
      ? "#fb923c"
      : "#34d399";

  return (
    <div className="oled-screen overflow-hidden rounded-xl p-3">
      <div className="oled-glass-sheen absolute inset-0" />
      <div className="relative flex items-center justify-between">
        <span className="oled-label">{label}</span>
        <span
          className="font-mono-tech rounded px-1.5 py-0.5 text-[10px] font-semibold tracking-wider"
          style={{
            color: statusColor,
            background: "rgba(255,255,255,0.05)",
            border: `1px solid ${statusColor}44`,
          }}
        >
          {statusText}
        </span>
      </div>

      <div className="relative mt-1 flex flex-col items-center">
        <svg viewBox="0 0 260 198" className="h-auto w-full max-w-[270px]" role="img" aria-label={`Risk score ${(clamped * 100).toFixed(1)} percent`}>
          <defs>
            <linearGradient id="gauge-arc-grad" x1="0%" y1="100%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="#10b981" />
              <stop offset="28%" stopColor="#eab308" />
              <stop offset="60%" stopColor="#f97316" />
              <stop offset="100%" stopColor="#ef4444" />
            </linearGradient>
            <radialGradient id="dial-face" cx="50%" cy="62%" r="65%">
              <stop offset="0%" stopColor="#1f2735" />
              <stop offset="70%" stopColor="#10151d" />
              <stop offset="100%" stopColor="#080b10" />
            </radialGradient>
            <radialGradient id="brass-cap" cx="35%" cy="32%" r="70%">
              <stop offset="0%" stopColor="#f3dfa5" />
              <stop offset="55%" stopColor="#c59c4a" />
              <stop offset="100%" stopColor="#6f5220" />
            </radialGradient>
            <filter id="needle-shadow" x="-30%" y="-30%" width="160%" height="160%">
              <feDropShadow dx="0" dy="2" stdDeviation="2.5" floodColor="#000000" floodOpacity="0.7" />
            </filter>
          </defs>

          {/* Outer machined bezel track */}
          <path
            d={arcPath(START_ANGLE, END_ANGLE, R + 6)}
            fill="none"
            stroke="#1f2733"
            strokeWidth="14"
            strokeLinecap="round"
          />

          {/* Subtle dial background */}
          <circle cx={CX} cy={CY} r={R - 8} fill="url(#dial-face)" opacity="0.75" />

          {/* Colored risk zone arc */}
          <path
            d={arcPath(START_ANGLE, valueToAngle(tau), R + 6)}
            fill="none"
            stroke="#10b981"
            strokeWidth="7"
            strokeLinecap="round"
            opacity="0.85"
          />
          <path
            d={arcPath(valueToAngle(tau), valueToAngle(0.5), R + 6)}
            fill="none"
            stroke="#f59e0b"
            strokeWidth="7"
            opacity="0.9"
          />
          <path
            d={arcPath(valueToAngle(0.5), valueToAngle(0.75), R + 6)}
            fill="none"
            stroke="#f97316"
            strokeWidth="7"
            opacity="0.92"
          />
          <path
            d={arcPath(valueToAngle(0.75), END_ANGLE, R + 6)}
            fill="none"
            stroke="#ef4444"
            strokeWidth="7"
            strokeLinecap="round"
            opacity="0.95"
          />

          {/* Active progress glow arc */}
          <path
            d={arcPath(START_ANGLE, needleDeg, R - 2)}
            fill="none"
            stroke={statusColor}
            strokeWidth="2.4"
            opacity="0.65"
            style={{ transition: "all 480ms cubic-bezier(0.22, 1, 0.36, 1)" }}
          />

          {/* Tick marks */}
          {ticks.map((t) => (
            <g key={t.val}>
              <line
                x1={t.inner.x}
                y1={t.inner.y}
                x2={t.outer.x}
                y2={t.outer.y}
                stroke={t.isMajor ? "#cbd5e1" : "#4b5563"}
                strokeWidth={t.isMajor ? 1.8 : 1}
              />
              {t.lbl ? (
                <text
                  x={t.lbl.x}
                  y={t.lbl.y + 3.5}
                  textAnchor="middle"
                  fill="#94a3b8"
                  fontSize="9"
                  className="font-mono-tech"
                >
                  {Math.round(t.val * 100)}
                </text>
              ) : null}
            </g>
          ))}

          {/* Decision threshold τ marker notch */}
          <line
            x1={tauInner.x}
            y1={tauInner.y}
            x2={tauOuter.x}
            y2={tauOuter.y}
            stroke="#fbbf24"
            strokeWidth="2.4"
            strokeLinecap="round"
          />
          <text
            x={tauOuter.x}
            y={tauOuter.y - 6}
            textAnchor="middle"
            fill="#fcd34d"
            fontSize="8.5"
            fontWeight="700"
            className="font-mono-tech"
          >
            τ
          </text>

          {/* Animated physical needle */}
          <g
            transform={`rotate(${needleDeg.toFixed(1)} ${CX} ${CY})`}
            style={{
              transition: "transform 620ms cubic-bezier(0.2, 1.15, 0.32, 1)",
              transformOrigin: `${CX}px ${CY}px`,
            }}
            filter="url(#needle-shadow)"
          >
            <polygon
              points={`${CX - 3.6},${CY + 14} ${CX + 3.6},${CY + 14} ${CX + 1.1},${CY - (R - 9)} ${CX - 1.1},${CY - (R - 9)}`}
              fill="#f97316"
            />
            <polygon
              points={`${CX - 1.2},${CY + 14} ${CX},${CY + 14} ${CX},${CY - (R - 9)} ${CX - 0.6},${CY - (R - 9)}`}
              fill="#fed7aa"
              opacity="0.7"
            />
          </g>

          {/* Center brass pivot cap */}
          <circle cx={CX} cy={CY} r="10.5" fill="#0d1117" stroke="#374151" strokeWidth="1.5" />
          <circle cx={CX} cy={CY} r="7.5" fill="url(#brass-cap)" />
          <circle cx={CX - 2} cy={CY - 2} r="2" fill="#fff7d6" opacity="0.65" />

          {/* Digital readout embedded cleanly below the arc */}
          <text
            x={CX}
            y={CY + 44}
            textAnchor="middle"
            fill="#f8fafc"
            fontSize="24"
            fontWeight="700"
            className="font-mono-tech"
          >
            {(clamped * 100).toFixed(1)}%
          </text>
          <text
            x={CX}
            y={CY + 62}
            textAnchor="middle"
            fill="#94a3b8"
            fontSize="9.5"
            className="font-mono-tech"
          >
            score {clamped.toFixed(4)} · τ {tau.toFixed(3)}
          </text>
        </svg>
      </div>
    </div>
  );
}
