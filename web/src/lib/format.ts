export function formatINR(value: number, compact = false): string {
  const n = Math.round(value);
  if (compact) {
    const abs = Math.abs(n);
    const sign = n < 0 ? "-" : "";
    if (abs >= 1_00_00_000) return `${sign}₹${(abs / 1_00_00_000).toFixed(2)} Cr`;
    if (abs >= 1_00_000) return `${sign}₹${(abs / 1_00_000).toFixed(2)} L`;
    if (abs >= 1_000) return `${sign}₹${(abs / 1_000).toFixed(1)}k`;
  }
  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 0,
  }).format(n);
}

export function formatNumber(value: number): string {
  return new Intl.NumberFormat("en-IN").format(Math.round(value));
}

export function formatPct(ratio: number, digits = 1): string {
  return `${(ratio * 100).toFixed(digits)}%`;
}

export function truncateHash(val: string, head = 6, tail = 4): string {
  if (!val) return "—";
  if (val.length <= head + tail + 2) return val;
  return `${val.slice(0, head)}…${val.slice(-tail)}`;
}

export function formatTimestamp(ts: string): string {
  if (!ts) return "—";
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return ts;
  return d.toLocaleString("en-IN", {
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
    hour12: true,
  });
}

export function formatDurationMins(mins: number): string {
  if (mins < 1) return `${Math.max(1, Math.round(mins * 60))} sec`;
  if (mins < 120) return `${mins.toFixed(1)} min`;
  if (mins < 2880) return `${(mins / 60).toFixed(1)} hr`;
  return `${(mins / 1440).toFixed(1)} days`;
}

export const INPUT_FIELD_LABELS: Record<string, { label: string; note: string }> = {
  application_id: { label: "Application ID", note: "Unique loan reference" },
  ts: { label: "Submission Time", note: "Timestamp (IST / ISO-8601)" },
  name: { label: "Applicant Name", note: "Normalized for typos & honorifics" },
  dob: { label: "Date of Birth", note: "DD-MM-YYYY or YYYY-MM-DD" },
  pin_code: { label: "Postal PIN Code", note: "6-digit Indian PIN (grouping only)" },
  device_id: { label: "Device Identifier", note: "Hashed handset token" },
  sim_hash: { label: "SIM Card Hash", note: "90-day recycled-SIM aware" },
  payout_account_hash: { label: "Payout Account Hash", note: "Hashed bank account" },
  ifsc: { label: "Bank Branch IFSC", note: "11-char code (burst context only)" },
  amount: { label: "Requested Amount", note: "Loan value in INR (₹)" },
  channel: { label: "Channel", note: "Android app or web browser" },
};

export const MODE_LABELS = {
  diffused_backfill: {
    short: "Batch + Backfill",
    detail: "Default retrospective scoring (α=0.30 diffusion) with earlier strong-ID backfill & 1% backstop",
    causal: false,
  },
  diffused_strict: {
    short: "Batch + Strict",
    detail: "Batch-diffused scores, but only applications above τ join a ring (no backfill)",
    causal: false,
  },
  causal_backfill: {
    short: "Causal Only",
    detail: "Strictly point-in-time pre-disbursal score — zero lookahead to later applications",
    causal: true,
  },
} as const;

export const HARD_NEG_DISPLAY: Record<string, string> = {
  blank_device: "Blank device IDs",
  cafe_phone: "Cafe / shop phones",
  family_phone: "Family shared phones",
  scheme_day: "Scheme-day crowds",
};
