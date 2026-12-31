export const EXPECTED_INPUT_COLUMNS = [
  "application_id",
  "ts",
  "name",
  "dob",
  "pin_code",
  "device_id",
  "sim_hash",
  "payout_account_hash",
  "ifsc",
  "amount",
  "channel",
] as const;

const PLACEHOLDERS = new Set([
  "",
  "unknown",
  "none",
  "null",
  "na",
  "n/a",
  "nan",
  "nil",
  "-",
  "--",
]);

const ID_COLS = ["device_id", "sim_hash", "payout_account_hash", "ifsc", "pin_code"];

export const MAX_UPLOAD_MB = 15;
export const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;

export const EXPECTED_LABEL_COLUMNS = ["application_id", "ring_id"] as const;
export const OPTIONAL_LABEL_COLUMNS = ["is_fraud", "attack_family"] as const;

export interface LabelsValidationReport {
  fileName: string;
  fileSizeBytes: number;
  rowCount: number;
  detectedColumns: string[];
  missingColumns: string[];
  hasRingColumn: boolean;
  hasIsFraudColumn: boolean;
  hasFamilyColumn: boolean;
  formatLabel: string;
  duplicateIds: number;
  blankIds: number;
  invalidIsFraudValues: number;
  overlapCount: number | null;
  unknownIdsCount: number;
  oversized: boolean;
  isValid: boolean;
  issues: string[];
}

export interface CsvValidationReport {
  fileName: string;
  fileSizeBytes: number;
  rowCount: number;
  applicationIds: string[];
  detectedColumns: string[];
  missingColumns: string[];
  extraColumns: string[];
  duplicateIds: number;
  blankIds: number;
  badTimestamps: number;
  badAmounts: number;
  placeholderIds: number;
  encodingNote: string;
  hasBom: boolean;
  hasBrokenQuotes: boolean;
  oversized: boolean;
  isValid: boolean;
  sampleRows: Record<string, string>[];
  repairNotes: string[];
  fixInstructions: string[];
  readyForBridge: boolean;
}

function parseCsvLine(line: string): { fields: string[]; brokenQuote: boolean } {
  const fields: string[] = [];
  let cur = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === "," && !inQuotes) {
      fields.push(cur);
      cur = "";
    } else {
      cur += ch;
    }
  }
  fields.push(cur);
  return { fields, brokenQuote: inQuotes };
}

function isValidTimestamp(val: string): boolean {
  const trimmed = val.trim();
  if (!trimmed || !/^\d/.test(trimmed)) return false;
  const parsed = Date.parse(trimmed);
  if (!Number.isNaN(parsed)) {
    const y = new Date(parsed).getUTCFullYear();
    return y >= 1990 && y <= 2100;
  }
  // Allow DD-MM-YYYY HH:MM fallback
  const m = trimmed.match(/^(\d{2})[-/](\d{2})[-/](\d{4})/);
  if (m) {
    const y = Number(m[3]);
    return y >= 1990 && y <= 2100;
  }
  return false;
}

export function validateApplicationCsv(
  fileName: string,
  fileSizeBytes: number,
  rawText: string
): CsvValidationReport {
  const hasBom = rawText.charCodeAt(0) === 0xfeff;
  const cleanedText = rawText.replace(/^\uFEFF/, "").replace(/\0/g, "");
  const lines = cleanedText
    .split(/\r?\n/)
    .map((l) => l)
    .filter((l) => l.trim().length > 0);

  if (lines.length === 0) {
    return {
      fileName,
      fileSizeBytes,
      rowCount: 0,
      applicationIds: [],
      detectedColumns: [],
      missingColumns: [...EXPECTED_INPUT_COLUMNS],
      extraColumns: [],
      duplicateIds: 0,
      blankIds: 0,
      badTimestamps: 0,
      badAmounts: 0,
      placeholderIds: 0,
      encodingNote: hasBom ? "UTF-8 with BOM" : "UTF-8",
      hasBom,
      hasBrokenQuotes: false,
      oversized: fileSizeBytes > MAX_UPLOAD_BYTES,
      isValid: false,
      sampleRows: [],
      repairNotes: ["File is empty — ps02_v3 requires at least 1 data row."],
      fixInstructions: ["Export a CSV with the 11-column header and at least one application row, or click 'Download Sample CSV'."],
      readyForBridge: false,
    };
  }

  const headerRes = parseCsvLine(lines[0]);
  const detectedColumns = headerRes.fields.map((c) => c.trim().replace(/^"|"$/g, "").toLowerCase());
  const detectedSet = new Set(detectedColumns);
  const expectedSet = new Set<string>(EXPECTED_INPUT_COLUMNS);

  const missingColumns = EXPECTED_INPUT_COLUMNS.filter((c) => !detectedSet.has(c));
  const extraColumns = detectedColumns.filter((c) => c && !expectedSet.has(c));

  const colIndex = new Map<string, number>();
  detectedColumns.forEach((c, idx) => {
    if (!colIndex.has(c)) colIndex.set(c, idx);
  });

  const seenIds = new Set<string>();
  let duplicateIds = 0;
  let blankIds = 0;
  let badTimestamps = 0;
  let badAmounts = 0;
  let placeholderIds = 0;
  let brokenQuotesCount = headerRes.brokenQuote ? 1 : 0;
  const sampleRows: Record<string, string>[] = [];

  for (let i = 1; i < lines.length; i++) {
    const { fields, brokenQuote } = parseCsvLine(lines[i]);
    if (brokenQuote) brokenQuotesCount++;

    const getVal = (col: string) => {
      const idx = colIndex.get(col);
      return idx !== undefined && idx < fields.length ? fields[idx].trim() : "";
    };

    if (colIndex.has("application_id")) {
      const id = getVal("application_id");
      if (!id) {
        blankIds++;
      } else if (seenIds.has(id)) {
        duplicateIds++;
      } else {
        seenIds.add(id);
      }
    }

    if (colIndex.has("ts") && !isValidTimestamp(getVal("ts"))) {
      badTimestamps++;
    }

    if (colIndex.has("amount")) {
      const amtText = getVal("amount").replace(/₹|inr|rs\.?|,|\s/gi, "");
      const num = Number(amtText);
      if (!amtText || Number.isNaN(num) || !Number.isFinite(num) || num < 0 || num > 1e12) {
        badAmounts++;
      }
    }

    for (const col of ID_COLS) {
      if (colIndex.has(col)) {
        const v = getVal(col).toLowerCase();
        if (v && PLACEHOLDERS.has(v)) placeholderIds++;
      }
    }

    if (sampleRows.length < 5) {
      const rowObj: Record<string, string> = {};
      for (const col of EXPECTED_INPUT_COLUMNS) {
        rowObj[col] = getVal(col);
      }
      sampleRows.push(rowObj);
    }
  }

  const repairNotes: string[] = [];
  if (missingColumns.length > 0) {
    repairNotes.push(`Missing column(s) would be added blank: ${missingColumns.join(", ")}`);
  }
  if (extraColumns.length > 0) {
    repairNotes.push(`Extra column(s) ignored safely: ${extraColumns.join(", ")}`);
  }
  if (duplicateIds + blankIds > 0) {
    repairNotes.push(
      `${duplicateIds + blankIds} duplicate or blank application_id(s) would be disambiguated internally (output preserves supplied order/IDs).`
    );
  }
  if (badTimestamps > 0) {
    repairNotes.push(
      `${badTimestamps} blank or unreadable timestamp(s) would be placed after the last valid date, 1 day apart (zero fake bursts).`
    );
  }
  if (badAmounts > 0) {
    repairNotes.push(`${badAmounts} unreadable, negative, or huge amount(s) would be coerced to 0.`);
  }
  if (placeholderIds > 0) {
    repairNotes.push(`${placeholderIds} placeholder ID string(s) (e.g. "unknown", "N/A", "null") would be normalized to blank.`);
  }
  if (brokenQuotesCount > 0) {
    repairNotes.push(`${brokenQuotesCount} row(s) contain broken quoting — ps02_v3 falls back to quote-safe parsing.`);
  }
  if (hasBom) {
    repairNotes.push("UTF-8 BOM detected and stripped cleanly.");
  }

  const oversized = fileSizeBytes > MAX_UPLOAD_BYTES;
  const rowCount = Math.max(0, lines.length - 1);
  const fixInstructions: string[] = [];
  if (oversized) {
    fixInstructions.push(`File exceeds the ${MAX_UPLOAD_MB} MB upload cap. Split into a smaller batch (5k rows is ~0.7 MB).`);
  }
  if (rowCount === 0) {
    fixInstructions.push("Add at least 1 application row below the header line.");
  }
  if (missingColumns.length > 0) {
    fixInstructions.push(`Add the missing header column(s) exactly as named: ${missingColumns.join(", ")}.`);
  }
  if (badTimestamps > 0) {
    fixInstructions.push("Use ISO-8601 (YYYY-MM-DDTHH:MM:SS) or DD-MM-YYYY HH:MM timestamps (invalid rows will otherwise be auto-imputed after the latest valid date).");
  }
  if (badAmounts > 0) {
    fixInstructions.push("Use plain numeric INR loan amounts (invalid/negative values are coerced to 0 by run.py).");
  }

  const isValid = !oversized && rowCount > 0 && missingColumns.length === 0;

  return {
    fileName,
    fileSizeBytes,
    rowCount,
    applicationIds: Array.from(seenIds),
    detectedColumns,
    missingColumns,
    extraColumns,
    duplicateIds,
    blankIds,
    badTimestamps,
    badAmounts,
    placeholderIds,
    encodingNote: hasBom ? "UTF-8 with BOM" : "UTF-8",
    hasBom,
    hasBrokenQuotes: brokenQuotesCount > 0,
    oversized,
    isValid,
    sampleRows,
    repairNotes,
    fixInstructions,
    readyForBridge: isValid,
  };
}

/**
 * Validates optional labels.csv.
 * Supports BOTH:
 *  - Fraud-only ring lists: application_id, ring_id (honest apps omitted — fewer rows than applications.csv!)
 *  - Full tables: application_id, is_fraud [, ring_id, attack_family]
 * Never rejects labels.csv simply for having fewer rows than applications.csv.
 */
export function validateLabelsCsv(
  fileName: string,
  fileSizeBytes: number,
  rawText: string,
  applicationIds?: string[] | null
): LabelsValidationReport {
  const cleanedText = rawText.replace(/^\uFEFF/, "").replace(/\0/g, "");
  const lines = cleanedText
    .split(/\r?\n/)
    .filter((l) => l.trim().length > 0);
  const oversized = fileSizeBytes > MAX_UPLOAD_BYTES;
  const issues: string[] = [];

  if (lines.length === 0) {
    return {
      fileName,
      fileSizeBytes,
      rowCount: 0,
      detectedColumns: [],
      missingColumns: ["application_id", "ring_id"],
      hasRingColumn: false,
      hasIsFraudColumn: false,
      hasFamilyColumn: false,
      formatLabel: "Empty file",
      duplicateIds: 0,
      blankIds: 0,
      invalidIsFraudValues: 0,
      overlapCount: null,
      unknownIdsCount: 0,
      oversized,
      isValid: false,
      issues: ["labels.csv is empty — include header application_id,ring_id (or application_id,is_fraud) and at least one row."],
    };
  }

  const headerRes = parseCsvLine(lines[0]);
  const detectedColumns = headerRes.fields.map((c) => c.trim().replace(/^"|"$/g, "").toLowerCase());
  const detectedSet = new Set(detectedColumns);
  const hasIdColumn = detectedSet.has("application_id");
  const hasRingColumn = detectedSet.has("ring_id");
  const hasIsFraudColumn = detectedSet.has("is_fraud");
  const hasFamilyColumn = detectedSet.has("attack_family");

  const missingColumns: string[] = [];
  if (!hasIdColumn) missingColumns.push("application_id");
  if (!hasRingColumn && !hasIsFraudColumn) missingColumns.push("ring_id");

  const idIdx = detectedColumns.indexOf("application_id");
  const yIdx = detectedColumns.indexOf("is_fraud");
  const seen = new Set<string>();
  let duplicateIds = 0;
  let blankIds = 0;
  let invalidIsFraudValues = 0;

  for (let i = 1; i < lines.length; i++) {
    const { fields } = parseCsvLine(lines[i]);
    if (idIdx >= 0) {
      const id = (fields[idIdx] ?? "").trim();
      if (!id) blankIds++;
      else if (seen.has(id)) duplicateIds++;
      else seen.add(id);
    }
    if (hasIsFraudColumn && yIdx >= 0) {
      const y = (fields[yIdx] ?? "").trim();
      if (y !== "0" && y !== "1") invalidIsFraudValues++;
    }
  }

  const rowCount = Math.max(0, lines.length - 1);
  let overlapCount: number | null = null;
  let unknownIdsCount = 0;

  if (applicationIds && applicationIds.length > 0 && hasIdColumn) {
    const appSet = new Set(applicationIds);
    overlapCount = 0;
    for (const id of seen) {
      if (appSet.has(id)) overlapCount++;
      else unknownIdsCount++;
    }
  }

  if (oversized) issues.push(`labels.csv exceeds the ${MAX_UPLOAD_MB} MB limit.`);
  if (missingColumns.length > 0) {
    issues.push(
      `Missing required column(s): ${missingColumns.join(", ")}. Expected 'application_id' + 'ring_id' (fraud-only) or 'application_id' + 'is_fraud'.`
    );
  }
  if (rowCount === 0) issues.push("No data rows found in labels.csv.");
  if (blankIds > 0) issues.push(`${blankIds} blank application_id value(s) detected.`);
  if (duplicateIds > 0) issues.push(`${duplicateIds} duplicate application_id(s) detected.`);
  if (invalidIsFraudValues > 0) {
    issues.push(`${invalidIsFraudValues} row(s) have is_fraud values other than 0 or 1.`);
  }
  if (overlapCount !== null && overlapCount === 0) {
    issues.push(
      "Zero application_ids in labels.csv overlap with applications.csv. Check that both files belong to the same dataset."
    );
  } else if (unknownIdsCount > 0) {
    issues.push(
      `${unknownIdsCount} application_id(s) in labels.csv do not appear in applications.csv (labels must be a subset of applications.csv IDs).`
    );
  }

  const isSparse =
    !hasIsFraudColumn ||
    (applicationIds && applicationIds.length > 0 && rowCount < applicationIds.length);
  const formatLabel = isSparse
    ? hasIsFraudColumn
      ? "Subset with is_fraud"
      : "Fraud-only ring list"
    : "Full-table labels";

  return {
    fileName,
    fileSizeBytes,
    rowCount,
    detectedColumns,
    missingColumns,
    hasRingColumn,
    hasIsFraudColumn,
    hasFamilyColumn,
    formatLabel,
    duplicateIds,
    blankIds,
    invalidIsFraudValues,
    overlapCount,
    unknownIdsCount,
    oversized,
    isValid: issues.length === 0,
    issues,
  };
}
