export type InferenceMode = "diffused_backfill" | "diffused_strict" | "causal_backfill";

export interface DatasetIndexItem {
  id: string;
  label: string;
  short_label: string;
  description: string;
  source_kind: string;
  source_path?: string;
  date_start?: string;
  date_end?: string;
  has_ground_truth?: boolean;
  is_live?: boolean;
  rows_count: number;
  rings_default: number;
  flagged_default: number;
  exposure_blocked: number;
  total_warm_ms: number;
  url: string;
  scores_csv_url: string | null;
  scores_causal_csv_url: string | null;
}

export interface ManifestData {
  version: string;
  lightgbm_version: string;
  tau: number;
  tau_causal: number;
  ring_mode_default: string;
  honest_shared_phone_scale: number;
  ensemble_weights: {
    lightgbm: number;
    ecod: number;
    isolation_forest: number;
  };
  train_seeds: number[];
  feature_count_x1: number;
  feature_count_x2: number;
  input_columns: string[];
  output_columns: string[];
  runtime_limit_ms: number;
  cold_start_ms: number[];
  cold_start_worst_ms: number;
  cold_start_best_ms: number;
  compliance: {
    regulation: string;
    allowed_inputs_count: number;
    forbidden_data_used: boolean;
    raw_ids_as_model_features: boolean;
    graph_edges_policy: string;
    fpr_ceiling_pct: number;
    oof_target_fpr_pct: number;
  };
  datasets: DatasetIndexItem[];
}

export interface RingDriver {
  priority: number;
  signal: string;
  metric: string;
  detail: string;
  severity: "critical" | "high" | "moderate" | "info";
}

export interface GraphEntityNode {
  id: string;
  kind: "device" | "sim" | "account" | "person";
  label: string;
  rawValue: string;
  count: number;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  kind:
    | "device"
    | "sim"
    | "account"
    | "person"
    | "burst_branch"
    | "burst_pin"
    | "burst_cross_pin";
  label: string;
  deltaMins?: number;
}

export interface RingMember {
  application_id: string;
  ts: string;
  name: string;
  dob: string;
  pin_code: string;
  ifsc: string;
  channel: string;
  amount: number;
  device_id: string;
  sim_hash: string;
  payout_account_hash: string;
  res_person_id: string;
  fraud_score: number;
  p1_score: number;
  ecod_score: number;
  iso_score: number;
  flagged: boolean;
  backstop: boolean;
  in_graph: boolean;
}

export interface RingRecord {
  ring_id: string;
  pattern_tag: string;
  risk_tier: "critical" | "high" | "elevated";
  verdict: string;
  members_count: number;
  flagged_count: number;
  backstop_count: number;
  max_score: number;
  mean_score: number;
  total_exposure: number;
  span_mins: number;
  span_label: string;
  min_gap_mins: number;
  median_gap_mins: number;
  first_ts: string;
  last_ts: string;
  night_share: number;
  channels: string[];
  unique_persons: number;
  unique_devices: number;
  unique_sims: number;
  unique_accounts: number;
  unique_pins: number;
  shared_device_count: number;
  shared_sim_count: number;
  shared_account_count: number;
  shared_person_count: number;
  max_branch_surprise: number;
  max_pin_surprise: number;
  max_amt_ratio: number;
  geo_zones_1hr: number;
  graph_capped: boolean;
  drivers: RingDriver[];
  score_mix: {
    lgbm: number;
    ecod: number;
    iso: number;
    diffusion_boost: number;
    p1_peak: number;
    final_peak: number;
  };
  graph: {
    entities: GraphEntityNode[];
    edges: GraphEdge[];
  };
  members: RingMember[];
}

export interface ModeSummary {
  total_applications: number;
  rings_flagged: number;
  high_risk_applications: number;
  flagged_rate_pct: number;
  singleton_flagged: number;
  exposure_blocked: number;
  ring_exposure: number;
  total_portfolio_amount: number;
  backstop_rows: number;
  avg_ring_size: number;
  max_ring_size: number;
}

export interface DatasetModePayload {
  tau: number;
  summary: ModeSummary;
  score_histogram: {
    bin: string;
    mid: number;
    count: number;
    aboveTau: boolean;
  }[];
  rings: RingRecord[];
}

export interface StageTiming {
  stage: string;
  ms: number;
}

export interface PreviewRow {
  application_id: string;
  ts: string;
  name: string;
  pin_code: string;
  channel: string;
  amount: number;
  fraud_score: number;
  ring_id: string;
}

export interface LiveRingStats {
  precision: number | null;
  recall: number | null;
  f1: number | null;
  n_true_rings: number;
  n_pred_rings: number;
  det_any_pct: number | null;
  det_half_pct: number | null;
  pure_rings_pct: number | null;
  clean_in_ring_pct: number | null;
  first_caught: number | null;
  first_total: number | null;
  later_caught: number | null;
  later_total: number | null;
}

export interface LiveModeEval {
  tau: number;
  roc_auc: number | null;
  pr_auc: number | null;
  recall: number | null;
  precision: number | null;
  f1: number | null;
  fpr: number | null;
  fpr_pass: boolean | null;
  ps_score: number | null;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  ring_stats: LiveRingStats | null;
}

export interface LiveFamilyEvalRow {
  family_id: string;
  name: string;
  caught: number;
  total: number;
  recall: number | null;
  rings_hit: number | null;
  rings_total: number | null;
}

export interface LiveFalsePositiveRow {
  application_id: string;
  name: string;
  pin_code: string;
  ifsc: string;
  amount: number;
  fraud_score: number;
  ring_id: string;
}

export interface LiveEvaluationResult {
  ground_truth_source?: string;
  format?: "fraud_only_sparse" | "full_table";
  label_rows_supplied?: number;
  rows_evaluated: number;
  fraud_rows: number;
  clean_rows: number;
  has_ring_labels: boolean;
  has_family_labels: boolean;
  modes: {
    diffused_backfill: LiveModeEval;
    causal_backfill: LiveModeEval;
  };
  family_breakdown: LiveFamilyEvalRow[];
  false_positives: LiveFalsePositiveRow[];
}

export interface DatasetPayload {
  id: string;
  label: string;
  short_label: string;
  description: string;
  source_kind: string;
  source_path?: string;
  date_start?: string;
  date_end?: string;
  has_ground_truth?: boolean;
  gt_note?: string;
  is_live_upload?: boolean;
  rows_count: number;
  schema_columns: string[];
  repair_notes: string[];
  timings_ms: StageTiming[];
  total_warm_ms: number;
  runtime_limit_ms: number;
  scores_csv_url: string | null;
  scores_causal_csv_url: string | null;
  scores_csv_inline?: string;
  scores_causal_csv_inline?: string;
  preview_top30: PreviewRow[];
  modes: Record<InferenceMode, DatasetModePayload>;
  evaluation?: LiveEvaluationResult | null;
}

export interface Seed42ModeMetrics {
  tau: number;
  roc_auc: number;
  pr_auc: number;
  recall: number;
  precision: number;
  f1: number;
  fpr: number;
  ps_score: number;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  first_caught: number;
  first_total: number;
  later_caught: number;
  later_total: number;
  ring_precision: number;
  ring_recall: number;
  ring_f1: number;
  n_true_rings: number;
  n_pred_rings: number;
  det_any_pct: number;
  det_half_pct: number;
  pure_rings_pct: number;
  clean_in_ring_pct: number;
}

export interface FamilyEvalRow {
  family_id: string;
  code: string;
  name: string;
  description: string;
  rows: number;
  caught_diffused: number | null;
  recall_diffused: number | null;
  caught_causal: number | null;
  recall_causal: number | null;
  rings_hit: number | null;
  rings_total: number | null;
  lofo_v3: number | null;
  lofo_scale1: number | null;
}

export interface HardNegativeRow {
  id: string;
  label: string;
  total: number;
  fp_diffused: number;
  fp_rate_diffused_pct: number;
  fp_causal: number;
  fp_rate_causal_pct: number;
}

export interface FeatureImportanceRow {
  raw: string;
  label: string;
  gain_pct: number;
  group: string;
}

export interface UnseenStressRow {
  version: string;
  dataset: string;
  ps: number;
  honest_pct: number;
  status: "PASS" | "FAIL";
  recall: number;
  precision: number;
  ring_f1: number;
  is_stress: boolean;
  honest_breakdown: Record<string, { flagged: number; total: number }> | null;
}

export interface EvaluationData {
  seed42_modes: Record<
    "diffused_backfill" | "diffused_strict" | "causal_backfill" | "causal_strict",
    Seed42ModeMetrics
  >;
  backstop_rows_seed42: number;
  cold_start_ms: number[];
  runtime_limit_ms: number;
  roc_curves: {
    diffused: { fpr: number; tpr: number }[];
    causal: { fpr: number; tpr: number }[];
  };
  pr_curves: {
    diffused: { recall: number; precision: number }[];
    causal: { recall: number; precision: number }[];
  };
  score_separation: {
    bin: string;
    clean: number;
    fraud: number;
    clean_pct: number;
    fraud_pct: number;
  }[];
  families: FamilyEvalRow[];
  hard_negatives: HardNegativeRow[];
  feature_importance_top15: FeatureImportanceRow[];
  report: {
    side_by_side: { metric: string; v2: string; v3: string }[];
    unseen_stress: UnseenStressRow[];
    malformed_cases: { id: number; status: "PASS" | "FAIL"; case: string }[];
    verify_checks: { status: "PASS" | "FAIL"; check: string }[];
    honest_limits: string[];
    scale1_lofo: Record<string, number>;
    v3_lofo: Record<string, number>;
    er_metrics: {
      pairwise_precision: number;
      pairwise_recall: number;
      pairwise_f1: number;
      exact_cluster_all: string;
      exact_cluster_multi: string;
      tier_a_recall: number;
      tier_a_precision: number;
      tier_b_recall: number;
      tier_b_precision: number;
      sim_split_tp: number;
      sim_split_precision: number;
      sim_split_recall: number;
      family_phone_false_merge: string;
      twin_false_merge: string;
      er_merged_twins_flagged: string;
      runtime_5k_s: number;
      unit_edge_cases: string;
      twins_breakdown: { pair: string; merged: number; total: number }[];
    };
  };
}

export interface SchemaData {
  input_columns: string[];
  output_columns: string[];
  features: { raw: string; label: string; stage: string }[];
}
