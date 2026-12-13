export interface SampleItem {
  id: string;
  name: string;
  description: string;
  filename: string;
  available: boolean;
}

export interface JobStatus {
  job_id: string;
  step: string;
  steps: string[];
  step_index: number;
  done: boolean;
  error: string | null;
  step_results?: Record<string, string>;
  preview_url?: string | null;
}

export interface AuditedStar {
  x: number;
  y: number;
  flux_before: number;
  flux_after: number | null;
  flux_ratio: number | null;
  status: string;
}

export interface ExtendedRegion {
  x: number;
  y: number;
  area_px: number;
  peak_sigma: number;
}

export interface ResidualSource {
  x: number;
  y: number;
  flux: number;
  size: number;
}

export interface StageAudit {
  before_total: number;
  after_total: number;
  kept_count: number;
  removed_count: number;
  invented_count: number;
  brightness_changed_count: number;
  brightness_changed_in_flat_gt20_count: number;
  under_trail_count: number;
  trail_fragments_excluded: number;
  excused_hot_pixels_count: number;
  median_flux_change_pct: number;
  trail_dilation_px: number;
  removed_stars: AuditedStar[];
  invented_stars: AuditedStar[];
  changed_stars: AuditedStar[];
}

export interface Stage2TruthCheck extends StageAudit {
  residual_star_count: number;
  residual_removed_sources: ResidualSource[];
  extended_signal_count: number;
  extended_signal_regions: ExtendedRegion[];
  energy_fractions: {
    smooth: number;
    noise: number;
    structured: number;
  };
  score: {
    score: number;
    label: string;
    base_score: number;
    residual_penalty: number;
    formula_text: string;
  };
}

export interface ExplanationCard {
  id: string;
  title: string;
  color: string;
  icon: string;
  sentences: string[];
  details: string[];
}

export interface JobResult {
  job_id: string;
  filename: string;
  width: number;
  height: number;
  file_format: string;
  is_color: boolean;
  is_8bit: boolean;
  used_full_res: boolean;
  elapsed_seconds: number;
  calibration: {
    applied: boolean;
    status_label: string;
    dark_includes_bias: boolean | null;
    bias_median: number | null;
    dark_median: number | null;
    light_exptime_s: number | null;
    dark_exptime_s: number | null;
    flat_min: number | null;
    flat_max: number | null;
    vignetting_pct: number | null;
    clipped_below_zero_pct: number | null;
    hot_pixels_before_cal: number | null;
    hot_pixels_after_cal: number | null;
    notes: string;
  };
  cleaning: {
    hot_pixels_count: number;
    trails_count: number;
    trail_lengths_px: number[];
    trail_fill_median: number | null;
    trail_neighbor_median: number | null;
    trail_fill_diff_sigma: number | null;
    background_method: string;
    background_method_label: string;
    unevenness_before: number;
    unevenness_after: number;
    brightest_side: string;
    brightest_pct: number;
    channel_floors_before: number[];
    channel_floors_after: number[];
    noise_sigma_before: number;
    noise_sigma_after: number;
    noise_reduction_pct: number;
  };
  stage1_calibration_audit: StageAudit | null;
  stage2_truth_check: Stage2TruthCheck;
  explanations: ExplanationCard[];
  images: {
    before: string;
    after: string;
    changemap: string;
    staraudit: string;
    removed: string;
    background_model: string;
  };
}

export interface TamperResult {
  job_id: string;
  fake_stars_injected: number;
  fake_stars_caught: number;
  dimmed_stars_applied: number;
  dimmed_stars_caught: number;
  fake_coords: [number, number][];
  dimmed_coords: [number, number][];
  passed: boolean;
  summary: string;
}
