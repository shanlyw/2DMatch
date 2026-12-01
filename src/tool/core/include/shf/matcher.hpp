#pragma once

#include "shf/model.hpp"
#include "shf/scene_context.hpp"
#include "shf/score_scalar.hpp"
#include "shf/score_simd.hpp"
#include "shf/types.hpp"
#include "shf/workspace.hpp"

#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace SHF {

namespace transform_bank { class Cache; }

enum class StartMode : int {
  SingleStart = 0,
  DualStartUnion = 1,  // start + start-1 independent, merge+NMS
  RetryIfEmpty = 2,    // if no finals, one shallower retry
};

struct RankedPose {
  Pose pose;
  double score = 0;
  double support = 0;
  int angle_i = 0;
  int scale_i = 0;
  int col_i = 0;
  int row_i = 0;
};

// Research hook. Null keeps the original dense top scan. Generated seeds are
// rescored by the original scorer before normal densify/propagation/verification.
struct TopCandidateSource {
  virtual ~TopCandidateSource() = default;
  virtual void ResetStatistics() {} // optional diagnostic counters, after warmup
  virtual bool Generate(const LayerModel& layer, const SceneLayer& scene,
                        const std::vector<double>& angles,
                        const std::vector<double>& scales,
                        const std::vector<std::vector<PackedFeature>>& bank,
                        int angle_stride, int step, int capacity, double diversify,
                        int cell_cap, std::vector<RankedPose>& seeds) = 0;
};

struct BeamStageSnapshot {
  std::string name;
  int level = -1;
  std::vector<RankedPose> beam;
};

// Diagnostic only. Records are local to a scan worker; the sink must synchronize
// Record if multiple Find calls share it. Never use profiled frames as timings.
struct TopExactWorkRecord {
  int level = -1, phase = 0, worker = -1; // phase: dense / xy / angle
  long long calls = 0, visited = 0, rejected = 0, complete = 0;
  long long eligible = 0, full_calls = 0, above_base = 0, first_full_after = 0;
  long long gate_bins[7]{}; // not full; <.5; <.6; <.7; <.8; <.9; >=.9
  double gate_sum = 0, last_gate = 0;
  long long samples = 0, sample_old_visited = 0, sample_new_visited = 0;
  long long sample_extra_reject = 0, sample_bad = 0;
};
struct TopExactWorkObserver {
  virtual ~TopExactWorkObserver() = default;
  virtual void Record(const TopExactWorkRecord&) = 0;
};

struct SearchOptions {
  // Optional caller-owned immutable-template bank reuse. Null preserves original path.
  // Caller keeps this owner alive and serializes calls sharing it.
  transform_bank::Cache* packed_bank_cache = nullptr;
  TopCandidateSource* top_candidate_source = nullptr; // experimental; caller owns lifetime
  // Optional native-source seed scoring; replay insertions in original order.
  // Each request owns its mutable scene/source/bank; nested/callback/large buffers fall back.
  bool parallel_source_seed_scores = false;
  // Find-local immutable raw float blocks/W; no scene or prior-frame values.
  bool reuse_raw_feature_layout = false;
  bool top_seed_joint_refine = false; // experimental source only: one joint local winner per seed
  bool dynamic_top_exact = false; // research: chunk SIMD, original dense entrance only
  TopExactWorkObserver* top_exact_work = nullptr; // diagnostic, no per-point clocks
  GradientReadObserver* gradient_reads = nullptr;  // diagnostic, lower pose scorers only
  double angle_min_deg = -180.0;
  double angle_max_deg = 180.0;
  double angle_step_deg = 1.0;
  double scale_min = 1.0;
  double scale_max = 1.0;
  double scale_step = 0.05;

  double candidate_min_score = 0.5;
  double final_min_score = 0.5;

  double scene_min_gradient = -1.0;
  PolarityMode polarity = PolarityMode::UsePolarity;
  bool exact_early_reject = true;

  // Product default: ExactReject only. Halcon/Legacy greediness belongs in a named Fast profile.
  bool greediness_enabled = false;
  GreedinessStyle greediness_style = GreedinessStyle::Halcon;
  double greediness = 1.0;

  int beam_capacity = 128;
  int children_per_parent = 2;
  // Pyramid refine half-window in level pixels / angle indices.
  // Product default xy=2 (= ±2) after hook occlusion drift diagnosis; ang stays 1.
  int prop_xy_half_win = 2;
  int prop_ang_half_win = 1;
  int max_matches = 32;
  double nms_dist_l0 = 8.0;
  // Top/pyramid beam diversify radius (level px after scale).
  // Default matches nms_dist_l0: keep separable peaks without the old r=16 near-dual kill.
  // 0 = pure global TopK (not recommended as sole strategy).
  double beam_diversify_l0 = 8.0;
  // TopKInsertDiverse per-cell cap (bucket = diversify cell). Default 4.
  int beam_diverse_max_per_cell = 4;

  int start_level_override = -1;
  int end_level_override = -1;
  // 0 = off. >0 = deepen start while scene layer min(w,h) exceeds this.
  // Left off by default: with RetryIfEmpty, deepening then shallow-retry can be slower on large scenes.
  int max_start_scene_side = 0;
  cv::Rect search_roi_l0;

  // Top-scan border inset in level pixels.
  //  0 = only 1px (Sobel-safe); features OOB still score as 0.
  // -1 = auto: ceil(rmax * scale_max) + 1 (legacy-style, clips near-border anchors).
  // >0 = fixed inset.
  int search_margin_px = 0;

  bool use_pose_cache = true;
  // Top dense scan: pre-rotate features per angle (packed MatchTop-style). false = RotCw each score.
  bool use_packed_top_bank = true;
  // When packed top bank is on: also store 8-wide SoA chunks so the scorer does not
  // re-copy x/y/dx/dy/w every anchor. Default off until equivalence + bench land.
  bool use_packed_chunk_layout = false;
  // g3–g9 / Release_v2-inspired: before packed float top score, reject with a 16-bin byte
  // direction cosine upper bound (UsePolarity only). Not on I16/CandX paths.
  // g7: if greediness_enabled and coarse top pose grid is small, Find skips UB automatically.
  // Default on after g10 accept (141 + neg + full/nog warm). Set false to disable.
  bool use_byte_dir_ub_prefilter = true;
  // G64/G65 cost rule: without greediness, bypass UB when the current
  // top scan has <=1200 spatial anchors. Re-evaluated on retries.
  // Default on by user decision (G67); independent holdout remains pending.
  // Does not force UB or shuffle on when their original eligibility fails.
  bool use_byte_dir_ub_small_grid_auto = true;
  bool use_byte_dir_ub_shuffle = false; // experimental force-on; local bank prep included in Find
  // s4/s5: enable shuffle only if step==2, nx>=64, nx*ny>=min_spatial, and
  // model-only uniform-direction upper U <= u_cut (s1–s3). Default on after s5 + user promote.
  // Effective shuffle = force || (auto && rule). Prep cost stays inside Find.
  bool use_byte_dir_ub_shuffle_auto = true;
  double byte_dir_ub_shuffle_u_cut = 0.50;           // frozen s3
  long long byte_dir_ub_shuffle_min_spatial = 16384; // frozen s3 / G49
  bool interleaved_top_unit = false; // experimental, prepare cost included in Find
  bool profile_top_beam = false; // diagnostic only: times over-gate insertions, not scoring
  bool skip_unused_greediness_sum = false;
  // When packed top bank is on: quantize offsets to int16 (floor(x+0.5)) for integer anchors.
  // Default off until equivalence + bench land; Exact reference remains float packed / Scalar.
  bool use_int_offset_bank = false;
  // Candidate-x SIMD (8 consecutive integer x, fixed y/angle/scale). Requires I16 bank,
  // top_scan_step==1, and unit gradients. Always completes (no exact early-reject on this path).
  bool use_cand_x_simd = false;
  ScoreBackend score_backend = ScoreBackend::Simd;
  size_t max_pose_cache_entries = 200000;

  // Top-scan stride in level pixels. 0 = auto (legacy Fast). Product default: 1 (no skip).
  int top_scan_step = 1;
  // After coarse top scan, re-score ±1 neighborhood of each beam seed at stride 1.
  bool top_scan_local_densify = true;

  // Top angle subsample: score every N-th angle from the full grid (N>=1). Prop still uses
  // full angle index space via ±1. Pair with top_angle_local_densify to recover neighbors.
  int top_angle_stride = 1;
  // After top compact, re-score ai±1 at each seed (x,y,scale) on the fine angle grid.
  bool top_angle_local_densify = false;

  // g16 / Release_v2 P2: at the start (top) level, coarsen angle stride from contour radius
  // interval = min(cap, acos(1 - d^2/(2r^2))*180/pi), r = max feature radius at that level.
  // g18: applied coarse = max(angle_step*top_angle_stride, formula*layered_angle_scale).
  // Never finer than existing top stride; if stride increases, angle densify runs.
  // Default off (g17 141 failed at scale=1).
  bool use_layered_angle_interval = false;
  double layered_angle_d_top_px = 1.5;   // commercial top-level chord
  double layered_angle_cap_deg = 11.25;  // commercial cap
  double layered_angle_scale = 0.5;      // g18: half formula; floor at current coarse (~4°)

  // L0 quadratic subpixel refine. Off by default until refine respects gate/domain/NMS.
  bool subpixel_refine = false;

  // M6 — product/Eval-A default is RetryIfEmpty (see V2_REF).
  StartMode start_mode = StartMode::RetryIfEmpty;
  // RetryIfEmpty: how many times to step start_level-1 after empty finals (0=off beyond mode).
  int retry_shallow_max = 1;

  // Optional diagnostic sink (not owned). When set, Find dumps beam after key stages.
  std::vector<BeamStageSnapshot>* beam_trace = nullptr;

  // false: mag/ux/uy only on the top-scan level. Lower levels are gx/gy only.
  // true: fill unit images on every level touched (previous behavior).
  bool unit_all_levels = false;
};

struct MatchInstance {
  Pose pose;
  double score = 0;
  double support = 0;
  int level = 0;
  bool complete = false;
};

struct SearchStats {
  long long n_top_beam_calls = 0;
  double ms_top_beam_worker_sum = 0; // worker elapsed sum, NOT top wall time
  long long n_top_i16_scored = 0;
  long long n_top_cand_x_batches = 0;
  int n_scored = 0;
  int n_exact_reject = 0;
  long long n_byte_dir_ub_reject = 0;  // g3: skipped packed float scores
  // s4 diagnostics (0 / false if shuffle auto unused).
  bool byte_dir_ub_shuffle_applied = false;
  double byte_dir_ub_shuffle_U = 0;
  long long byte_dir_ub_shuffle_spatial = 0;
  long long n_feat_visited = 0;
  int n_truncated = 0;
  int n_nms_suppressed = 0;
  int n_cache_hits = 0;
  int n_cache_misses = 0;
  int n_start_passes = 0;
  int n_empty_retries = 0;
  int start_level_primary = -1;
  int start_level_secondary = -1;
  // g16 diagnostics (0 if layered angle off / unused).
  double layered_rmax = 0;
  double layered_angle_interval_deg = 0;
  int layered_ang_stride = 0;
  // Wall ms inside one FindSinglePass (summed across Dual/Retry passes via AddStats).
  double ms_grad = 0;
  double ms_top = 0;
  double ms_prop = 0;
  double ms_verify = 0;
};

struct MatchResult {
  Status status = Status::NotImplemented;
  std::string message;
  std::vector<MatchInstance> matches;
  SearchStats stats;
};

MatchResult Find(const ModelPyramid& model, SceneContext& scene, const SearchOptions& opt,
                 SearchWorkspace* ws = nullptr);

// Release_v2 ContinuousSearch top/refine angle spacing (degrees).
// interval = min(cap_deg, acos(clamp(1 - d_px^2/(2 r_px^2), -1, 1)) * 180/pi).
double LayerAngleIntervalDeg(double r_px, double d_px, double cap_deg = 11.25);

bool TopKInsert(std::vector<RankedPose>& beam, int capacity, const RankedPose& cand);

// Spatially diversified TopK: candidates are grouped into floor(xy / diversify_px) buckets;
// each bucket keeps the best few poses (score order). Order of insertion does not change
// the surviving multiset. diversify_px<=0 falls back to pure TopKInsert.
bool TopKInsertDiverse(std::vector<RankedPose>& beam, int capacity, const RankedPose& cand,
                       double diversify_px, int max_per_cell = 4);

// Deterministic global compact: sort by score, greedy keep if not within diversify of a kept peak.
void CompactDiverseBeam(std::vector<RankedPose>& beam, int capacity, double diversify_px);

std::string MakeSearchProfileId(const ModelPyramid& model, const SearchOptions& opt);

// Merge two match lists by score, apply NMS + max_matches (exported for tests).
std::vector<MatchInstance> MergeMatchesNms(std::vector<MatchInstance> a,
                                           const std::vector<MatchInstance>& b, double nms_dist,
                                           int max_matches, int* n_suppressed = nullptr);

}  // namespace SHF
