#pragma once

// Named SearchOptions presets.
#include "shf/matcher.hpp"

namespace SHF {

// Parent Exact-only integer track (product default search preset).
inline void ApplyExactParentSearch(SearchOptions& s, double amin, double amax) {
  s.scale_min = s.scale_max = 1.0;
  s.angle_step_deg = 2.0;
  s.angle_min_deg = amin;
  s.angle_max_deg = amax;
  s.candidate_min_score = 0.45;
  s.final_min_score = 0.5;
  s.beam_capacity = 128;
  s.children_per_parent = 2;
  s.prop_xy_half_win = 2;
  s.prop_ang_half_win = 1;
  s.max_matches = 64;
  s.beam_diversify_l0 = 8;
  s.search_margin_px = 0;
  s.max_start_scene_side = 0;
  s.score_backend = ScoreBackend::Simd;
  s.use_packed_top_bank = true;
  s.use_int_offset_bank = false;
  s.use_cand_x_simd = false;
  s.start_mode = StartMode::RetryIfEmpty;
  s.retry_shallow_max = 1;
  s.exact_early_reject = true;
  s.greediness_enabled = false;
  s.top_scan_step = 1;
  s.top_scan_local_densify = false;
  s.top_angle_stride = 1;
  s.top_angle_local_densify = false;
  s.subpixel_refine = false;
}

// CandX: parent + integer offset bank + candidate-x SIMD.
inline void ApplyExactCandX(SearchOptions& s) {
  s.use_int_offset_bank = true;
  s.use_cand_x_simd = true;
  s.top_scan_step = 1;
  s.top_angle_stride = 1;
  s.top_angle_local_densify = false;
}

inline SearchOptions MakeExactParentSearch(double amin, double amax) {
  SearchOptions s;
  ApplyExactParentSearch(s, amin, amax);
  return s;
}

inline SearchOptions MakeExactCandXSearch(double amin, double amax) {
  SearchOptions s;
  ApplyExactParentSearch(s, amin, amax);
  ApplyExactCandX(s);
  return s;
}

inline ModelBuildOptions MakeExactParentBuild() {
  ModelBuildOptions bo;
  bo.max_levels = 4;
  bo.point_budget = 64;
  bo.verify_point_budget = 128;
  bo.edge_low = 40;
  bo.edge_high = 120;
  bo.use_contour_filter = true;
  bo.min_component_length_l0 = 0;
  bo.balanced_component_sample = true;
  bo.gaussian_blur = true;
  bo.min_start_side = 0;
  return bo;
}

}  // namespace SHF
