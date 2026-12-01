#pragma once

#include "shf/types.hpp"

#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace SHF {

struct ModelBuildOptions {
  int max_levels = 4;
  int min_features = 8;
  // Per-layer search sampling cap (coarse scan / pyramid propagation).
  int point_budget = 256;
  // Final-score / verify sampling cap. 0 = same as point_budget (legacy).
  // When > point_budget, search is an even subsample of the denser verify pool so
  // changing search budget does not change the final score denominator.
  int verify_point_budget = 0;
  int sparse_dist = 3;  // used only when contour filter disabled
  double edge_low = 40;
  double edge_high = 120;
  double template_min_gradient = 1.0;
  // Scene gate is not used at build time; stored on model for Find/score (M4+).
  double scene_min_gradient = 0.0;
  // Unique-edge arc length in L0 pixels. 0 = keep all components.
  // Coarse layer uses min_component_length_l0 / 2^level.
  double min_component_length_l0 = 0.0;
  bool use_contour_filter = true;
  bool balanced_component_sample = true;
  int pad = 0;
  cv::Rect roi;
  bool use_custom_anchor = false;
  Anchor custom_anchor;
  bool gaussian_blur = true;
  // 0 = deepest-available start layer.
  // >0 = optionally refuse layers with min(w,h) below this (safer, often slower).
  int min_start_side = 0;
};

struct LayerModel {
  int level = 0;
  int width = 0;
  int height = 0;
  bool available = false;
  Anchor anchor_level;
  std::vector<FeaturePoint> search_features;
  std::vector<FeaturePoint> verify_features;
  double weight_sum = 0;
  int edge_pixels = 0;
  int components_total = 0;
  int components_kept = 0;
  int components_removed = 0;
  double kept_arc_length = 0;
  double scene_min_gradient = 0;  // copied from build options for this profile
  std::string reject_reason;
};

struct ModelPyramid {
  bool valid = false;
  Status status = Status::NotImplemented;
  std::string message;

  int raw_width = 0;
  int raw_height = 0;
  int pad = 0;
  cv::Rect roi_applied;
  Anchor anchor_l0;
  int num_levels = 0;
  int start_level = 0;
  int end_level = 0;
  double scene_min_gradient = 0;
  double min_component_length_l0 = 0;
  std::vector<LayerModel> layers;
  std::string config_hash;
  const char* score_version = kScoreVersion;
  const char* gradient_unit = kGradientUnit;
};

struct LayerInspection {
  int level = 0;
  int width = 0;
  int height = 0;
  bool available = false;
  int n_search = 0;
  int n_verify = 0;
  double weight_sum = 0;
  double anchor_col = 0;
  double anchor_row = 0;
  double bbox_w = 0;
  double bbox_h = 0;
  int components_kept = 0;
  int components_removed = 0;
  double kept_arc_length = 0;
  std::string reject_reason;
};

struct ModelInspection {
  bool ok = false;
  int raw_width = 0;
  int raw_height = 0;
  int pad = 0;
  double anchor_col = 0;
  double anchor_row = 0;
  int num_levels = 0;
  int start_level = 0;
  int end_level = 0;
  double scene_min_gradient = 0;
  double min_component_length_l0 = 0;
  std::string config_hash;
  std::vector<LayerInspection> layers;
};

struct BuildResult {
  Status status = Status::NotImplemented;
  ModelPyramid model;
  std::string message;
};

BuildResult BuildModel(const cv::Mat& src, const ModelBuildOptions& opt);
ModelInspection InspectModel(const ModelPyramid& model);

}  // namespace SHF
