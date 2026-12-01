#pragma once

#include "shf/score_scalar.hpp"
#include "shf/types.hpp"

#include <opencv2/core.hpp>
#include <string>
#include <vector>
#include <memory>
#include "shf/gradient_capacity.hpp"

namespace SHF {

struct PreprocessSpec {
  int max_levels = 8;       // gray pyramid depth (level 0 = full)
  bool gaussian_blur = false;
  cv::Rect roi;             // optional crop of gray L0 before pyramid (empty = full)
  // Copied onto the scene at PrepareScene and not changed during Find.
  // true: two cv::Sobel calls. false: fused 3×3. Default is the fused path.
  bool opencv_sobel = false;
  int gradient_tile_min_pixels = 0; // experimental; 0 disables, top/unit levels stay full
};

// Optional wall-time sink for one new-frame pass (not owned). Default null = no timing.
struct NewFrameProfile {
  static constexpr int kMaxLevels = 8;
  double ms_to_gray = 0;
  double ms_blur = 0;
  double ms_pyramid = 0;
  double ms_sobel = 0;       // first-touch Sobel across levels
  double ms_unit_norm = 0;   // mag + unit ux/uy loops
  double ms_sobel_level[kMaxLevels]{};
  double ms_unit_level[kMaxLevels]{};
  int level_cols[kMaxLevels]{};
  int level_rows[kMaxLevels]{};
  int n_grad_hits = 0;    // EnsureLevelGradient returned cached
  int n_grad_misses = 0;  // EnsureLevelGradient computed
  int n_levels_graded = 0;
  double ms_prepare_wall = 0;  // PrepareScene wall (gray+blur+pyr)
  // Filled by caller from SearchStats / Find wall:
  double ms_find_grad = 0;     // Ensure inside Find (≈ sobel+unit if not pre-warmed)
  double ms_top = 0;
  double ms_prop = 0;
  double ms_verify = 0;
  double ms_find_wall = 0;
  double ms_total_wall = 0;
  int raw_w = 0;
  int raw_h = 0;
  int n_levels = 0;
};

struct GradientTiles;
struct SceneLayer {
  cv::Mat gray;   // CV_8UC1
  cv::Mat gx;     // CV_32F, lazy Sobel
  cv::Mat gy;     // CV_32F, lazy Sobel
  cv::Mat mag;    // CV_32F L2 magnitude (with gx/gy)
  cv::Mat ux;     // CV_32F unit gx/mag (0 if mag==0)
  cv::Mat uy;     // CV_32F unit gy/mag
  bool grad_ready = false;
  bool unit_ready = false;
  std::shared_ptr<GradientTiles> tiles;
};

struct SceneContext : PoseScoreOptions::GradientAccess {
  GradientCapacityPool* capacity_pool = nullptr; // G198 optional, caller owned
  void Ensure(const cv::Mat& gx, int x, int y) override;
  int gradient_tile_min_pixels = 0;
  Status status = Status::NotImplemented;
  std::string message;
  int frame_id = 0;
  int raw_width = 0;
  int raw_height = 0;
  cv::Rect domain_l0;  // valid search domain in L0 (after optional roi)
  std::vector<SceneLayer> layers;
  // Optional profiling sink (not owned). When set, PrepareScene / EnsureLevelGradient accumulate.
  NewFrameProfile* profile = nullptr;
  // Fixed for this scene. PrepareScene copies PreprocessSpec::opencv_sobel. Find does not change it.
  bool opencv_sobel = false;
};

// Convert to gray, optional ROI crop, build ceil-half pyramid [0..max_levels-1].
// If ctx.profile is set before return... actually PrepareScene creates ctx — pass profile via spec.
SceneContext PrepareScene(const cv::Mat& src, const PreprocessSpec& spec,
                          NewFrameProfile* profile = nullptr);

// Build Sobel 3×3 float gradients for level if missing.
// need_unit: also fill mag/ux/uy. The packed top scan reads those. Propagation,
// final verify, and ICP rescore only read gx/gy, so they pass false.
Status EnsureLevelGradient(SceneContext& ctx, int level, bool need_unit = true);
// Experimental scoring-only preparation. Partial buffers require gradient_access on every read.
// EnsureLevelGradient above always materializes a whole level, including previously tiled ones.
Status PrepareScoringGradient(SceneContext& ctx, int level, bool need_unit = true);
struct GradientTileUsage {
  int level=0, cols=0, rows=0, allocated=0, filled=0;
  long long pixels=0;
};
// Read after all scorers have joined; diagnostic only, outside timed frame.
std::vector<GradientTileUsage> InspectGradientTiles(const SceneContext& ctx);

// Nearest-neighbor sample; border (1px) treated as OOB for consistency with model GradAt.
SceneSample SampleSceneGrad(const SceneContext& ctx, int level, double col, double row);

// Bench-only: fused 3×3 Sobel versus cv::Sobel on one 8-bit image. Not a search path.
struct SobelFuseCheck {
  int ok = 0;
  int cols = 0;
  int rows = 0;
  int interior_mismatch = 0;
  int border_mismatch = 0;
  double ms_opencv = 0;
  double ms_fused = 0;
};
SobelFuseCheck CheckFusedSobel(const cv::Mat& gray, int repeats);
// Scalar fallback versus cv::Sobel. This is the non-AVX2 body, not the OpenCV switch.
SobelFuseCheck CheckScalarSobel(const cv::Mat& gray);

}  // namespace SHF
