#pragma once

#include "shf/types.hpp"

#include <opencv2/core.hpp>
#include <cmath>
#include <cstdint>
#include <vector>

namespace SHF {

struct SceneSample {
  double gx = 0;
  double gy = 0;
  bool in_bounds = false;
};

struct ScoreOptions {
  PolarityMode polarity = PolarityMode::UsePolarity;
  double scene_min_gradient = 0.0;  // L2 magnitude gate; valid iff mag >= gate
  double ub_eps = 1e-9;
};

// Finalize score/support after sum and support_w are known (out.W must be set).
inline void ApplyFinalScore(ScoreBreakdown& out, double sum, double support_w,
                            const ScoreOptions& opt) {
  out.support = (out.W > 0.0) ? (support_w / out.W) : 0.0;
  if (out.W <= opt.ub_eps) {
    out.score = 0.0;
    return;
  }
  out.score = (opt.polarity == PolarityMode::IgnoreGlobalPolarity) ? (std::abs(sum) / out.W)
                                                                  : (sum / out.W);
}

// Complete scalar score over a fixed feature set and scene samples (1:1).
// Weak/OOB contribute 0 but remain in W. Accepted scores always complete=true.
ScoreBreakdown ScoreComplete(const std::vector<FeaturePoint>& feats,
                             const std::vector<SceneSample>& samples,
                             const ScoreOptions& opt);

// Exact early-reject upper bound after k visited points (0-based count visited).
// UB_signed = (P + R) / W ; UB_global = (|P| + R) / W
bool ExactReject(double partial_weighted_sum, double remaining_weight, double W,
                 PolarityMode polarity, double gate, double eps);

// Rotate template unit direction by pose angle (image CW).
void RotateDirectionCw(double dx0, double dy0, double angle_deg, double& dx, double& dy);

// Heuristic early-stop style (independent of ExactReject).
enum class GreedinessStyle : int {
  Off = 0,
  Legacy = 1,  // engineering formula (normGreediness / min_score-1.5)
  Halcon = 2,  // Score_j criteria; g in [0,1] interpolates safe↔greedy
};

// Optional diagnostic for actual in-bounds gx/gy reads in non-packed pose scorers.
// Not a packed top-scan tracer. Caller owns lifetime and synchronization.
struct GradientReadObserver {
  virtual ~GradientReadObserver() = default;
  virtual void Read(const cv::Mat& gx, int x, int y) = 0;
  virtual void Stage(const char*) {}
};

struct PoseScoreOptions : ScoreOptions {
  const cv::Mat* interleaved_unit = nullptr; // experimental CV_32FC3: ux, uy, mag
  bool skip_unused_greediness_sum = false; // experimental chunk-only, exact scores unchanged
  struct GradientAccess {
    virtual ~GradientAccess() = default;
    virtual void Ensure(const cv::Mat& gx, int x, int y) = 0;
  };
  GradientAccess* gradient_access = nullptr; // experimental lazy tiles, before either read
  GradientReadObserver* gradient_reads = nullptr;
  bool exact_early_reject = true;
  double reject_gate = 0.0;  // used only when exact_early_reject
  double beam_exact_gate = 0.0; // research chunk SIMD only; never changes the greediness gate

  // Heuristic greediness early stop (may reject recoverable poses when style≠Off).
  // Product default off; Fast profiles may enable Halcon/Legacy after polarity-safe calibration.
  bool greediness_enabled = false;
  GreedinessStyle greediness_style = GreedinessStyle::Halcon;
  double greediness = 1.0;      // Halcon [0,1]; Legacy path typically used 0.75
  int greediness_pyr_num = 1;   // Legacy only: like 0.1 * pyr_num
};

// Legacy-style greediness on unnormalized partial sum (≈ sum of dots). true = reject.
bool GreedinessReject(double partial_sum_unnorm, int visited_count, int n_points, double gate,
                      double greediness, int pyr_num);

// Halcon / MVTec Score_j greediness. Score_j = partial_sum / N.
// g=0: Score_j < MinScore-(1-j/N); g=1: Score_j < MinScore*(j/N); else linear mix.
bool HalconGreedinessReject(double partial_sum_unnorm, int visited_count, int n_points,
                            double min_score, double greediness);

// Dispatch by style. Off → never reject.
bool GreedinessRejectByStyle(GreedinessStyle style, double partial_sum_unnorm, int visited_count,
                             int n_points, double gate, double greediness, int pyr_num);

// Pre-rotated/scaled feature (packed MatchTop layout). Scene sample at (col+x, row+y).
struct PackedFeature {
  float x = 0;
  float y = 0;
  float dx = 0;
  float dy = 0;
  float w = 1.f;
};

// Pre-laid 8-wide SoA for the packed top scorer. remaining_after is the exact-reject
// remaining after this chunk's weights were subtracted in the original double order.
struct alignas(32) PackedFeatureChunk8 {
  float x[8]{};
  float y[8]{};
  float dx[8]{};
  float dy[8]{};
  float w[8]{};
  double remaining_after = 0;
};

struct PackedFeatureLayout {
  std::vector<PackedFeatureChunk8> chunks;
  std::vector<PackedFeature> tail;
  int n = 0;
  double W = 0;
};

// Integer scene offsets: ox/oy = floor(x+0.5) / floor(y+0.5) matching ScorePosePacked.
// Used when top-scan anchors are integer (col_i,row_i) so ix = col_i + ox.
struct PackedFeatureI16 {
  std::int16_t ox = 0;
  std::int16_t oy = 0;
  float dx = 0;
  float dy = 0;
  float w = 1.f;
};

// Build angle×scale bank: bank[ai * n_scales + si] holds packed feats for that pose.
void BuildPackedAngleBank(const std::vector<FeaturePoint>& feats,
                          const std::vector<double>& angles_deg,
                          const std::vector<double>& scales,
                          std::vector<std::vector<PackedFeature>>& bank, double* W_out);

// Build 8-wide SoA chunks from an AoS packed bank. remaining_after follows the same
// sequential double weight subtraction as ScorePosePackedDispatch.
void BuildPackedChunkLayouts(const std::vector<std::vector<PackedFeature>>& bank, double W,
                             std::vector<PackedFeatureLayout>& layouts);

// Quantize float packed bank → I16 offsets (same floor(v+0.5) rule as scorer).
// Returns false if any offset is outside int16; caller must NOT use the I16 bank
// (silent saturate would change sample positions — expert post-fast ruling).
bool QuantizePackedBankI16(const std::vector<std::vector<PackedFeature>>& src,
                           std::vector<std::vector<PackedFeatureI16>>& dst);

// I16 offset score; semantic twin of ScorePosePacked when col/row are integers.
ScoreBreakdown ScorePosePackedI16(const PackedFeatureI16* feats, int n, double W, const cv::Mat& gx,
                                  const cv::Mat& gy, int col_i, int row_i,
                                  const PoseScoreOptions& opt, bool* rejected_early = nullptr,
                                  const cv::Mat* mag = nullptr, const cv::Mat* ux = nullptr,
                                  const cv::Mat* uy = nullptr);

// Score using pre-rotated packed feats (no per-point RotCw).
// Optional mag/ux/uy (same size as gx) skip per-sample sqrt; must be semantic-equivalent.
ScoreBreakdown ScorePosePacked(const PackedFeature* feats, int n, double W, const cv::Mat& gx,
                               const cv::Mat& gy, double col, double row,
                               const PoseScoreOptions& opt, bool* rejected_early = nullptr,
                               const cv::Mat* mag = nullptr, const cv::Mat* ux = nullptr,
                               const cv::Mat* uy = nullptr);

// Score features (offsets relative to layer anchor) at pose in the same level coords.
// gx/gy: CV_32F Sobel; OOB / weak gate -> q=0, still in W.
// If exact_early_reject and UB < reject_gate, returns complete=false and rejected_early=true.
ScoreBreakdown ScorePose(const std::vector<FeaturePoint>& feats, const cv::Mat& gx,
                         const cv::Mat& gy, const Pose& pose, const PoseScoreOptions& opt,
                         bool* rejected_early = nullptr);

}  // namespace SHF
