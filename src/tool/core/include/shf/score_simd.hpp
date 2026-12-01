#pragma once

#include "shf/score_scalar.hpp"

namespace SHF {

enum class ScoreBackend : int {
  Scalar = 0,
  Simd = 1,  // AVX2 when available; else scalar
};

// Complete score (no early-reject / no greediness). Must match ScorePose with
// exact_early_reject=false and greediness_enabled=false within 1e-4 abs.
ScoreBreakdown ScorePoseSimd(const std::vector<FeaturePoint>& feats, const cv::Mat& gx,
                             const cv::Mat& gy, const Pose& pose, const PoseScoreOptions& opt);

// Dispatch: Simd uses AVX2 path with optional exact + greediness early-reject.
ScoreBreakdown ScorePoseDispatch(ScoreBackend backend, const std::vector<FeaturePoint>& feats,
                                 const cv::Mat& gx, const cv::Mat& gy, const Pose& pose,
                                 const PoseScoreOptions& opt, bool* rejected_early = nullptr);

// Optional cycle split for the packed top scorer. Null means the scorer does not time itself.
struct ScorePartCycles {
  unsigned long long setup = 0;   // copy features, nearest pixel, in-bounds
  unsigned long long gather = 0;  // read mag/ux/uy or gx/gy
  unsigned long long math = 0;    // dot, clamp, horizontal sum, early reject
  unsigned long long chunks = 0;
};

// Top-scan path: pre-rotated packed feats (no per-point RotCw).
// Optional mag/ux/uy skip per-sample sqrt when precomputed on the scene layer.
// parts is diagnostic only. A null pointer does not change the score.
ScoreBreakdown ScorePosePackedDispatch(ScoreBackend backend, const PackedFeature* feats, int n,
                                       double W, const cv::Mat& gx, const cv::Mat& gy, double col,
                                       double row, const PoseScoreOptions& opt,
                                       bool* rejected_early = nullptr,
                                       const cv::Mat* mag = nullptr, const cv::Mat* ux = nullptr,
                                       const cv::Mat* uy = nullptr,
                                       ScorePartCycles* parts = nullptr);

// True only for the AVX2 chunk body. Otherwise the caller should score the existing
// AoS bank; the chunk function itself then walks chunks in place and does not rebuild one.
bool PackedChunkSimdEligible(ScoreBackend backend, const PackedFeatureLayout& layout);

// Same decisions as ScorePosePackedDispatch, reading pre-laid 8-wide chunks.
ScoreBreakdown ScorePosePackedChunkDispatch(ScoreBackend backend, const PackedFeatureLayout& layout,
                                            const cv::Mat& gx, const cv::Mat& gy, double col,
                                            double row, const PoseScoreOptions& opt,
                                            bool* rejected_early = nullptr,
                                            const cv::Mat* mag = nullptr, const cv::Mat* ux = nullptr,
                                            const cv::Mat* uy = nullptr);

// Score up to 4 x positions at one row. Each lane matches ScorePosePackedChunkDispatch,
// including its own early reject. nlane is 1..4. Not the step-1 integer cand-x path.
void ScorePosePackedChunkBatch(ScoreBackend backend, const PackedFeatureLayout& layout,
                               const cv::Mat& gx, const cv::Mat& gy, const double* cols, int nlane,
                               double row, const PoseScoreOptions& opt, ScoreBreakdown* outs,
                               bool* rejected_early, const cv::Mat* mag = nullptr,
                               const cv::Mat* ux = nullptr, const cv::Mat* uy = nullptr);

// Integer-offset packed top path (col_i/row_i integer anchors).
ScoreBreakdown ScorePosePackedI16Dispatch(ScoreBackend backend, const PackedFeatureI16* feats,
                                          int n, double W, const cv::Mat& gx, const cv::Mat& gy,
                                          int col_i, int row_i, const PoseScoreOptions& opt,
                                          bool* rejected_early = nullptr,
                                          const cv::Mat* mag = nullptr, const cv::Mat* ux = nullptr,
                                          const cv::Mat* uy = nullptr);

// Score 8 consecutive integer x anchors at fixed row (candidate-lane SIMD).
// Requires precomputed mag/ux/uy. Always completes (no early-reject). out_score/support length 8.
// Denominator is always W (fixed template weight sum).
void ScorePackedI16CandX8(const PackedFeatureI16* feats, int n, double W, const cv::Mat& mag,
                          const cv::Mat& ux, const cv::Mat& uy, int x0, int row_i,
                          double scene_min_gradient, PolarityMode polarity, float* out_score,
                          float* out_support, int* out_n_valid = nullptr);

bool SimdScoreAvailable();

}  // namespace SHF
