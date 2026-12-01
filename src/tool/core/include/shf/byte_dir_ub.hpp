#pragma once

// Experimental: 16-bin byte direction map + conservative cosine upper bound for
// UsePolarity packed top scoring (Release_v2-inspired). See g14 safety repair.
// Design: docs/m8/COMMERCIAL_SHAPE_MATCH_OPT_PLAN_20261009.md + G_SERIES_RELEASE_V2.md
// Acceleration A/B baseline: product v2_full / v2_nog (not ExactParent step1).

#include "shf/score_scalar.hpp"

#include <opencv2/core.hpp>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace SHF {

constexpr int kByteDirBins = 16;
// Experimental row-kernel dispatch validated for step=2; not a search stride.
constexpr int kByteDirShuffleMinRowCount = 64;
constexpr std::uint8_t kByteDirInvalid = 255;
constexpr std::uint8_t kByteDirUncertain = 254; // validity differs across scorers: bound by 1

// 0..15 direction bins, 254 = uncertain validity, 255 = weak/OOB margin.
// Interior valid region matches ScorePosePacked: x,y in [1, cols-2] x [1, rows-2].
cv::Mat BuildByteDirMap(const cv::Mat& gx, const cv::Mat& gy, double scene_min_gradient);

// Max of dx*cos(φ)+dy*sin(φ) for unit (dx,dy) over φ in bin's half-open cone.
double MaxCosInBin(double dx, double dy, int bin);

double PackedByteDirUpperBound(const PackedFeature* feats, int n, double W, const cv::Mat& byte_dir,
                              double col, double row, PolarityMode polarity);

// Integer offsets may only be used within sampling_safe_radius. Outside it,
// the feature contributes its full weight to the UB (never rejects on that point).
using ByteDirUbFeatTable = std::vector<std::array<float, kByteDirBins>>;
struct ByteDirUbShuffle;

struct ByteDirUbAccel {
  ByteDirUbFeatTable cos;  // [feat][bin]
  std::vector<int> ox;
  std::vector<int> oy;
  std::vector<float> w;
  std::vector<double> sampling_safe_radius;
  double roundoff_slack = 0.0; // unnormalized bound for float accumulation
  int n = 0;
  // Optional immutable row table; owned by this Find's angle bank, never a global cache.
  std::shared_ptr<const ByteDirUbShuffle> shuffle;
};

// Prepare before parallel row reads. Unsupported inputs leave the original double path active.
bool PrepareByteDirUbShuffle(ByteDirUbAccel& accel, double W);

ByteDirUbFeatTable BuildByteDirUbFeatTable(const PackedFeature* feats, int n);
ByteDirUbAccel BuildByteDirUbAccel(const PackedFeature* feats, int n);

// s1–s3: max over scene bins of (Σ w·cos[bin] / W). Model-only; used by shuffle auto gate.
double ByteDirUniformDirectionUpper(const ByteDirUbAccel& accel, double W);

double PackedByteDirUpperBoundTable(const PackedFeature* feats, int n, double W,
                                   const ByteDirUbFeatTable& table, const cv::Mat& byte_dir,
                                   double col, double row, PolarityMode polarity);

double PackedByteDirUpperBoundAccel(const ByteDirUbAccel& accel, double W, const cv::Mat& byte_dir,
                                   double col, double row, PolarityMode polarity);

bool ByteDirUpperBoundReject(const PackedFeature* feats, int n, double W, const cv::Mat& byte_dir,
                            double col, double row, double gate, double eps,
                            PolarityMode polarity);

bool ByteDirUpperBoundRejectTable(const PackedFeature* feats, int n, double W,
                                 const ByteDirUbFeatTable& table, const cv::Mat& byte_dir,
                                 double col, double row, double gate, double eps,
                                 PolarityMode polarity);

bool ByteDirUpperBoundRejectAccel(const ByteDirUbAccel& accel, double W, const cv::Mat& byte_dir,
                                 double col, double row, double gate, double eps,
                                 PolarityMode polarity);

// g5/g6: row anchors x = x0 + i*x_step, i in [0, count). x_step >= 1.
// Must match per-point ByteDirUpperBoundRejectAccel at each anchor.
// count may be 0. reject_out length >= count. reject_out[i]!=0 => reject that anchor.
void ByteDirUpperBoundRejectRowAccel(const ByteDirUbAccel& accel, double W, const cv::Mat& byte_dir,
                                    int y, int x0, int count, int x_step, double gate, double eps,
                                    PolarityMode polarity, std::uint8_t* reject_out);

}  // namespace SHF
