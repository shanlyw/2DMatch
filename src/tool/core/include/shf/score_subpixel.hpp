#pragma once

#include "shf/score_scalar.hpp"
#include "shf/types.hpp"

#include <opencv2/core.hpp>
#include <vector>

namespace SHF {

// Fit S ≈ a x^2 + b y^2 + c t^2 + d xy + e xt + f yt + g x + h y + i t + j
// on 3x3x3 samples (t in degrees via angle_step). Returns false if ill-conditioned / out of cell.
bool FitSubpixelQuadratic27(const std::vector<float>& scores27, double angle_step_deg, double* out_dx,
                            double* out_dy, double* out_dang_deg);

// Sample 3x3x3 neighborhood around integer pose (col/row rounded), fit subpixel, re-score.
// Uses complete scoring (no early reject). On failure, leaves pose unchanged and returns false.
// Angle is clamped to [angle_min_deg, angle_max_deg]; out-of-range refine is rejected.
bool RefinePoseSubpixel(const std::vector<FeaturePoint>& feats, const cv::Mat& gx, const cv::Mat& gy,
                        Pose& pose, double angle_step_deg, const PoseScoreOptions& opt,
                        ScoreBreakdown* out_breakdown = nullptr, double angle_min_deg = -1e9,
                        double angle_max_deg = 1e9);

}  // namespace SHF
