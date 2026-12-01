#include "shf/score_subpixel.hpp"

#include <algorithm>
#include <cmath>
#include <opencv2/core.hpp>

namespace SHF {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kD2R = kPi / 180.0;
constexpr double kR2D = 180.0 / kPi;

}  // namespace

bool FitSubpixelQuadratic27(const std::vector<float>& scores27, double angle_step_deg, double* out_dx,
                            double* out_dy, double* out_dang_deg) {
  if (scores27.size() != 27 || !out_dx || !out_dy || !out_dang_deg) return false;
  cv::Mat matA(27, 10, CV_64F);
  cv::Mat matS(27, 1, CV_64F);
  int iRow = 0;
  for (int theta = 0; theta <= 2; ++theta) {
    for (int y = -1; y <= 1; ++y) {
      for (int x = -1; x <= 1; ++x) {
        const double dX = double(x);
        const double dY = double(y);
        const double dT = double(theta - 1) * angle_step_deg * kD2R;
        matA.at<double>(iRow, 0) = dX * dX;
        matA.at<double>(iRow, 1) = dY * dY;
        matA.at<double>(iRow, 2) = dT * dT;
        matA.at<double>(iRow, 3) = dX * dY;
        matA.at<double>(iRow, 4) = dX * dT;
        matA.at<double>(iRow, 5) = dY * dT;
        matA.at<double>(iRow, 6) = dX;
        matA.at<double>(iRow, 7) = dY;
        matA.at<double>(iRow, 8) = dT;
        matA.at<double>(iRow, 9) = 1.0;
        matS.at<double>(iRow, 0) =
            double(scores27[size_t(theta * 9 + (y + 1) * 3 + (x + 1))]);
        ++iRow;
      }
    }
  }
  cv::Mat matZ = (matA.t() * matA).inv(cv::DECOMP_SVD) * matA.t() * matS;
  const double* dZ = matZ.ptr<double>(0);
  // Local maximum: full 3x3 Hessian must be negative definite (not merely negative diagonal).
  // H = [[2a, d, e],[d, 2b, f],[e, f, 2c]] with a=dZ[0], b=dZ[1], c=dZ[2], d=dZ[3], ...
  const double H00 = 2.0 * dZ[0], H01 = dZ[3], H02 = dZ[4];
  const double H11 = 2.0 * dZ[1], H12 = dZ[5];
  const double H22 = 2.0 * dZ[2];
  const double m1 = H00;
  const double m2 = H00 * H11 - H01 * H01;
  const double m3 = H00 * (H11 * H22 - H12 * H12) - H01 * (H01 * H22 - H12 * H02) +
                    H02 * (H01 * H12 - H11 * H02);
  // Sylvester criterion for negative definite: m1<0, m2>0, m3<0.
  constexpr double kHessEps = 1e-12;
  if (!(m1 < -kHessEps && m2 > kHessEps && m3 < -kHessEps)) return false;
  cv::Mat matK1 =
      (cv::Mat_<double>(3, 3) << H00, H01, H02, H01, H11, H12, H02, H12, H22);
  cv::Mat matK2 = (cv::Mat_<double>(3, 1) << -dZ[6], -dZ[7], -dZ[8]);
  cv::Mat matDelta;
  if (!cv::solve(matK1, matK2, matDelta, cv::DECOMP_SVD)) return false;
  const double dx = matDelta.at<double>(0, 0);
  const double dy = matDelta.at<double>(1, 0);
  const double dth = matDelta.at<double>(2, 0) * kR2D;
  if (!std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(dth)) return false;
  if (std::fabs(dx) > 1.25 || std::fabs(dy) > 1.25 || std::fabs(dth) > 1.25 * angle_step_deg)
    return false;
  *out_dx = dx;
  *out_dy = dy;
  *out_dang_deg = dth;
  return true;
}

bool RefinePoseSubpixel(const std::vector<FeaturePoint>& feats, const cv::Mat& gx, const cv::Mat& gy,
                        Pose& pose, double angle_step_deg, const PoseScoreOptions& opt,
                        ScoreBreakdown* out_breakdown, double angle_min_deg,
                        double angle_max_deg) {
  PoseScoreOptions ps = opt;
  ps.exact_early_reject = false;
  ps.greediness_enabled = false;

  const int cx = int(std::lround(pose.col));
  const int cy = int(std::lround(pose.row));
  const double ang0 = pose.angle_deg;
  const double step = std::max(1e-6, angle_step_deg);

  std::vector<float> scores27(27, 0.f);
  float best = -1.f;
  int best_dx = 0, best_dy = 0, best_dt = 0;
  for (int dt = -1; dt <= 1; ++dt) {
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
        Pose p = pose;
        p.col = double(cx + dx);
        p.row = double(cy + dy);
        p.angle_deg = ang0 + double(dt) * step;
        auto br = ScorePose(feats, gx, gy, p, ps, nullptr);
        const float sc = br.complete ? float(br.score) : 0.f;
        scores27[size_t((dt + 1) * 9 + (dy + 1) * 3 + (dx + 1))] = sc;
        if (sc > best) {
          best = sc;
          best_dx = dx;
          best_dy = dy;
          best_dt = dt;
        }
      }
    }
  }

  double fdx = 0, fdy = 0, fdang = 0;
  Pose refined = pose;
  refined.col = double(cx);
  refined.row = double(cy);
  if (FitSubpixelQuadratic27(scores27, step, &fdx, &fdy, &fdang)) {
    refined.col = double(cx) + fdx;
    refined.row = double(cy) + fdy;
    refined.angle_deg = ang0 + fdang;
  } else {
    refined.col = double(cx + best_dx);
    refined.row = double(cy + best_dy);
    refined.angle_deg = ang0 + double(best_dt) * step;
  }

  if (refined.angle_deg < angle_min_deg - 1e-9 || refined.angle_deg > angle_max_deg + 1e-9) {
    if (out_breakdown) {
      Pose p = pose;
      p.col = double(cx);
      p.row = double(cy);
      *out_breakdown = ScorePose(feats, gx, gy, p, ps, nullptr);
    }
    return false;
  }

  auto br = ScorePose(feats, gx, gy, refined, ps, nullptr);
  if (!br.complete) {
    if (out_breakdown) *out_breakdown = br;
    return false;
  }
  const float center = scores27[13];
  if (br.score + 1e-6 < double(std::max(best, center)) - 0.02) {
    if (out_breakdown) {
      Pose p = pose;
      p.col = double(cx);
      p.row = double(cy);
      *out_breakdown = ScorePose(feats, gx, gy, p, ps, nullptr);
    }
    return false;
  }
  pose = refined;
  if (out_breakdown) *out_breakdown = br;
  return true;
}

}  // namespace SHF
