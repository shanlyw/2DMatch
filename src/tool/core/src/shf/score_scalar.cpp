#include "shf/score_scalar.hpp"

#include "shf/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace SHF {

void RotateDirectionCw(double dx0, double dy0, double angle_deg, double& dx, double& dy) {
  double c, s;
  RotCw(angle_deg, c, s);
  dx = c * dx0 - s * dy0;
  dy = s * dx0 + c * dy0;
}

ScoreBreakdown ScoreComplete(const std::vector<FeaturePoint>& feats,
                             const std::vector<SceneSample>& samples,
                             const ScoreOptions& opt) {
  ScoreBreakdown out;
  out.n_points = int(feats.size());
  if (feats.empty() || feats.size() != samples.size()) {
    out.complete = false;
    return out;
  }

  double W = 0;
  for (const auto& f : feats) {
    W += std::max(0.0, f.weight);
  }
  out.W = W;
  if (W <= 0) {
    out.complete = false;
    return out;
  }

  double sum = 0;
  double support_w = 0;
  for (size_t i = 0; i < feats.size(); ++i) {
    const auto& f = feats[i];
    const auto& s = samples[i];
    const double w = std::max(0.0, f.weight);
    bool valid = s.in_bounds;
    double mag = 0;
    if (valid) {
      mag = std::sqrt(s.gx * s.gx + s.gy * s.gy);
      valid = (mag >= opt.scene_min_gradient) && (mag > 0.0);
    }
    double q = 0;
    if (valid) {
      const double inv = 1.0 / mag;
      const double ux = s.gx * inv;
      const double uy = s.gy * inv;
      double dtx = f.dx, dty = f.dy;
      // feats are expected already pose-rotated by caller, or stored at 0 deg.
      q = dtx * ux + dty * uy;
      q = std::max(-1.0, std::min(1.0, q));
      ++out.n_valid;
      support_w += w;
    }
    sum += w * q;
  }

  ApplyFinalScore(out, sum, support_w, opt);
  out.complete = true;
  return out;
}

bool ExactReject(double partial_weighted_sum, double remaining_weight, double W,
                 PolarityMode polarity, double gate, double eps) {
  if (W <= 0) return true;
  double ub = 0;
  if (polarity == PolarityMode::IgnoreGlobalPolarity) {
    ub = (std::abs(partial_weighted_sum) + remaining_weight) / W;
  } else {
    ub = (partial_weighted_sum + remaining_weight) / W;
  }
  return ub < gate - eps;
}

bool GreedinessReject(double partial_sum_unnorm, int visited_count, int n_points, double gate,
                      double greediness, int pyr_num) {
  if (visited_count <= 0 || n_points <= 0) return false;
  // Need enough evidence; V2 OOB features add 0 but still advance k — wait until ~1/8 of points.
  if (visited_count < std::max(8, n_points / 8)) return false;
  double g = greediness;
  if (g < 0.1) g = 0.1;
  if (g > 0.99) g = 0.99;
  const double k = double(visited_count);
  const double n = double(n_points);
  // Slightly looser than legacy (gate-1.5 vs gate-1.1): V2 samples OOB as 0 more often.
  const double norm_g =
      ((1.0 - g * (gate - 0.1 * double(std::max(1, pyr_num)))) / (1.0 - g)) / n;
  const double a = (gate - 1.5) + norm_g * k;
  const double b = gate * k;
  const double thr = k * std::min(a, b);
  return partial_sum_unnorm < thr;
}

bool HalconGreedinessReject(double partial_sum_unnorm, int visited_count, int n_points,
                            double min_score, double greediness) {
  if (visited_count <= 0 || n_points <= 0) return false;
  double g = greediness;
  if (g < 0.0) g = 0.0;
  if (g > 1.0) g = 1.0;
  const double n = double(n_points);
  const double j = double(visited_count);
  const double frac = j / n;
  // Score_j = (1/N) * sum_{1..j} s_i  (unvisited contribute 0)
  const double score_j = partial_sum_unnorm / n;
  const double thr0 = min_score - (1.0 - frac);  // safe (g=0)
  const double thr1 = min_score * frac;          // greedy (g=1)
  const double thr = (1.0 - g) * thr0 + g * thr1;
  return score_j < thr;
}

bool GreedinessRejectByStyle(GreedinessStyle style, double partial_sum_unnorm, int visited_count,
                             int n_points, double gate, double greediness, int pyr_num) {
  switch (style) {
    case GreedinessStyle::Legacy:
      return GreedinessReject(partial_sum_unnorm, visited_count, n_points, gate, greediness,
                              pyr_num);
    case GreedinessStyle::Halcon:
      return HalconGreedinessReject(partial_sum_unnorm, visited_count, n_points, gate, greediness);
    case GreedinessStyle::Off:
    default:
      return false;
  }
}

ScoreBreakdown ScorePose(const std::vector<FeaturePoint>& feats, const cv::Mat& gx,
                         const cv::Mat& gy, const Pose& pose, const PoseScoreOptions& opt,
                         bool* rejected_early) {
  if (rejected_early) *rejected_early = false;
  ScoreBreakdown out;
  out.n_points = int(feats.size());
  if (feats.empty() || gx.empty() || gy.empty() || gx.size() != gy.size()) {
    out.complete = false;
    return out;
  }

  double W = 0;
  for (const auto& f : feats) W += std::max(0.0, f.weight);
  out.W = W;
  if (W <= 0) {
    out.complete = false;
    return out;
  }

  double sum = 0;
  double support_w = 0;
  double remaining = W;
  const int wmax = gx.cols - 1;
  const int hmax = gx.rows - 1;
  double sum_unnorm = 0;

  for (size_t i = 0; i < feats.size(); ++i) {
    const auto& f = feats[i];
    const double ww = std::max(0.0, f.weight);
    remaining -= ww;

    // Relative feature offsets: scene = pose + scale * R_cw * (x,y)
    double c, s;
    RotCw(pose.angle_deg, c, s);
    const double sx = pose.col + pose.scale * (c * f.x - s * f.y);
    const double sy = pose.row + pose.scale * (s * f.x + c * f.y);
    const int ix = int(std::floor(sx + 0.5));
    const int iy = int(std::floor(sy + 0.5));

    bool valid = (ix >= 1 && iy >= 1 && ix < wmax && iy < hmax);
    double mag = 0;
    double gx_v = 0, gy_v = 0;
    if (valid) {
      if (opt.gradient_access) opt.gradient_access->Ensure(gx, ix, iy);
      gx_v = double(gx.at<float>(iy, ix));
      if (opt.gradient_reads) opt.gradient_reads->Read(gx, ix, iy);
      gy_v = double(gy.at<float>(iy, ix));
      mag = std::sqrt(gx_v * gx_v + gy_v * gy_v);
      valid = (mag >= opt.scene_min_gradient) && (mag > 0.0);
    }

    double q = 0;
    if (valid) {
      const double inv = 1.0 / mag;
      double dtx, dty;
      RotateDirectionCw(f.dx, f.dy, pose.angle_deg, dtx, dty);
      q = dtx * (gx_v * inv) + dty * (gy_v * inv);
      q = std::max(-1.0, std::min(1.0, q));
      ++out.n_valid;
      support_w += ww;
    }
    sum += ww * q;
    sum_unnorm += q;  // legacy MatchTop counts unit dots per feature

    const int visited = int(i + 1);
    if (opt.exact_early_reject &&
        ExactReject(sum, remaining, W, opt.polarity, opt.reject_gate, opt.ub_eps)) {
      if (rejected_early) *rejected_early = true;
      out.score = 0;
      out.support = support_w / W;
      out.complete = false;
      return out;
    }
    // Heuristic uses signed partial sum; unsafe for IgnoreGlobalPolarity (abs final).
    if (opt.greediness_enabled && opt.polarity != PolarityMode::IgnoreGlobalPolarity &&
        GreedinessRejectByStyle(opt.greediness_style, sum_unnorm, visited, int(feats.size()),
                                opt.reject_gate, opt.greediness, opt.greediness_pyr_num)) {
      if (rejected_early) *rejected_early = true;
      out.score = 0;
      out.support = support_w / W;
      out.complete = false;
      return out;
    }
  }
  ApplyFinalScore(out, sum, support_w, opt);
  out.complete = true;
  return out;
}

void BuildPackedAngleBank(const std::vector<FeaturePoint>& feats,
                          const std::vector<double>& angles_deg,
                          const std::vector<double>& scales,
                          std::vector<std::vector<PackedFeature>>& bank, double* W_out) {
  double W = 0;
  for (const auto& f : feats) W += std::max(0.0, f.weight);
  if (W_out) *W_out = W;
  const int na = int(angles_deg.size());
  const int ns = std::max(1, int(scales.size()));
  bank.assign(size_t(na * ns), {});
  for (int ai = 0; ai < na; ++ai) {
    double c, s;
    RotCw(angles_deg[size_t(ai)], c, s);
    for (int si = 0; si < ns; ++si) {
      const double sc = scales.empty() ? 1.0 : scales[size_t(si)];
      auto& slot = bank[size_t(ai * ns + si)];
      slot.resize(feats.size());
      for (size_t i = 0; i < feats.size(); ++i) {
        const auto& f = feats[i];
        PackedFeature p;
        p.x = float(sc * (c * f.x - s * f.y));
        p.y = float(sc * (s * f.x + c * f.y));
        p.dx = float(c * f.dx - s * f.dy);
        p.dy = float(s * f.dx + c * f.dy);
        p.w = float(std::max(0.0, f.weight));
        slot[i] = p;
      }
    }
  }
}

void BuildPackedChunkLayouts(const std::vector<std::vector<PackedFeature>>& bank, double W,
                             std::vector<PackedFeatureLayout>& layouts) {
  layouts.resize(bank.size());
  for (size_t bi = 0; bi < bank.size(); ++bi) {
    const auto& feats = bank[bi];
    PackedFeatureLayout& lay = layouts[bi];
    lay.n = int(feats.size());
    lay.W = W;
    lay.chunks.clear();
    lay.tail.clear();
    double remaining = W;
    int i = 0;
    for (; i + 8 <= lay.n; i += 8) {
      PackedFeatureChunk8 ch;
      for (int k = 0; k < 8; ++k) {
        const auto& f = feats[size_t(i + k)];
        ch.x[k] = f.x;
        ch.y[k] = f.y;
        ch.dx[k] = f.dx;
        ch.dy[k] = f.dy;
        ch.w[k] = f.w;
        remaining -= double(f.w);
      }
      ch.remaining_after = remaining;
      lay.chunks.push_back(ch);
    }
    for (; i < lay.n; ++i) lay.tail.push_back(feats[size_t(i)]);
  }
}

ScoreBreakdown ScorePosePacked(const PackedFeature* feats, int n, double W, const cv::Mat& gx,
                               const cv::Mat& gy, double col, double row,
                               const PoseScoreOptions& opt, bool* rejected_early,
                               const cv::Mat* mag, const cv::Mat* ux, const cv::Mat* uy) {
  if (rejected_early) *rejected_early = false;
  ScoreBreakdown out;
  out.n_points = n;
  out.W = W;
  if (!feats || n <= 0 || W <= 0 || gx.empty() || gy.empty() || gx.size() != gy.size()) {
    out.complete = false;
    return out;
  }
  const bool use_unit =
      mag && ux && uy && !mag->empty() && mag->size() == gx.size() && ux->size() == gx.size() &&
      uy->size() == gx.size();

  double sum = 0;
  double support_w = 0;
  double remaining = W;
  double sum_unnorm = 0;
  const int wmax = gx.cols - 1;
  const int hmax = gx.rows - 1;

  for (int i = 0; i < n; ++i) {
    const PackedFeature& f = feats[i];
    const double ww = double(f.w);
    remaining -= ww;
    const int ix = int(std::floor(col + double(f.x) + 0.5));
    const int iy = int(std::floor(row + double(f.y) + 0.5));
    bool valid = (ix >= 1 && iy >= 1 && ix < wmax && iy < hmax);
    double q = 0;
    if (valid) {
      if (use_unit) {
        const double m = double(mag->at<float>(iy, ix));
        valid = (m >= opt.scene_min_gradient) && (m > 0.0);
        if (valid) {
          q = double(f.dx) * double(ux->at<float>(iy, ix)) +
              double(f.dy) * double(uy->at<float>(iy, ix));
          q = std::max(-1.0, std::min(1.0, q));
          ++out.n_valid;
          support_w += ww;
        }
      } else {
        const double gx_v = double(gx.at<float>(iy, ix));
        const double gy_v = double(gy.at<float>(iy, ix));
        const double m = std::sqrt(gx_v * gx_v + gy_v * gy_v);
        valid = (m >= opt.scene_min_gradient) && (m > 0.0);
        if (valid) {
          const double inv = 1.0 / m;
          q = double(f.dx) * (gx_v * inv) + double(f.dy) * (gy_v * inv);
          q = std::max(-1.0, std::min(1.0, q));
          ++out.n_valid;
          support_w += ww;
        }
      }
    }
    sum += ww * q;
    sum_unnorm += q;

    const int visited = i + 1;
    if (opt.exact_early_reject &&
        ExactReject(sum, remaining, W, opt.polarity, opt.reject_gate, opt.ub_eps)) {
      if (rejected_early) *rejected_early = true;
      out.score = 0;
      out.support = support_w / W;
      out.complete = false;
      return out;
    }
    if (opt.greediness_enabled && opt.polarity != PolarityMode::IgnoreGlobalPolarity &&
        GreedinessRejectByStyle(opt.greediness_style, sum_unnorm, visited, n, opt.reject_gate,
                                opt.greediness, opt.greediness_pyr_num)) {
      if (rejected_early) *rejected_early = true;
      out.score = 0;
      out.support = support_w / W;
      out.complete = false;
      return out;
    }
  }

  ApplyFinalScore(out, sum, support_w, opt);
  out.complete = true;
  return out;
}

bool QuantizePackedBankI16(const std::vector<std::vector<PackedFeature>>& src,
                           std::vector<std::vector<PackedFeatureI16>>& dst) {
  dst.resize(src.size());
  for (size_t s = 0; s < src.size(); ++s) {
    dst[s].resize(src[s].size());
    for (size_t i = 0; i < src[s].size(); ++i) {
      const auto& f = src[s][i];
      PackedFeatureI16 p;
      const int ox = int(std::floor(double(f.x) + 0.5));
      const int oy = int(std::floor(double(f.y) + 0.5));
      if (ox < -32768 || ox > 32767 || oy < -32768 || oy > 32767) {
        dst.clear();
        return false;
      }
      p.ox = std::int16_t(ox);
      p.oy = std::int16_t(oy);
      p.dx = f.dx;
      p.dy = f.dy;
      p.w = f.w;
      dst[s][i] = p;
    }
  }
  return true;
}

ScoreBreakdown ScorePosePackedI16(const PackedFeatureI16* feats, int n, double W, const cv::Mat& gx,
                                  const cv::Mat& gy, int col_i, int row_i,
                                  const PoseScoreOptions& opt, bool* rejected_early,
                                  const cv::Mat* mag, const cv::Mat* ux, const cv::Mat* uy) {
  if (rejected_early) *rejected_early = false;
  ScoreBreakdown out;
  out.n_points = n;
  out.W = W;
  if (!feats || n <= 0 || W <= 0 || gx.empty() || gy.empty() || gx.size() != gy.size()) {
    out.complete = false;
    return out;
  }
  const bool use_unit =
      mag && ux && uy && !mag->empty() && mag->size() == gx.size() && ux->size() == gx.size() &&
      uy->size() == gx.size();

  double sum = 0;
  double support_w = 0;
  double remaining = W;
  double sum_unnorm = 0;
  const int wmax = gx.cols - 1;
  const int hmax = gx.rows - 1;

  for (int i = 0; i < n; ++i) {
    const PackedFeatureI16& f = feats[i];
    const double ww = double(f.w);
    remaining -= ww;
    const int ix = col_i + int(f.ox);
    const int iy = row_i + int(f.oy);
    bool valid = (ix >= 1 && iy >= 1 && ix < wmax && iy < hmax);
    double q = 0;
    if (valid) {
      if (use_unit) {
        const double m = double(mag->at<float>(iy, ix));
        valid = (m >= opt.scene_min_gradient) && (m > 0.0);
        if (valid) {
          q = double(f.dx) * double(ux->at<float>(iy, ix)) +
              double(f.dy) * double(uy->at<float>(iy, ix));
          q = std::max(-1.0, std::min(1.0, q));
          ++out.n_valid;
          support_w += ww;
        }
      } else {
        const double gx_v = double(gx.at<float>(iy, ix));
        const double gy_v = double(gy.at<float>(iy, ix));
        const double m = std::sqrt(gx_v * gx_v + gy_v * gy_v);
        valid = (m >= opt.scene_min_gradient) && (m > 0.0);
        if (valid) {
          const double inv = 1.0 / m;
          q = double(f.dx) * (gx_v * inv) + double(f.dy) * (gy_v * inv);
          q = std::max(-1.0, std::min(1.0, q));
          ++out.n_valid;
          support_w += ww;
        }
      }
    }
    sum += ww * q;
    sum_unnorm += q;

    const int visited = i + 1;
    if (opt.exact_early_reject &&
        ExactReject(sum, remaining, W, opt.polarity, opt.reject_gate, opt.ub_eps)) {
      if (rejected_early) *rejected_early = true;
      out.score = 0;
      out.support = support_w / W;
      out.complete = false;
      return out;
    }
    if (opt.greediness_enabled && opt.polarity != PolarityMode::IgnoreGlobalPolarity &&
        GreedinessRejectByStyle(opt.greediness_style, sum_unnorm, visited, n, opt.reject_gate,
                                opt.greediness, opt.greediness_pyr_num)) {
      if (rejected_early) *rejected_early = true;
      out.score = 0;
      out.support = support_w / W;
      out.complete = false;
      return out;
    }
  }

  ApplyFinalScore(out, sum, support_w, opt);
  out.complete = true;
  return out;
}

}  // namespace SHF
