#include "raw_feature_layout.hpp"
#include "shf/score_simd.hpp"

#include "shf/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(__AVX2__) || defined(_MSC_VER)
#include <immintrin.h>
#define SHF_HAVE_AVX2 1
#else
#define SHF_HAVE_AVX2 0
#endif

namespace SHF {

bool SimdScoreAvailable() {
#if SHF_HAVE_AVX2
  return true;
#else
  return false;
#endif
}

namespace {

#if SHF_HAVE_AVX2
ScoreBreakdown ScorePoseAvx2(const std::vector<FeaturePoint>& feats, const cv::Mat& gx,
                             const cv::Mat& gy, const Pose& pose, const PoseScoreOptions& opt,
                             bool* rejected_early) {
  if (rejected_early) *rejected_early = false;
  ScoreBreakdown out;
  out.n_points = int(feats.size());
  if (feats.empty() || gx.empty() || gy.empty() || gx.size() != gy.size()) {
    out.complete = false;
    return out;
  }

  const auto* raw = raw_feature_layout::Lookup(feats);
  double W = raw ? raw->W : 0;
  if (!raw) for (const auto& f : feats) W += std::max(0.0, f.weight);
  out.W = W;
  if (W <= 0) {
    out.complete = false;
    return out;
  }

  double c, s;
  RotCw(pose.angle_deg, c, s);
  const __m256 v_c = _mm256_set1_ps(float(c));
  const __m256 v_s = _mm256_set1_ps(float(s));
  const __m256 v_pcol = _mm256_set1_ps(float(pose.col));
  const __m256 v_prow = _mm256_set1_ps(float(pose.row));
  const __m256 v_scale = _mm256_set1_ps(float(pose.scale));
  const __m256 v_gate = _mm256_set1_ps(float(opt.scene_min_gradient));
  const __m256 v_one = _mm256_set1_ps(1.f);
  const __m256 v_neg1 = _mm256_set1_ps(-1.f);
  const __m256 v_half = _mm256_set1_ps(0.5f);
  const int wmax = gx.cols - 1;
  const int hmax = gx.rows - 1;
  const __m256 v_xmin = _mm256_set1_ps(1.f);
  const __m256 v_ymin = _mm256_set1_ps(1.f);
  const __m256 v_xmax = _mm256_set1_ps(float(wmax));
  const __m256 v_ymax = _mm256_set1_ps(float(hmax));

  float sum = 0.f;
  float support_w = 0.f;
  float sum_unnorm = 0.f;
  double remaining = W;
  int n_valid = 0;
  const size_t n = feats.size();
  size_t i = 0;

  alignas(32) float bx[8], by[8], bdx[8], bdy[8], bw[8];

  auto early_out = [&](bool rej) -> ScoreBreakdown {
    if (rej && rejected_early) *rejected_early = true;
    out.n_valid = n_valid;
    out.support = double(support_w) / W;
    out.score = 0;
    out.complete = false;
    return out;
  };

  for (; i + 8 <= n; i += 8) {
    const auto* block = raw ? &raw->blocks[i / 8] : nullptr;
    if (block) {
      for (int k = 0; k < 8; ++k) remaining -= double(block->w[k]);
    } else for (int k = 0; k < 8; ++k) {
      const auto& f = feats[i + size_t(k)];
      bx[k] = float(f.x);
      by[k] = float(f.y);
      bdx[k] = float(f.dx);
      bdy[k] = float(f.dy);
      bw[k] = float(std::max(0.0, f.weight));
      remaining -= double(bw[k]);
    }
    __m256 vx = _mm256_load_ps(block ? block->x : bx);
    __m256 vy = _mm256_load_ps(block ? block->y : by);
    __m256 vdx0 = _mm256_load_ps(block ? block->dx : bdx);
    __m256 vdy0 = _mm256_load_ps(block ? block->dy : bdy);
    __m256 vw = _mm256_load_ps(block ? block->w : bw);

    __m256 rx = _mm256_sub_ps(_mm256_mul_ps(v_c, vx), _mm256_mul_ps(v_s, vy));
    __m256 ry = _mm256_add_ps(_mm256_mul_ps(v_s, vx), _mm256_mul_ps(v_c, vy));
    __m256 sx = _mm256_add_ps(v_pcol, _mm256_mul_ps(v_scale, rx));
    __m256 sy = _mm256_add_ps(v_prow, _mm256_mul_ps(v_scale, ry));
    __m256 ix_f = _mm256_floor_ps(_mm256_add_ps(sx, v_half));
    __m256 iy_f = _mm256_floor_ps(_mm256_add_ps(sy, v_half));

    __m256 inb = _mm256_and_ps(_mm256_cmp_ps(ix_f, v_xmin, _CMP_GE_OQ),
                               _mm256_cmp_ps(iy_f, v_ymin, _CMP_GE_OQ));
    inb = _mm256_and_ps(inb, _mm256_cmp_ps(ix_f, v_xmax, _CMP_LT_OQ));
    inb = _mm256_and_ps(inb, _mm256_cmp_ps(iy_f, v_ymax, _CMP_LT_OQ));

    alignas(32) float ix_a[8], iy_a[8], inb_a[8];
    _mm256_store_ps(ix_a, ix_f);
    _mm256_store_ps(iy_a, iy_f);
    _mm256_store_ps(inb_a, inb);

    alignas(32) float sgx[8], sgy[8];
    for (int k = 0; k < 8; ++k) {
      if (inb_a[k] != 0.f) {
        const int ix = int(ix_a[k]);
        const int iy = int(iy_a[k]);
        if (opt.gradient_access) opt.gradient_access->Ensure(gx, ix, iy);
        sgx[k] = gx.at<float>(iy, ix);
        if (opt.gradient_reads) opt.gradient_reads->Read(gx, ix, iy);
        sgy[k] = gy.at<float>(iy, ix);
      } else {
        sgx[k] = 0.f;
        sgy[k] = 0.f;
      }
    }
    __m256 vgx = _mm256_load_ps(sgx);
    __m256 vgy = _mm256_load_ps(sgy);
    __m256 mag2 = _mm256_add_ps(_mm256_mul_ps(vgx, vgx), _mm256_mul_ps(vgy, vgy));
    __m256 mag = _mm256_sqrt_ps(mag2);
    __m256 valid = _mm256_and_ps(inb, _mm256_cmp_ps(mag, v_gate, _CMP_GE_OQ));
    valid = _mm256_and_ps(valid, _mm256_cmp_ps(mag, _mm256_setzero_ps(), _CMP_GT_OQ));

    __m256 inv = _mm256_div_ps(v_one, _mm256_max_ps(mag, _mm256_set1_ps(1e-20f)));
    __m256 ux = _mm256_mul_ps(vgx, inv);
    __m256 uy = _mm256_mul_ps(vgy, inv);

    __m256 dtx = _mm256_sub_ps(_mm256_mul_ps(v_c, vdx0), _mm256_mul_ps(v_s, vdy0));
    __m256 dty = _mm256_add_ps(_mm256_mul_ps(v_s, vdx0), _mm256_mul_ps(v_c, vdy0));
    __m256 q = _mm256_add_ps(_mm256_mul_ps(dtx, ux), _mm256_mul_ps(dty, uy));
    q = _mm256_min_ps(v_one, _mm256_max_ps(v_neg1, q));
    q = _mm256_and_ps(q, valid);

    __m256 contrib = _mm256_mul_ps(vw, q);
    __m256 supp = _mm256_and_ps(vw, valid);

    alignas(32) float contrib_a[8], supp_a[8], valid_a[8], q_a[8];
    _mm256_store_ps(contrib_a, contrib);
    _mm256_store_ps(supp_a, supp);
    _mm256_store_ps(valid_a, valid);
    _mm256_store_ps(q_a, q);
    for (int k = 0; k < 8; ++k) {
      sum += contrib_a[k];
      support_w += supp_a[k];
      sum_unnorm += q_a[k];
      if (valid_a[k] != 0.f) ++n_valid;
      const int visited = int(i + k + 1);
      if (opt.greediness_enabled && opt.polarity != PolarityMode::IgnoreGlobalPolarity &&
          GreedinessRejectByStyle(opt.greediness_style, double(sum_unnorm), visited, int(n),
                                  opt.reject_gate, opt.greediness, opt.greediness_pyr_num)) {
        return early_out(true);
      }
    }
    if (opt.exact_early_reject &&
        ExactReject(double(sum), remaining, W, opt.polarity, opt.reject_gate, opt.ub_eps)) {
      return early_out(true);
    }
  }

  for (; i < n; ++i) {
    const auto& f = feats[i];
    const float ww = float(std::max(0.0, f.weight));
    remaining -= double(ww);
    const double sx = pose.col + pose.scale * (c * f.x - s * f.y);
    const double sy = pose.row + pose.scale * (s * f.x + c * f.y);
    const int ix = int(std::floor(sx + 0.5));
    const int iy = int(std::floor(sy + 0.5));
    bool valid = (ix >= 1 && iy >= 1 && ix < wmax && iy < hmax);
    float gx_v = 0, gy_v = 0, mag = 0;
    if (valid) {
      if (opt.gradient_access) opt.gradient_access->Ensure(gx, ix, iy);
      if (opt.gradient_reads) opt.gradient_reads->Read(gx, ix, iy);
      gx_v = gx.at<float>(iy, ix);
      gy_v = gy.at<float>(iy, ix);
      mag = std::sqrt(gx_v * gx_v + gy_v * gy_v);
      valid = (mag >= float(opt.scene_min_gradient)) && (mag > 0.f);
    }
    float q = 0;
    if (valid) {
      float dtx = float(c * f.dx - s * f.dy);
      float dty = float(s * f.dx + c * f.dy);
      const float invm = 1.f / mag;
      q = dtx * (gx_v * invm) + dty * (gy_v * invm);
      q = std::max(-1.f, std::min(1.f, q));
      ++n_valid;
      support_w += ww;
    }
    sum += ww * q;
    sum_unnorm += q;

    const int visited = int(i + 1);
    if (opt.exact_early_reject &&
        ExactReject(double(sum), remaining, W, opt.polarity, opt.reject_gate, opt.ub_eps)) {
      return early_out(true);
    }
    if (opt.greediness_enabled && opt.polarity != PolarityMode::IgnoreGlobalPolarity &&
        GreedinessRejectByStyle(opt.greediness_style, double(sum_unnorm), visited, int(n),
                                opt.reject_gate, opt.greediness, opt.greediness_pyr_num)) {
      return early_out(true);
    }
  }

  out.n_valid = n_valid;
  ApplyFinalScore(out, double(sum), double(support_w), opt);
  out.complete = true;
  return out;
}
#endif

}  // namespace

ScoreBreakdown ScorePoseSimd(const std::vector<FeaturePoint>& feats, const cv::Mat& gx,
                             const cv::Mat& gy, const Pose& pose, const PoseScoreOptions& opt) {
  PoseScoreOptions ps = opt;
  ps.exact_early_reject = false;
  ps.greediness_enabled = false;
#if SHF_HAVE_AVX2
  return ScorePoseAvx2(feats, gx, gy, pose, ps, nullptr);
#else
  return ScorePose(feats, gx, gy, pose, ps, nullptr);
#endif
}

ScoreBreakdown ScorePoseDispatch(ScoreBackend backend, const std::vector<FeaturePoint>& feats,
                                 const cv::Mat& gx, const cv::Mat& gy, const Pose& pose,
                                 const PoseScoreOptions& opt, bool* rejected_early) {
  if (backend == ScoreBackend::Simd && SimdScoreAvailable()) {
#if SHF_HAVE_AVX2
    return ScorePoseAvx2(feats, gx, gy, pose, opt, rejected_early);
#else
    return ScorePose(feats, gx, gy, pose, opt, rejected_early);
#endif
  }
  return ScorePose(feats, gx, gy, pose, opt, rejected_early);
}

ScoreBreakdown ScorePosePackedDispatch(ScoreBackend backend, const PackedFeature* feats, int n,
                                       double W, const cv::Mat& gx, const cv::Mat& gy, double col,
                                       double row, const PoseScoreOptions& opt,
                                       bool* rejected_early, const cv::Mat* mag, const cv::Mat* ux,
                                       const cv::Mat* uy, ScorePartCycles* parts) {
  const bool use_unit =
      mag && ux && uy && !mag->empty() && mag->size() == gx.size() && ux->size() == gx.size() &&
      uy->size() == gx.size();
  if (backend == ScoreBackend::Simd && SimdScoreAvailable() && n >= 8) {
#if SHF_HAVE_AVX2
    if (rejected_early) *rejected_early = false;
    ScoreBreakdown out;
    out.n_points = n;
    out.W = W;
    if (!feats || n <= 0 || W <= 0 || gx.empty() || gy.empty()) {
      out.complete = false;
      return out;
    }
    const __m256 v_col = _mm256_set1_ps(float(col));
    const __m256 v_row = _mm256_set1_ps(float(row));
    const __m256 v_gate = _mm256_set1_ps(float(opt.scene_min_gradient));
    const __m256 v_one = _mm256_set1_ps(1.f);
    const __m256 v_neg1 = _mm256_set1_ps(-1.f);
    const __m256 v_half = _mm256_set1_ps(0.5f);
    const int wmax = gx.cols - 1;
    const int hmax = gx.rows - 1;
    const __m256 v_xmin = _mm256_set1_ps(1.f);
    const __m256 v_ymin = _mm256_set1_ps(1.f);
    const __m256 v_xmax = _mm256_set1_ps(float(wmax));
    const __m256 v_ymax = _mm256_set1_ps(float(hmax));

    float sum = 0.f, support_w = 0.f, sum_unnorm = 0.f;
    double remaining = W;
    int n_valid = 0;
    int i = 0;

    auto early_out = [&](int visited) {
      if (rejected_early) *rejected_early = true;
      out.n_valid = n_valid;
      out.n_visited = visited;
      out.support = double(support_w) / W;
      out.score = 0;
      out.complete = false;
      return out;
    };

    alignas(32) float bx[8], by[8], bdx[8], bdy[8], bw[8];
    auto stamp = []() -> unsigned long long {
      _mm_lfence();
      return __rdtsc();
    };
    auto note = [&](unsigned long long t0, unsigned long long t1, unsigned long long t2) {
      if (!parts) return;
      const unsigned long long t3 = stamp();
      parts->setup += t1 - t0;
      parts->gather += t2 - t1;
      parts->math += t3 - t2;
      ++parts->chunks;
    };
    for (; i + 8 <= n; i += 8) {
      bool take = false;
      if (parts) {
        static thread_local unsigned sample_n = 0;
        take = (sample_n++ & 63) == 0;
      }
      const unsigned long long t0 = take ? stamp() : 0;
      for (int k = 0; k < 8; ++k) {
        const auto& f = feats[i + k];
        bx[k] = f.x; by[k] = f.y; bdx[k] = f.dx; bdy[k] = f.dy; bw[k] = f.w;
        remaining -= double(f.w);
      }
      __m256 vx = _mm256_add_ps(v_col, _mm256_load_ps(bx));
      __m256 vy = _mm256_add_ps(v_row, _mm256_load_ps(by));
      __m256 ix_f = _mm256_floor_ps(_mm256_add_ps(vx, v_half));
      __m256 iy_f = _mm256_floor_ps(_mm256_add_ps(vy, v_half));
      __m256 inb = _mm256_and_ps(_mm256_cmp_ps(ix_f, v_xmin, _CMP_GE_OQ),
                                 _mm256_cmp_ps(iy_f, v_ymin, _CMP_GE_OQ));
      inb = _mm256_and_ps(inb, _mm256_cmp_ps(ix_f, v_xmax, _CMP_LT_OQ));
      inb = _mm256_and_ps(inb, _mm256_cmp_ps(iy_f, v_ymax, _CMP_LT_OQ));
      alignas(32) float ix_a[8], iy_a[8], inb_a[8];
      _mm256_store_ps(ix_a, ix_f);
      _mm256_store_ps(iy_a, iy_f);
      _mm256_store_ps(inb_a, inb);
      const unsigned long long t1 = take ? stamp() : 0;
      alignas(32) float sgx[8], sgy[8], smag[8];
      for (int k = 0; k < 8; ++k) {
        if (inb_a[k] != 0.f) {
          const int iy = int(iy_a[k]), ix = int(ix_a[k]);
          if (use_unit) {
            sgx[k] = ux->at<float>(iy, ix);
            sgy[k] = uy->at<float>(iy, ix);
            smag[k] = mag->at<float>(iy, ix);
          } else {
            sgx[k] = gx.at<float>(iy, ix);
            sgy[k] = gy.at<float>(iy, ix);
            smag[k] = 0.f;
          }
        } else {
          sgx[k] = sgy[k] = smag[k] = 0.f;
        }
      }
      const unsigned long long t2 = take ? stamp() : 0;
      __m256 vgx = _mm256_load_ps(sgx);
      __m256 vgy = _mm256_load_ps(sgy);
      __m256 vmag, vux, vuy;
      if (use_unit) {
        vmag = _mm256_load_ps(smag);
        vux = vgx;
        vuy = vgy;
      } else {
        vmag = _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(vgx, vgx), _mm256_mul_ps(vgy, vgy)));
        __m256 inv = _mm256_div_ps(v_one, _mm256_max_ps(vmag, _mm256_set1_ps(1e-20f)));
        vux = _mm256_mul_ps(vgx, inv);
        vuy = _mm256_mul_ps(vgy, inv);
      }
      __m256 valid = _mm256_and_ps(inb, _mm256_cmp_ps(vmag, v_gate, _CMP_GE_OQ));
      valid = _mm256_and_ps(valid, _mm256_cmp_ps(vmag, _mm256_setzero_ps(), _CMP_GT_OQ));
      __m256 vdx = _mm256_load_ps(bdx);
      __m256 vdy = _mm256_load_ps(bdy);
      __m256 q = _mm256_add_ps(_mm256_mul_ps(vdx, vux), _mm256_mul_ps(vdy, vuy));
      q = _mm256_min_ps(v_one, _mm256_max_ps(v_neg1, q));
      q = _mm256_and_ps(q, valid);
      __m256 vw = _mm256_load_ps(bw);
      __m256 contrib = _mm256_mul_ps(vw, q);
      __m256 supp = _mm256_and_ps(vw, valid);
      alignas(32) float ca[8], sa[8], qa[8], va[8];
      _mm256_store_ps(ca, contrib);
      _mm256_store_ps(sa, supp);
      _mm256_store_ps(qa, q);
      _mm256_store_ps(va, valid);
      for (int k = 0; k < 8; ++k) {
        sum += ca[k];
        support_w += sa[k];
        sum_unnorm += qa[k];
        if (va[k] != 0.f) ++n_valid;
        const int visited = i + k + 1;
        if (opt.greediness_enabled && opt.polarity != PolarityMode::IgnoreGlobalPolarity &&
            GreedinessRejectByStyle(opt.greediness_style, double(sum_unnorm), visited, n,
                                    opt.reject_gate, opt.greediness, opt.greediness_pyr_num)) {
          if (take) note(t0, t1, t2);
          return early_out(i + 8);
        }
      }
      if (opt.exact_early_reject &&
          ExactReject(double(sum), remaining, W, opt.polarity, opt.reject_gate, opt.ub_eps)) {
        if (take) note(t0, t1, t2);
        return early_out(i + 8);
      }
      if (take) note(t0, t1, t2);
    }
    for (; i < n; ++i) {
      const auto& f = feats[i];
      remaining -= double(f.w);
      const int ix = int(std::floor(col + double(f.x) + 0.5));
      const int iy = int(std::floor(row + double(f.y) + 0.5));
      bool valid = (ix >= 1 && iy >= 1 && ix < wmax && iy < hmax);
      float gx_v = 0, gy_v = 0, m = 0;
      if (valid) {
        if (use_unit) {
          m = mag->at<float>(iy, ix);
          gx_v = ux->at<float>(iy, ix);
          gy_v = uy->at<float>(iy, ix);
        } else {
          gx_v = gx.at<float>(iy, ix);
          gy_v = gy.at<float>(iy, ix);
          m = std::sqrt(gx_v * gx_v + gy_v * gy_v);
        }
        valid = (m >= float(opt.scene_min_gradient)) && (m > 0.f);
      }
      float q = 0;
      if (valid) {
        q = use_unit ? (f.dx * gx_v + f.dy * gy_v) : (f.dx * (gx_v / m) + f.dy * (gy_v / m));
        q = std::max(-1.f, std::min(1.f, q));
        ++n_valid;
        support_w += f.w;
      }
      sum += f.w * q;
      sum_unnorm += q;
      if (opt.exact_early_reject &&
          ExactReject(double(sum), remaining, W, opt.polarity, opt.reject_gate, opt.ub_eps))
        return early_out(i + 1);
      if (opt.greediness_enabled && opt.polarity != PolarityMode::IgnoreGlobalPolarity &&
          GreedinessRejectByStyle(opt.greediness_style, double(sum_unnorm), i + 1, n,
                                  opt.reject_gate, opt.greediness, opt.greediness_pyr_num))
        return early_out(i + 1);
    }
    out.n_valid = n_valid;
    out.n_visited = n;
    ApplyFinalScore(out, double(sum), double(support_w), opt);
    out.complete = true;
    return out;
#endif
  }
  return ScorePosePacked(feats, n, W, gx, gy, col, row, opt, rejected_early, mag, ux, uy);
}

bool PackedChunkSimdEligible(ScoreBackend backend, const PackedFeatureLayout& layout) {
  return backend == ScoreBackend::Simd && SimdScoreAvailable() && layout.n >= 8 &&
         !layout.chunks.empty();
}

namespace {

// Scalar twin of ScorePosePacked, reading chunks then tail. No heap AoS rebuild.
ScoreBreakdown ScorePosePackedChunkInPlace(const PackedFeatureLayout& layout, const cv::Mat& gx,
                                           const cv::Mat& gy, double col, double row,
                                           const PoseScoreOptions& opt, bool* rejected_early,
                                           const cv::Mat* mag, const cv::Mat* ux,
                                           const cv::Mat* uy) {
  const int n = layout.n;
  const double W = layout.W;
  if (rejected_early) *rejected_early = false;
  ScoreBreakdown out;
  out.n_points = n;
  out.W = W;
  if (n <= 0 || W <= 0 || gx.empty() || gy.empty() || gx.size() != gy.size()) {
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
  int seen = 0;
  auto one = [&](float x, float y, float dx, float dy, float w) -> bool {
    const double ww = double(w);
    remaining -= ww;
    const int ix = int(std::floor(col + double(x) + 0.5));
    const int iy = int(std::floor(row + double(y) + 0.5));
    bool valid = (ix >= 1 && iy >= 1 && ix < wmax && iy < hmax);
    double q = 0;
    if (valid) {
      if (use_unit) {
        const double m = double(mag->at<float>(iy, ix));
        valid = (m >= opt.scene_min_gradient) && (m > 0.0);
        if (valid) {
          q = double(dx) * double(ux->at<float>(iy, ix)) + double(dy) * double(uy->at<float>(iy, ix));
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
          q = double(dx) * (gx_v * inv) + double(dy) * (gy_v * inv);
          q = std::max(-1.0, std::min(1.0, q));
          ++out.n_valid;
          support_w += ww;
        }
      }
    }
    sum += ww * q;
    sum_unnorm += q;
    ++seen;
    if (opt.exact_early_reject &&
        ExactReject(sum, remaining, W, opt.polarity, opt.reject_gate, opt.ub_eps)) {
      if (rejected_early) *rejected_early = true;
      out.score = 0;
      out.support = support_w / W;
      out.complete = false;
      return true;
    }
    if (opt.greediness_enabled && opt.polarity != PolarityMode::IgnoreGlobalPolarity &&
        GreedinessRejectByStyle(opt.greediness_style, sum_unnorm, seen, n, opt.reject_gate,
                                opt.greediness, opt.greediness_pyr_num)) {
      if (rejected_early) *rejected_early = true;
      out.score = 0;
      out.support = support_w / W;
      out.complete = false;
      return true;
    }
    return false;
  };
  for (const auto& ch : layout.chunks) {
    for (int k = 0; k < 8; ++k) {
      if (one(ch.x[k], ch.y[k], ch.dx[k], ch.dy[k], ch.w[k])) return out;
    }
  }
  for (const auto& f : layout.tail) {
    if (one(f.x, f.y, f.dx, f.dy, f.w)) return out;
  }
  ApplyFinalScore(out, sum, support_w, opt);
  out.complete = true;
  return out;
}

}  // namespace

ScoreBreakdown ScorePosePackedChunkDispatch(ScoreBackend backend, const PackedFeatureLayout& layout,
                                            const cv::Mat& gx, const cv::Mat& gy, double col,
                                            double row, const PoseScoreOptions& opt,
                                            bool* rejected_early, const cv::Mat* mag,
                                            const cv::Mat* ux, const cv::Mat* uy) {
  const int n = layout.n;
  const double W = layout.W;
  if (n <= 0 || W <= 0) {
    ScoreBreakdown out;
    out.n_points = n;
    out.W = W;
    out.complete = false;
    return out;
  }
  // Not the SIMD chunk body. A short pack's points already sit in tail; a longer
  // scalar pack is walked in place. Neither path builds a temporary AoS vector.
  if (!PackedChunkSimdEligible(backend, layout)) {
    if (layout.chunks.empty()) {
      const PackedFeature* tail = layout.tail.empty() ? nullptr : layout.tail.data();
      return ScorePosePacked(tail, int(layout.tail.size()), W, gx, gy, col, row, opt, rejected_early,
                             mag, ux, uy);
    }
    return ScorePosePackedChunkInPlace(layout, gx, gy, col, row, opt, rejected_early, mag, ux, uy);
  }
#if SHF_HAVE_AVX2
  const bool use_unit =
      mag && ux && uy && !mag->empty() && mag->size() == gx.size() && ux->size() == gx.size() &&
      uy->size() == gx.size();
  if (rejected_early) *rejected_early = false;
  ScoreBreakdown out;
  out.n_points = n;
  out.W = W;
  if (gx.empty() || gy.empty()) {
    out.complete = false;
    return out;
  }
  const __m256 v_col = _mm256_set1_ps(float(col));
  const __m256 v_row = _mm256_set1_ps(float(row));
  const __m256 v_gate = _mm256_set1_ps(float(opt.scene_min_gradient));
  const __m256 v_one = _mm256_set1_ps(1.f);
  const __m256 v_neg1 = _mm256_set1_ps(-1.f);
  const __m256 v_half = _mm256_set1_ps(0.5f);
  const int wmax = gx.cols - 1;
  const int hmax = gx.rows - 1;
  const __m256 v_xmin = _mm256_set1_ps(1.f);
  const __m256 v_ymin = _mm256_set1_ps(1.f);
  const __m256 v_xmax = _mm256_set1_ps(float(wmax));
  const __m256 v_ymax = _mm256_set1_ps(float(hmax));

  float sum = 0.f, support_w = 0.f, sum_unnorm = 0.f;
  double remaining = W;
  int n_valid = 0;
  int i = 0;

  auto early_out = [&](int visited) {
    if (rejected_early) *rejected_early = true;
    out.n_valid = n_valid;
    out.n_visited = visited;
    out.support = double(support_w) / W;
    out.score = 0;
    out.complete = false;
    return out;
  };

  for (const auto& ch : layout.chunks) {
    remaining = ch.remaining_after;
    __m256 vx = _mm256_add_ps(v_col, _mm256_load_ps(ch.x));
    __m256 vy = _mm256_add_ps(v_row, _mm256_load_ps(ch.y));
    __m256 ix_f = _mm256_floor_ps(_mm256_add_ps(vx, v_half));
    __m256 iy_f = _mm256_floor_ps(_mm256_add_ps(vy, v_half));
    __m256 inb = _mm256_and_ps(_mm256_cmp_ps(ix_f, v_xmin, _CMP_GE_OQ),
                               _mm256_cmp_ps(iy_f, v_ymin, _CMP_GE_OQ));
    inb = _mm256_and_ps(inb, _mm256_cmp_ps(ix_f, v_xmax, _CMP_LT_OQ));
    inb = _mm256_and_ps(inb, _mm256_cmp_ps(iy_f, v_ymax, _CMP_LT_OQ));
    alignas(32) float ix_a[8], iy_a[8], inb_a[8];
    _mm256_store_ps(ix_a, ix_f);
    _mm256_store_ps(iy_a, iy_f);
    _mm256_store_ps(inb_a, inb);
    alignas(32) float sgx[8], sgy[8], smag[8];
    for (int k = 0; k < 8; ++k) {
      if (inb_a[k] != 0.f) {
        const int iy = int(iy_a[k]), ix = int(ix_a[k]);
        if (use_unit && opt.interleaved_unit &&
            opt.interleaved_unit->type()==CV_32FC3 && opt.interleaved_unit->size()==gx.size()) {
          const auto& u=opt.interleaved_unit->at<cv::Vec3f>(iy,ix);
          sgx[k]=u[0]; sgy[k]=u[1]; smag[k]=u[2];
        } else if (use_unit) {
          sgx[k] = ux->at<float>(iy, ix);
          sgy[k] = uy->at<float>(iy, ix);
          smag[k] = mag->at<float>(iy, ix);
        } else {
          sgx[k] = gx.at<float>(iy, ix);
          sgy[k] = gy.at<float>(iy, ix);
          smag[k] = 0.f;
        }
      } else {
        sgx[k] = sgy[k] = smag[k] = 0.f;
      }
    }
    __m256 vgx = _mm256_load_ps(sgx);
    __m256 vgy = _mm256_load_ps(sgy);
    __m256 vmag, vux, vuy;
    if (use_unit) {
      vmag = _mm256_load_ps(smag);
      vux = vgx;
      vuy = vgy;
    } else {
      vmag = _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(vgx, vgx), _mm256_mul_ps(vgy, vgy)));
      __m256 inv = _mm256_div_ps(v_one, _mm256_max_ps(vmag, _mm256_set1_ps(1e-20f)));
      vux = _mm256_mul_ps(vgx, inv);
      vuy = _mm256_mul_ps(vgy, inv);
    }
    __m256 valid = _mm256_and_ps(inb, _mm256_cmp_ps(vmag, v_gate, _CMP_GE_OQ));
    valid = _mm256_and_ps(valid, _mm256_cmp_ps(vmag, _mm256_setzero_ps(), _CMP_GT_OQ));
    __m256 vdx = _mm256_load_ps(ch.dx);
    __m256 vdy = _mm256_load_ps(ch.dy);
    __m256 q = _mm256_add_ps(_mm256_mul_ps(vdx, vux), _mm256_mul_ps(vdy, vuy));
    q = _mm256_min_ps(v_one, _mm256_max_ps(v_neg1, q));
    q = _mm256_and_ps(q, valid);
    __m256 vw = _mm256_load_ps(ch.w);
    __m256 contrib = _mm256_mul_ps(vw, q);
    __m256 supp = _mm256_and_ps(vw, valid);
    alignas(32) float ca[8], sa[8], qa[8], va[8];
    _mm256_store_ps(ca, contrib);
    _mm256_store_ps(sa, supp);
    _mm256_store_ps(va, valid);
    if (opt.skip_unused_greediness_sum && !opt.greediness_enabled) {
      for (int k = 0; k < 8; ++k) {
        sum += ca[k];
        support_w += sa[k];
        if (va[k] != 0.f) ++n_valid;
      }
    } else {
      _mm256_store_ps(qa, q);
      for (int k = 0; k < 8; ++k) {
        sum += ca[k];
        support_w += sa[k];
        sum_unnorm += qa[k];
        if (va[k] != 0.f) ++n_valid;
        const int visited = i + k + 1;
        if (opt.greediness_enabled && opt.polarity != PolarityMode::IgnoreGlobalPolarity &&
            GreedinessRejectByStyle(opt.greediness_style, double(sum_unnorm), visited, n,
                                    opt.reject_gate, opt.greediness, opt.greediness_pyr_num))
          return early_out(i + 8);
      }
    }
    if (opt.exact_early_reject &&
        ExactReject(double(sum), remaining, W, opt.polarity, opt.beam_exact_gate > 0.0 ? std::max(opt.reject_gate, opt.beam_exact_gate) : opt.reject_gate,
                    opt.beam_exact_gate > 0.0 ? std::max(opt.ub_eps, 1e-6) : opt.ub_eps))
      return early_out(i + 8);
    i += 8;
  }
  for (size_t t = 0; t < layout.tail.size(); ++t) {
    const auto& f = layout.tail[t];
    remaining -= double(f.w);
    const int ix = int(std::floor(col + double(f.x) + 0.5));
    const int iy = int(std::floor(row + double(f.y) + 0.5));
    bool valid = (ix >= 1 && iy >= 1 && ix < wmax && iy < hmax);
    float gx_v = 0, gy_v = 0, m = 0;
    if (valid) {
      if (use_unit) {
        m = mag->at<float>(iy, ix);
        gx_v = ux->at<float>(iy, ix);
        gy_v = uy->at<float>(iy, ix);
      } else {
        gx_v = gx.at<float>(iy, ix);
        gy_v = gy.at<float>(iy, ix);
        m = std::sqrt(gx_v * gx_v + gy_v * gy_v);
      }
      valid = (m >= float(opt.scene_min_gradient)) && (m > 0.f);
    }
    float q = 0;
    if (valid) {
      q = use_unit ? (f.dx * gx_v + f.dy * gy_v) : (f.dx * (gx_v / m) + f.dy * (gy_v / m));
      q = std::max(-1.f, std::min(1.f, q));
      ++n_valid;
      support_w += f.w;
    }
    sum += f.w * q;
    sum_unnorm += q;
    if (opt.exact_early_reject &&
        ExactReject(double(sum), remaining, W, opt.polarity, opt.beam_exact_gate > 0.0 ? std::max(opt.reject_gate, opt.beam_exact_gate) : opt.reject_gate,
                    opt.beam_exact_gate > 0.0 ? std::max(opt.ub_eps, 1e-6) : opt.ub_eps))
      return early_out(i + 1);
    if (opt.greediness_enabled && opt.polarity != PolarityMode::IgnoreGlobalPolarity &&
        GreedinessRejectByStyle(opt.greediness_style, double(sum_unnorm), i + 1, n, opt.reject_gate,
                                opt.greediness, opt.greediness_pyr_num))
      return early_out(i + 1);
    ++i;
  }
  out.n_valid = n_valid;
  out.n_visited = n;
  ApplyFinalScore(out, double(sum), double(support_w), opt);
  out.complete = true;
  return out;
#else
  return ScorePosePackedChunkInPlace(layout, gx, gy, col, row, opt, rejected_early, mag, ux, uy);
#endif
}

void ScorePosePackedChunkBatch(ScoreBackend backend, const PackedFeatureLayout& layout,
                               const cv::Mat& gx, const cv::Mat& gy, const double* cols, int nlane,
                               double row, const PoseScoreOptions& opt, ScoreBreakdown* outs,
                               bool* rejected_early, const cv::Mat* mag, const cv::Mat* ux,
                               const cv::Mat* uy) {
  if (nlane > 4) nlane = 4;
  if (nlane <= 0) return;
  if (!PackedChunkSimdEligible(backend, layout)) {
    for (int t = 0; t < nlane; ++t) {
      bool early = false;
      outs[t] = ScorePosePackedChunkDispatch(backend, layout, gx, gy, cols[t], row, opt, &early, mag,
                                             ux, uy);
      if (rejected_early) rejected_early[t] = early;
    }
    return;
  }
#if SHF_HAVE_AVX2
  const int n = layout.n;
  const double W = layout.W;
  const bool use_unit =
      mag && ux && uy && !mag->empty() && mag->size() == gx.size() && ux->size() == gx.size() &&
      uy->size() == gx.size();
  const __m256 v_row = _mm256_set1_ps(float(row));
  const __m256 v_gate = _mm256_set1_ps(float(opt.scene_min_gradient));
  const __m256 v_one = _mm256_set1_ps(1.f);
  const __m256 v_neg1 = _mm256_set1_ps(-1.f);
  const __m256 v_half = _mm256_set1_ps(0.5f);
  const int wmax = gx.cols - 1;
  const int hmax = gx.rows - 1;
  const __m256 v_xmin = _mm256_set1_ps(1.f);
  const __m256 v_ymin = _mm256_set1_ps(1.f);
  const __m256 v_xmax = _mm256_set1_ps(float(wmax));
  const __m256 v_ymax = _mm256_set1_ps(float(hmax));

  struct Lane {
    float sum = 0.f;
    float support_w = 0.f;
    float sum_unnorm = 0.f;
    int n_valid = 0;
    int i = 0;
    bool alive = true;
    bool early = false;
    ScoreBreakdown out;
  };
  Lane lane[4];
  for (int t = 0; t < nlane; ++t) {
    lane[t].out.n_points = n;
    lane[t].out.W = W;
    if (rejected_early) rejected_early[t] = false;
  }
  if (gx.empty() || gy.empty()) {
    for (int t = 0; t < nlane; ++t) {
      lane[t].out.complete = false;
      outs[t] = lane[t].out;
    }
    return;
  }

  auto kill = [&](Lane& L, int visited) {
    L.alive = false;
    L.early = true;
    L.out.n_valid = L.n_valid;
    L.out.n_visited = visited;
    L.out.support = double(L.support_w) / W;
    L.out.score = 0;
    L.out.complete = false;
  };

  double remaining = W;
  for (const auto& ch : layout.chunks) {
    remaining = ch.remaining_after;
    const __m256 fx = _mm256_load_ps(ch.x);
    const __m256 fy = _mm256_load_ps(ch.y);
    const __m256 fdx = _mm256_load_ps(ch.dx);
    const __m256 fdy = _mm256_load_ps(ch.dy);
    const __m256 fw = _mm256_load_ps(ch.w);
    for (int t = 0; t < nlane; ++t) {
      Lane& L = lane[t];
      if (!L.alive) continue;
      const __m256 v_col = _mm256_set1_ps(float(cols[t]));
      __m256 vx = _mm256_add_ps(v_col, fx);
      __m256 vy = _mm256_add_ps(v_row, fy);
      __m256 ix_f = _mm256_floor_ps(_mm256_add_ps(vx, v_half));
      __m256 iy_f = _mm256_floor_ps(_mm256_add_ps(vy, v_half));
      __m256 inb = _mm256_and_ps(_mm256_cmp_ps(ix_f, v_xmin, _CMP_GE_OQ),
                                 _mm256_cmp_ps(iy_f, v_ymin, _CMP_GE_OQ));
      inb = _mm256_and_ps(inb, _mm256_cmp_ps(ix_f, v_xmax, _CMP_LT_OQ));
      inb = _mm256_and_ps(inb, _mm256_cmp_ps(iy_f, v_ymax, _CMP_LT_OQ));
      alignas(32) float ix_a[8], iy_a[8], inb_a[8];
      _mm256_store_ps(ix_a, ix_f);
      _mm256_store_ps(iy_a, iy_f);
      _mm256_store_ps(inb_a, inb);
      alignas(32) float sgx[8], sgy[8], smag[8];
      for (int k = 0; k < 8; ++k) {
        if (inb_a[k] != 0.f) {
          const int iy = int(iy_a[k]), ix = int(ix_a[k]);
          if (use_unit) {
            sgx[k] = ux->at<float>(iy, ix);
            sgy[k] = uy->at<float>(iy, ix);
            smag[k] = mag->at<float>(iy, ix);
          } else {
            sgx[k] = gx.at<float>(iy, ix);
            sgy[k] = gy.at<float>(iy, ix);
            smag[k] = 0.f;
          }
        } else {
          sgx[k] = sgy[k] = smag[k] = 0.f;
        }
      }
      __m256 vgx = _mm256_load_ps(sgx);
      __m256 vgy = _mm256_load_ps(sgy);
      __m256 vmag, vux, vuy;
      if (use_unit) {
        vmag = _mm256_load_ps(smag);
        vux = vgx;
        vuy = vgy;
      } else {
        vmag = _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(vgx, vgx), _mm256_mul_ps(vgy, vgy)));
        __m256 inv = _mm256_div_ps(v_one, _mm256_max_ps(vmag, _mm256_set1_ps(1e-20f)));
        vux = _mm256_mul_ps(vgx, inv);
        vuy = _mm256_mul_ps(vgy, inv);
      }
      __m256 valid = _mm256_and_ps(inb, _mm256_cmp_ps(vmag, v_gate, _CMP_GE_OQ));
      valid = _mm256_and_ps(valid, _mm256_cmp_ps(vmag, _mm256_setzero_ps(), _CMP_GT_OQ));
      __m256 q = _mm256_add_ps(_mm256_mul_ps(fdx, vux), _mm256_mul_ps(fdy, vuy));
      q = _mm256_min_ps(v_one, _mm256_max_ps(v_neg1, q));
      q = _mm256_and_ps(q, valid);
      __m256 contrib = _mm256_mul_ps(fw, q);
      __m256 supp = _mm256_and_ps(fw, valid);
      alignas(32) float ca[8], sa[8], qa[8], va[8];
      _mm256_store_ps(ca, contrib);
      _mm256_store_ps(sa, supp);
      _mm256_store_ps(qa, q);
      _mm256_store_ps(va, valid);
      bool killed = false;
      for (int k = 0; k < 8; ++k) {
        L.sum += ca[k];
        L.support_w += sa[k];
        L.sum_unnorm += qa[k];
        if (va[k] != 0.f) ++L.n_valid;
        const int visited = L.i + k + 1;
        if (opt.greediness_enabled && opt.polarity != PolarityMode::IgnoreGlobalPolarity &&
            GreedinessRejectByStyle(opt.greediness_style, double(L.sum_unnorm), visited, n,
                                    opt.reject_gate, opt.greediness, opt.greediness_pyr_num)) {
          kill(L, L.i + 8);
          killed = true;
          break;
        }
      }
      if (!killed && opt.exact_early_reject &&
          ExactReject(double(L.sum), remaining, W, opt.polarity, opt.reject_gate, opt.ub_eps)) {
        kill(L, L.i + 8);
        killed = true;
      }
      if (!killed) L.i += 8;
    }
  }
  for (size_t ti = 0; ti < layout.tail.size(); ++ti) {
    const auto& f = layout.tail[ti];
    remaining -= double(f.w);
    for (int t = 0; t < nlane; ++t) {
      Lane& L = lane[t];
      if (!L.alive) continue;
      const int ix = int(std::floor(cols[t] + double(f.x) + 0.5));
      const int iy = int(std::floor(row + double(f.y) + 0.5));
      bool valid = (ix >= 1 && iy >= 1 && ix < wmax && iy < hmax);
      float gx_v = 0, gy_v = 0, m = 0;
      if (valid) {
        if (use_unit) {
          m = mag->at<float>(iy, ix);
          gx_v = ux->at<float>(iy, ix);
          gy_v = uy->at<float>(iy, ix);
        } else {
          gx_v = gx.at<float>(iy, ix);
          gy_v = gy.at<float>(iy, ix);
          m = std::sqrt(gx_v * gx_v + gy_v * gy_v);
        }
        valid = (m >= float(opt.scene_min_gradient)) && (m > 0.f);
      }
      float q = 0;
      if (valid) {
        q = use_unit ? (f.dx * gx_v + f.dy * gy_v) : (f.dx * (gx_v / m) + f.dy * (gy_v / m));
        q = std::max(-1.f, std::min(1.f, q));
        ++L.n_valid;
        L.support_w += f.w;
      }
      L.sum += f.w * q;
      L.sum_unnorm += q;
      if (opt.exact_early_reject &&
          ExactReject(double(L.sum), remaining, W, opt.polarity, opt.reject_gate, opt.ub_eps)) {
        kill(L, L.i + 1);
        continue;
      }
      if (opt.greediness_enabled && opt.polarity != PolarityMode::IgnoreGlobalPolarity &&
          GreedinessRejectByStyle(opt.greediness_style, double(L.sum_unnorm), L.i + 1, n,
                                  opt.reject_gate, opt.greediness, opt.greediness_pyr_num)) {
        kill(L, L.i + 1);
        continue;
      }
      ++L.i;
    }
  }
  for (int t = 0; t < nlane; ++t) {
    Lane& L = lane[t];
    if (L.alive) {
      L.out.n_valid = L.n_valid;
      L.out.n_visited = n;
      ApplyFinalScore(L.out, double(L.sum), double(L.support_w), opt);
      L.out.complete = true;
    }
    outs[t] = L.out;
    if (rejected_early) rejected_early[t] = L.early;
  }
#else
  for (int t = 0; t < nlane; ++t) {
    bool early = false;
    outs[t] = ScorePosePackedChunkDispatch(backend, layout, gx, gy, cols[t], row, opt, &early, mag, ux,
                                           uy);
    if (rejected_early) rejected_early[t] = early;
  }
#endif
}

ScoreBreakdown ScorePosePackedI16Dispatch(ScoreBackend backend, const PackedFeatureI16* feats,
                                          int n, double W, const cv::Mat& gx, const cv::Mat& gy,
                                          int col_i, int row_i, const PoseScoreOptions& opt,
                                          bool* rejected_early, const cv::Mat* mag,
                                          const cv::Mat* ux, const cv::Mat* uy) {
  // v0: scalar I16 is the correctness baseline; SIMD I16 mirrors float packed gather style.
  if (!(backend == ScoreBackend::Simd && SimdScoreAvailable() && n >= 8)) {
    return ScorePosePackedI16(feats, n, W, gx, gy, col_i, row_i, opt, rejected_early, mag, ux, uy);
  }
#if SHF_HAVE_AVX2
  const bool use_unit =
      mag && ux && uy && !mag->empty() && mag->size() == gx.size() && ux->size() == gx.size() &&
      uy->size() == gx.size();
  if (rejected_early) *rejected_early = false;
  ScoreBreakdown out;
  out.n_points = n;
  out.W = W;
  if (!feats || n <= 0 || W <= 0 || gx.empty() || gy.empty()) {
    out.complete = false;
    return out;
  }
  const __m256 v_gate = _mm256_set1_ps(float(opt.scene_min_gradient));
  const __m256 v_one = _mm256_set1_ps(1.f);
  const __m256 v_neg1 = _mm256_set1_ps(-1.f);
  const int wmax = gx.cols - 1;
  const int hmax = gx.rows - 1;

  float sum = 0.f, support_w = 0.f, sum_unnorm = 0.f;
  double remaining = W;
  int n_valid = 0;
  int i = 0;

  auto early_out = [&]() {
    if (rejected_early) *rejected_early = true;
    out.n_valid = n_valid;
    out.support = double(support_w) / W;
    out.score = 0;
    out.complete = false;
    return out;
  };

  alignas(32) float bdx[8], bdy[8], bw[8], sgx[8], sgy[8], smag[8], inb_a[8];
  for (; i + 8 <= n; i += 8) {
    for (int k = 0; k < 8; ++k) {
      const auto& f = feats[i + k];
      const int ix = col_i + int(f.ox);
      const int iy = row_i + int(f.oy);
      bdx[k] = f.dx;
      bdy[k] = f.dy;
      bw[k] = f.w;
      remaining -= double(f.w);
      const bool inb = (ix >= 1 && iy >= 1 && ix < wmax && iy < hmax);
      inb_a[k] = inb ? 1.f : 0.f;
      if (inb) {
        if (use_unit) {
          sgx[k] = ux->at<float>(iy, ix);
          sgy[k] = uy->at<float>(iy, ix);
          smag[k] = mag->at<float>(iy, ix);
        } else {
          sgx[k] = gx.at<float>(iy, ix);
          sgy[k] = gy.at<float>(iy, ix);
          smag[k] = 0.f;
        }
      } else {
        sgx[k] = sgy[k] = smag[k] = 0.f;
      }
    }
    __m256 inb = _mm256_cmp_ps(_mm256_load_ps(inb_a), _mm256_setzero_ps(), _CMP_GT_OQ);
    __m256 vgx = _mm256_load_ps(sgx);
    __m256 vgy = _mm256_load_ps(sgy);
    __m256 vmag, vux, vuy;
    if (use_unit) {
      vmag = _mm256_load_ps(smag);
      vux = vgx;
      vuy = vgy;
    } else {
      vmag = _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(vgx, vgx), _mm256_mul_ps(vgy, vgy)));
      __m256 inv = _mm256_div_ps(v_one, _mm256_max_ps(vmag, _mm256_set1_ps(1e-20f)));
      vux = _mm256_mul_ps(vgx, inv);
      vuy = _mm256_mul_ps(vgy, inv);
    }
    __m256 valid = _mm256_and_ps(inb, _mm256_cmp_ps(vmag, v_gate, _CMP_GE_OQ));
    valid = _mm256_and_ps(valid, _mm256_cmp_ps(vmag, _mm256_setzero_ps(), _CMP_GT_OQ));
    __m256 vdx = _mm256_load_ps(bdx);
    __m256 vdy = _mm256_load_ps(bdy);
    __m256 q = _mm256_add_ps(_mm256_mul_ps(vdx, vux), _mm256_mul_ps(vdy, vuy));
    q = _mm256_min_ps(v_one, _mm256_max_ps(v_neg1, q));
    q = _mm256_and_ps(q, valid);
    __m256 vw = _mm256_load_ps(bw);
    __m256 contrib = _mm256_mul_ps(vw, q);
    __m256 supp = _mm256_and_ps(vw, valid);
    alignas(32) float ca[8], sa[8], qa[8], va[8];
    _mm256_store_ps(ca, contrib);
    _mm256_store_ps(sa, supp);
    _mm256_store_ps(qa, q);
    _mm256_store_ps(va, valid);
    for (int k = 0; k < 8; ++k) {
      sum += ca[k];
      support_w += sa[k];
      sum_unnorm += qa[k];
      if (va[k] != 0.f) ++n_valid;
      const int visited = i + k + 1;
      if (opt.greediness_enabled && opt.polarity != PolarityMode::IgnoreGlobalPolarity &&
          GreedinessRejectByStyle(opt.greediness_style, double(sum_unnorm), visited, n,
                                  opt.reject_gate, opt.greediness, opt.greediness_pyr_num))
        return early_out();
    }
    if (opt.exact_early_reject &&
        ExactReject(double(sum), remaining, W, opt.polarity, opt.reject_gate, opt.ub_eps))
      return early_out();
  }
  for (; i < n; ++i) {
    const auto& f = feats[i];
    remaining -= double(f.w);
    const int ix = col_i + int(f.ox);
    const int iy = row_i + int(f.oy);
    bool valid = (ix >= 1 && iy >= 1 && ix < wmax && iy < hmax);
    float gx_v = 0, gy_v = 0, m = 0;
    if (valid) {
      if (use_unit) {
        m = mag->at<float>(iy, ix);
        gx_v = ux->at<float>(iy, ix);
        gy_v = uy->at<float>(iy, ix);
      } else {
        gx_v = gx.at<float>(iy, ix);
        gy_v = gy.at<float>(iy, ix);
        m = std::sqrt(gx_v * gx_v + gy_v * gy_v);
      }
      valid = (m >= float(opt.scene_min_gradient)) && (m > 0.f);
    }
    float q = 0;
    if (valid) {
      if (use_unit)
        q = f.dx * gx_v + f.dy * gy_v;
      else
        q = f.dx * (gx_v / m) + f.dy * (gy_v / m);
      q = std::max(-1.f, std::min(1.f, q));
      ++n_valid;
      support_w += f.w;
    }
    sum += f.w * q;
    sum_unnorm += q;
    if (opt.exact_early_reject &&
        ExactReject(double(sum), remaining, W, opt.polarity, opt.reject_gate, opt.ub_eps))
      return early_out();
    if (opt.greediness_enabled && opt.polarity != PolarityMode::IgnoreGlobalPolarity &&
        GreedinessRejectByStyle(opt.greediness_style, double(sum_unnorm), i + 1, n, opt.reject_gate,
                                opt.greediness, opt.greediness_pyr_num))
      return early_out();
  }
  out.n_valid = n_valid;
  ApplyFinalScore(out, double(sum), double(support_w), opt);
  out.complete = true;
  return out;
#else
  return ScorePosePackedI16(feats, n, W, gx, gy, col_i, row_i, opt, rejected_early, mag, ux, uy);
#endif
}

void ScorePackedI16CandX8(const PackedFeatureI16* feats, int n, double W, const cv::Mat& mag,
                          const cv::Mat& ux, const cv::Mat& uy, int x0, int row_i,
                          double scene_min_gradient, PolarityMode polarity, float* out_score,
                          float* out_support, int* out_n_valid) {
  for (int k = 0; k < 8; ++k) {
    out_score[k] = 0.f;
    out_support[k] = 0.f;
    if (out_n_valid) out_n_valid[k] = 0;
  }
  if (!feats || n <= 0 || W <= 0 || mag.empty() || ux.empty() || uy.empty() || !out_score ||
      !out_support) {
    return;
  }
  const int wmax = mag.cols - 1;
  const int hmax = mag.rows - 1;
  const float gate = float(scene_min_gradient);

#if SHF_HAVE_AVX2
  __m256 v_sum = _mm256_setzero_ps();
  __m256 v_supp = _mm256_setzero_ps();
  alignas(32) int nval[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const __m256 v_gate = _mm256_set1_ps(gate);
  const __m256 v_one = _mm256_set1_ps(1.f);
  const __m256 v_neg1 = _mm256_set1_ps(-1.f);
  const __m256 v_wmax = _mm256_set1_ps(float(wmax));
  const __m256 v_one_i = _mm256_set1_ps(1.f);

  for (int i = 0; i < n; ++i) {
    const auto& f = feats[i];
    const int iy = row_i + int(f.oy);
    const int base_ix = x0 + int(f.ox);
    const __m256 v_dx = _mm256_set1_ps(f.dx);
    const __m256 v_dy = _mm256_set1_ps(f.dy);
    const __m256 v_w = _mm256_set1_ps(f.w);

    alignas(32) float sgx[8], sgy[8], smag[8], inb_a[8];
    if (iy >= 1 && iy < hmax && base_ix >= 1 && base_ix + 7 < wmax) {
      // Fast path: 8 contiguous samples fully inside valid band.
      const float* pux = ux.ptr<float>(iy) + base_ix;
      const float* puy = uy.ptr<float>(iy) + base_ix;
      const float* pmag = mag.ptr<float>(iy) + base_ix;
      __m256 vux = _mm256_loadu_ps(pux);
      __m256 vuy = _mm256_loadu_ps(puy);
      __m256 vmag = _mm256_loadu_ps(pmag);
      __m256 valid = _mm256_and_ps(_mm256_cmp_ps(vmag, v_gate, _CMP_GE_OQ),
                                   _mm256_cmp_ps(vmag, _mm256_setzero_ps(), _CMP_GT_OQ));
      __m256 q = _mm256_add_ps(_mm256_mul_ps(v_dx, vux), _mm256_mul_ps(v_dy, vuy));
      q = _mm256_min_ps(v_one, _mm256_max_ps(v_neg1, q));
      q = _mm256_and_ps(q, valid);
      v_sum = _mm256_add_ps(v_sum, _mm256_mul_ps(v_w, q));
      v_supp = _mm256_add_ps(v_supp, _mm256_and_ps(v_w, valid));
      alignas(32) float va[8];
      _mm256_store_ps(va, valid);
      for (int k = 0; k < 8; ++k)
        if (va[k] != 0.f) ++nval[k];
    } else {
      for (int k = 0; k < 8; ++k) {
        const int ix = base_ix + k;
        const bool inb = (iy >= 1 && iy < hmax && ix >= 1 && ix < wmax);
        inb_a[k] = inb ? 1.f : 0.f;
        if (inb) {
          sgx[k] = ux.at<float>(iy, ix);
          sgy[k] = uy.at<float>(iy, ix);
          smag[k] = mag.at<float>(iy, ix);
        } else {
          sgx[k] = sgy[k] = smag[k] = 0.f;
        }
      }
      __m256 inb = _mm256_cmp_ps(_mm256_load_ps(inb_a), _mm256_setzero_ps(), _CMP_GT_OQ);
      __m256 vux = _mm256_load_ps(sgx);
      __m256 vuy = _mm256_load_ps(sgy);
      __m256 vmag = _mm256_load_ps(smag);
      __m256 valid = _mm256_and_ps(inb, _mm256_cmp_ps(vmag, v_gate, _CMP_GE_OQ));
      valid = _mm256_and_ps(valid, _mm256_cmp_ps(vmag, _mm256_setzero_ps(), _CMP_GT_OQ));
      __m256 q = _mm256_add_ps(_mm256_mul_ps(v_dx, vux), _mm256_mul_ps(v_dy, vuy));
      q = _mm256_min_ps(v_one, _mm256_max_ps(v_neg1, q));
      q = _mm256_and_ps(q, valid);
      v_sum = _mm256_add_ps(v_sum, _mm256_mul_ps(v_w, q));
      v_supp = _mm256_add_ps(v_supp, _mm256_and_ps(v_w, valid));
      alignas(32) float va[8];
      _mm256_store_ps(va, valid);
      for (int k = 0; k < 8; ++k)
        if (va[k] != 0.f) ++nval[k];
    }
    (void)v_wmax;
    (void)v_one_i;
  }

  alignas(32) float sum_a[8], supp_a[8];
  _mm256_store_ps(sum_a, v_sum);
  _mm256_store_ps(supp_a, v_supp);
  const float invW = float(1.0 / W);
  for (int k = 0; k < 8; ++k) {
    float sc = sum_a[k] * invW;
    if (polarity == PolarityMode::IgnoreGlobalPolarity) sc = std::fabs(sc);
    out_score[k] = sc;
    out_support[k] = supp_a[k] * invW;
    if (out_n_valid) out_n_valid[k] = nval[k];
  }
#else
  PoseScoreOptions ps;
  ps.exact_early_reject = false;
  ps.greediness_enabled = false;
  ps.scene_min_gradient = scene_min_gradient;
  ps.polarity = polarity;
  cv::Mat gx_dummy, gy_dummy;  // unused when mag/ux/uy set — ScorePosePackedI16 needs gx size
  gx_dummy = mag;
  gy_dummy = mag;
  for (int k = 0; k < 8; ++k) {
    auto br = ScorePosePackedI16(feats, n, W, gx_dummy, gy_dummy, x0 + k, row_i, ps, nullptr, &mag,
                                 &ux, &uy);
    out_score[k] = float(br.score);
    out_support[k] = float(br.support);
    if (out_n_valid) out_n_valid[k] = br.n_valid;
  }
#endif
}

}  // namespace SHF
