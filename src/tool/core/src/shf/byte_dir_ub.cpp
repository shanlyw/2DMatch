#include "shf/byte_dir_ub.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include "shf/score_simd.hpp"
#if (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))) || (defined(__SSSE3__) && defined(__SSE4_1__))
#define SHF_BYTE_SHUFFLE_COMPILED 1
#include <immintrin.h>
#else
#define SHF_BYTE_SHUFFLE_COMPILED 0
#endif

// thread_local sum scratch (g8b); one buffer per OpenMP worker.

namespace SHF {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kBinWidth = kTwoPi / double(kByteDirBins);

inline double WrapTwoPi(double a) {
  while (a < 0.0) a += kTwoPi;
  while (a >= kTwoPi) a -= kTwoPi;
  return a;
}

inline double DotUnitAtAngle(double dx, double dy, double phi) {
  return dx * std::cos(phi) + dy * std::sin(phi);
}

inline int FloorHalf(double v) { return int(std::floor(v + 0.5)); }

// Float SIMD uses floor(float(float(anchor)+offset)+0.5f), whereas scalar
// and SIMD tails use double arithmetic. Certify a common integer offset;
// otherwise use q<=1 instead of choosing either of the two sampled pixels.
// 4*epsilon*(|anchor|+|offset|+1) bounds both float additions conservatively.
double SafeAnchorRadius(float offset) {
  const double v = double(offset);
  if (!std::isfinite(v) || std::abs(v) >= 1048576.0) return -1.0;
  // Half-integer sums/additions are exact below 2^22. Use a smaller limit.
  if (v * 2.0 == std::floor(v * 2.0)) return 1048576.0 - std::abs(v);
  const double f = v - std::floor(v);
  return std::min(1048576.0 - std::abs(v),
      std::abs(f - 0.5) / (4.0 * std::numeric_limits<float>::epsilon()) - std::abs(v) - 1.0);
}

double AnchorRadius(const cv::Mat& map, double col, double row) {
  if (!std::isfinite(col) || !std::isfinite(row) || col != std::floor(col) ||
      row != std::floor(row)) return std::numeric_limits<double>::infinity();
  return std::max({double(map.cols), double(map.rows), std::abs(col), std::abs(row)});
}

float ConservativeBin(float dx, float dy, int bin) {
  const double norm = std::hypot(double(dx), double(dy));
  if (!std::isfinite(norm)) return 1.f;
  // Validity disagreements use kByteDirUncertain, not a directional bin.
  // Preserve feature norm; packed directions are not exactly unit.
  const double v = std::clamp(norm * MaxCosInBin(dx, dy, bin) +
      16.0 * std::numeric_limits<float>::epsilon() * std::max(1.0, norm), -1.0, 1.0);
  return std::min(1.f, std::nextafter(float(v), std::numeric_limits<float>::infinity()));
}

double RoundoffSlack(int n, double weight_sum) {
  const double ne = (double(n) + 2.0) * std::numeric_limits<float>::epsilon();
  return ne < 0.5 ? weight_sum * ne / (1.0 - ne) : std::numeric_limits<double>::infinity();
}

// g5–g7 production path. g8 gather-SIMD vetoed. g8b: TLS sum scratch (no per-call alloc).
void RejectRowFeatureMajor(const ByteDirUbAccel& accel, double W, const cv::Mat& byte_dir, int y,
                           int x0, int count, int x_step, double gate, double eps,
                           std::uint8_t* reject_out) {
  if (!reject_out || count <= 0) return;
  const double e = (eps > 0.0) ? eps : 1e-9;
  double thresh = (gate - e) * W - accel.roundoff_slack;
  const int wmax = byte_dir.cols - 1;
  const int hmax = byte_dir.rows - 1;
  const int step = std::max(1, x_step);
  const double radius = std::max(AnchorRadius(byte_dir, x0, y),
      AnchorRadius(byte_dir, double(x0) + double(count - 1) * step, y));
  thread_local std::vector<double> tls_sum;
  if (int(tls_sum.size()) < count) tls_sum.resize(size_t(count));
  double* sum = tls_sum.data();
  std::fill(sum, sum + count, 0.0);

  for (int fi = 0; fi < accel.n; ++fi) {
    const double ww = double(accel.w[size_t(fi)]);
    if (!(ww > 0.0)) continue;
    if (!(radius < accel.sampling_safe_radius[size_t(fi)])) {
      thresh -= ww;
      continue;
    }
    const int iy = y + accel.oy[size_t(fi)];
    const int ox = accel.ox[size_t(fi)];
    if (!(iy >= 1 && iy < hmax)) continue;
    const std::uint8_t* row = byte_dir.ptr<std::uint8_t>(iy);
    const float* lut = accel.cos[size_t(fi)].data();
    for (int i = 0; i < count; ++i) {
      const int ix = x0 + i * step + ox;
      if (!(ix >= 1 && ix < wmax)) continue;
      const std::uint8_t b = row[ix];
      if (b == kByteDirUncertain) { sum[i] += ww; continue; }
      if (b == kByteDirInvalid || b >= kByteDirBins) continue;
      sum[i] += ww * double(lut[b]);
    }
  }

  for (int i = 0; i < count; ++i) reject_out[i] = (sum[i] < thresh) ? 1 : 0;
}

}  // namespace

cv::Mat BuildByteDirMap(const cv::Mat& gx, const cv::Mat& gy, double scene_min_gradient) {
  cv::Mat out;
  if (gx.empty() || gy.empty() || gx.size() != gy.size() || gx.type() != CV_32F ||
      gy.type() != CV_32F) {
    return out;
  }
  out.create(gx.rows, gx.cols, CV_8U);
  out.setTo(cv::Scalar(kByteDirInvalid));
  const int x1 = std::max(1, gx.cols - 1);
  const int y1 = std::max(1, gx.rows - 1);
  for (int y = 1; y < y1; ++y) {
    const float* px = gx.ptr<float>(y);
    const float* py = gy.ptr<float>(y);
    std::uint8_t* po = out.ptr<std::uint8_t>(y);
    for (int x = 1; x < x1; ++x) {
      const double sx = double(px[x]);
      const double sy = double(py[x]);
      const double m2 = sx * sx + sy * sy;
      const float mf = std::sqrt(px[x] * px[x] + py[x] * py[x]);
      const bool float_valid = mf >= float(scene_min_gradient) && mf > 0.f;
      const bool double_valid = std::sqrt(m2) >= scene_min_gradient && m2 > 0.0;
      const bool cached_valid = double(mf) >= scene_min_gradient && mf > 0.f;
      if (!(double_valid || float_valid || cached_valid)) {
        po[x] = kByteDirInvalid;
        continue;
      }
      if (!(double_valid && float_valid && cached_valid) || !std::isfinite(mf) || mf < 1e-10f) {
        po[x] = kByteDirUncertain;
        continue;
      }
      double a = std::atan2(sy, sx);
      a = WrapTwoPi(a);
      int bin = int(a / kBinWidth);
      if (bin < 0) bin = 0;
      if (bin >= kByteDirBins) bin = kByteDirBins - 1;
      po[x] = std::uint8_t(bin);
    }
  }
  return out;
}

double MaxCosInBin(double dx, double dy, int bin) {
  if (bin < 0 || bin >= kByteDirBins) return 0.0;
  const double n2 = dx * dx + dy * dy;
  if (!(n2 > 0.0)) return 0.0;
  const double inv = 1.0 / std::sqrt(n2);
  dx *= inv;
  dy *= inv;

  const double lo = double(bin) * kBinWidth;
  const double hi = lo + kBinWidth;
  const double a = WrapTwoPi(std::atan2(dy, dx));

  if ((a >= lo && a < hi) || (bin == kByteDirBins - 1 && a >= lo && a <= kTwoPi + 1e-15)) {
    return 1.0;
  }
  for (double shift : {0.0, kTwoPi, -kTwoPi}) {
    const double ap = a + shift;
    if (ap >= lo && ap < hi) return 1.0;
  }

  const double vlo = DotUnitAtAngle(dx, dy, lo);
  const double vhi = DotUnitAtAngle(dx, dy, hi - 1e-12);
  return std::max(vlo, vhi);
}

double PackedByteDirUpperBound(const PackedFeature* feats, int n, double W, const cv::Mat& byte_dir,
                              double col, double row, PolarityMode polarity) {
  if (polarity != PolarityMode::UsePolarity) {
    return std::numeric_limits<double>::infinity();
  }
  if (!feats || n <= 0 || !(W > 0.0) || byte_dir.empty() || byte_dir.type() != CV_8U) {
    return 0.0;
  }
  const int wmax = byte_dir.cols - 1;
  const int hmax = byte_dir.rows - 1;
  double sum = 0.0;
  double weight_sum = 0.0;
  const double radius = AnchorRadius(byte_dir, col, row);
  for (int i = 0; i < n; ++i) {
    const PackedFeature& f = feats[i];
    const double ww = double(f.w);
    if (!(ww > 0.0)) continue;
    weight_sum += ww;
    if (!(radius < std::min(SafeAnchorRadius(f.x), SafeAnchorRadius(f.y)))) {
      sum += ww;
      continue;
    }
    const int ix = FloorHalf(col + double(f.x));
    const int iy = FloorHalf(row + double(f.y));
    if (!(ix >= 1 && iy >= 1 && ix < wmax && iy < hmax)) continue;
    const std::uint8_t b = byte_dir.at<std::uint8_t>(iy, ix);
    if (b == kByteDirUncertain) { sum += ww; continue; }
    if (b == kByteDirInvalid || b >= kByteDirBins) continue;
    sum += ww * double(ConservativeBin(f.dx, f.dy, int(b)));
  }
  return (sum + RoundoffSlack(n, weight_sum)) / W;
}

bool ByteDirUpperBoundReject(const PackedFeature* feats, int n, double W, const cv::Mat& byte_dir,
                            double col, double row, double gate, double eps,
                            PolarityMode polarity) {
  if (polarity != PolarityMode::UsePolarity) return false;
  const double ub = PackedByteDirUpperBound(feats, n, W, byte_dir, col, row, polarity);
  if (!(std::isfinite(ub))) return false;
  const double e = (eps > 0.0) ? eps : 1e-9;
  return ub < gate - e;
}

ByteDirUbFeatTable BuildByteDirUbFeatTable(const PackedFeature* feats, int n) {
  return BuildByteDirUbAccel(feats, n).cos;
}

// G75: reuse feature invariants and exact fixed endpoints; keep conservative table values.
ByteDirUbAccel BuildByteDirUbAccel(const PackedFeature* feats, int n) {
  struct Endpoint{double lo,hi,clo,slo,chi,shi;};
  static const auto endpoints=[](){std::array<Endpoint,kByteDirBins> e{};for(int b=0;b<kByteDirBins;++b){
    const double lo=double(b)*kBinWidth,hi=lo+kBinWidth;
    e[size_t(b)]={lo,hi,std::cos(lo),std::sin(lo),std::cos(hi-1e-12),std::sin(hi-1e-12)};
  }return e;}();
  ByteDirUbAccel a;
  if (!feats || n <= 0) return a;
  a.n = n;
  a.cos.resize(size_t(n));
  a.ox.resize(size_t(n));
  a.oy.resize(size_t(n));
  a.w.resize(size_t(n));
  a.sampling_safe_radius.resize(size_t(n));
  double weight_sum = 0.0;
  for (int i = 0; i < n; ++i) {
    a.ox[size_t(i)] = std::isfinite(feats[i].x) && std::abs(feats[i].x)<1048576.f ? FloorHalf(double(feats[i].x)) : 0;
    a.oy[size_t(i)] = std::isfinite(feats[i].y) && std::abs(feats[i].y)<1048576.f ? FloorHalf(double(feats[i].y)) : 0;
    a.w[size_t(i)] = feats[i].w;
    weight_sum += std::max(0.0, double(feats[i].w));
    a.sampling_safe_radius[size_t(i)] = std::min(SafeAnchorRadius(feats[i].x), SafeAnchorRadius(feats[i].y));
    const double norm=std::hypot(double(feats[i].dx),double(feats[i].dy));
    const double n2=double(feats[i].dx)*double(feats[i].dx)+double(feats[i].dy)*double(feats[i].dy);
    double dx=double(feats[i].dx),dy=double(feats[i].dy),angle=0;
    if(n2>0 && std::isfinite(norm)) {
      const double inv=1.0/std::sqrt(n2);dx*=inv;dy*=inv;
      angle=WrapTwoPi(std::atan2(dy,dx));
    }
    for(int b=0;b<kByteDirBins;++b) {
      if(!std::isfinite(norm)){a.cos[size_t(i)][size_t(b)]=1.f;continue;}
      double c=0;
      if(n2>0) {
        const auto& e=endpoints[size_t(b)];
        bool inside=(angle>=e.lo && angle<e.hi) || (b==kByteDirBins-1 && angle>=e.lo && angle<=kTwoPi+1e-15);
        if(!inside)for(double shift:{0.0,kTwoPi,-kTwoPi}){const double ap=angle+shift;if(ap>=e.lo && ap<e.hi){inside=true;break;}}
        c=inside?1.0:std::max(dx*e.clo+dy*e.slo,dx*e.chi+dy*e.shi);
      }
      const double v=std::clamp(norm*c+16.0*std::numeric_limits<float>::epsilon()*std::max(1.0,norm),-1.0,1.0);
      a.cos[size_t(i)][size_t(b)]=std::min(1.f,std::nextafter(float(v),std::numeric_limits<float>::infinity()));
    }
  }
  a.roundoff_slack = RoundoffSlack(n, weight_sum);
  return a;
}

double ByteDirUniformDirectionUpper(const ByteDirUbAccel& accel, double W) {
  if (accel.n <= 0 || !(W > 0.0) || int(accel.cos.size()) != accel.n || int(accel.w.size()) != accel.n) {
    return 0.0;
  }
  double best = 0.0;
  for (int b = 0; b < kByteDirBins; ++b) {
    double sum = 0.0;
    for (int i = 0; i < accel.n; ++i) {
      sum += double(accel.w[size_t(i)]) * double(accel.cos[size_t(i)][size_t(b)]);
    }
    best = std::max(best, sum / W);
  }
  return best;
}

double PackedByteDirUpperBoundTable(const PackedFeature* feats, int n, double W,
                                   const ByteDirUbFeatTable& table, const cv::Mat& byte_dir,
                                   double col, double row, PolarityMode polarity) {
  if (polarity != PolarityMode::UsePolarity) {
    return std::numeric_limits<double>::infinity();
  }
  if (!feats || n <= 0 || !(W > 0.0) || byte_dir.empty() || byte_dir.type() != CV_8U ||
      int(table.size()) != n) {
    return 0.0;
  }
  const int wmax = byte_dir.cols - 1;
  const int hmax = byte_dir.rows - 1;
  double sum = 0.0;
  double weight_sum = 0.0;
  const double radius = AnchorRadius(byte_dir, col, row);
  for (int i = 0; i < n; ++i) {
    const PackedFeature& f = feats[i];
    const double ww = double(f.w);
    if (!(ww > 0.0)) continue;
    weight_sum += ww;
    if (!(radius < std::min(SafeAnchorRadius(f.x), SafeAnchorRadius(f.y)))) {
      sum += ww;
      continue;
    }
    const int ix = FloorHalf(col + double(f.x));
    const int iy = FloorHalf(row + double(f.y));
    if (!(ix >= 1 && iy >= 1 && ix < wmax && iy < hmax)) continue;
    const std::uint8_t b = byte_dir.at<std::uint8_t>(iy, ix);
    if (b == kByteDirUncertain) { sum += ww; continue; }
    if (b == kByteDirInvalid || b >= kByteDirBins) continue;
    sum += ww * double(table[size_t(i)][size_t(b)]);
  }
  return (sum + RoundoffSlack(n, weight_sum)) / W;
}

double PackedByteDirUpperBoundAccel(const ByteDirUbAccel& accel, double W, const cv::Mat& byte_dir,
                                   double col, double row, PolarityMode polarity) {
  if (polarity != PolarityMode::UsePolarity) {
    return std::numeric_limits<double>::infinity();
  }
  if (accel.n <= 0 || !(W > 0.0) || byte_dir.empty() || byte_dir.type() != CV_8U ||
      int(accel.cos.size()) != accel.n) {
    return 0.0;
  }
  const int wmax = byte_dir.cols - 1;
  const int hmax = byte_dir.rows - 1;
  const double radius = AnchorRadius(byte_dir, col, row);
  if (!std::isfinite(radius)) return std::numeric_limits<double>::infinity();
  if (radius >= 1048576.0) return std::numeric_limits<double>::infinity();
  const int coli = int(col);
  const int rowi = int(row);
  double sum = 0.0;
  for (int i = 0; i < accel.n; ++i) {
    const float ww = accel.w[size_t(i)];
    if (!(ww > 0.f)) continue;
    if (!(radius < accel.sampling_safe_radius[size_t(i)])) {
      sum += double(ww);
      continue;
    }
    const int ix = coli + accel.ox[size_t(i)];
    const int iy = rowi + accel.oy[size_t(i)];
    if (!(ix >= 1 && iy >= 1 && ix < wmax && iy < hmax)) continue;
    const std::uint8_t b = byte_dir.at<std::uint8_t>(iy, ix);
    if (b == kByteDirUncertain) { sum += double(ww); continue; }
    if (b == kByteDirInvalid || b >= kByteDirBins) continue;
    sum += double(ww) * double(accel.cos[size_t(i)][size_t(b)]);
  }
  return (sum + accel.roundoff_slack) / W;
}

bool ByteDirUpperBoundRejectTable(const PackedFeature* feats, int n, double W,
                                 const ByteDirUbFeatTable& table, const cv::Mat& byte_dir,
                                 double col, double row, double gate, double eps,
                                 PolarityMode polarity) {
  if (polarity != PolarityMode::UsePolarity) return false;
  const double ub =
      PackedByteDirUpperBoundTable(feats, n, W, table, byte_dir, col, row, polarity);
  if (!(std::isfinite(ub))) return false;
  const double e = (eps > 0.0) ? eps : 1e-9;
  return ub < gate - e;
}

bool ByteDirUpperBoundRejectAccel(const ByteDirUbAccel& accel, double W, const cv::Mat& byte_dir,
                                 double col, double row, double gate, double eps,
                                 PolarityMode polarity) {
  if (polarity != PolarityMode::UsePolarity) return false;
  const double ub = PackedByteDirUpperBoundAccel(accel, W, byte_dir, col, row, polarity);
  if (!(std::isfinite(ub))) return false;
  const double e = (eps > 0.0) ? eps : 1e-9;
  return ub < gate - e;
}

#include "byte_dir_ub_shuffle.hpp"

void ByteDirUpperBoundRejectRowAccel(const ByteDirUbAccel& accel, double W, const cv::Mat& byte_dir,
                                    int y, int x0, int count, int x_step, double gate, double eps,
                                    PolarityMode polarity, std::uint8_t* reject_out) {
  if (!reject_out || count <= 0) return;
  if (polarity != PolarityMode::UsePolarity || accel.n <= 0 || !(W > 0.0) || byte_dir.empty() ||
      byte_dir.type() != CV_8U || x_step < 1) {
    for (int i = 0; i < count; ++i) reject_out[i] = 0;
    return;
  }
#if SHF_BYTE_SHUFFLE_COMPILED
  if (accel.shuffle && accel.shuffle->W == W && x_step == 2 &&
      count >= kByteDirShuffleMinRowCount) {
    RejectRowShuffle<true>(accel, *accel.shuffle, W, byte_dir, y, x0, count, x_step,
                          gate, eps, polarity, reject_out);
    return;
  }
#endif
  RejectRowFeatureMajor(accel, W, byte_dir, y, x0, count, x_step, gate, eps, reject_out);
}

}  // namespace SHF
