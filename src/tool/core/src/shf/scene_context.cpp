#include "shf/scene_context.hpp"

#include "shf/geometry.hpp"
#include "shf/gray.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>
#include <opencv2/imgproc.hpp>

#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(__AVX2__) || defined(_MSC_VER)
#include <immintrin.h>
#define SHF_SCENE_AVX2 1
#else
#define SHF_SCENE_AVX2 0
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace SHF {
struct GradientTiles {
  int nx=0, ny=0;
  std::unique_ptr<std::atomic<bool>[]> ready;
  std::mutex fill_mutex;
};
namespace {

using Clock = std::chrono::steady_clock;

void PyrDownCeilHalf(const cv::Mat& src, cv::Mat& dst) {
  const int nw = CeilHalf(src.cols);
  const int nh = CeilHalf(src.rows);
  if (nw < 1 || nh < 1) {
    dst.release();
    return;
  }
  cv::pyrDown(src, dst, cv::Size(nw, nh));
}

std::atomic<int> g_frame_seq{0};

inline double MsSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Mag + unit directions; bitwise-equivalent to scalar m>0 ? g/m : 0 (within float ops).
void FillMagUnitRow(const float* pgx, const float* pgy, float* pmag, float* pux, float* puy,
                   int cols) {
  int x = 0;
#if SHF_SCENE_AVX2
  const __m256 v_zero = _mm256_setzero_ps();
  const __m256 v_eps = _mm256_set1_ps(1e-20f);
  const __m256 v_one = _mm256_set1_ps(1.f);
  for (; x + 8 <= cols; x += 8) {
    const __m256 vgx = _mm256_loadu_ps(pgx + x);
    const __m256 vgy = _mm256_loadu_ps(pgy + x);
    const __m256 mag2 =
        _mm256_add_ps(_mm256_mul_ps(vgx, vgx), _mm256_mul_ps(vgy, vgy));
    const __m256 mag = _mm256_sqrt_ps(mag2);
    const __m256 valid = _mm256_cmp_ps(mag, v_zero, _CMP_GT_OQ);
    const __m256 inv = _mm256_div_ps(v_one, _mm256_max_ps(mag, v_eps));
    const __m256 ux = _mm256_and_ps(_mm256_mul_ps(vgx, inv), valid);
    const __m256 uy = _mm256_and_ps(_mm256_mul_ps(vgy, inv), valid);
    _mm256_storeu_ps(pmag + x, mag);
    _mm256_storeu_ps(pux + x, ux);
    _mm256_storeu_ps(puy + x, uy);
  }
#endif
  for (; x < cols; ++x) {
    const float m = std::sqrt(pgx[x] * pgx[x] + pgy[x] * pgy[x]);
    pmag[x] = m;
    if (m > 0.f) {
      pux[x] = pgx[x] / m;
      puy[x] = pgy[x] / m;
    } else {
      pux[x] = 0.f;
      puy[x] = 0.f;
    }
  }
}

#if SHF_SCENE_AVX2
void StoreI16AsF32(__m256i v, float* dst) {
  const __m128i lo = _mm256_castsi256_si128(v);
  const __m128i hi = _mm256_extracti128_si256(v, 1);
  _mm256_storeu_ps(dst, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(lo)));
  _mm256_storeu_ps(dst + 8, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(hi)));
}

__m256i LoadU8x16(const uchar* p) {
  return _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}
#endif

// Whole-image 3×3 Sobel. This is the body a non-AVX2 build must run for every pixel.
void Sobel3ScalarAll(const cv::Mat& gray, cv::Mat& gx, cv::Mat& gy) {
  gx.create(gray.size(), CV_32F);
  gy.create(gray.size(), CV_32F);
  const int rows = gray.rows;
  const int cols = gray.cols;
  auto reflect = [](int v, int n) {
    if (n <= 1) return 0;
    if (v < 0) return -v;
    if (v >= n) return 2 * n - 2 - v;
    return v;
  };
  for (int y = 0; y < rows; ++y) {
    float* pgx = gx.ptr<float>(y);
    float* pgy = gy.ptr<float>(y);
    for (int x = 0; x < cols; ++x) {
      const int xm = gray.ptr<uchar>(reflect(y - 1, rows))[reflect(x - 1, cols)];
      const int x0 = gray.ptr<uchar>(reflect(y - 1, rows))[reflect(x, cols)];
      const int xp = gray.ptr<uchar>(reflect(y - 1, rows))[reflect(x + 1, cols)];
      const int ym = gray.ptr<uchar>(reflect(y, rows))[reflect(x - 1, cols)];
      const int yp = gray.ptr<uchar>(reflect(y, rows))[reflect(x + 1, cols)];
      const int zm = gray.ptr<uchar>(reflect(y + 1, rows))[reflect(x - 1, cols)];
      const int z0 = gray.ptr<uchar>(reflect(y + 1, rows))[reflect(x, cols)];
      const int zp = gray.ptr<uchar>(reflect(y + 1, rows))[reflect(x + 1, cols)];
      pgx[x] = float((xm * -1 + xp) + (ym * -2 + yp * 2) + (zm * -1 + zp));
      pgy[x] = float((xm * -1 + x0 * -2 + xp * -1) + (zm + z0 * 2 + zp));
    }
  }
}

// 3×3 Sobel, BORDER_REFLECT_101, integer weights stored as exact float32.
// Interior AVX2 when that build is on; otherwise the scalar body fills every pixel.
void Sobel3Reflect101(const cv::Mat& gray, cv::Mat& gx, cv::Mat& gy) {
  const int rows = gray.rows;
  const int cols = gray.cols;
  if (rows < 3 || cols < 18) {
    Sobel3ScalarAll(gray, gx, gy);
    return;
  }
#if !SHF_SCENE_AVX2
  Sobel3ScalarAll(gray, gx, gy);
  return;
#else
  gx.create(gray.size(), CV_32F);
  gy.create(gray.size(), CV_32F);
  auto reflect = [](int v, int n) {
    if (n <= 1) return 0;
    if (v < 0) return -v;
    if (v >= n) return 2 * n - 2 - v;
    return v;
  };
  auto pix = [&](int y, int x) {
    return gray.ptr<uchar>(reflect(y, rows))[reflect(x, cols)];
  };
  auto one = [&](int y, int x, float& ogx, float& ogy) {
    const int xm = pix(y - 1, x - 1), x0 = pix(y - 1, x), xp = pix(y - 1, x + 1);
    const int ym = pix(y, x - 1), yp = pix(y, x + 1);
    const int zm = pix(y + 1, x - 1), z0 = pix(y + 1, x), zp = pix(y + 1, x + 1);
    ogx = float((xm * -1 + xp * 1) + (ym * -2 + yp * 2) + (zm * -1 + zp * 1));
    ogy = float((xm * -1 + x0 * -2 + xp * -1) + (zm * 1 + z0 * 2 + zp * 1));
  };

  int y_begin = 1;
  int y_end = rows - 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rows * cols >= 64 * 1024)
#endif
  for (int y = 1; y <= rows - 2; ++y) {
      const uchar* r0 = gray.ptr<uchar>(y - 1);
      const uchar* r1 = gray.ptr<uchar>(y);
      const uchar* r2 = gray.ptr<uchar>(y + 1);
      float* pgx = gx.ptr<float>(y);
      float* pgy = gy.ptr<float>(y);
      one(y, 0, pgx[0], pgy[0]);
      int x = 1;
      for (; x + 16 <= cols - 1; x += 16) {
        const __m256i topL = LoadU8x16(r0 + x - 1);
        const __m256i topC = LoadU8x16(r0 + x);
        const __m256i topR = LoadU8x16(r0 + x + 1);
        const __m256i midL = LoadU8x16(r1 + x - 1);
        const __m256i midR = LoadU8x16(r1 + x + 1);
        const __m256i botL = LoadU8x16(r2 + x - 1);
        const __m256i botC = LoadU8x16(r2 + x);
        const __m256i botR = LoadU8x16(r2 + x + 1);
        const __m256i vx = _mm256_sub_epi16(
            _mm256_add_epi16(topR, _mm256_add_epi16(_mm256_slli_epi16(midR, 1), botR)),
            _mm256_add_epi16(topL, _mm256_add_epi16(_mm256_slli_epi16(midL, 1), botL)));
        const __m256i vy = _mm256_sub_epi16(
            _mm256_add_epi16(botL, _mm256_add_epi16(_mm256_slli_epi16(botC, 1), botR)),
            _mm256_add_epi16(topL, _mm256_add_epi16(_mm256_slli_epi16(topC, 1), topR)));
        StoreI16AsF32(vx, pgx + x);
        StoreI16AsF32(vy, pgy + x);
      }
      for (; x < cols; ++x) one(y, x, pgx[x], pgy[x]);
  }
  for (int y = 0; y < y_begin; ++y) {
    float* pgx = gx.ptr<float>(y);
    float* pgy = gy.ptr<float>(y);
    for (int x = 0; x < cols; ++x) one(y, x, pgx[x], pgy[x]);
  }
  for (int y = y_end; y < rows; ++y) {
    float* pgx = gx.ptr<float>(y);
    float* pgy = gy.ptr<float>(y);
    for (int x = 0; x < cols; ++x) one(y, x, pgx[x], pgy[x]);
  }
#endif
}

void FillMagUnit(cv::Mat& gx, cv::Mat& gy, cv::Mat& mag, cv::Mat& ux, cv::Mat& uy) {
  mag.create(gx.size(), CV_32F);
  ux.create(gx.size(), CV_32F);
  uy.create(gx.size(), CV_32F);
  const int rows = gx.rows;
  const int cols = gx.cols;
  // Skip nested parallel if Find already owns an OpenMP region.
  int do_omp = 0;
#ifdef _OPENMP
  do_omp = (!omp_in_parallel() && rows * cols >= 64 * 1024) ? 1 : 0;
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (do_omp)
#endif
  for (int y = 0; y < rows; ++y) {
    FillMagUnitRow(gx.ptr<float>(y), gy.ptr<float>(y), mag.ptr<float>(y), ux.ptr<float>(y),
                  uy.ptr<float>(y), cols);
  }
}

}  // namespace

SceneContext PrepareScene(const cv::Mat& src, const PreprocessSpec& spec,
                          NewFrameProfile* profile) {
  SceneContext ctx;
  ctx.profile = profile;
  ctx.opencv_sobel = spec.opencv_sobel;
  ctx.gradient_tile_min_pixels = spec.gradient_tile_min_pixels;
  ctx.frame_id = g_frame_seq.fetch_add(1, std::memory_order_relaxed) + 1;
  const auto t_prep0 = Clock::now();

  cv::Mat gray;
  {
    const auto t0 = Clock::now();
    const Status st = ToGray8(src, gray);
    if (profile) profile->ms_to_gray += MsSince(t0);
    if (st != Status::Ok || gray.empty()) {
      ctx.status = Status::InvalidInput;
      ctx.message = "PrepareScene: unsupported or empty image";
      return ctx;
    }
  }
  ctx.raw_width = gray.cols;
  ctx.raw_height = gray.rows;
  ctx.domain_l0 = cv::Rect(0, 0, gray.cols, gray.rows);
  if (profile) {
    profile->raw_w = gray.cols;
    profile->raw_h = gray.rows;
  }

  if (spec.roi.width > 0 && spec.roi.height > 0) {
    cv::Rect r = spec.roi;
    r.x = std::max(0, r.x);
    r.y = std::max(0, r.y);
    r.width = std::min(r.width, gray.cols - r.x);
    r.height = std::min(r.height, gray.rows - r.y);
    if (r.width < 1 || r.height < 1) {
      ctx.status = Status::InvalidInput;
      ctx.message = "PrepareScene: empty ROI";
      return ctx;
    }
    // Domain only — pyramid stays full-frame so poses stay in absolute L0.
    ctx.domain_l0 = r;
  }

  cv::Mat domain = gray;
  if (spec.gaussian_blur) {
    const auto t0 = Clock::now();
    cv::GaussianBlur(gray, domain, cv::Size(3, 3), 0);
    if (profile) profile->ms_blur += MsSince(t0);
  }

  {
    const auto t0 = Clock::now();
    const int nlev = std::max(1, spec.max_levels);
    ctx.layers.resize(size_t(nlev));
    ctx.layers[0].gray = domain;
    for (int l = 1; l < nlev; ++l) {
      PyrDownCeilHalf(ctx.layers[size_t(l - 1)].gray, ctx.layers[size_t(l)].gray);
      if (ctx.layers[size_t(l)].gray.empty()) {
        ctx.layers.resize(size_t(l));
        break;
      }
    }
    if (profile) {
      profile->ms_pyramid += MsSince(t0);
      profile->n_levels = int(ctx.layers.size());
    }
  }

  ctx.status = Status::Ok;
  if (profile) profile->ms_prepare_wall += MsSince(t_prep0);
  return ctx;
}

Status EnsureLevelGradient(SceneContext& ctx, int level, bool need_unit) {
  if (ctx.status != Status::Ok) return ctx.status;
  if (level < 0 || level >= int(ctx.layers.size())) return Status::InvalidInput;
  auto& L = ctx.layers[size_t(level)];
  NewFrameProfile* profile = ctx.profile;
  const bool grad_ok = L.grad_ready && !L.gx.empty() && !L.gy.empty();
  const bool unit_ok = L.unit_ready && !L.mag.empty() && !L.ux.empty() && !L.uy.empty();
  if (grad_ok && (!need_unit || unit_ok)) {
    if (profile) ++profile->n_grad_hits;
    return Status::Ok;
  }
  if (L.gray.empty()) return Status::InvalidInput;
  if (profile) ++profile->n_grad_misses;
  const bool first = !grad_ok;

  if (!grad_ok) {
    const auto t0 = Clock::now();
    if (ctx.capacity_pool) {
      ctx.capacity_pool->Borrow(level,0,L.gray.size(),L.gx);
      ctx.capacity_pool->Borrow(level,1,L.gray.size(),L.gy);
    }
    if (L.gray.type() == CV_8UC1 && !ctx.opencv_sobel)
      Sobel3Reflect101(L.gray, L.gx, L.gy);
    else {
      cv::Sobel(L.gray, L.gx, CV_32F, 1, 0, 3);
      cv::Sobel(L.gray, L.gy, CV_32F, 0, 1, 3);
    }
    const double dt = MsSince(t0);
    if (profile) {
      profile->ms_sobel += dt;
      if (level >= 0 && level < NewFrameProfile::kMaxLevels) profile->ms_sobel_level[level] += dt;
    }
    L.grad_ready = true;
    L.tiles.reset();
    if (profile && level >= 0 && level < NewFrameProfile::kMaxLevels) {
      profile->level_cols[level] = L.gx.cols;
      profile->level_rows[level] = L.gx.rows;
    }
  }
  if (need_unit && !unit_ok) {
    const auto t0 = Clock::now();
    if (ctx.capacity_pool) {
      ctx.capacity_pool->Borrow(level,2,L.gray.size(),L.mag);
      ctx.capacity_pool->Borrow(level,3,L.gray.size(),L.ux);
      ctx.capacity_pool->Borrow(level,4,L.gray.size(),L.uy);
    }
    FillMagUnit(L.gx, L.gy, L.mag, L.ux, L.uy);
    const double dt = MsSince(t0);
    if (profile) {
      profile->ms_unit_norm += dt;
      if (level >= 0 && level < NewFrameProfile::kMaxLevels) {
        profile->ms_unit_level[level] += dt;
        profile->level_cols[level] = L.gx.cols;
        profile->level_rows[level] = L.gx.rows;
      }
    }
    L.unit_ready = true;
  }
  if (profile && first) ++profile->n_levels_graded;
  return Status::Ok;
}

Status PrepareScoringGradient(SceneContext& ctx,int level,bool need_unit) {
  if(ctx.status!=Status::Ok) return ctx.status;
  if(level<0 || level>=int(ctx.layers.size())) return Status::InvalidInput;
  auto& l=ctx.layers[size_t(level)];
  if(need_unit || ctx.gradient_tile_min_pixels<=0 || ctx.opencv_sobel ||
     l.gray.type()!=CV_8UC1 || l.gray.total()<size_t(ctx.gradient_tile_min_pixels) || l.grad_ready)
    return EnsureLevelGradient(ctx,level,need_unit);
  if(l.tiles) return Status::Ok;
  if(l.gray.empty()) return Status::InvalidInput;
  l.gx.create(l.gray.size(),CV_32F); l.gy.create(l.gray.size(),CV_32F);
  auto t=std::make_shared<GradientTiles>();
  t->nx=(l.gray.cols+31)/32; t->ny=(l.gray.rows+31)/32;
  t->ready.reset(new std::atomic<bool>[size_t(t->nx)*t->ny]);
  for(int i=0;i<t->nx*t->ny;++i) t->ready[i].store(false,std::memory_order_relaxed);
  l.tiles=std::move(t);
  return Status::Ok;
}

std::vector<GradientTileUsage> InspectGradientTiles(const SceneContext& ctx) {
  std::vector<GradientTileUsage> result;
  for(size_t i=0;i<ctx.layers.size();++i) {
    const auto& l=ctx.layers[i];
    GradientTileUsage u; u.level=int(i); u.cols=l.gray.cols; u.rows=l.gray.rows;
    if(l.tiles) {
      const auto& t=*l.tiles; u.allocated=t.nx*t.ny;
      for(int y=0;y<t.ny;++y) for(int x=0;x<t.nx;++x)
        if(t.ready[y*t.nx+x].load(std::memory_order_acquire)) {
          ++u.filled;
          u.pixels+=std::min(32,u.cols-x*32)*std::min(32,u.rows-y*32);
        }
    }
    result.push_back(u);
  }
  return result;
}

void SceneContext::Ensure(const cv::Mat& gx,int x,int y) {
  for(auto& l:layers) {
    if(l.gx.data!=gx.data || !l.tiles) continue;
    auto& t=*l.tiles;
    const int tx=x/32,ty=y/32,id=ty*t.nx+tx;
    if(t.ready[id].load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lock(t.fill_mutex);
    if(t.ready[id].load(std::memory_order_relaxed)) return;
    auto reflect=[](int a,int n) { if(n<=1) return 0; return a<0?-a:(a>=n?2*n-2-a:a); };
    const int xmax=std::min((tx+1)*32,l.gray.cols), ymax=std::min((ty+1)*32,l.gray.rows);
    for(int yy=ty*32;yy<ymax;++yy) {
      const auto* a=l.gray.ptr<uchar>(reflect(yy-1,l.gray.rows));
      const auto* b=l.gray.ptr<uchar>(yy);
      const auto* c=l.gray.ptr<uchar>(reflect(yy+1,l.gray.rows));
      auto* ox=l.gx.ptr<float>(yy); auto* oy=l.gy.ptr<float>(yy);
      int xx=tx*32;
      auto one=[&](int x) {
        const int xm=reflect(x-1,l.gray.cols),xp=reflect(x+1,l.gray.cols);
        ox[x]=float(-int(a[xm])+a[xp]-2*int(b[xm])+2*int(b[xp])-int(c[xm])+c[xp]);
        oy[x]=float(-int(a[xm])-2*int(a[x])-int(a[xp])+int(c[xm])+2*int(c[x])+c[xp]);
      };
      if(xx==0) { one(xx); ++xx; }
#if SHF_SCENE_AVX2
      // Same integer fused Sobel arithmetic as the whole-image path. Only load
      // a vector when its entire one-pixel halo stays inside the real image.
      for(;xx+16<=xmax && xx+16<=l.gray.cols-1;xx+=16) {
        const auto al=LoadU8x16(a+xx-1), ac=LoadU8x16(a+xx), ar=LoadU8x16(a+xx+1);
        const auto bl=LoadU8x16(b+xx-1), br=LoadU8x16(b+xx+1);
        const auto cl=LoadU8x16(c+xx-1), cc=LoadU8x16(c+xx), cr=LoadU8x16(c+xx+1);
        const auto vx=_mm256_sub_epi16(
          _mm256_add_epi16(ar,_mm256_add_epi16(_mm256_slli_epi16(br,1),cr)),
          _mm256_add_epi16(al,_mm256_add_epi16(_mm256_slli_epi16(bl,1),cl)));
        const auto vy=_mm256_sub_epi16(
          _mm256_add_epi16(cl,_mm256_add_epi16(_mm256_slli_epi16(cc,1),cr)),
          _mm256_add_epi16(al,_mm256_add_epi16(_mm256_slli_epi16(ac,1),ar)));
        StoreI16AsF32(vx,ox+xx); StoreI16AsF32(vy,oy+xx);
      }
#endif
      for(;xx<xmax;++xx) {
        const int xm=reflect(xx-1,l.gray.cols),xp=reflect(xx+1,l.gray.cols);
        ox[xx]=float(-int(a[xm])+a[xp]-2*int(b[xm])+2*int(b[xp])-int(c[xm])+c[xp]);
        oy[xx]=float(-int(a[xm])-2*int(a[xx])-int(a[xp])+int(c[xm])+2*int(c[xx])+c[xp]);
      }
    }
    t.ready[id].store(true,std::memory_order_release);
    return;
  }
}

SceneSample SampleSceneGrad(const SceneContext& ctx, int level, double col, double row) {
  SceneSample s;
  if (level < 0 || level >= int(ctx.layers.size())) return s;
  const auto& L = ctx.layers[size_t(level)];
  if (!L.grad_ready || L.gx.empty()) return s;
  const int ix = int(std::floor(col + 0.5));
  const int iy = int(std::floor(row + 0.5));
  if (ix < 1 || iy < 1 || ix >= L.gx.cols - 1 || iy >= L.gx.rows - 1) return s;
  s.in_bounds = true;
  s.gx = double(L.gx.at<float>(iy, ix));
  s.gy = double(L.gy.at<float>(iy, ix));
  return s;
}

SobelFuseCheck CheckFusedSobel(const cv::Mat& gray, int repeats) {
  SobelFuseCheck r;
  if (gray.empty() || gray.type() != CV_8UC1) return r;
  r.ok = 1;
  r.cols = gray.cols;
  r.rows = gray.rows;
  cv::Mat ax, ay, bx, by;
  const int n = std::max(1, repeats);
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < n; ++i) {
    cv::Sobel(gray, ax, CV_32F, 1, 0, 3);
    cv::Sobel(gray, ay, CV_32F, 0, 1, 3);
  }
  r.ms_opencv = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / n;
  const auto t1 = std::chrono::steady_clock::now();
  for (int i = 0; i < n; ++i) Sobel3Reflect101(gray, bx, by);
  r.ms_fused = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / n;
  for (int y = 0; y < gray.rows; ++y) {
    const float* px = ax.ptr<float>(y);
    const float* py = ay.ptr<float>(y);
    const float* qx = bx.ptr<float>(y);
    const float* qy = by.ptr<float>(y);
    const bool edge_row = y == 0 || y == gray.rows - 1;
    for (int x = 0; x < gray.cols; ++x) {
      const bool edge = edge_row || x == 0 || x == gray.cols - 1;
      if (px[x] != qx[x] || py[x] != qy[x]) {
        if (edge) ++r.border_mismatch;
        else ++r.interior_mismatch;
      }
    }
  }
  return r;
}

SobelFuseCheck CheckScalarSobel(const cv::Mat& gray) {
  SobelFuseCheck r;
  if (gray.empty() || gray.type() != CV_8UC1) return r;
  r.ok = 1;
  r.cols = gray.cols;
  r.rows = gray.rows;
  cv::Mat packed;
  if (gray.isContinuous()) packed = gray;
  else gray.copyTo(packed);
  cv::Mat ax, ay, bx, by;
  cv::Sobel(packed, ax, CV_32F, 1, 0, 3);
  cv::Sobel(packed, ay, CV_32F, 0, 1, 3);
  Sobel3ScalarAll(gray, bx, by);
  for (int y = 0; y < gray.rows; ++y) {
    const float* px = ax.ptr<float>(y);
    const float* py = ay.ptr<float>(y);
    const float* qx = bx.ptr<float>(y);
    const float* qy = by.ptr<float>(y);
    const bool edge_row = y == 0 || y == gray.rows - 1;
    for (int x = 0; x < gray.cols; ++x) {
      const bool edge = edge_row || x == 0 || x == gray.cols - 1;
      if (px[x] != qx[x] || py[x] != qy[x]) {
        if (edge) ++r.border_mismatch;
        else ++r.interior_mismatch;
      }
    }
  }
  return r;
}

}  // namespace SHF
