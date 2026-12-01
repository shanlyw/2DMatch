#pragma once
// JR42: current V2 runtime shared by the named entry and historical bench.
// Bodies below are moved unchanged from the JR41 bench snapshot.
#include "shf/assoc.hpp"
#include "shf/geometry.hpp"
#include "shf/matcher.hpp"
#include "shf/model.hpp"
#include "shf/profiles.hpp"
#include "shf/scene_context.hpp"
#include "shf/score_scalar.hpp"


#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using namespace SHF;

static double ms_between(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}
static float wrap180(float a) {
  while (a > 180.f) a -= 360.f;
  while (a < -180.f) a += 360.f;
  return a;
}

struct Pred {
  float row = 0, col = 0, ang = 0, score = 0, scale = 1;
};
struct Run {
  bool ok = false;
  double ms = 0;          // engine find call only; excludes model build and result ordering
  double model_ms = 0;    // template model, outside the match clock
  double ingest_ms = 0;   // decoded scene wrapped for that engine, outside the match clock
  double ordered_ms = 0;  // match clock through the ordered pred list
  std::string error;
  std::vector<Pred> preds;
};

struct IndexedEdge { int x; double gx,gy,ex,ey; };
struct EdgeBoundary {
  cv::Mat edge, gx, gy, shift;
  std::vector<FeaturePoint> points;
  std::vector<std::vector<IndexedEdge>> rows;
  std::vector<std::vector<size_t>> x_bins;
  // When set, indexed ICP uses these instead of edge.rows/cols. Local builds leave edge empty.
  int limit_rows = 0, limit_cols = 0;
};
struct EdgeBuildProfile {
  double ms_thresh = 0, ms_canny = 0, ms_index = 0;
};
static void build_icp_x_bins(EdgeBoundary& scene) {
  scene.x_bins.clear();
  const int width=scene.limit_cols>0?scene.limit_cols:scene.edge.cols;
  if(width<=0) return;
  const int bins=(width+31)/32;
  scene.x_bins.resize(scene.rows.size());
  for(size_t y=0;y<scene.rows.size();++y) {
    const auto& row=scene.rows[y]; if(row.empty()) continue;
    auto& offsets=scene.x_bins[y]; offsets.resize(size_t(bins)+1);
    size_t i=0;
    for(int b=0;b<=bins;++b) {
      while(i<row.size()&&row[i].x<b*32) ++i;
      offsets[size_t(b)]=i;
    }
  }
}
static std::vector<IndexedEdge>::const_iterator icp_row_start(
    const EdgeBoundary& scene, int y, int left) {
  const auto& row=scene.rows[size_t(y)];
  auto begin=row.begin(),end=row.end();
  if(!scene.x_bins.empty()&&!scene.x_bins[size_t(y)].empty()) {
    const auto& bins=scene.x_bins[size_t(y)];
    const size_t b=size_t(std::max(0,left)/32);
    if(b+1<bins.size()) { begin=row.begin()+bins[b]; end=row.begin()+bins[b+1]; }
    else begin=end;
  }
  return std::lower_bound(begin,end,left,[](const IndexedEdge& e,int x){return e.x<x;});
}
static EdgeBoundary make_edge_boundary(const cv::Mat& image, double threshold = 30, bool indexed_scene=false,
                                      EdgeBuildProfile* prof=nullptr) {
  cv::Mat gray, mask;
  const auto t_thr = prof ? Clock::now() : Clock::time_point{};
  if (image.channels() == 3) cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  else gray = image;
  cv::threshold(gray, mask, threshold, 255, cv::THRESH_BINARY);
  if (prof) prof->ms_thresh = ms_between(t_thr, Clock::now());
  EdgeBoundary b;
  if(indexed_scene){
    const auto t_canny = prof ? Clock::now() : Clock::time_point{};
    cv::Canny(mask,b.edge,40,120);
    if (prof) prof->ms_canny = ms_between(t_canny, Clock::now());
    const auto t_ix = prof ? Clock::now() : Clock::time_point{};
    b.rows.resize(mask.rows);
    for(int y=1;y<mask.rows-1;++y)for(int x=1;x<mask.cols-1;++x)if(b.edge.at<uchar>(y,x)){
      // Exact Sobel3 on binary bytes, only where Canny emitted an interior edge.
      // Integer sums are exactly representable in the legacy CV_32F gradients.
      const auto* prev=mask.ptr<uchar>(y-1);const auto* cur=mask.ptr<uchar>(y);const auto* next=mask.ptr<uchar>(y+1);
      double gx=(int(prev[x+1])-prev[x-1])+2*(int(cur[x+1])-cur[x-1])+(int(next[x+1])-next[x-1]);
      double gy=(int(next[x-1])+2*next[x]+next[x+1])-(int(prev[x-1])+2*prev[x]+prev[x+1]);
      double m=std::hypot(gx,gy);if(m==0)continue;
      gx/=m;gy/=m;double shift=mask.at<uchar>(y,x)?-.5:.5;
      b.rows[y].push_back({x,gx,gy,x+shift*gx,y+shift*gy});
    }
    if (prof) prof->ms_index = ms_between(t_ix, Clock::now());
    return b;
  }
  b.shift = cv::Mat(mask.size(), CV_32F);
  for (int y = 0; y < mask.rows; ++y)
    for (int x = 0; x < mask.cols; ++x) b.shift.at<float>(y, x) = mask.at<uchar>(y, x) ? -.5f : .5f;
  cv::Canny(mask, b.edge, 40, 120);
  cv::Sobel(mask, b.gx, CV_32F, 1, 0, 3);
  cv::Sobel(mask, b.gy, CV_32F, 0, 1, 3);
  for (int y = 1; y < mask.rows - 1; ++y)
    for (int x = 1; x < mask.cols - 1; ++x)
      if (b.edge.at<uchar>(y, x)) {
        double gx = b.gx.at<float>(y, x), gy = b.gy.at<float>(y, x), m = std::hypot(gx, gy);
        if (m > 0)
          b.points.push_back({x + b.shift.at<float>(y, x) * gx / m - image.cols * 0.5,
                              y + b.shift.at<float>(y, x) * gy / m - image.rows * 0.5, gx / m, gy / m,
                              1, -1});
      }
  return b;
}

// Local scene edges match the current ICP contract only:
// the mask is thresholded to 0/255, Canny is 3x3 at 40/120, and there is no scale.
// On that mask a nonzero Sobel response is a multiple of 255 and already above the
// high threshold, so keeping an edge does not depend on a strong edge outside the crop.
// A fixed pad does not give the same guarantee for grayscale Canny.
// kIcpMoveLimit: after an update, movement of the center or the angle past this
//   returns the seed and does not query that pose. The test is strict >, so exactly 8
//   is still queried on the next iteration.
// kIcpQueryRadius: integer window around lround of the query.
// kIcpRoundSlack: one pixel so the seed box's floor/ceil covers that rounding.
// kIcpCannyPad: pixels of context for Sobel and non-maximum suppression. If the pad
//   does not fit in the image, the caller builds the whole image instead.
static constexpr double kIcpMoveLimit = 8.0;
static constexpr int kIcpQueryRadius = 6;
static constexpr double kIcpRoundSlack = 1.0;
static constexpr int kIcpCannyPad = 2;

static bool icp_movement_exceeds(const Pose& pose, const Pose& seed) {
  return std::hypot(pose.col - seed.col, pose.row - seed.row) > kIcpMoveLimit ||
         std::abs(pose.angle_deg - seed.angle_deg) > kIcpMoveLimit;
}

static void icp_seed_box(const std::vector<MatchInstance>& matches, const EdgeBoundary& tpl, int& bx0, int& by0,
                         int& bx1, int& by1) {
  double rmax = 0;
  for (const auto& f : tpl.points) rmax = std::max(rmax, std::hypot(f.x, f.y));
  const double margin = kIcpMoveLimit + double(kIcpQueryRadius) + kIcpRoundSlack;
  bx0 = 1 << 30;
  by0 = 1 << 30;
  bx1 = -1;
  by1 = -1;
  for (const auto& m : matches) {
    bx0 = std::min(bx0, int(std::floor(m.pose.col - m.pose.scale * rmax - margin)));
    by0 = std::min(by0, int(std::floor(m.pose.row - m.pose.scale * rmax - margin)));
    bx1 = std::max(bx1, int(std::ceil(m.pose.col + m.pose.scale * rmax + margin)));
    by1 = std::max(by1, int(std::ceil(m.pose.row + m.pose.scale * rmax + margin)));
  }
}

static bool icp_box_has_canny_pad(int bx0, int by0, int bx1, int by1, int cols, int rows) {
  return bx1 >= bx0 && by1 >= by0 && bx0 >= kIcpCannyPad && by0 >= kIcpCannyPad &&
         bx1 <= cols - 1 - kIcpCannyPad && by1 <= rows - 1 - kIcpCannyPad;
}

// Indexed scene edges for the ICP box only. The crop is the box plus 2 pixels, cloned, so Canny
// does not see the rest of the image. Caller must have checked icp_box_has_canny_pad.
static EdgeBoundary make_indexed_edges_in_box(const cv::Mat& image, double threshold, int bx0, int by0, int bx1,
                                             int by1) {
  const int ox = bx0 - kIcpCannyPad;
  const int oy = by0 - kIcpCannyPad;
  const int w = bx1 - bx0 + 2 * kIcpCannyPad + 1;
  const int h = by1 - by0 + 2 * kIcpCannyPad + 1;
  cv::Mat view = image(cv::Rect(ox, oy, w, h));
  cv::Mat gray, mask, canny;
  if (view.channels() == 3) cv::cvtColor(view, gray, cv::COLOR_BGR2GRAY);
  else gray = view.clone();
  cv::threshold(gray, mask, threshold, 255, cv::THRESH_BINARY);
  cv::Canny(mask, canny, 40, 120);
  EdgeBoundary b;
  b.limit_rows = image.rows;
  b.limit_cols = image.cols;
  b.rows.resize(size_t(image.rows));
  for (int y = 1; y < mask.rows - 1; ++y) {
    const int iy = oy + y;
    if (iy < by0 || iy > by1) continue;
    const auto* prev = mask.ptr<uchar>(y - 1);
    const auto* cur = mask.ptr<uchar>(y);
    const auto* next = mask.ptr<uchar>(y + 1);
    const auto* ce = canny.ptr<uchar>(y);
    for (int x = 1; x < mask.cols - 1; ++x) {
      const int ix = ox + x;
      if (ix < bx0 || ix > bx1 || !ce[x]) continue;
      double gx = (int(prev[x + 1]) - prev[x - 1]) + 2 * (int(cur[x + 1]) - cur[x - 1]) +
                  (int(next[x + 1]) - next[x - 1]);
      double gy = (int(next[x - 1]) + 2 * next[x] + next[x + 1]) - (int(prev[x - 1]) + 2 * prev[x] + prev[x + 1]);
      double m = std::hypot(gx, gy);
      if (m == 0) continue;
      gx /= m;
      gy /= m;
      const double shift = mask.at<uchar>(y, x) ? -.5 : .5;
      b.rows[size_t(iy)].push_back({ix, gx, gy, ix + shift * gx, iy + shift * gy});
    }
  }
  return b;
}

struct IcpCorr {
  cv::Vec3d j;
  double r, d2;
};
struct IcpAudit {
  int iterations=0, pairs=0, total=0;
  std::string status="iteration_limit";
  double ms_corr=0, ms_solve=0;
  long long visited=0;
  bool count_gates=false;
  long long dot_reject=0, dot_pass=0, d2_never=0, d2_tie=0, d2_improve=0, queries=0;
  int max_window=0, win0=0, win4=0, win16=0, win64=0, win_more=0;
  int q_x0 = 1 << 30, q_y0 = 1 << 30, q_x1 = -1, q_y1 = -1;
  std::vector<std::vector<unsigned char>>* touch = nullptr;
};
// JR44: optional request-owned observation, never a required matching state.
struct IcpWorkerCounter {
  std::atomic<int> inflight{0};
  std::atomic<int> peak{0};
};
struct V2Audit {
  IcpWorkerCounter* icp_workers = nullptr; // caller owns lifetime through Match

  TopExactWorkObserver* top_exact_work = nullptr;
  SearchOptions* diagnostic_search = nullptr; // optional bench-only configuration snapshot
  int research_top_angle_stride = 0; // zero leaves the named configuration unchanged
  int top_angle_stride_used = 0;
  bool capture_bin_cost=false;
  double bin_build_ms=0;
  size_t bin_payload_bytes=0, bin_nonempty_rows=0, bin_edge_points=0, bin_max_row=0;
  bool capture_tile_usage=false;
  std::vector<GradientTileUsage> tile_usage;
  std::vector<Pose> precise_after;
  std::vector<double> precise_scores;
  double model_build_ms=0,prep_ms=0,edges_ms=0,find_ms=0,icp_verify_ms=0,frame_wall_ms=0;
  // First-touch Sobel+unit on the timed scene only. Subset of find/icp, not added into the frame wall.
  double grad_ms=0, sobel_ms=0, unit_ms=0;
  int n_levels_graded=0, n_grad_hits=0, n_grad_misses=0;
  int raw_w=0, raw_h=0, n_pyr=0;
  double sobel_lv[8]{};
  double unit_lv[8]{};
  int lv_cols[8]{};
  int lv_rows[8]{};
  int tpl_edge_points=0, scn_edge_points=0;
  bool grad_cold_at_start=false;
  bool capture_edge_touch=false;
  bool count_corr_gates=false;
  EdgeBuildProfile edge_build;
  int n_unique_touch=0, n_edge_in_query_box=0;
  int q_x0 = 1 << 30, q_y0 = 1 << 30, q_x1 = -1, q_y1 = -1;
  std::vector<std::vector<unsigned char>> touch_rows;
  SearchStats search_stats;
  std::vector<Pred> before, after_all;
  std::vector<IcpAudit> icp;
  std::vector<BeamStageSnapshot> trace;
  bool capture_trace=false;
};
static Pose refine_icp(const EdgeBoundary& tpl, const EdgeBoundary& scn, Pose seed, double trim,
                       bool robust, IcpAudit* audit=nullptr) {
  Pose p = seed;
  for (int iter = 0; iter < 15; ++iter) {
    if(audit){audit->iterations=iter+1;audit->total=int(tpl.points.size());}
    double c, s;
    RotCw(p.angle_deg, c, s);
    std::vector<IcpCorr> pairs;
    const auto corr_t0 = Clock::now();
    for (const auto& f : tpl.points) {
      double rx = p.scale * (c * f.x - s * f.y), ry = p.scale * (s * f.x + c * f.y);
      double x = p.col + rx, y = p.row + ry, nx = c * f.dx - s * f.dy, ny = s * f.dx + c * f.dy;
      int ix = int(std::lround(x)), iy = int(std::lround(y));
      double best = 37;
      IcpCorr corr{};
      bool found = false;
      if(!scn.rows.empty()){
        const int er = scn.limit_rows > 0 ? scn.limit_rows : scn.edge.rows;
        if (audit && audit->touch) {
          audit->q_x0 = std::min(audit->q_x0, ix - kIcpQueryRadius);
          audit->q_x1 = std::max(audit->q_x1, ix + kIcpQueryRadius);
          audit->q_y0 = std::min(audit->q_y0, iy - kIcpQueryRadius);
          audit->q_y1 = std::max(audit->q_y1, iy + kIcpQueryRadius);
        }
        int window_n = 0;
        // Same row-major candidate order and strict tie comparison as the dense loop.
        for(int yy=std::max(1,iy-kIcpQueryRadius);yy<=std::min(er-2,iy+kIcpQueryRadius);++yy){
          const auto& row=scn.rows[yy];
          auto it=icp_row_start(scn,yy,ix-kIcpQueryRadius);
          for(;it!=row.end()&&it->x<=ix+kIcpQueryRadius;++it){
            if(audit){
              ++audit->visited;
              if (audit->touch && yy < int(audit->touch->size())) {
                auto& marks = (*audit->touch)[size_t(yy)];
                const size_t k = size_t(it - row.begin());
                if (k < marks.size()) marks[k] = 1;
              }
            }
            ++window_n;
            double gx=it->gx,gy=it->gy,ex=it->ex,ey=it->ey;
            const double dot = gx * nx + gy * ny;
            if (dot < 0.7) {
              if (audit && audit->count_gates) ++audit->dot_reject;
              continue;
            }
            double d2=(x-ex)*(x-ex)+(y-ey)*(y-ey);
            if (audit && audit->count_gates) {
              ++audit->dot_pass;
              if (d2 >= 37.0) ++audit->d2_never;
              if (found && d2 == best) ++audit->d2_tie;
              if (d2 < best) ++audit->d2_improve;
            }
            if(d2<best){best=d2;found=true;corr={{gx,gy,-gx*ry+gy*rx},gx*(x-ex)+gy*(y-ey),d2};}
          }
        }
        if (audit && audit->count_gates) {
          ++audit->queries;
          audit->max_window = std::max(audit->max_window, window_n);
          if (window_n == 0) ++audit->win0;
          else if (window_n <= 4) ++audit->win4;
          else if (window_n <= 16) ++audit->win16;
          else if (window_n <= 64) ++audit->win64;
          else ++audit->win_more;
        }
      }else{
      for (int dy = -kIcpQueryRadius; dy <= kIcpQueryRadius; ++dy)
        for (int dx = -kIcpQueryRadius; dx <= kIcpQueryRadius; ++dx) {
          int xx = ix + dx, yy = iy + dy;
          if (xx < 1 || yy < 1 || xx >= scn.edge.cols - 1 || yy >= scn.edge.rows - 1 ||
              !scn.edge.at<uchar>(yy, xx))
            continue;
          if (audit) ++audit->visited;
          double gx = scn.gx.at<float>(yy, xx), gy = scn.gy.at<float>(yy, xx), m = std::hypot(gx, gy);
          if (m == 0) continue;
          gx /= m;
          gy /= m;
          if (gx * nx + gy * ny < 0.7) continue;
          double ex = xx + scn.shift.at<float>(yy, xx) * gx, ey = yy + scn.shift.at<float>(yy, xx) * gy;
          double d2 = (x - ex) * (x - ex) + (y - ey) * (y - ey);
          if (d2 < best) {
            best = d2;
            found = true;
            corr = {{gx, gy, -gx * ry + gy * rx}, gx * (x - ex) + gy * (y - ey), d2};
          }
        }
      }
      if (found) pairs.push_back(corr);
    }
    if (audit) audit->ms_corr += ms_between(corr_t0, Clock::now());
    const auto solve_t0 = Clock::now();
    if(audit)audit->pairs=int(pairs.size());
    if (pairs.size() < std::max(size_t(12), tpl.points.size() / 2)) {
      if (audit) {
        audit->status = "coverage_fallback";
        audit->ms_solve += ms_between(solve_t0, Clock::now());
      }
      return seed;
    }
    std::sort(pairs.begin(), pairs.end(),
              [](const IcpCorr& a, const IcpCorr& b) { return a.d2 < b.d2; });
    size_t keep = size_t(pairs.size() * (1 - trim));
    cv::Matx33d H = cv::Matx33d::zeros();
    cv::Vec3d rhs(0, 0, 0);
    for (size_t i = 0; i < keep; ++i) {
      auto a = pairs[i];
      double w = robust ? 1.0 / std::max(1.0, std::abs(a.r)) : 1.0;
      H += w * (a.j * a.j.t());
      rhs -= w * a.j * a.r;
    }
    cv::Vec3d delta;
    if (!cv::solve(H, rhs, delta, cv::DECOMP_CHOLESKY)) {
      if (audit) {
        audit->status = "solve_fallback";
        audit->ms_solve += ms_between(solve_t0, Clock::now());
      }
      return seed;
    }
    p.col += std::clamp(delta[0], -1.0, 1.0);
    p.row += std::clamp(delta[1], -1.0, 1.0);
    p.angle_deg += std::clamp(delta[2] * kRad2Deg, -1.0, 1.0);
    if (icp_movement_exceeds(p, seed)) {
      if (audit) {
        audit->status = "movement_fallback";
        audit->ms_solve += ms_between(solve_t0, Clock::now());
      }
      return seed;
    }
    if (audit) audit->ms_solve += ms_between(solve_t0, Clock::now());
    if (cv::norm(delta) < 1e-5) {if(audit)audit->status="converged";break;}
  }
  return p;
}

struct IcpTplEdgeCache {
  bool has = false;
  double threshold = -1;
  int cols = 0, rows = 0;
  int fills = 0;
  bool from_otsu = false;
  uint64_t content_hash = 0;
  EdgeBoundary edges;
};

// Pixel bytes, not pointer or size. In-place edits and same-size different templates miss.
static uint64_t hash_image_bytes(const cv::Mat& image) {
  uint64_t h = 14695981039346656037ull;
  const int ch = image.channels();
  for (int y = 0; y < image.rows; ++y) {
    const uint8_t* p = image.ptr<uint8_t>(y);
    for (int i = 0; i < image.cols * ch; ++i) {
      h ^= p[i];
      h *= 1099511628211ull;
    }
  }
  return h;
}

static int edge_point_count(const EdgeBoundary& b) {
  if (!b.points.empty()) return int(b.points.size());
  int n = 0;
  for (const auto& row : b.rows) n += int(row.size());
  return n;
}

static double icp_threshold_for_mode(const cv::Mat& tpl_bgr, int audit_mode) {
  double threshold = 30;
  if (audit_mode >= 5) {
    cv::Mat gray, mask;
    if (tpl_bgr.channels() == 3) cv::cvtColor(tpl_bgr, gray, cv::COLOR_BGR2GRAY);
    else gray = tpl_bgr;
    threshold = cv::threshold(gray, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
  }
  return threshold;
}

static const EdgeBoundary& ensure_tpl_icp_edges(IcpTplEdgeCache& cache, const cv::Mat& tpl_bgr,
                                                 double threshold) {
  const uint64_t hash = hash_image_bytes(tpl_bgr);
  if (cache.has && cache.threshold == threshold && cache.cols == tpl_bgr.cols &&
      cache.rows == tpl_bgr.rows && cache.content_hash == hash)
    return cache.edges;
  cache.edges = make_edge_boundary(tpl_bgr, threshold, false);
  cache.threshold = threshold;
  cache.cols = tpl_bgr.cols;
  cache.rows = tpl_bgr.rows;
  cache.content_hash = hash;
  cache.from_otsu = false;
  cache.has = true;
  ++cache.fills;
  return cache.edges;
}

// Shape model identity is the template pixel hash, not width/height. Threshold is not part of
// the shape model; ICP edges keep their own hash+threshold key.
struct V2ModelHold {
  double edge_low=40, edge_high=120, min_contour_length=0;
  bool valid = false;
  uint64_t content_hash = 0;
  int cols = 0, rows = 0;
  BuildResult br;
  double model_build_ms = 0;
  // JR40: bound spare verification data to the current model's lifetime.
  bool spare_ready = false;
  std::vector<FeaturePoint> spare_points;
};

// Indexed scene edges for ICP.
// false: whole image, the previous path.
// true: after Find, only the seed box; whole image if the 2 px Canny pad does not fit.
// Flip this one constant to roll the timed path back. Acceptance passes the flag itself.
static bool g265_aligned_scale=false;
static bool g267_allow_scale=true;
static double gScaleFitHalfWindow=.05;
static double gScaleFitMin=.6;
static double gScaleFitMax=1.6;
// JR41: explicit per-request values; legacy callers retain their old globals.
struct RefinementSettings {
 bool aligned=false,allow=true,sparse=false;
 double half_window=.05,scale_min=.6,scale_max=1.6;
};
struct SpareGuardRecord {Pose pose;double original,spare;size_t n;bool kept;};
struct RunFrameState {
 RefinementSettings refinement;
 bool use_spare_guard=true;
 std::vector<SpareGuardRecord> spare_records;
};
#include "similarity.hpp"
#include "model_edges.hpp"
static Pose refine_with_settings(const EdgeBoundary&t,const EdgeBoundary&s,Pose p,double trim,bool robust,const RefinementSettings&settings,IcpAudit*a=nullptr){return settings.aligned && settings.allow?refine_similarity(t,s,p,trim,robust,a,settings.half_window,settings.scale_min,settings.scale_max):refine_icp(t,s,p,trim,robust,a);}
static constexpr bool kLocalSceneEdges = true;
// Parallel refine_icp across seed poses. Each pose keeps its own visit order;
// results are written by original index. Small-set gate passed 2026-09-21.
// Edge-touch audits stay serial because they share a mark table.
// Flip false to force the timed path back to one pose at a time.
// The OpenMP region carries its own team size. This function does not call
// cv::setNumThreads or omp_set_num_threads; those are process-wide.
static constexpr bool kParallelIcpByPose = true;
static constexpr int kParallelIcpThreads = 4;
// Worker accounting is explicit diagnostics; default matching has no counter.
struct IcpInflight {
  IcpWorkerCounter* counter;
  explicit IcpInflight(IcpWorkerCounter* value) : counter(value) {
    if (!counter) return;
    const int now = ++counter->inflight;
    int peak = counter->peak.load(std::memory_order_relaxed);
    while (now > peak &&
           !counter->peak.compare_exchange_weak(peak, now, std::memory_order_relaxed)) {}
  }
  ~IcpInflight() { if (counter) --counter->inflight; }
};

// Pre-laid 8-wide template blocks for the packed top scorer.
// Flip false to score from the AoS packed bank again.
static constexpr bool kPackedChunkLayout = true;

// One cold frame: scene prep, scene edges, Find (first-touch gradients), ICP/rescore.
// Model build and template ICP edges are outside that frame and reported separately.
// Process warmup, if requested, uses a scene context that is discarded before the timed frame.
struct BenchFrameSetup {
  virtual ~BenchFrameSetup() = default;
  virtual void Bind(const ModelPyramid&, SceneContext&, SearchOptions&) = 0;
  // Optional owner-local postprocessing while this frame's context is alive.
  virtual void TransformResults(std::vector<Pred>&, SceneContext&) {}
};

#include <map>
#include <set>
#include <stdexcept>
static bool gUseSpareGuard=true;
static std::map<uint64_t,std::vector<FeaturePoint>> spare_cache;
static std::vector<SpareGuardRecord> spare_records;
static const std::vector<FeaturePoint>& spare_pool(uint64_t hash,const cv::Mat&tpl,const ModelBuildOptions&bo,const ModelPyramid&model,V2ModelHold* owner=nullptr){
 if(owner){if(owner->spare_ready)return owner->spare_points;}
 else {auto it=spare_cache.find(hash);if(it!=spare_cache.end())return it->second;}
 auto dense_opt=bo;dense_opt.max_levels=1;dense_opt.verify_point_budget=1000000;
 auto dense=BuildModel(tpl,dense_opt);if(dense.model.layers.empty())throw std::runtime_error("spare pool build failed");
 const auto&original=model.layers[0].verify_features;std::set<std::pair<double,double>>used;
 for(const auto&f:original)used.insert({f.x,f.y});std::vector<FeaturePoint>spare;size_t found=0;
 for(const auto&f:dense.model.layers[0].verify_features){if(!used.count({f.x,f.y}))spare.push_back(f);else{bool ok=false;for(const auto&g:original)if(g.x==f.x&&g.y==f.y&&g.dx==f.dx&&g.dy==f.dy){ok=true;break;}if(!ok)throw std::runtime_error("spare direction mismatch");++found;}}
 if(found!=original.size())throw std::runtime_error("original not contained in spare pool");
 if(owner){owner->spare_points=std::move(spare);owner->spare_ready=true;return owner->spare_points;}
 return spare_cache.emplace(hash,std::move(spare)).first->second;
}

static Run run_v2(const cv::Mat& tpl_bgr, const cv::Mat& scn_bgr, float amin, float amax, bool fullaccel,
                  int warmup, bool icp, int audit_mode = -1, V2Audit* audit = nullptr,
                  IcpTplEdgeCache* tpl_edge_cache = nullptr, V2ModelHold* model_hold = nullptr,
                  bool opencv_sobel = false, bool unit_all_levels = false,
                  bool local_scene_edges = kLocalSceneEdges, bool /*profile_top_split*/ = false,
                  int parallel_icp_threads = -1, bool packed_chunk_layout = kPackedChunkLayout,
                  int /*top_x_batch*/ = 0, GradientReadObserver* gradient_reads = nullptr,
                  int gradient_tile_min_pixels = 0, bool icp_x_bins = false, bool interleaved_top=false,
                  bool profile_top_beam=false, bool skip_unused_greediness_sum=false,
                  TopCandidateSource* top_candidate_source=nullptr, bool reuse_warm_scene=false, bool joint_seed_refine=false, bool dynamic_exact=false,
                  BenchFrameSetup* research_frame_setup=nullptr, RunFrameState* request_state=nullptr) {
  const RefinementSettings refinement = request_state ? request_state->refinement :
    RefinementSettings{g265_aligned_scale,g267_allow_scale,g268_sparse,gScaleFitHalfWindow,gScaleFitMin,gScaleFitMax};
  const bool use_spare_guard = request_state ? request_state->use_spare_guard : gUseSpareGuard;
  auto& frame_spare_records = request_state ? request_state->spare_records : spare_records;
  if (parallel_icp_threads < 0)
    parallel_icp_threads = kParallelIcpByPose ? kParallelIcpThreads : 1;
  Run r;
  ModelBuildOptions bo;
  bo.max_levels = 4;
  bo.point_budget = 64;
  bo.verify_point_budget = 128;
  bo.edge_low = model_hold ? model_hold->edge_low : 40;
  bo.edge_high = model_hold ? model_hold->edge_high : 120;
  bo.use_contour_filter = true;
  bo.min_component_length_l0 = model_hold ? model_hold->min_contour_length : 0;
  bo.balanced_component_sample = true;
  bo.gaussian_blur = true;
  bo.min_start_side = 0;
  const uint64_t tpl_hash = hash_image_bytes(tpl_bgr);
  const auto model_t0 = Clock::now();
  BuildResult br;
  double model_build_ms = 0;
  if (model_hold && model_hold->valid && model_hold->content_hash == tpl_hash &&
      model_hold->cols == tpl_bgr.cols && model_hold->rows == tpl_bgr.rows) {
    br = model_hold->br;
    model_build_ms = 0;
  } else {
    br = BuildModel(tpl_bgr, bo);
    model_build_ms = ms_between(model_t0, Clock::now());
    if (model_hold && br.model.valid) {
      model_hold->spare_ready = false;
      std::vector<FeaturePoint>().swap(model_hold->spare_points);
      model_hold->valid = true;
      model_hold->content_hash = tpl_hash;
      model_hold->cols = tpl_bgr.cols;
      model_hold->rows = tpl_bgr.rows;
      model_hold->br = br;
      model_hold->model_build_ms = model_build_ms;
    }
  }
  if (!br.model.valid) {
    r.error = "v2 build failed";
    return r;
  }
  SearchOptions s;
  s.gradient_reads = gradient_reads;
  s.scale_min = s.scale_max = 1;
  s.angle_step_deg = 2;
  s.angle_min_deg = amin;
  s.angle_max_deg = amax;
  s.candidate_min_score = 0.45;
  s.final_min_score = 0.8;
  s.beam_capacity = 128;
  s.children_per_parent = 2;
  s.prop_xy_half_win = 2;
  s.prop_ang_half_win = 1;
  s.max_matches = 64;
  s.beam_diversify_l0 = 8;
  s.search_margin_px = 0;
  s.max_start_scene_side = 0;
  s.score_backend = ScoreBackend::Simd;
  s.use_packed_top_bank = true;
  s.start_mode = StartMode::RetryIfEmpty;
  s.retry_shallow_max = 1;
  s.exact_early_reject = true;
  s.greediness_enabled = false;
  s.top_scan_step = 1;
  s.top_scan_local_densify = false;
  s.subpixel_refine = false;
  s.unit_all_levels = unit_all_levels;
  s.use_packed_chunk_layout = packed_chunk_layout;
  s.interleaved_top_unit = interleaved_top;
  s.profile_top_beam = profile_top_beam;
  s.skip_unused_greediness_sum = skip_unused_greediness_sum;
  s.top_candidate_source = top_candidate_source;
  s.top_seed_joint_refine = joint_seed_refine;
  s.dynamic_top_exact = dynamic_exact;
  if (audit) s.top_exact_work = audit->top_exact_work;
  if (fullaccel) {
    s.top_scan_step = 2;
    s.top_scan_local_densify = true;
    s.top_angle_stride = 2;
    s.top_angle_local_densify = true;
    s.greediness_enabled = true;
    s.greediness_style = GreedinessStyle::Halcon;
    s.greediness = 1.0;
    s.use_int_offset_bank = false;
    s.use_cand_x_simd = false;
  }
  if (audit_mode == 1) {
    s.top_scan_step = 1;
    s.top_scan_local_densify = false;
    s.top_angle_stride = 1;
    s.top_angle_local_densify = false;
    s.greediness_enabled = false;
  }
  if (audit_mode == 2 || audit_mode == 5 || audit_mode >= 7) s.greediness_enabled = false;
  if (audit_mode == 8 || audit_mode == 10 || audit_mode == 11 || audit_mode == 12)
    s.use_int_offset_bank = true;
  if (audit_mode == 9 || audit_mode == 10 || audit_mode == 12) s.use_cand_x_simd = true;
  if (audit_mode == 11 || audit_mode == 12) s.top_scan_step = 1;
  if (audit_mode == 3) {
    s.top_scan_step = 1;
    s.top_scan_local_densify = false;
  }
  if (audit_mode == 4) {
    s.top_angle_stride = 1;
    s.top_angle_local_densify = false;
  }
#ifdef SHM2D_LIBRARY_BUILD
  s.use_byte_dir_ub_prefilter = true;
  s.use_layered_angle_interval = false;
  s.use_byte_dir_ub_shuffle_auto = true;
#else
  // Regress override: SHF_BYTE_DIR_UB=1 force on, =0 force off (else SearchOptions default).
  if (const char* ub = std::getenv("SHF_BYTE_DIR_UB")) {
    if (ub[0] == '1' || ub[0] == 'y' || ub[0] == 'Y' || ub[0] == 't' || ub[0] == 'T')
      s.use_byte_dir_ub_prefilter = true;
    else if (ub[0] == '0' || ub[0] == 'n' || ub[0] == 'N' || ub[0] == 'f' || ub[0] == 'F')
      s.use_byte_dir_ub_prefilter = false;
  }
  // g17: SHF_LAYERED_ANGLE=1 force on, =0 force off (else SearchOptions default false).
  if (const char* la = std::getenv("SHF_LAYERED_ANGLE")) {
    if (la[0] == '1' || la[0] == 'y' || la[0] == 'Y' || la[0] == 't' || la[0] == 'T')
      s.use_layered_angle_interval = true;
    else if (la[0] == '0' || la[0] == 'n' || la[0] == 'N' || la[0] == 'f' || la[0] == 'F')
      s.use_layered_angle_interval = false;
  }
  // s4/s6: SHF_BYTE_DIR_UB_SHUFFLE_AUTO=1/0 force on/off (else SearchOptions default true).
  if (const char* sa = std::getenv("SHF_BYTE_DIR_UB_SHUFFLE_AUTO")) {
    if (sa[0] == '1' || sa[0] == 'y' || sa[0] == 'Y' || sa[0] == 't' || sa[0] == 'T')
      s.use_byte_dir_ub_shuffle_auto = true;
    else if (sa[0] == '0' || sa[0] == 'n' || sa[0] == 'N' || sa[0] == 'f' || sa[0] == 'F')
      s.use_byte_dir_ub_shuffle_auto = false;
  }
#endif
  if (audit && audit->research_top_angle_stride > 0)
    s.top_angle_stride = audit->research_top_angle_stride;
  if (audit) audit->top_angle_stride_used = s.top_angle_stride;
  if (audit && audit->capture_trace) s.beam_trace = &audit->trace;

  IcpTplEdgeCache local_tpl_cache;
  IcpTplEdgeCache* tpl_cache = tpl_edge_cache ? tpl_edge_cache : &local_tpl_cache;
  const EdgeBoundary* tb = nullptr;
  double icp_thr = 30;
  EdgeBoundary g265_template;
  if(icp && refinement.aligned){g265_template.points=br.model.layers[0].verify_features;tb=&g265_template;}
  else if (icp) {
    const bool want_otsu = audit_mode >= 5;
    const bool cached_threshold = tpl_cache->has && tpl_cache->content_hash == tpl_hash &&
                                  tpl_cache->cols == tpl_bgr.cols && tpl_cache->rows == tpl_bgr.rows &&
                                  tpl_cache->from_otsu == want_otsu;
    const auto edge_t0 = Clock::now();
    const int fills_before = tpl_cache->fills;
    icp_thr = cached_threshold ? tpl_cache->threshold : icp_threshold_for_mode(tpl_bgr, audit_mode);
    tb = &ensure_tpl_icp_edges(*tpl_cache, tpl_bgr, icp_thr);
    if (want_otsu) tpl_cache->from_otsu = true;
    if (tpl_cache->fills != fills_before) model_build_ms += ms_between(edge_t0, Clock::now());
  }

  PreprocessSpec prep;
  prep.max_levels = std::max(br.model.num_levels, br.model.start_level + 1);
  prep.opencv_sobel = opencv_sobel;
  prep.gradient_tile_min_pixels = gradient_tile_min_pixels;
  auto bind_level = [&](SceneContext& ctx) {
    s.start_level_override = -1;
    if (br.model.start_level >= int(ctx.layers.size()))
      s.start_level_override = int(ctx.layers.size()) - 1;
  };
  const bool icp_active = icp && tb && !tb->points.empty();
  auto scene_edges_for = [&](const std::vector<MatchInstance>& matches, const SceneContext& edge_ctx) {
    EdgeBoundary built;
    if (!icp_active || matches.empty()) return built;
    if(refinement.aligned)return scene_model_edges_reused(scn_bgr,edge_ctx.layers[0].gray,refinement.sparse);
    int bx0, by0, bx1, by1;
    icp_seed_box(matches, *tb, bx0, by0, bx1, by1);
    if (local_scene_edges && icp_box_has_canny_pad(bx0, by0, bx1, by1, scn_bgr.cols, scn_bgr.rows))
      return make_indexed_edges_in_box(scn_bgr, icp_thr, bx0, by0, bx1, by1);
    return make_edge_boundary(scn_bgr, icp_thr, true, audit && audit->capture_edge_touch ? &audit->edge_build : nullptr);
  };

  // Operator warmup only. This context is dropped so it cannot pay the timed frame's gradients.
  SceneContext warm_ctx;
  if (warmup > 0) {
    warm_ctx = PrepareScene(scn_bgr, prep);
    bind_level(warm_ctx);
    if (research_frame_setup) research_frame_setup->Bind(br.model, warm_ctx, s);
    for (int w = 0; w < warmup; ++w) {
      MatchResult warm = Find(br.model, warm_ctx, s, nullptr);
      if (icp_active) {
        EdgeBoundary warm_sb = scene_edges_for(warm.matches, warm_ctx);
        for (auto& m : warm.matches) m.pose = refine_icp(*tb, warm_sb, m.pose, 0.25, true);
      }
    }
  }

  if (top_candidate_source) top_candidate_source->ResetStatistics();
  frame_spare_records.clear();
  const std::vector<FeaturePoint>* spare=nullptr;
  if(top_candidate_source && use_spare_guard){auto build0=Clock::now();spare=&spare_pool(tpl_hash,tpl_bgr,bo,br.model,model_hold);model_build_ms+=ms_between(build0,Clock::now());}
  NewFrameProfile frame_profile;
  const auto fresh_start = Clock::now();
  auto ctx = (reuse_warm_scene && warmup > 0) ? std::move(warm_ctx)
                                             : PrepareScene(scn_bgr, prep, &frame_profile);
  ctx.profile = &frame_profile;
  const auto prep_end = Clock::now();
  bool grad_cold = true;
  for (const auto& layer : ctx.layers) {
    if (layer.grad_ready || !layer.gx.empty() || !layer.gy.empty()) grad_cold = false;
  }
  bind_level(ctx);
  if (research_frame_setup) research_frame_setup->Bind(br.model, ctx, s);

  if (!grad_cold && !reuse_warm_scene) {
    r.error = "timed frame started with scene gradient";
    r.model_ms = model_build_ms;
    if (audit) {
      audit->model_build_ms = model_build_ms;
      audit->grad_cold_at_start = false;
      audit->tpl_edge_points = tb ? edge_point_count(*tb) : 0;
    }
    return r;
  }

  auto t0 = Clock::now();
  if (audit && audit->diagnostic_search) *audit->diagnostic_search = s;
  MatchResult fr = Find(br.model, ctx, s, nullptr);
  const auto find_end = Clock::now();
  if (gradient_reads) gradient_reads->Stage("icp_rescore");
  if (audit) audit->search_stats = fr.stats;
  EdgeBoundary sb;
  double edges_span = 0;
  const auto icp_start = Clock::now();
  if (icp_active && !fr.matches.empty()) {
    const auto edge_t0 = Clock::now();
    sb = scene_edges_for(fr.matches, ctx);
    if(icp_x_bins) {
      const auto bin_start=Clock::now();
      build_icp_x_bins(sb);
      if(audit&&audit->capture_bin_cost) audit->bin_build_ms=ms_between(bin_start,Clock::now());
    }
    edges_span = ms_between(edge_t0, Clock::now());
    if (audit && audit->capture_edge_touch) {
      audit->touch_rows.resize(sb.rows.size());
      for (size_t y = 0; y < sb.rows.size(); ++y) audit->touch_rows[y].assign(sb.rows[y].size(), 0);
    }
    PrepareScoringGradient(ctx, 0, unit_all_levels);
    PoseScoreOptions ps;
    ps.exact_early_reject = false;
    const bool touch_diag = audit && audit->capture_edge_touch;
    ps.gradient_reads = gradient_reads;
    ps.gradient_access = ctx.layers[0].tiles ? &ctx : nullptr;
    const int n_seed = int(fr.matches.size());
    const int want_threads = (touch_diag || gradient_reads || n_seed <= 1) ? 1 : std::max(1, parallel_icp_threads);
    std::vector<MatchInstance> refined(fr.matches.begin(), fr.matches.end());
    std::vector<IcpAudit> seed_audits(static_cast<size_t>(n_seed));
    std::vector<double> pose_scores(static_cast<size_t>(n_seed), 0.0);
    const auto& verify_feats = br.model.layers[0].verify_features;
    const cv::Mat& gx0 = ctx.layers[0].gx;
    const cv::Mat& gy0 = ctx.layers[0].gy;
    if (want_threads > 1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(want_threads)
#endif
      for (int i = 0; i < n_seed; ++i) {
        IcpInflight guard(audit ? audit->icp_workers : nullptr);
        MatchInstance m = refined[size_t(i)];
        IcpAudit slot;
        if (touch_diag) slot.touch = &audit->touch_rows;
        if (audit && audit->count_corr_gates) slot.count_gates = true;
        m.pose = refine_with_settings(*tb, sb, m.pose, 0.25, true, refinement, audit ? &slot : nullptr);
        m.score = ScorePose(verify_feats, gx0, gy0, m.pose, ps).score;
        refined[size_t(i)] = m;
        pose_scores[size_t(i)] = m.score;
        seed_audits[size_t(i)] = slot;
      }
    } else {
      for (int i = 0; i < n_seed; ++i) {
        IcpInflight guard(audit ? audit->icp_workers : nullptr);
        MatchInstance m = refined[size_t(i)];
        IcpAudit slot;
        if (touch_diag) slot.touch = &audit->touch_rows;
        if (audit && audit->count_corr_gates) slot.count_gates = true;
        m.pose = refine_with_settings(*tb, sb, m.pose, 0.25, true, refinement, audit ? &slot : nullptr);
        m.score = ScorePose(verify_feats, gx0, gy0, m.pose, ps).score;
        refined[size_t(i)] = m;
        pose_scores[size_t(i)] = m.score;
        seed_audits[size_t(i)] = slot;
      }
    }
    std::vector<MatchInstance> kept;
    kept.reserve(size_t(n_seed));
    for (int i = 0; i < n_seed; ++i) {
      const MatchInstance& m = refined[size_t(i)];
      const IcpAudit& slot = seed_audits[size_t(i)];
      if (audit) {
        audit->before.push_back(
            {float(fr.matches[size_t(i)].pose.row), float(fr.matches[size_t(i)].pose.col),
             float(fr.matches[size_t(i)].pose.angle_deg), float(fr.matches[size_t(i)].score)});
        audit->precise_after.push_back(m.pose);
        audit->precise_scores.push_back(pose_scores[size_t(i)]);
        audit->icp.push_back(slot);
        if (slot.q_x1 >= slot.q_x0) {
          audit->q_x0 = std::min(audit->q_x0, slot.q_x0);
          audit->q_y0 = std::min(audit->q_y0, slot.q_y0);
          audit->q_x1 = std::max(audit->q_x1, slot.q_x1);
          audit->q_y1 = std::max(audit->q_y1, slot.q_y1);
        }
        audit->after_all.push_back(
            {float(m.pose.row), float(m.pose.col), float(m.pose.angle_deg), float(m.score)});
      }
      if (m.score >= s.final_min_score) kept.push_back(m);
    }
    if (audit && audit->capture_edge_touch) {
      int uniq = 0, in_box = 0;
      const bool have_box = audit->q_x1 >= audit->q_x0 && audit->q_y1 >= audit->q_y0;
      for (int y = 0; y < int(sb.rows.size()); ++y) {
        const auto& row = sb.rows[size_t(y)];
        const auto& marks = audit->touch_rows[size_t(y)];
        for (size_t i = 0; i < row.size(); ++i) {
          if (i < marks.size() && marks[i]) ++uniq;
          if (have_box && y >= audit->q_y0 && y <= audit->q_y1 && row[i].x >= audit->q_x0 &&
              row[i].x <= audit->q_x1)
            ++in_box;
        }
      }
      audit->n_unique_touch = uniq;
      audit->n_edge_in_query_box = in_box;
    }
    fr.matches = std::move(kept);
  } else if (icp) {
    PrepareScoringGradient(ctx, 0, unit_all_levels);
    PoseScoreOptions ps;
    ps.exact_early_reject = false;
    ps.gradient_reads = gradient_reads;
    ps.gradient_access = ctx.layers[0].tiles ? &ctx : nullptr;
    std::vector<MatchInstance> kept;
    for (auto m : fr.matches) {
      if (audit)
        audit->before.push_back(
            {float(m.pose.row), float(m.pose.col), float(m.pose.angle_deg), float(m.score)});
      m.score = ScorePose(br.model.layers[0].verify_features, ctx.layers[0].gx, ctx.layers[0].gy,
                          m.pose, ps)
                    .score;
      if (audit) {
        audit->precise_after.push_back(m.pose);
        audit->precise_scores.push_back(m.score);
        audit->after_all.push_back(
            {float(m.pose.row), float(m.pose.col), float(m.pose.angle_deg), float(m.score)});
        IcpAudit ia;
        ia.iterations = 1;
        ia.status = "coverage_fallback";
        ia.total = 0;
        audit->icp.push_back(ia);
      }
      if (m.score >= s.final_min_score) kept.push_back(m);
    }
    fr.matches = std::move(kept);
  }
  // Final-only gate: after original Find/ICP filtering; no retry or competition changes.
  if(spare && !fr.matches.empty()){
    PrepareScoringGradient(ctx,0,unit_all_levels);PoseScoreOptions guard;guard.exact_early_reject=false;
    guard.gradient_access=ctx.layers[0].tiles?&ctx:nullptr;std::vector<MatchInstance>accepted;
    for(const auto&m:fr.matches){double extra=spare->empty()?1.0:ScorePose(*spare,ctx.layers[0].gx,ctx.layers[0].gy,m.pose,guard).score;
      bool pass=extra>=.5;frame_spare_records.push_back({m.pose,m.score,extra,spare->size(),pass});if(pass)accepted.push_back(m);}
    fr.matches=std::move(accepted);
  }
  auto t1 = Clock::now();
  r.ok = (fr.status == Status::Ok);
  if (!r.ok) r.error = "v2 find status not ok: " + fr.message;
  if (r.ok) {
    r.preds.reserve(fr.matches.size());
    for (const auto& m : fr.matches)
      r.preds.push_back(
          {float(m.pose.row), float(m.pose.col), float(m.pose.angle_deg), float(m.score), float(m.pose.scale)});
  }
  if (research_frame_setup && r.ok) research_frame_setup->TransformResults(r.preds, ctx);
  r.model_ms = model_build_ms;
  r.ordered_ms = ms_between(fresh_start, Clock::now());
  if(audit&&audit->capture_bin_cost) {
    audit->bin_payload_bytes=sb.x_bins.capacity()*sizeof(std::vector<size_t>);
    for(const auto& bins:sb.x_bins) audit->bin_payload_bytes+=bins.capacity()*sizeof(size_t);
    for(const auto& row:sb.rows) if(!row.empty()) {
      ++audit->bin_nonempty_rows; audit->bin_edge_points+=row.size();
      audit->bin_max_row=std::max(audit->bin_max_row,row.size());
    }
  }
  if (audit && audit->capture_tile_usage) audit->tile_usage = InspectGradientTiles(ctx);
  if (audit) {
    audit->model_build_ms = model_build_ms;
    audit->prep_ms = ms_between(fresh_start, prep_end);
    audit->edges_ms = edges_span;
    audit->find_ms = ms_between(t0, find_end);
    audit->icp_verify_ms = ms_between(icp_start, t1) - edges_span;
    audit->frame_wall_ms = ms_between(fresh_start, t1);
    audit->grad_ms = frame_profile.ms_sobel + frame_profile.ms_unit_norm;
    audit->sobel_ms = frame_profile.ms_sobel;
    audit->unit_ms = frame_profile.ms_unit_norm;
    audit->n_levels_graded = frame_profile.n_levels_graded;
    audit->n_grad_hits = frame_profile.n_grad_hits;
    audit->n_grad_misses = frame_profile.n_grad_misses;
    audit->raw_w = frame_profile.raw_w;
    audit->raw_h = frame_profile.raw_h;
    audit->n_pyr = frame_profile.n_levels;
    for (int i = 0; i < 8; ++i) {
      audit->sobel_lv[i] = frame_profile.ms_sobel_level[i];
      audit->unit_lv[i] = frame_profile.ms_unit_level[i];
      audit->lv_cols[i] = frame_profile.level_cols[i];
      audit->lv_rows[i] = frame_profile.level_rows[i];
    }
    audit->tpl_edge_points = tb ? edge_point_count(*tb) : 0;
    audit->scn_edge_points = edge_point_count(sb);
    audit->grad_cold_at_start = grad_cold;
  }
  r.ok = (fr.status == Status::Ok);
  // Frame wall is the timed scene only. Gradient is inside find_ms / icp_verify_ms, not added again.
  r.ms = (audit_mode >= 0) ? (audit ? (audit->prep_ms + audit->edges_ms + audit->find_ms + audit->icp_verify_ms)
                                     : ms_between(fresh_start, t1))
                          : ms_between(t0, t1);
  return r;
}

