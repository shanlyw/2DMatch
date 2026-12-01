#include "raw_feature_layout.hpp"
#include "shf/transform_bank_cache.hpp"
#include "shf/matcher.hpp"

#include "shf/byte_dir_ub.hpp"
#include "shf/geometry.hpp"
#include "shf/score_subpixel.hpp"
#include "source_beam_floor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace SHF {
namespace {

void TraceBeam(const SearchOptions& opt, const char* name, int level,
               const std::vector<RankedPose>& beam) {
  if (!opt.beam_trace) return;
  BeamStageSnapshot snap;
  snap.name = name;
  snap.level = level;
  snap.beam = beam;
  opt.beam_trace->push_back(std::move(snap));
}

bool BetterThan(const RankedPose& a, const RankedPose& b) {
  if (a.score != b.score) return a.score > b.score;
  if (a.angle_i != b.angle_i) return a.angle_i < b.angle_i;
  if (a.scale_i != b.scale_i) return a.scale_i < b.scale_i;
  if (a.row_i != b.row_i) return a.row_i < b.row_i;
  return a.col_i < b.col_i;
}

void FeatureExtent(const std::vector<FeaturePoint>& feats, double& rmax) {
  rmax = 1.0;
  for (const auto& f : feats) {
    const double r = std::sqrt(f.x * f.x + f.y * f.y);
    rmax = std::max(rmax, r);
  }
}

}  // namespace

double LayerAngleIntervalDeg(double r_px, double d_px, double cap_deg) {
  if (!(cap_deg > 0.0) || !std::isfinite(cap_deg)) cap_deg = 11.25;
  if (!(r_px > 1e-9) || !std::isfinite(r_px) || !(d_px > 0.0) || !std::isfinite(d_px)) {
    return cap_deg;
  }
  const double arg = std::clamp(1.0 - (d_px * d_px) / (2.0 * r_px * r_px), -1.0, 1.0);
  const double deg = std::acos(arg) * (180.0 / 3.14159265358979323846);
  if (!std::isfinite(deg)) return cap_deg;
  return std::min(cap_deg, deg);
}

namespace {

// Restore anonymous namespace for the rest of this translation unit.

std::vector<double> BuildAngles(const SearchOptions& opt) {
  std::vector<double> angs;
  double a0 = opt.angle_min_deg;
  double a1 = opt.angle_max_deg;
  const double step = std::max(1e-6, opt.angle_step_deg);
  if (a1 < a0) std::swap(a0, a1);
  for (double a = a0; a <= a1 + 1e-9; a += step) {
    double w = Wrap180(a);
    if (std::fabs(std::fabs(w) - 180.0) < 1e-9) w = 180.0;
    bool dup = false;
    for (double e : angs) {
      if (std::fabs(Wrap180(e - w)) < 1e-6) {
        dup = true;
        break;
      }
    }
    if (!dup) angs.push_back(w);
  }
  if (angs.empty()) angs.push_back(0.0);
  return angs;
}

std::vector<double> BuildScales(const SearchOptions& opt) {
  std::vector<double> sc;
  double s0 = opt.scale_min;
  double s1 = opt.scale_max;
  if (s1 < s0) std::swap(s0, s1);
  if (std::fabs(s1 - s0) < 1e-12) {
    sc.push_back(s0);
    return sc;
  }
  const double step = std::max(1e-6, opt.scale_step);
  for (double s = s0; s <= s1 + 1e-12; s += step) sc.push_back(s);
  if (sc.empty()) sc.push_back(1.0);
  return sc;
}

double ResolveSceneGate(const ModelPyramid& model, const SearchOptions& opt) {
  if (opt.scene_min_gradient >= 0.0) return opt.scene_min_gradient;
  return model.scene_min_gradient;
}

Pose ToL0Pose(const Pose& lvl, int level) {
  Pose p = lvl;
  const Vec2 v = FromLevel(Vec2{lvl.col, lvl.row}, level);
  p.col = v.x;
  p.row = v.y;
  return p;
}

cv::Rect LevelRoi(const cv::Rect& l0, int level, int lw, int lh) {
  const double s = PyramidScale(level);
  int x0 = int(std::floor(l0.x * s));
  int y0 = int(std::floor(l0.y * s));
  int x1 = int(std::ceil((l0.x + l0.width) * s));
  int y1 = int(std::ceil((l0.y + l0.height) * s));
  x0 = std::max(0, x0);
  y0 = std::max(0, y0);
  x1 = std::min(lw, x1);
  y1 = std::min(lh, y1);
  return cv::Rect(x0, y0, std::max(0, x1 - x0), std::max(0, y1 - y0));
}

ScoreBreakdown ScoreCandCached(const LayerModel& layer, SceneContext& scene, int level,
                               const Pose& pose_lvl, int col_i, int row_i, int angle_i,
                               int scale_i, const PoseScoreOptions& ps, ScoreBackend backend,
                               bool use_cache, SearchWorkspace* ws, SearchStats& stats,
                               bool* early) {
  PoseCacheKey key;
  key.frame_id = scene.frame_id;
  key.level = level;
  key.col_i = col_i;
  key.row_i = row_i;
  key.angle_i = angle_i;
  key.scale_i = scale_i;

  if (use_cache && ws) {
    PoseCacheEntry hit;
    if (ws->Lookup(key, hit)) {
      ++stats.n_cache_hits;
      if (early) *early = hit.early_reject;
      ScoreBreakdown br;
      br.score = hit.score;
      br.support = hit.support;
      br.complete = hit.complete;
      return br;
    }
    ++stats.n_cache_misses;
  }

  ++stats.n_scored;
  bool early_local = false;
  PoseScoreOptions scoring = ps;
  scoring.gradient_access = scene.layers[size_t(level)].tiles ? &scene : nullptr;
  auto br = ScorePoseDispatch(backend, layer.search_features, scene.layers[size_t(level)].gx,
                              scene.layers[size_t(level)].gy, pose_lvl, scoring, &early_local);
  if (early_local) ++stats.n_exact_reject;
  if (early) *early = early_local;

  if (use_cache && ws) {
    PoseCacheEntry e;
    e.score = br.score;
    e.support = br.support;
    e.complete = br.complete;
    e.early_reject = early_local;
    ws->Store(key, e);
  }
  return br;
}

}  // namespace

bool TopKInsert(std::vector<RankedPose>& beam, int capacity, const RankedPose& cand) {
  if (capacity <= 0) return false;
  for (size_t i = 0; i < beam.size(); ++i) {
    const auto& e = beam[i];
    if (e.col_i == cand.col_i && e.row_i == cand.row_i && e.angle_i == cand.angle_i &&
        e.scale_i == cand.scale_i) {
      if (!BetterThan(cand, e)) return false;
      beam.erase(beam.begin() + int(i));
      break;
    }
  }
  if (int(beam.size()) < capacity) {
    beam.push_back(cand);
    std::sort(beam.begin(), beam.end(), BetterThan);
    return true;
  }
  if (!BetterThan(cand, beam.back())) return false;
  beam.back() = cand;
  std::sort(beam.begin(), beam.end(), BetterThan);
  return true;
}

// Preserve the allocating path for nonstandard/large callers.
static bool TopKInsertDiverseAllocating(std::vector<RankedPose>& beam, int capacity, const RankedPose& cand,
                       double diversify_px, int max_per_cell) {
  if (capacity <= 0) return false;
  if (diversify_px <= 0.0) return TopKInsert(beam, capacity, cand);
  if (max_per_cell < 1) max_per_cell = 1;

  for (size_t i = 0; i < beam.size(); ++i) {
    const auto& e = beam[i];
    if (e.col_i == cand.col_i && e.row_i == cand.row_i && e.angle_i == cand.angle_i &&
        e.scale_i == cand.scale_i) {
      if (!BetterThan(cand, e)) return false;
      beam.erase(beam.begin() + int(i));
      break;
    }
  }

  const double cell = diversify_px;
  const int bx = int(std::floor(double(cand.col_i) / cell));
  const int by = int(std::floor(double(cand.row_i) / cell));

  std::vector<RankedPose> cell_poses;
  cell_poses.reserve(size_t(max_per_cell) + 1);
  cell_poses.push_back(cand);
  std::vector<RankedPose> others;
  others.reserve(beam.size());
  for (const auto& e : beam) {
    const int ebx = int(std::floor(double(e.col_i) / cell));
    const int eby = int(std::floor(double(e.row_i) / cell));
    if (ebx == bx && eby == by)
      cell_poses.push_back(e);
    else
      others.push_back(e);
  }
  std::sort(cell_poses.begin(), cell_poses.end(), BetterThan);
  if (int(cell_poses.size()) > max_per_cell) cell_poses.resize(size_t(max_per_cell));

  beam.swap(others);
  beam.insert(beam.end(), cell_poses.begin(), cell_poses.end());
  std::sort(beam.begin(), beam.end(), BetterThan);
  if (int(beam.size()) > capacity) beam.resize(size_t(capacity));
  for (const auto& e : cell_poses) {
    if (e.col_i == cand.col_i && e.row_i == cand.row_i && e.angle_i == cand.angle_i &&
        e.scale_i == cand.scale_i && e.score == cand.score)
      return true;
  }
  // Accepted into cell then possibly truncated by global capacity.
  for (const auto& e : beam) {
    if (e.col_i == cand.col_i && e.row_i == cand.row_i && e.angle_i == cand.angle_i &&
        e.scale_i == cand.scale_i)
      return true;
  }
  return false;
}

static bool TopKInsertDiverseSorted(std::vector<RankedPose>& beam, int capacity, const RankedPose& cand,
                       double diversify_px, int max_per_cell) {
  // G68: bounded per-thread storage only; ranking and return semantics are unchanged.
  if (capacity > 128 || max_per_cell > 128 || beam.size() > 128 || beam.capacity() > 256)
    return TopKInsertDiverseAllocating(beam, capacity, cand, diversify_px, max_per_cell);
  if (capacity <= 0) return false;
  if (diversify_px <= 0.0) return TopKInsert(beam, capacity, cand);
  if (max_per_cell < 1) max_per_cell = 1;

  for (size_t i = 0; i < beam.size(); ++i) {
    const auto& e = beam[i];
    if (e.col_i == cand.col_i && e.row_i == cand.row_i && e.angle_i == cand.angle_i &&
        e.scale_i == cand.scale_i) {
      if (!BetterThan(cand, e)) return false;
      beam.erase(beam.begin() + int(i));
      break;
    }
  }

  const double cell = diversify_px;
  const int bx = int(std::floor(double(cand.col_i) / cell));
  const int by = int(std::floor(double(cand.row_i) / cell));
  struct Scratch { std::vector<RankedPose> cell_poses, others; };
  thread_local Scratch scratch;
  auto& cell_poses = scratch.cell_poses;
  auto& others = scratch.others;
  cell_poses.clear();
  others.clear();
  cell_poses.reserve(size_t(max_per_cell) + 1);
  cell_poses.push_back(cand);
  others.reserve(beam.size());
  for (const auto& e : beam) {
    const int ebx = int(std::floor(double(e.col_i) / cell));
    const int eby = int(std::floor(double(e.row_i) / cell));
    if (ebx == bx && eby == by)
      cell_poses.push_back(e);
    else
      others.push_back(e);
  }
  std::sort(cell_poses.begin(), cell_poses.end(), BetterThan);
  if (int(cell_poses.size()) > max_per_cell) cell_poses.resize(size_t(max_per_cell));
  beam.swap(others);
  beam.insert(beam.end(), cell_poses.begin(), cell_poses.end());
  std::sort(beam.begin(), beam.end(), BetterThan);
  if (int(beam.size()) > capacity) beam.resize(size_t(capacity));
  for (const auto& e : cell_poses) {
    if (e.col_i == cand.col_i && e.row_i == cand.row_i && e.angle_i == cand.angle_i &&
        e.scale_i == cand.scale_i && e.score == cand.score)
      return true;
  }
  // Accepted into the cell may still be truncated by global capacity (original contract).
  for (const auto& e : beam) {
    if (e.col_i == cand.col_i && e.row_i == cand.row_i && e.angle_i == cand.angle_i &&
        e.scale_i == cand.scale_i)
      return true;
  }
  return false;
}

bool TopKInsertDiverse(std::vector<RankedPose>& beam, int capacity, const RankedPose& cand,
                       double diversify_px, int max_per_cell) {
  // G70: merge strictly ranked groups; preserve the sorted G68 path as fallback.
  if (capacity > 128 || max_per_cell > 128 || beam.size() > 128 || beam.capacity() > 256)
    return TopKInsertDiverseSorted(beam, capacity, cand, diversify_px, max_per_cell);
  // Strict ranking has no equivalent comparator keys. Unsorted/equivalent or
  // nonfinite-score inputs retain the baseline path before any mutation.
  if (!std::isfinite(cand.score) || !std::isfinite(diversify_px))
    return TopKInsertDiverseSorted(beam, capacity, cand, diversify_px, max_per_cell);
  for (size_t i = 0; i < beam.size(); ++i) {
    if (!std::isfinite(beam[i].score) || (i && !BetterThan(beam[i - 1], beam[i])))
      return TopKInsertDiverseSorted(beam, capacity, cand, diversify_px, max_per_cell);
  }
  if (capacity <= 0) return false;
  if (diversify_px <= 0.0) return TopKInsert(beam, capacity, cand);
  if (max_per_cell < 1) max_per_cell = 1;

  for (size_t i = 0; i < beam.size(); ++i) {
    const auto& e = beam[i];
    if (e.col_i == cand.col_i && e.row_i == cand.row_i && e.angle_i == cand.angle_i &&
        e.scale_i == cand.scale_i) {
      if (!BetterThan(cand, e)) return false;
      beam.erase(beam.begin() + int(i));
      break;
    }
  }

  const double cell = diversify_px;
  const int bx = int(std::floor(double(cand.col_i) / cell));
  const int by = int(std::floor(double(cand.row_i) / cell));
  struct Scratch { std::vector<RankedPose> cell_poses, others; };
  thread_local Scratch scratch;
  auto& cell_poses = scratch.cell_poses;
  auto& others = scratch.others;
  cell_poses.clear();
  others.clear();
  cell_poses.reserve(size_t(max_per_cell) + 1);
  cell_poses.push_back(cand);
  others.reserve(beam.size());
  for (const auto& e : beam) {
    const int ebx = int(std::floor(double(e.col_i) / cell));
    const int eby = int(std::floor(double(e.row_i) / cell));
    if (ebx == bx && eby == by)
      cell_poses.push_back(e);
    else
      others.push_back(e);
  }
  std::sort(cell_poses.begin(), cell_poses.end(), BetterThan);
  if (int(cell_poses.size()) > max_per_cell) cell_poses.resize(size_t(max_per_cell));
  beam.clear();
  beam.reserve(others.size() + cell_poses.size());
  std::merge(others.begin(), others.end(), cell_poses.begin(), cell_poses.end(),
             std::back_inserter(beam), BetterThan);
  if (int(beam.size()) > capacity) beam.resize(size_t(capacity));
  for (const auto& e : cell_poses) {
    if (e.col_i == cand.col_i && e.row_i == cand.row_i && e.angle_i == cand.angle_i &&
        e.scale_i == cand.scale_i && e.score == cand.score)
      return true;
  }
  // Accepted into the cell may still be truncated by global capacity (original contract).
  for (const auto& e : beam) {
    if (e.col_i == cand.col_i && e.row_i == cand.row_i && e.angle_i == cand.angle_i &&
        e.scale_i == cand.scale_i)
      return true;
  }
  return false;
}

void CompactDiverseBeam(std::vector<RankedPose>& beam, int capacity, double diversify_px) {
  if (capacity <= 0) {
    beam.clear();
    return;
  }
  std::sort(beam.begin(), beam.end(), BetterThan);
  // Dedup exact keys (keep first = best).
  {
    std::vector<RankedPose> uniq;
    for (const auto& c : beam) {
      bool dup = false;
      for (const auto& u : uniq) {
        if (u.col_i == c.col_i && u.row_i == c.row_i && u.angle_i == c.angle_i &&
            u.scale_i == c.scale_i) {
          dup = true;
          break;
        }
      }
      if (!dup) uniq.push_back(c);
    }
    beam.swap(uniq);
  }

  if (diversify_px <= 0.0) {
    if (int(beam.size()) > capacity) beam.resize(size_t(capacity));
    return;
  }
  std::vector<RankedPose> kept;
  for (const auto& c : beam) {
    bool ok = true;
    for (const auto& k : kept) {
      const double d = std::hypot(double(c.col_i - k.col_i), double(c.row_i - k.row_i));
      if (d < diversify_px) {
        ok = false;
        break;
      }
    }
    if (!ok) continue;
    kept.push_back(c);
    if (int(kept.size()) >= capacity) break;
  }
  beam.swap(kept);
}

std::string MakeSearchProfileId(const ModelPyramid& model, const SearchOptions& opt) {
  char buf[512];
  const double gate =
      (opt.scene_min_gradient >= 0.0) ? opt.scene_min_gradient : model.scene_min_gradient;
  std::snprintf(
      buf, sizeof(buf),
      "cfg=%s|nl=%d|sl=%d|el=%d|pol=%d|gate=%.6g|cand=%.6g|fin=%.6g|ex=%d|gr=%d|gs=%d|g=%.6g|"
      "be=%d|amin=%.6g|amax=%.6g|astep=%.6g|smin=%.6g|smax=%.6g|sstep=%.6g|div=%.6g|tstep=%d|"
      "sp=%d|roi=%d,%d,%d,%d|raw=%dx%d",
      model.config_hash.c_str(), model.num_levels, model.start_level, model.end_level,
      int(opt.polarity), gate, opt.candidate_min_score, opt.final_min_score,
      opt.exact_early_reject ? 1 : 0, opt.greediness_enabled ? 1 : 0, int(opt.greediness_style),
      opt.greediness, int(opt.score_backend), opt.angle_min_deg, opt.angle_max_deg,
      opt.angle_step_deg, opt.scale_min, opt.scale_max, opt.scale_step, opt.beam_diversify_l0,
      opt.top_scan_step, opt.subpixel_refine ? 1 : 0, opt.search_roi_l0.x, opt.search_roi_l0.y,
      opt.search_roi_l0.width, opt.search_roi_l0.height, model.raw_width, model.raw_height);
  return std::string(buf);
}

std::vector<MatchInstance> MergeMatchesNms(std::vector<MatchInstance> a,
                                           const std::vector<MatchInstance>& b, double nms_dist,
                                           int max_matches, int* n_suppressed) {
  a.insert(a.end(), b.begin(), b.end());
  std::sort(a.begin(), a.end(), [](const MatchInstance& x, const MatchInstance& y) {
    if (x.score != y.score) return x.score > y.score;
    if (x.pose.row != y.pose.row) return x.pose.row < y.pose.row;
    return x.pose.col < y.pose.col;
  });
  std::vector<MatchInstance> kept;
  int suppressed = 0;
  for (const auto& m : a) {
    bool hit = false;
    for (const auto& k : kept) {
      const double dc = m.pose.col - k.pose.col;
      const double dr = m.pose.row - k.pose.row;
      if (std::sqrt(dc * dc + dr * dr) < nms_dist) {
        hit = true;
        ++suppressed;
        break;
      }
    }
    if (hit) continue;
    kept.push_back(m);
    if (int(kept.size()) >= max_matches) break;
  }
  if (n_suppressed) *n_suppressed = suppressed;
  return kept;
}

static void AddStats(SearchStats& dst, const SearchStats& src) {
  dst.n_top_beam_calls += src.n_top_beam_calls;
  dst.ms_top_beam_worker_sum += src.ms_top_beam_worker_sum;
  dst.n_top_i16_scored += src.n_top_i16_scored;
  dst.n_top_cand_x_batches += src.n_top_cand_x_batches;
  dst.n_scored += src.n_scored;
  dst.n_exact_reject += src.n_exact_reject;
  dst.n_byte_dir_ub_reject += src.n_byte_dir_ub_reject;
  if (src.byte_dir_ub_shuffle_spatial > 0 || src.byte_dir_ub_shuffle_applied) {
    dst.byte_dir_ub_shuffle_applied = src.byte_dir_ub_shuffle_applied;
    dst.byte_dir_ub_shuffle_U = src.byte_dir_ub_shuffle_U;
    dst.byte_dir_ub_shuffle_spatial = src.byte_dir_ub_shuffle_spatial;
  }
  dst.n_feat_visited += src.n_feat_visited;
  dst.n_truncated += src.n_truncated;
  dst.n_nms_suppressed += src.n_nms_suppressed;
  dst.n_cache_hits += src.n_cache_hits;
  dst.n_cache_misses += src.n_cache_misses;
  dst.ms_grad += src.ms_grad;
  dst.ms_top += src.ms_top;
  dst.ms_prop += src.ms_prop;
  dst.ms_verify += src.ms_verify;
}

static int ResolveStart(const ModelPyramid& model, const SceneContext& scene,
                        const SearchOptions& opt) {
  int start = (opt.start_level_override >= 0) ? opt.start_level_override : model.start_level;
  int end = (opt.end_level_override >= 0) ? opt.end_level_override : model.end_level;
  start = std::min(start, int(model.layers.size()) - 1);
  start = std::min(start, int(scene.layers.size()) - 1);
  end = std::max(0, end);
  if (start < end) start = end;
  if (int(scene.layers.size()) <= start) start = int(scene.layers.size()) - 1;

  // Scene-size clamp: model.start_level only looks at template side (min_start_side).
  // On large scenes that can pin a tiny template to L0 and scan millions of anchors.
  // Optionally deepen while the scene layer is still wider than max_start_scene_side
  // and the next model/scene layer exists.
  if (opt.max_start_scene_side > 0 && opt.start_level_override < 0) {
    while (start + 1 < int(model.layers.size()) && start + 1 < int(scene.layers.size()) &&
           model.layers[size_t(start + 1)].available) {
      const auto& S = scene.layers[size_t(start)];
      if (S.gray.empty()) break;
      if (std::min(S.gray.cols, S.gray.rows) <= opt.max_start_scene_side) break;
      ++start;
    }
    if (start < end) start = end;
  }
  return start;
}

static int ResolveEnd(const ModelPyramid& model, const SearchOptions& opt) {
  int end = (opt.end_level_override >= 0) ? opt.end_level_override : model.end_level;
  return std::max(0, end);
}

// Single pyramid pass (ignores start_mode).
static MatchResult FindSinglePass(const ModelPyramid& model, SceneContext& scene,
                                  const SearchOptions& opt, SearchWorkspace* workspace) {
  MatchResult out;
  if (!model.valid || model.layers.empty()) {
    out.status = Status::InvalidInput;
    out.message = "Find: invalid model";
    return out;
  }
  if (scene.status != Status::Ok || scene.layers.empty()) {
    out.status = Status::InvalidInput;
    out.message = "Find: invalid scene";
    return out;
  }

  int start = ResolveStart(model, scene, opt);
  int end = ResolveEnd(model, opt);
  if (start < end) std::swap(start, end);

  const auto angles = BuildAngles(opt);
  const auto scales = BuildScales(opt);
  const double scene_gate = ResolveSceneGate(model, opt);

  PoseScoreOptions ps;
  ps.gradient_reads = opt.gradient_reads;
  ps.polarity = opt.polarity;
  ps.scene_min_gradient = scene_gate;
  ps.exact_early_reject = opt.exact_early_reject;
  ps.reject_gate = opt.candidate_min_score;
  ps.greediness_enabled =
      opt.greediness_enabled && opt.polarity != PolarityMode::IgnoreGlobalPolarity;
  ps.greediness_style = opt.greediness_style;
  ps.greediness = opt.greediness;
  ps.greediness_pyr_num = std::max(1, model.num_levels);

  const bool roi_specified = opt.search_roi_l0.width > 0 && opt.search_roi_l0.height > 0;
  cv::Rect roi_l0 = scene.domain_l0;
  if (roi_specified) {
    cv::Rect r = opt.search_roi_l0 & scene.domain_l0;
    if (r.width <= 0 || r.height <= 0) {
      out.status = Status::Ok;
      out.message = "roi_empty_intersection";
      out.matches.clear();
      return out;
    }
    roi_l0 = r;
  }

  std::vector<RankedPose> beam;
  const bool use_cache = opt.use_pose_cache;
  out.stats.start_level_primary = start;

  {
    const int L = start;
    if (L < 0 || L >= int(model.layers.size()) || !model.layers[size_t(L)].available) {
      out.status = Status::ModelInsufficient;
      out.message = "Find: start level unavailable";
      return out;
    }
    {
      const auto t0 = std::chrono::steady_clock::now();
      if (EnsureLevelGradient(scene, L) != Status::Ok) {
        out.status = Status::InvalidInput;
        out.message = "Find: gradient failed";
        return out;
      }
      out.stats.ms_grad += std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
    }
    const auto t_top0 = std::chrono::steady_clock::now();
    const auto& layer = model.layers[size_t(L)];
    const auto& SL = scene.layers[size_t(L)];
    const cv::Mat* pmag = SL.unit_ready ? &SL.mag : nullptr;
    const cv::Mat* pux = SL.unit_ready ? &SL.ux : nullptr;
    const cv::Mat* puy = SL.unit_ready ? &SL.uy : nullptr;
    cv::Mat interleaved_unit;
    PoseScoreOptions ps_top=ps;
    ps_top.skip_unused_greediness_sum=opt.skip_unused_greediness_sum;
    if(opt.interleaved_top_unit && opt.use_packed_chunk_layout && pmag && pux && puy) {
      const cv::Mat planes[]={*pux,*puy,*pmag};
      cv::merge(planes,3,interleaved_unit);
      ps_top.interleaved_unit=&interleaved_unit;
    }
    double rmax = 1;
    FeatureExtent(layer.search_features, rmax);
    int margin = 1;
    if (opt.search_margin_px < 0) {
      margin = std::max(2, int(std::ceil(rmax * scales.back())) + 1);
    } else if (opt.search_margin_px > 0) {
      margin = opt.search_margin_px;
    }
    const auto& gray = scene.layers[size_t(L)].gray;
    cv::Rect roi = LevelRoi(roi_l0, L, gray.cols, gray.rows);
    const int x0 = std::max(margin, roi.x);
    const int y0 = std::max(margin, roi.y);
    const int x1 = std::min(gray.cols - margin, roi.x + roi.width);
    const int y1 = std::min(gray.rows - margin, roi.y + roi.height);

    const cv::Mat& top_gx = scene.layers[size_t(L)].gx;
    const cv::Mat& top_gy = scene.layers[size_t(L)].gy;
    const bool use_pack = opt.use_packed_top_bank;
    const double div_px =
        (opt.beam_diversify_l0 > 0.0) ? (opt.beam_diversify_l0 / double(1 << L)) : 0.0;
    const int cell_cap = std::max(1, opt.beam_diverse_max_per_cell);
    const int scan_cap = opt.beam_capacity;
    const double scan_div = div_px;

    int step = opt.top_scan_step;
    if (step <= 0) {
      const int side = std::min(gray.cols, gray.rows);
      if (side > 900)
        step = 3;
      else if (side > 512)
        step = 2;
      else
        step = 1;
    }
    step = std::max(1, step);

    transform_bank::Bundle scratch;
    std::shared_ptr<const transform_bank::Bundle> held;
    std::vector<std::vector<PackedFeatureI16>> angle_bank_i16;
    const int n_scales = std::max(1, int(scales.size()));
    bool use_i16 = false;
    const bool use_layout = use_pack && opt.use_packed_chunk_layout && !opt.use_int_offset_bank;
    if(use_pack && !opt.use_int_offset_bank && opt.packed_bank_cache)
      held=opt.packed_bank_cache->Acquire(L,layer.search_features,angles,scales,use_layout);
    else if(use_pack){
      BuildPackedAngleBank(layer.search_features,angles,scales,scratch.bank,&scratch.W);
      if(use_layout)BuildPackedChunkLayouts(scratch.bank,scratch.W,scratch.layouts);
    }
    const auto& angle_bank=held?held->bank:scratch.bank;
    const auto& angle_layouts=held?held->layouts:scratch.layouts;
    const double pack_W=held?held->W:scratch.W;
    if(use_pack && opt.use_int_offset_bank){
      use_i16=QuantizePackedBankI16(angle_bank,angle_bank_i16);
      if(!use_i16)angle_bank_i16.clear();
    }
    // g3–g7: build once per top level; only gates packed float (not I16/CandX).
    // g6: row-batch for any top_scan_step. g7: with greediness, skip UB on small top grids
    // (prep+UB often exceeds greediness-shortened score savings — e.g. xueren/full).
    // g16: optional Release_v2 radius angle interval → coarsen top ang_stride only.
    int ang_stride = std::max(1, opt.top_angle_stride);
    bool angle_densify = opt.top_angle_local_densify;
    if (opt.use_layered_angle_interval) {
      double rmax = 1.0;
      FeatureExtent(layer.search_features, rmax);
      const double iv_raw =
          LayerAngleIntervalDeg(rmax, opt.layered_angle_d_top_px, opt.layered_angle_cap_deg);
      const double base = std::max(1e-6, opt.angle_step_deg);
      const double floor_deg = base * double(std::max(1, opt.top_angle_stride));
      const double scale =
          (opt.layered_angle_scale > 0.0 && std::isfinite(opt.layered_angle_scale))
              ? opt.layered_angle_scale
              : 1.0;
      const double iv = std::max(floor_deg, iv_raw * scale);
      const int derived = std::max(1, int(std::lround(iv / base)));
      out.stats.layered_rmax = rmax;
      out.stats.layered_angle_interval_deg = iv;
      out.stats.layered_ang_stride = derived;
      if (derived > ang_stride) {
        ang_stride = derived;
        angle_densify = true;
      }
    }
    const long long nx =
        (x1 > x0) ? (long long)((x1 - x0 + step - 1) / step) : 0;
    const long long ny =
        (y1 > y0) ? (long long)((y1 - y0 + step - 1) / step) : 0;
    const long long na =
        angles.empty() ? 0
                       : (long long)((int(angles.size()) + ang_stride - 1) / ang_stride);
    const long long est_top_poses = nx * ny * na * long long(n_scales);
    // Tuned on g6 warm set: xueren~3.2e5 skip; 8_e~6e5 keep. Not a per-image name switch.
    constexpr long long kByteUbGreedyMinPoses = 400000;
    const bool ub_grid_ok =
        !opt.greediness_enabled || est_top_poses >= kByteUbGreedyMinPoses;
    const bool ub_small_grid_bypass = opt.use_byte_dir_ub_small_grid_auto &&
                                      !opt.greediness_enabled && nx * ny <= 1200;
    const bool use_byte_ub = opt.use_byte_dir_ub_prefilter && use_pack && !use_i16 &&
                             ps.polarity == PolarityMode::UsePolarity && ub_grid_ok &&
                             !ub_small_grid_bypass;
    cv::Mat top_byte_dir;
    std::vector<ByteDirUbAccel> ub_accels;
    // s4: auto gate (default off). U from identity-orientation search features (s1–s3).
    const long long spatial = nx * ny;
    double shuffle_U = 0.0;
    bool shuffle_auto_ok = false;
    if (use_byte_ub && (opt.use_byte_dir_ub_shuffle || opt.use_byte_dir_ub_shuffle_auto)) {
      std::vector<PackedFeature> id_pack;
      id_pack.reserve(layer.search_features.size());
      double id_W = 0.0;
      for (const auto& f : layer.search_features) {
        PackedFeature p;
        p.x = float(f.x);
        p.y = float(f.y);
        p.dx = float(f.dx);
        p.dy = float(f.dy);
        p.w = float(f.weight);
        id_pack.push_back(p);
        id_W += double(p.w);
      }
      if (!id_pack.empty() && id_W > 0.0) {
        const auto id_accel = BuildByteDirUbAccel(id_pack.data(), int(id_pack.size()));
        shuffle_U = ByteDirUniformDirectionUpper(id_accel, id_W);
      }
      const double u_cut =
          (opt.byte_dir_ub_shuffle_u_cut > 0.0 && std::isfinite(opt.byte_dir_ub_shuffle_u_cut))
              ? opt.byte_dir_ub_shuffle_u_cut
              : 0.50;
      const long long min_spatial = (opt.byte_dir_ub_shuffle_min_spatial > 0)
                                        ? opt.byte_dir_ub_shuffle_min_spatial
                                        : 16384;
      shuffle_auto_ok = (step == 2 && nx >= kByteDirShuffleMinRowCount && spatial >= min_spatial &&
                         shuffle_U <= u_cut);
    }
    const bool use_shuffle =
        use_byte_ub &&
        (opt.use_byte_dir_ub_shuffle || (opt.use_byte_dir_ub_shuffle_auto && shuffle_auto_ok));
    out.stats.byte_dir_ub_shuffle_U = shuffle_U;
    out.stats.byte_dir_ub_shuffle_spatial = spatial;
    out.stats.byte_dir_ub_shuffle_applied = use_shuffle;
    if (use_byte_ub) {
      top_byte_dir = BuildByteDirMap(top_gx, top_gy, ps.scene_min_gradient);
      ub_accels.resize(angle_bank.size());
      for (size_t bi = 0; bi < angle_bank.size(); ++bi) {
        ub_accels[bi] = BuildByteDirUbAccel(angle_bank[bi].data(), int(angle_bank[bi].size()));
        // Only coarse-scan angles use the row kernel. Intermediate angles
        // are scored through the original single-position UB path.
        const size_t angle_i = bi / size_t(n_scales);
        if (use_shuffle && step == 2 && nx >= kByteDirShuffleMinRowCount &&
            angle_i % size_t(ang_stride) == 0)
          PrepareByteDirUbShuffle(ub_accels[bi], pack_W);
      }
    }
    const bool use_cand_x = use_i16 && opt.use_cand_x_simd && step == 1 && pmag && pux && puy &&
                            SimdScoreAvailable();
    // Densify/angle-refine still use per-point Accel via consider(); coarse scan uses row batch.
    const bool use_byte_ub_row = use_byte_ub && step >= 1 && !use_cand_x;

    auto score_top = [&](int x, int y, int ai, int si, SearchStats& st, bool* early,
                         double beam_gate = 0.0, bool skip_byte_ub = false) {
      Pose pose;
      pose.col = double(x);
      pose.row = double(y);
      pose.angle_deg = angles[size_t(ai)];
      pose.scale = scales[size_t(si)];
      if (use_pack) {
        ScoreBreakdown br;
        if (use_i16) {
          ++st.n_scored;
          ++st.n_top_i16_scored;
          const auto& pack = angle_bank_i16[size_t(ai * n_scales + si)];
          br = ScorePosePackedI16Dispatch(opt.score_backend, pack.data(), int(pack.size()), pack_W,
                                          top_gx, top_gy, x, y, ps, early, pmag, pux, puy);
        } else {
          const size_t bank_i = size_t(ai * n_scales + si);
          const auto& pack = angle_bank[bank_i];
          if (!skip_byte_ub && use_byte_ub && !top_byte_dir.empty() && bank_i < ub_accels.size() &&
              ByteDirUpperBoundRejectAccel(ub_accels[bank_i], pack_W, top_byte_dir, double(x),
                                          double(y), opt.candidate_min_score, ps.ub_eps,
                                          PolarityMode::UsePolarity)) {
            ++st.n_byte_dir_ub_reject;
            if (early) *early = false;
            br.complete = false;
            br.score = 0;
            br.support = 0;
            br.W = pack_W;
            br.n_points = int(pack.size());
            return std::make_pair(br, pose);
          }
          ++st.n_scored;
          // Short packs and the scalar backend keep the AoS bank built above.
          // Do not ask the chunk scorer to allocate a fresh copy per candidate.
          const bool chunk_hot =
              use_layout && PackedChunkSimdEligible(opt.score_backend, angle_layouts[bank_i]);
          if (chunk_hot) {
            auto local_ps = ps_top;
            local_ps.beam_exact_gate = beam_gate;
            br = ScorePosePackedChunkDispatch(opt.score_backend, angle_layouts[bank_i], top_gx, top_gy,
                                              double(x), double(y), local_ps, early, pmag, pux, puy);
          } else {
            br = ScorePosePackedDispatch(opt.score_backend, pack.data(), int(pack.size()), pack_W,
                                         top_gx, top_gy, double(x), double(y), ps, early, pmag, pux,
                                         puy);
          }
        }
        if (early && *early) ++st.n_exact_reject;
        st.n_feat_visited += br.n_visited;
        return std::make_pair(br, pose);
      }
      auto br = ScoreCandCached(layer, scene, L, pose, x, y, ai, si, ps, opt.score_backend,
                                /*use_cache=*/false, /*ws=*/nullptr, st, early);
      return std::make_pair(br, pose);
    };

    // Process configuration: set before matching, never toggle during concurrent requests.
    // FR22: accepted current full/nog default; explicit 0 (or any non-1 value) rolls back.
    // The unified core stays opt-in; frozen copies are unchanged.
#ifdef SHM2D_LIBRARY_BUILD
    constexpr bool skip_source_floor = true;
#else
    const char* floor_env = std::getenv("SHF_BEAM_FLOOR_SKIP");
    const bool skip_source_floor = !floor_env || std::strcmp(floor_env, "1") == 0;
#endif
    detail::SourceBeamFloor source_floor(beam, scan_cap, scan_div, cell_cap);
    auto insert_top = [&](std::vector<RankedPose>& dest, const RankedPose& rp, SearchStats& st) {
      if (skip_source_floor && opt.top_candidate_source && &dest == &beam &&
          source_floor.Skip(dest, rp)) return;
      if (!opt.profile_top_beam) {
        TopKInsertDiverse(dest, scan_cap, rp, scan_div, cell_cap);
        return;
      }
      const auto t0 = std::chrono::steady_clock::now();
      TopKInsertDiverse(dest, scan_cap, rp, scan_div, cell_cap);
      st.ms_top_beam_worker_sum += std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0).count();
      ++st.n_top_beam_calls;
    };
    auto consider = [&](int x, int y, int ai, int si, SearchStats& st,
                        std::vector<RankedPose>& dest, TopExactWorkRecord* work = nullptr,
                        bool skip_byte_ub = false) {
      if (x < x0 || y < y0 || x >= x1 || y >= y1) return;
      bool early = false;
      const double beam_gate = opt.dynamic_top_exact && !opt.top_candidate_source &&
          int(dest.size()) >= scan_cap && scan_cap > 0 ? dest.back().score : 0.0;
      auto scored = score_top(x, y, ai, si, st, &early, beam_gate, skip_byte_ub);
      const auto& br = scored.first;
      if (work) {
        ++work->calls;
        work->visited += br.n_visited;
        work->rejected += early;
        work->complete += br.complete;
        const bool full = scan_cap > 0 && int(dest.size()) >= scan_cap;
        const double floor = full ? dest.back().score : 0.0;
        const bool eligible = use_layout && !use_i16 &&
            PackedChunkSimdEligible(opt.score_backend, angle_layouts[size_t(ai * n_scales + si)]);
        work->eligible += eligible;
        work->full_calls += full;
        work->above_base += full && floor > ps.reject_gate;
        work->gate_sum += floor;
        work->last_gate = floor;
        const int bin = !full ? 0 : floor < .5 ? 1 : floor < .6 ? 2 : floor < .7 ? 3 :
                        floor < .8 ? 4 : floor < .9 ? 5 : 6;
        ++work->gate_bins[bin];
        // Counterfactual at the SAME pose and cutoff, without affecting the beam.
        // Only diagnostics incur this extra score (one in 1024 local calls).
        if (opt.dynamic_top_exact && work->calls % 1024 == 0) {
          SearchStats scratch;
          bool old_early = false;
          const auto old = score_top(x, y, ai, si, scratch, &old_early, 0.0).first;
          ++work->samples;
          work->sample_old_visited += old.n_visited;
          work->sample_new_visited += br.n_visited;
          work->sample_extra_reject += old.complete && !br.complete;
          work->sample_bad += br.complete && (!old.complete || br.score != old.score ||
                                                            br.support != old.support);
          work->sample_bad += old.complete && !br.complete &&
                             old.score >= ps.reject_gate && old.score >= floor;
        }
      }
      if (!br.complete || br.score < opt.candidate_min_score) return;
      RankedPose rp;
      rp.pose = scored.second;
      rp.score = br.score;
      rp.support = br.support;
      rp.angle_i = ai;
      rp.scale_i = si;
      rp.col_i = x;
      rp.row_i = y;
      insert_top(dest, rp, st);
      if (work && !work->first_full_after && scan_cap > 0 && int(dest.size()) >= scan_cap)
        work->first_full_after = work->calls;
    };

    auto consider_cand_x8 = [&](int x, int y, int ai, int si, SearchStats& st,
                                std::vector<RankedPose>& dest) {
      if (x < x0 || y < y0 || y >= y1) return;
      const int n_ok = std::min(8, x1 - x);
      if (n_ok <= 0) return;
      const auto& pack = angle_bank_i16[size_t(ai * n_scales + si)];
      float scores[8], supports[8];
      ++st.n_top_cand_x_batches;
      ScorePackedI16CandX8(pack.data(), int(pack.size()), pack_W, *pmag, *pux, *puy, x, y,
                           ps.scene_min_gradient, ps.polarity, scores, supports);
      st.n_scored += n_ok;
      for (int k = 0; k < n_ok; ++k) {
        if (scores[k] < opt.candidate_min_score) continue;
        RankedPose rp;
        rp.pose.col = double(x + k);
        rp.pose.row = double(y);
        rp.pose.angle_deg = angles[size_t(ai)];
        rp.pose.scale = scales[size_t(si)];
        rp.score = double(scores[k]);
        rp.support = double(supports[k]);
        rp.angle_i = ai;
        rp.scale_i = si;
        rp.col_i = x + k;
        rp.row_i = y;
        insert_top(dest, rp, st);
      }
    };

    if (opt.top_candidate_source) {
      std::vector<RankedPose> seeds;
      if (!use_pack || !opt.top_candidate_source->Generate(layer, SL, angles, scales, angle_bank,
                ang_stride, step, scan_cap, scan_div, cell_cap, seeds)) {
        out.status = Status::InvalidInput;
        out.message = "research top candidate source unsupported";
        return out;
      }
#ifdef _OPENMP
      struct SeedResult { ScoreBreakdown br; Pose pose; bool valid=false; };
      const bool parallel_ok=opt.parallel_source_seed_scores && !opt.top_seed_joint_refine && use_pack &&
          !use_i16 && !opt.gradient_reads && !ps.gradient_access && !ps_top.gradient_access &&
          seeds.size()>1 && seeds.size()<=size_t(8*1024*1024)/sizeof(SeedResult) && !omp_in_parallel();
      if(parallel_ok){
        const int workers=std::min(4,int(seeds.size()));
        std::vector<SeedResult> results(seeds.size());
        SearchStats worker_stats[4];
#pragma omp parallel num_threads(workers)
        {
          auto& st=worker_stats[omp_get_thread_num()];
#pragma omp for schedule(static)
          for(int i=0;i<int(seeds.size());++i){
            const auto&rp=seeds[size_t(i)];
            if(rp.angle_i<0||rp.angle_i>=int(angles.size())||rp.scale_i<0||rp.scale_i>=int(scales.size())||rp.col_i<x0||rp.row_i<y0||rp.col_i>=x1||rp.row_i>=y1)continue;
            bool early=false;auto scored=score_top(rp.col_i,rp.row_i,rp.angle_i,rp.scale_i,st,&early);
            auto&dst=results[size_t(i)];dst.br=scored.first;dst.pose=scored.second;dst.valid=true;
          }
        }
        for(int w=0;w<workers;++w)AddStats(out.stats,worker_stats[w]);
        for(size_t i=0;i<seeds.size();++i){
          const auto&z=results[i];if(!z.valid||!z.br.complete||z.br.score<opt.candidate_min_score)continue;
          const auto&src=seeds[i];RankedPose rp;rp.pose=z.pose;rp.score=z.br.score;rp.support=z.br.support;
          rp.angle_i=src.angle_i;rp.scale_i=src.scale_i;rp.col_i=src.col_i;rp.row_i=src.row_i;
          insert_top(beam,rp,out.stats);
        }
      }else
#endif
      {
      for (const auto& rp : seeds) {
        if (rp.angle_i < 0 || rp.angle_i >= int(angles.size()) || rp.scale_i < 0 ||
            rp.scale_i >= int(scales.size())) continue;
        if (!opt.top_seed_joint_refine) {
          consider(rp.col_i, rp.row_i, rp.angle_i, rp.scale_i, out.stats, beam);
          continue;
        }
        RankedPose best;
        bool found = false;
        for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx)
          for (int da = -1; da <= 1; ++da) {
            const int x = rp.col_i + dx, y = rp.row_i + dy, ai = rp.angle_i + da;
            if (x < x0 || x >= x1 || y < y0 || y >= y1 || ai < 0 || ai >= int(angles.size())) continue;
            bool early = false;
            auto scored = score_top(x, y, ai, rp.scale_i, out.stats, &early);
            if (!scored.first.complete || scored.first.score < opt.candidate_min_score) continue;
            RankedPose candidate;
            candidate.pose = scored.second;
            candidate.score = scored.first.score;
            candidate.support = scored.first.support;
            candidate.angle_i = ai; candidate.scale_i = rp.scale_i;
            candidate.col_i = x; candidate.row_i = y;
            if (!found || BetterThan(candidate, best)) { best = candidate; found = true; }
          }
        if (found) insert_top(beam, best, out.stats);
      }
      }
    } else {
    auto scan_dense_row = [&](int y, SearchStats& st, std::vector<RankedPose>& dest,
                              TopExactWorkRecord* work) {
      if (use_cand_x) {
        for (int ai = 0; ai < int(angles.size()); ai += ang_stride) {
          for (int si = 0; si < int(scales.size()); ++si) {
            for (int x = x0; x < x1; x += 8) consider_cand_x8(x, y, ai, si, st, dest);
          }
        }
        return;
      }
      if (use_byte_ub_row) {
        const int x_step = std::max(1, step);
        int count = 0;
        for (int x = x0; x < x1; x += x_step) ++count;
        // g8b: reuse reject mask across angle×scale (and across rows via TLS growth).
        thread_local std::vector<std::uint8_t> tls_rej;
        if (int(tls_rej.size()) < count) tls_rej.resize(size_t(std::max(0, count)));
        std::uint8_t* rej = tls_rej.data();
        for (int ai = 0; ai < int(angles.size()); ai += ang_stride) {
          for (int si = 0; si < int(scales.size()); ++si) {
            const size_t bank_i = size_t(ai * n_scales + si);
            if (bank_i >= ub_accels.size() || top_byte_dir.empty()) {
              for (int x = x0; x < x1; x += x_step)
                consider(x, y, ai, si, st, dest, work, /*skip_byte_ub=*/false);
              continue;
            }
            ByteDirUpperBoundRejectRowAccel(ub_accels[bank_i], pack_W, top_byte_dir, y, x0, count,
                                           x_step, opt.candidate_min_score, ps.ub_eps,
                                           PolarityMode::UsePolarity, rej);
            for (int i = 0; i < count; ++i) {
              if (rej[i]) {
                ++st.n_byte_dir_ub_reject;
                continue;
              }
              consider(x0 + i * x_step, y, ai, si, st, dest, work, /*skip_byte_ub=*/true);
            }
          }
        }
        return;
      }
      for (int x = x0; x < x1; x += step) {
        for (int ai = 0; ai < int(angles.size()); ai += ang_stride) {
          for (int si = 0; si < int(scales.size()); ++si) {
            consider(x, y, ai, si, st, dest, work, /*skip_byte_ub=*/false);
          }
        }
      }
    };

#ifdef _OPENMP
#pragma omp parallel
    {
      std::vector<RankedPose> local_beam;
      SearchStats local_stats;
      TopExactWorkRecord local_work;
      local_work.level = L;
      local_work.worker = omp_get_thread_num();
#pragma omp for schedule(dynamic, 4)
      for (int y = y0; y < y1; y += step) {
        scan_dense_row(y, local_stats, local_beam, opt.top_exact_work ? &local_work : nullptr);
      }
#pragma omp critical(shf_top_merge)
      {
        if (opt.top_exact_work) opt.top_exact_work->Record(local_work);
        AddStats(out.stats, local_stats);
        for (const auto& rp : local_beam)
          insert_top(beam, rp, out.stats);
      }
    }
#else
    TopExactWorkRecord local_work;
    local_work.level = L;
    for (int y = y0; y < y1; y += step) {
      scan_dense_row(y, out.stats, beam, opt.top_exact_work ? &local_work : nullptr);
    }
    if (opt.top_exact_work) opt.top_exact_work->Record(local_work);
#endif

    }

    // Diagnostic snapshot before either local densification; never used for decisions.
    TraceBeam(opt, "top_after_dense", L, beam);
    // Local 1px densify around coarse seeds (recovers peaks between stride samples).
    if (opt.top_candidate_source) TraceBeam(opt, "research_seed_scored", L, beam);
    const bool joint_source = opt.top_candidate_source && opt.top_seed_joint_refine;
    TopExactWorkRecord refine_work;
    refine_work.level = L;
    refine_work.phase = 1;
    if (!joint_source && opt.top_scan_local_densify && step > 1 && !beam.empty()) {
      std::vector<RankedPose> seeds = beam;
      for (const auto& s : seeds) {
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            consider(s.col_i + dx, s.row_i + dy, s.angle_i, s.scale_i, out.stats, beam,
                     opt.top_exact_work ? &refine_work : nullptr);
          }
        }
      }
    }
    if (opt.top_exact_work) opt.top_exact_work->Record(refine_work);
    refine_work = TopExactWorkRecord{};
    refine_work.level = L;
    refine_work.phase = 2;
    TraceBeam(opt, "top_after_xy", L, beam);
    if (opt.top_candidate_source) TraceBeam(opt, "research_xy_densified", L, beam);
    // Fine-angle densify around top seeds (stride>1, or g16 when radius coarsened stride).
    if (!joint_source && angle_densify && ang_stride > 1 && !beam.empty()) {
      std::vector<RankedPose> seeds = beam;
      for (const auto& s : seeds) {
        for (int dai = -ang_stride + 1; dai <= ang_stride - 1; ++dai) {
          if (dai == 0) continue;
          const int ai = s.angle_i + dai;
          if (ai < 0 || ai >= int(angles.size())) continue;
          consider(s.col_i, s.row_i, ai, s.scale_i, out.stats, beam,
                   opt.top_exact_work ? &refine_work : nullptr);
        }
      }
    }
    if (opt.top_exact_work) opt.top_exact_work->Record(refine_work);
    TraceBeam(opt, "top_pre_compact", L, beam);
    CompactDiverseBeam(beam, opt.beam_capacity, div_px);
    TraceBeam(opt, "top_post_compact", L, beam);
    out.stats.ms_top += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_top0)
                            .count();
    (void)use_cache;
  }

  // Pyramid refine: keep exact UB reject; greediness only on top dense scan.
  ps.greediness_enabled = false;
  if (opt.gradient_reads) opt.gradient_reads->Stage("propagation");

  for (int L = start - 1; L >= end; --L) {
    if (L >= int(model.layers.size()) || !model.layers[size_t(L)].available) continue;
    {
      const auto t0 = std::chrono::steady_clock::now();
      if (PrepareScoringGradient(scene, L, opt.unit_all_levels) != Status::Ok) continue;
      out.stats.ms_grad += std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
    }
    const auto t_prop0 = std::chrono::steady_clock::now();
    const auto& layer = model.layers[size_t(L)];
    ps.reject_gate = opt.candidate_min_score;

    std::vector<RankedPose> next;
    const double div_px =
        (opt.beam_diversify_l0 > 0.0) ? (opt.beam_diversify_l0 / double(1 << L)) : 0.0;
    const int cell_cap = std::max(1, opt.beam_diverse_max_per_cell);
    for (const auto& parent : beam) {
      Pose seed = parent.pose;
      seed.col *= 2.0;
      seed.row *= 2.0;

      std::vector<RankedPose> kids;
      const int win = std::max(0, opt.prop_xy_half_win);
      const int awin = std::max(0, opt.prop_ang_half_win);
      for (int dy = -win; dy <= win; ++dy) {
        for (int dx = -win; dx <= win; ++dx) {
          for (int dai = -awin; dai <= awin; ++dai) {
            const int ai = parent.angle_i + dai;
            if (ai < 0 || ai >= int(angles.size())) continue;
            for (int dsi = (scales.size() == 1 ? 0 : -1); dsi <= (scales.size() == 1 ? 0 : 1);
                 ++dsi) {
              const int si = parent.scale_i + dsi;
              if (si < 0 || si >= int(scales.size())) continue;
              Pose pose = seed;
              pose.col = std::round(seed.col) + dx;
              pose.row = std::round(seed.row) + dy;
              pose.angle_deg = angles[size_t(ai)];
              pose.scale = scales[size_t(si)];
              const auto& g = scene.layers[size_t(L)].gray;
              if (pose.col < 1 || pose.row < 1 || pose.col >= g.cols - 1 ||
                  pose.row >= g.rows - 1)
                continue;
              cv::Rect roi_L = LevelRoi(roi_l0, L, g.cols, g.rows);
              if (pose.col < roi_L.x || pose.row < roi_L.y ||
                  pose.col >= roi_L.x + roi_L.width || pose.row >= roi_L.y + roi_L.height)
                continue;
              const int coli = int(std::lround(pose.col));
              const int rowi = int(std::lround(pose.row));
              bool early = false;
              auto br = ScoreCandCached(layer, scene, L, pose, coli, rowi, ai, si, ps,
                                        opt.score_backend, use_cache, workspace, out.stats,
                                        &early);
              if (!br.complete || br.score < opt.candidate_min_score) continue;
              RankedPose rp;
              rp.pose = pose;
              rp.score = br.score;
              rp.support = br.support;
              rp.angle_i = ai;
              rp.scale_i = si;
              rp.col_i = coli;
              rp.row_i = rowi;
              TopKInsert(kids, std::max(1, opt.children_per_parent), rp);
            }
          }
        }
      }
      for (const auto& k : kids) TopKInsertDiverse(next, opt.beam_capacity, k, div_px, cell_cap);
    }
    TraceBeam(opt, "prop_pre_compact", L, next);
    CompactDiverseBeam(next, opt.beam_capacity, div_px);
    TraceBeam(opt, "prop_post_compact", L, next);
    beam.swap(next);
    out.stats.ms_prop += std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t_prop0)
                             .count();
  }

  {
    const int L = end;
    {
      const auto t0 = std::chrono::steady_clock::now();
      if (PrepareScoringGradient(scene, L, opt.unit_all_levels) != Status::Ok) {
        out.status = Status::InvalidInput;
        out.message = "Find: final gradient failed";
        return out;
      }
      out.stats.ms_grad += std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
    }
    const auto t_ver0 = std::chrono::steady_clock::now();
    const auto& layer = model.layers[size_t(L)];
    const auto& feats =
        layer.verify_features.empty() ? layer.search_features : layer.verify_features;
    PoseScoreOptions ps_final = ps;
    ps_final.gradient_access = scene.layers[size_t(L)].tiles ? &scene : nullptr;
    if (opt.gradient_reads) opt.gradient_reads->Stage("verify");
    ps_final.exact_early_reject = false;
    ps_final.greediness_enabled = false;
    ps_final.reject_gate = 0.0;

    TraceBeam(opt, "pre_final_verify", L, beam);
    std::vector<MatchInstance> finals;
    for (auto& c : beam) {
      ++out.stats.n_scored;
      auto br = ScorePoseDispatch(opt.score_backend, feats, scene.layers[size_t(L)].gx,
                                  scene.layers[size_t(L)].gy, c.pose, ps_final, nullptr);
      if (!br.complete || br.score < opt.final_min_score) continue;
      MatchInstance m;
      m.pose = ToL0Pose(c.pose, L);
      m.score = br.score;
      m.support = br.support;
      m.level = L;
      m.complete = true;
      // Anchor must remain inside requested L0 ROI when specified.
      if (roi_specified) {
        if (m.pose.col < roi_l0.x || m.pose.row < roi_l0.y ||
            m.pose.col >= roi_l0.x + roi_l0.width || m.pose.row >= roi_l0.y + roi_l0.height)
          continue;
      }
      finals.push_back(m);
    }

    std::sort(finals.begin(), finals.end(), [](const MatchInstance& a, const MatchInstance& b) {
      if (a.score != b.score) return a.score > b.score;
      if (a.pose.row != b.pose.row) return a.pose.row < b.pose.row;
      return a.pose.col < b.pose.col;
    });

    std::vector<MatchInstance> kept;
    for (const auto& m : finals) {
      bool suppressed = false;
      for (const auto& k : kept) {
        const double dc = m.pose.col - k.pose.col;
        const double dr = m.pose.row - k.pose.row;
        if (std::sqrt(dc * dc + dr * dr) < opt.nms_dist_l0) {
          suppressed = true;
          ++out.stats.n_nms_suppressed;
          break;
        }
      }
      if (suppressed) continue;
      kept.push_back(m);
      if (int(kept.size()) >= opt.max_matches) break;
    }

    // Subpixel: refine then re-apply final gate, ROI, NMS, max_matches (F5).
    if (opt.subpixel_refine && end == 0 && !model.layers.empty() && model.layers[0].available &&
        EnsureLevelGradient(scene, 0, opt.unit_all_levels) == Status::Ok) {
      const auto& L0 = model.layers[0];
      const auto& feats0 =
          L0.verify_features.empty() ? L0.search_features : L0.verify_features;
      PoseScoreOptions ps_sp = ps_final;
      const double ang_step = std::max(1e-6, opt.angle_step_deg);
      std::vector<MatchInstance> refined;
      refined.reserve(kept.size());
      for (const auto& m0 : kept) {
        MatchInstance m = m0;
        ScoreBreakdown br;
        const bool accepted =
            RefinePoseSubpixel(feats0, scene.layers[0].gx, scene.layers[0].gy, m.pose, ang_step,
                               ps_sp, &br, opt.angle_min_deg, opt.angle_max_deg) &&
            br.complete;
        ++out.stats.n_scored;
        if (accepted) {
          m.score = br.score;
          m.support = br.support;
        } else {
          m = m0;  // keep integer survivor
        }
        // Refine accepted but below final gate → restore integer survivor (expert R2).
        if (m.score < opt.final_min_score) {
          if (m0.score >= opt.final_min_score) refined.push_back(m0);
          continue;
        }
        const cv::Rect domain = roi_specified ? roi_l0 : scene.domain_l0;
        if (m.pose.col < domain.x || m.pose.row < domain.y ||
            m.pose.col >= domain.x + domain.width || m.pose.row >= domain.y + domain.height) {
          if (m0.score >= opt.final_min_score && m0.pose.col >= domain.x &&
              m0.pose.row >= domain.y && m0.pose.col < domain.x + domain.width &&
              m0.pose.row < domain.y + domain.height) {
            refined.push_back(m0);
          }
          continue;
        }
        refined.push_back(m);
      }
      std::sort(refined.begin(), refined.end(),
                [](const MatchInstance& a, const MatchInstance& b) {
                  if (a.score != b.score) return a.score > b.score;
                  if (a.pose.row != b.pose.row) return a.pose.row < b.pose.row;
                  return a.pose.col < b.pose.col;
                });
      kept.clear();
      for (const auto& m : refined) {
        bool suppressed = false;
        for (const auto& k : kept) {
          const double dc = m.pose.col - k.pose.col;
          const double dr = m.pose.row - k.pose.row;
          if (std::sqrt(dc * dc + dr * dr) < opt.nms_dist_l0) {
            suppressed = true;
            ++out.stats.n_nms_suppressed;
            break;
          }
        }
        if (suppressed) continue;
        kept.push_back(m);
        if (int(kept.size()) >= opt.max_matches) break;
      }
    }
    out.matches = std::move(kept);
    out.stats.ms_verify += std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t_ver0)
                               .count();
  }

  out.status = Status::Ok;
  out.message = "ok";
  out.stats.n_start_passes = 1;
  return out;
}

MatchResult Find(const ModelPyramid& model, SceneContext& scene, const SearchOptions& opt,
                 SearchWorkspace* ws) {
  raw_feature_layout::Frame raw_frame(model, opt.reuse_raw_feature_layout);
  MatchResult out;
  if (!std::isfinite(opt.angle_min_deg) || !std::isfinite(opt.angle_max_deg) ||
      !std::isfinite(opt.angle_step_deg) || opt.angle_step_deg <= 0 ||
      !std::isfinite(opt.scale_min) || !std::isfinite(opt.scale_max) ||
      !std::isfinite(opt.scale_step) || opt.scale_step <= 0 ||
      opt.scale_min <= 0 || opt.scale_max <= 0 ||
      opt.angle_min_deg + std::max(1e-6, opt.angle_step_deg) == opt.angle_min_deg ||
      opt.angle_max_deg + std::max(1e-6, opt.angle_step_deg) == opt.angle_max_deg ||
      opt.scale_min + std::max(1e-6, opt.scale_step) == opt.scale_min ||
      opt.scale_max + std::max(1e-6, opt.scale_step) == opt.scale_max) {
    out.status = Status::InvalidInput;
    out.message = "Find: invalid angle/scale range or step";
    return out;
  }
  if (!model.valid || model.layers.empty()) {
    out.status = Status::InvalidInput;
    out.message = "Find: invalid model";
    return out;
  }
  if (scene.status != Status::Ok || scene.layers.empty()) {
    out.status = Status::InvalidInput;
    out.message = "Find: invalid scene";
    return out;
  }

  SearchWorkspace local_ws;
  SearchWorkspace* workspace = ws ? ws : &local_ws;
  workspace->max_entries = opt.max_pose_cache_entries;
  const std::string profile = MakeSearchProfileId(model, opt);
  workspace->Reset(scene.frame_id, profile);

  const int start0 = ResolveStart(model, scene, opt);
  const int end0 = ResolveEnd(model, opt);

  auto run_at = [&](int start_level) {
    SearchOptions o = opt;
    o.start_mode = StartMode::SingleStart;
    o.start_level_override = start_level;
    return FindSinglePass(model, scene, o, workspace);
  };

  if (opt.start_mode == StartMode::SingleStart) {
    out = run_at(start0);
    out.stats.start_level_primary = start0;
    out.stats.start_level_secondary = -1;
    out.stats.n_start_passes = 1;
    out.stats.n_empty_retries = 0;
    return out;
  }

  if (opt.start_mode == StartMode::DualStartUnion) {
    out = run_at(start0);
    out.stats.start_level_primary = start0;
    out.stats.n_start_passes = 1;
    out.stats.n_empty_retries = 0;
    const int start1 = start0 - 1;
    if (start1 >= end0 && start1 >= 0) {
      auto second = run_at(start1);
      AddStats(out.stats, second.stats);
      out.stats.n_start_passes = 2;
      out.stats.start_level_secondary = start1;
      int extra_nms = 0;
      out.matches =
          MergeMatchesNms(std::move(out.matches), second.matches, opt.nms_dist_l0,
                          opt.max_matches, &extra_nms);
      out.stats.n_nms_suppressed += extra_nms;
      if (second.status != Status::Ok && out.status == Status::Ok) {
        // keep primary ok if it succeeded
      } else if (out.status != Status::Ok && second.status == Status::Ok) {
        out.status = second.status;
        out.message = second.message;
      }
    }
    if (out.status == Status::Ok) out.message = "ok";
    return out;
  }

  // RetryIfEmpty: step shallower up to retry_shallow_max times until non-empty.
  out = run_at(start0);
  out.stats.start_level_primary = start0;
  out.stats.n_start_passes = 1;
  out.stats.n_empty_retries = 0;
  if (!out.matches.empty() || out.status != Status::Ok) {
    return out;
  }
  const int max_retry = std::max(0, opt.retry_shallow_max);
  int cur = start0;
  for (int r = 0; r < max_retry; ++r) {
    const int next = cur - 1;
    if (next < end0 || next < 0) {
      out.message = "ok_empty_no_retry_level";
      return out;
    }
    auto second = run_at(next);
    AddStats(out.stats, second.stats);
    ++out.stats.n_start_passes;
    ++out.stats.n_empty_retries;
    out.stats.start_level_secondary = next;
    out.matches = std::move(second.matches);
    out.status = second.status;
    out.message = second.message;
    if (out.status != Status::Ok) return out;
    cur = next;
    if (!out.matches.empty()) {
      out.message = "ok_after_retry";
      return out;
    }
  }
  out.message = "ok_empty_after_retry";
  return out;
}

}  // namespace SHF
