#include "shf/model.hpp"

#include "shf/contour_graph.hpp"
#include "shf/geometry.hpp"
#include "shf/gray.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <opencv2/imgproc.hpp>

namespace SHF {
namespace {

std::string Fingerprint(const ModelBuildOptions& o) {
  char buf[360];
  const int vbud = (o.verify_point_budget > 0) ? o.verify_point_budget : o.point_budget;
  std::snprintf(buf, sizeof(buf),
                "ml%d_mf%d_pb%d_vb%d_sd%d_el%.1f_eh%.1f_tg%.1f_sg%.1f_cl%.1f_cf%d_bal%d_pad%d_g%d_"
                "mss%d",
                o.max_levels, o.min_features, o.point_budget, vbud, o.sparse_dist, o.edge_low,
                o.edge_high, o.template_min_gradient, o.scene_min_gradient,
                o.min_component_length_l0, o.use_contour_filter ? 1 : 0,
                o.balanced_component_sample ? 1 : 0, o.pad, o.gaussian_blur ? 1 : 0,
                o.min_start_side);
  return std::string(buf);
}

cv::Mat BuildGrayPadded(const cv::Mat& src, const ModelBuildOptions& opt, Status& st,
                        int& raw_w, int& raw_h) {
  cv::Mat gray;
  st = ToGray8(src, gray);
  if (st != Status::Ok) return {};
  raw_w = gray.cols;
  raw_h = gray.rows;
  if (opt.pad > 0) {
    cv::Mat padded;
    cv::copyMakeBorder(gray, padded, opt.pad, opt.pad, opt.pad, opt.pad, cv::BORDER_REPLICATE);
    return padded;
  }
  return gray;
}

cv::Rect ResolveRoi(const cv::Mat& gray, const ModelBuildOptions& opt) {
  if (opt.roi.width > 0 && opt.roi.height > 0) {
    cv::Rect r = opt.roi;
    r.x = std::max(0, r.x);
    r.y = std::max(0, r.y);
    r.width = std::min(r.width, gray.cols - r.x);
    r.height = std::min(r.height, gray.rows - r.y);
    return r;
  }
  return cv::Rect(0, 0, gray.cols, gray.rows);
}

void PyrDownCeilHalf(const cv::Mat& src, cv::Mat& dst) {
  const int nw = CeilHalf(src.cols);
  const int nh = CeilHalf(src.rows);
  if (nw < 1 || nh < 1) {
    dst.release();
    return;
  }
  cv::pyrDown(src, dst, cv::Size(nw, nh));
}

struct RawEdgePt {
  int x = 0;
  int y = 0;
  double dx = 0;
  double dy = 0;
  int contour_id = -1;
};

bool GradAt(const cv::Mat& gx, const cv::Mat& gy, int x, int y, double min_g, RawEdgePt& out) {
  if (x < 1 || y < 1 || x >= gx.cols - 1 || y >= gx.rows - 1) return false;
  const float sx = gx.at<float>(y, x);
  const float sy = gy.at<float>(y, x);
  const double mag = std::sqrt(double(sx) * sx + double(sy) * sy);
  if (mag < min_g || mag <= 0) return false;
  out.x = x;
  out.y = y;
  out.dx = double(sx) / mag;
  out.dy = double(sy) / mag;
  return true;
}

std::vector<RawEdgePt> SampleComponentEvenly(const ContourComponent& c, int quota,
                                             const cv::Mat& gx, const cv::Mat& gy,
                                             double min_g) {
  std::vector<RawEdgePt> out;
  if (quota <= 0 || c.pixels.empty()) return out;
  const int n = int(c.pixels.size());
  for (int k = 0; k < quota; ++k) {
    const int idx = (quota == 1) ? n / 2 : int((double(k) + 0.5) * n / double(quota));
    const int i = std::min(n - 1, std::max(0, idx));
    RawEdgePt rp;
    if (!GradAt(gx, gy, c.pixels[size_t(i)].x, c.pixels[size_t(i)].y, min_g, rp)) continue;
    rp.contour_id = c.id;
    bool dup = false;
    for (const auto& p : out) {
      if (p.x == rp.x && p.y == rp.y) {
        dup = true;
        break;
      }
    }
    if (!dup) out.push_back(rp);
  }
  return out;
}

struct ExtractStats {
  int edge_pixels = 0;
  int components_total = 0;
  int components_kept = 0;
  int components_removed = 0;
  double kept_arc_length = 0;
};

std::vector<RawEdgePt> ExtractLayerPoints(const cv::Mat& gray, const ModelBuildOptions& opt,
                                          int level, int point_budget, ExtractStats* stats) {
  cv::Mat work = gray;
  cv::Mat blurred;
  if (opt.gaussian_blur) {
    cv::GaussianBlur(gray, blurred, cv::Size(5, 5), 1.5);
    work = blurred;
  }
  cv::Mat edges;
  cv::Canny(work, edges, opt.edge_low, opt.edge_high, 3, true);

  cv::Mat gx, gy;
  cv::Sobel(gray, gx, CV_32F, 1, 0, 3);
  cv::Sobel(gray, gy, CV_32F, 0, 1, 3);

  ExtractStats local;
  std::vector<RawEdgePt> pts;
  const int budget = std::max(1, point_budget);

  if (opt.use_contour_filter) {
    ContourGraphResult graph = BuildContourGraph(edges);
    local.edge_pixels = graph.edge_pixel_count;
    local.components_total = int(graph.components.size());
    const double min_len =
        (level <= 0) ? opt.min_component_length_l0
                     : opt.min_component_length_l0 / double(1 << level);
    FilterByArcLength(graph, min_len);
    local.components_kept = graph.n_kept;
    local.components_removed = graph.n_removed;
    local.kept_arc_length = graph.total_kept_length;

    if (opt.balanced_component_sample) {
      auto quotas = AllocateBudgetByLength(graph, budget);
      for (const auto& c : graph.components) {
        if (!c.kept) continue;
        auto samp =
            SampleComponentEvenly(c, quotas[size_t(c.id)], gx, gy, opt.template_min_gradient);
        pts.insert(pts.end(), samp.begin(), samp.end());
      }
    } else {
      const int dist = std::max(1, opt.sparse_dist);
      for (const auto& c : graph.components) {
        if (!c.kept) continue;
        for (const auto& p : c.pixels) {
          RawEdgePt rp;
          if (!GradAt(gx, gy, p.x, p.y, opt.template_min_gradient, rp)) continue;
          rp.contour_id = c.id;
          bool add = true;
          for (const auto& q : pts) {
            if (std::abs(q.x - rp.x) < dist && std::abs(q.y - rp.y) < dist) {
              add = false;
              break;
            }
          }
          if (add) pts.push_back(rp);
        }
      }
      if (int(pts.size()) > budget) pts.resize(size_t(budget));
    }
  } else {
    const int dist = std::max(1, opt.sparse_dist);
    for (int y = 1; y < edges.rows - 1; ++y) {
      const uchar* er = edges.ptr<uchar>(y);
      for (int x = 1; x < edges.cols - 1; ++x) {
        if (er[x] == 0) continue;
        ++local.edge_pixels;
        RawEdgePt rp;
        if (!GradAt(gx, gy, x, y, opt.template_min_gradient, rp)) continue;
        bool add = true;
        for (const auto& p : pts) {
          if (std::abs(p.x - x) < dist && std::abs(p.y - y) < dist) {
            add = false;
            break;
          }
        }
        if (add) pts.push_back(rp);
      }
    }
    if (int(pts.size()) > budget) pts.resize(size_t(budget));
  }

  if (stats) *stats = local;
  return pts;
}

std::vector<RawEdgePt> SubsampleEven(const std::vector<RawEdgePt>& in, int n) {
  if (n <= 0 || in.empty()) return {};
  if (int(in.size()) <= n) return in;
  std::vector<RawEdgePt> out;
  out.reserve(size_t(n));
  for (int i = 0; i < n; ++i) {
    const size_t idx =
        size_t((static_cast<long long>(i) * static_cast<long long>(in.size())) / n);
    out.push_back(in[idx]);
  }
  return out;
}

FeaturePoint ToRelative(const RawEdgePt& p, const Anchor& anchor_level) {
  FeaturePoint f;
  f.x = double(p.x) - anchor_level.col;
  f.y = double(p.y) - anchor_level.row;
  f.dx = p.dx;
  f.dy = p.dy;
  f.weight = 1.0;
  f.contour_id = p.contour_id;
  return f;
}

void BBoxSpan(const std::vector<FeaturePoint>& feats, double& bw, double& bh) {
  if (feats.empty()) {
    bw = bh = 0;
    return;
  }
  double minx = feats[0].x, maxx = feats[0].x, miny = feats[0].y, maxy = feats[0].y;
  for (const auto& f : feats) {
    minx = std::min(minx, f.x);
    maxx = std::max(maxx, f.x);
    miny = std::min(miny, f.y);
    maxy = std::max(maxy, f.y);
  }
  bw = maxx - minx;
  bh = maxy - miny;
}

}  // namespace

BuildResult BuildModel(const cv::Mat& src, const ModelBuildOptions& opt) {
  BuildResult out;
  out.model.config_hash = Fingerprint(opt);
  out.model.score_version = kScoreVersion;
  out.model.gradient_unit = kGradientUnit;
  out.model.scene_min_gradient = opt.scene_min_gradient;
  out.model.min_component_length_l0 = opt.min_component_length_l0;

  if (src.empty()) {
    out.status = Status::InvalidInput;
    out.message = "empty_src";
    out.model.status = out.status;
    out.model.message = out.message;
    return out;
  }
  if (opt.max_levels < 1 || opt.min_features < 1 || opt.point_budget < 1) {
    out.status = Status::InvalidInput;
    out.message = "bad_options";
    out.model.status = out.status;
    out.model.message = out.message;
    return out;
  }

  Status gst = Status::Ok;
  int raw_w = 0, raw_h = 0;
  cv::Mat gray = BuildGrayPadded(src, opt, gst, raw_w, raw_h);
  if (gst != Status::Ok || gray.empty()) {
    out.status = Status::InvalidInput;
    out.message = "gray_convert_failed";
    out.model.status = out.status;
    out.model.message = out.message;
    return out;
  }

  const cv::Rect roi = ResolveRoi(gray, opt);
  if (roi.width < 3 || roi.height < 3) {
    out.status = Status::InvalidInput;
    out.message = "roi_too_small";
    out.model.status = out.status;
    out.model.message = out.message;
    return out;
  }

  cv::Mat domain = gray(roi).clone();
  Anchor anchor_raw =
      opt.use_custom_anchor ? opt.custom_anchor : TemplateImageCenter(raw_w, raw_h);
  const double anchor_in_domain_col = anchor_raw.col + double(opt.pad) - double(roi.x);
  const double anchor_in_domain_row = anchor_raw.row + double(opt.pad) - double(roi.y);

  out.model.raw_width = raw_w;
  out.model.raw_height = raw_h;
  out.model.pad = opt.pad;
  out.model.roi_applied = roi;
  out.model.anchor_l0 = Anchor{anchor_in_domain_col, anchor_in_domain_row};

  std::vector<cv::Mat> pyr;
  pyr.push_back(domain);
  for (int l = 1; l < opt.max_levels; ++l) {
    cv::Mat nxt;
    PyrDownCeilHalf(pyr.back(), nxt);
    if (nxt.empty() || nxt.cols < 3 || nxt.rows < 3) break;
    pyr.push_back(nxt);
  }

  out.model.layers.clear();
  for (int l = 0; l < int(pyr.size()); ++l) {
    LayerModel layer;
    layer.level = l;
    layer.width = pyr[size_t(l)].cols;
    layer.height = pyr[size_t(l)].rows;
    layer.anchor_level = Anchor{ToLevel(Vec2{out.model.anchor_l0.col, out.model.anchor_l0.row}, l).x,
                                ToLevel(Vec2{out.model.anchor_l0.col, out.model.anchor_l0.row}, l).y};
    layer.scene_min_gradient = opt.scene_min_gradient;

    ExtractStats st{};
    const int search_bud = std::max(1, opt.point_budget);
    const int verify_bud =
        (opt.verify_point_budget > 0) ? opt.verify_point_budget : search_bud;
    // Verify pool never depends on search budget (expert R3). If search > verify, clamp search.
    const int search_use = std::min(search_bud, verify_bud);
    auto raw_verify = ExtractLayerPoints(pyr[size_t(l)], opt, l, verify_bud, &st);
    layer.edge_pixels = st.edge_pixels;
    layer.components_total = st.components_total;
    layer.components_kept = st.components_kept;
    layer.components_removed = st.components_removed;
    layer.kept_arc_length = st.kept_arc_length;

    const auto raw_search = SubsampleEven(raw_verify, search_use);
    for (const auto& rp : raw_search) {
      layer.search_features.push_back(ToRelative(rp, layer.anchor_level));
    }
    for (const auto& rp : raw_verify) {
      layer.verify_features.push_back(ToRelative(rp, layer.anchor_level));
    }
    // Final-score denominator follows verify set (DESIGN: search budget ≠ final W).
    layer.weight_sum = double(layer.verify_features.size());

    if (int(layer.search_features.size()) < opt.min_features) {
      layer.available = false;
      layer.reject_reason = "below_min_features";
      if (l == 0) {
        out.model.layers.push_back(layer);
        out.status = Status::ModelInsufficient;
        out.message = "l0_below_min_features";
        out.model.valid = false;
        out.model.status = out.status;
        out.model.message = out.message;
        out.model.num_levels = 1;
        return out;
      }
      break;
    }
    layer.available = true;
    out.model.layers.push_back(layer);
  }

  if (out.model.layers.empty()) {
    out.status = Status::ModelInsufficient;
    out.message = "no_layers";
    out.model.status = out.status;
    out.model.message = out.message;
    return out;
  }

  out.model.num_levels = int(out.model.layers.size());
  out.model.end_level = 0;
  out.model.start_level = out.model.num_levels - 1;
  // Prefer a start layer with enough spatial resolution (avoids deep false empties).
  if (opt.min_start_side > 0) {
    while (out.model.start_level > out.model.end_level) {
      const auto& L = out.model.layers[size_t(out.model.start_level)];
      if (L.available && std::min(L.width, L.height) >= opt.min_start_side) break;
      --out.model.start_level;
    }
  }
  out.model.valid = true;
  out.status = Status::Ok;
  out.message = "ok";
  out.model.status = Status::Ok;
  out.model.message = "ok";
  (void)anchor_raw;
  return out;
}

ModelInspection InspectModel(const ModelPyramid& model) {
  ModelInspection insp;
  insp.ok = model.valid;
  insp.raw_width = model.raw_width;
  insp.raw_height = model.raw_height;
  insp.pad = model.pad;
  insp.anchor_col = TemplateImageCenter(model.raw_width, model.raw_height).col;
  insp.anchor_row = TemplateImageCenter(model.raw_width, model.raw_height).row;
  if (model.raw_width <= 0) {
    insp.anchor_col = model.anchor_l0.col;
    insp.anchor_row = model.anchor_l0.row;
  }
  insp.num_levels = model.num_levels;
  insp.start_level = model.start_level;
  insp.end_level = model.end_level;
  insp.scene_min_gradient = model.scene_min_gradient;
  insp.min_component_length_l0 = model.min_component_length_l0;
  insp.config_hash = model.config_hash;
  for (const auto& L : model.layers) {
    LayerInspection li;
    li.level = L.level;
    li.width = L.width;
    li.height = L.height;
    li.available = L.available;
    li.n_search = int(L.search_features.size());
    li.n_verify = int(L.verify_features.size());
    li.weight_sum = L.weight_sum;
    li.anchor_col = L.anchor_level.col;
    li.anchor_row = L.anchor_level.row;
    BBoxSpan(L.search_features, li.bbox_w, li.bbox_h);
    li.components_kept = L.components_kept;
    li.components_removed = L.components_removed;
    li.kept_arc_length = L.kept_arc_length;
    li.reject_reason = L.reject_reason;
    insp.layers.push_back(li);
  }
  return insp;
}

}  // namespace SHF
