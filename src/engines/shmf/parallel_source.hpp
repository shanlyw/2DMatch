#pragma once
#include "g110_source.hpp"
#include "integer_peak.hpp"

namespace shm2d_detail {

// G194 accepted implementation. Each pixel keeps the original bin expression.
// The label team finishes before the existing angle team starts.
inline cv::Mat NativeDirectionLabels(const SceneLayer& layer, bool parallel) {
  cv::Mat labels(layer.gx.size(), CV_8U, cv::Scalar(255));
  auto row = [&](int y) {
    for (int x = 1; x < labels.cols - 1; ++x) {
      if (layer.mag.at<float>(y, x) > 0) {
        labels.at<unsigned char>(y, x) =
            NativeRow::bin(layer.ux.at<float>(y, x), layer.uy.at<float>(y, x));
      }
    }
  };
  if (parallel) {
    #pragma omp parallel for schedule(static) num_threads(4)
    for (int y = 1; y < labels.rows - 1; ++y) row(y);
  } else {
    for (int y = 1; y < labels.rows - 1; ++y) row(y);
  }
  return labels;
}

// Named current full/nog entry only; frozen and unified Find defaults stay intact.
struct ParallelLabelSource : ::NativeSource {
  bool enabled = true;
  bool integer_peaks = true;

  bool Generate(const LayerModel& lm, const SceneLayer& sl,
                const std::vector<double>& angles, const std::vector<double>& scales,
                const std::vector<std::vector<PackedFeature>>& bank,
                int stride, int step, int cap, double gate, int par,
                std::vector<RankedPose>& seeds) override {
    if (!enabled && !integer_peaks) {
      return ::NativeSource::Generate(lm, sl, angles, scales, bank,
                                      stride, step, cap, gate, par, seeds);
    }
    // Same eligibility and fallback as the frozen source. Scale is not enabled.
    if (scales.size() != 1 || scales[0] != 1 || step != 2 || stride != 2 ||
        soft_rel != .05 || angle_mode_ratio != 1 || sl.mag.empty() ||
        sl.ux.empty() || sl.uy.empty() || bank.empty()) return false;
    for (const auto& points : bank)
      for (const auto& point : points)
        if (point.w != 1) return false;

    auto labels = NativeDirectionLabels(sl, enabled);
    auto field = NativeStream::field(labels);
    const int na = (int(angles.size()) + stride - 1) / stride;
    const int nx = (labels.cols - 1) / 2, ny = (labels.rows - 1) / 2;
    std::vector<std::vector<RankedPose>> planes(na);
    // One immutable exact threshold table per source invocation, shared by angles.
    const integer_peak::Table peak_table(integer_peaks ? int(bank[0].size()) : 0);
    #pragma omp parallel for schedule(dynamic,1) num_threads(4)
    for (int k = 0; k < na; ++k) {
      int ai = k * stride;
      auto scores = NativeStream::row(field, bank[ai]);
      auto peaks = integer_peaks
          ? integer_peak::peaks(scores, nx, ny, int(bank[ai].size()), peak_table)
          : NativeRow::peaks(scores, nx, ny, int(bank[ai].size()));
      for (int idx : peaks) {
        RankedPose r;
        r.col_i = 1 + 2 * (idx % nx);
        r.row_i = 1 + 2 * (idx / nx);
        r.angle_i = ai;
        r.scale_i = 0;
        r.pose.col = r.col_i;
        r.pose.row = r.row_i;
        r.pose.angle_deg = angles[ai];
        r.pose.scale = 1;
        r.score = double(scores[idx]) / (4. * bank[ai].size());
        planes[k].push_back(r);
      }
    }
    for (auto& plane : planes) seeds.insert(seeds.end(), plane.begin(), plane.end());
    std::sort(seeds.begin(), seeds.end(), [](const RankedPose& a, const RankedPose& b) {
      if (a.row_i != b.row_i) return a.row_i < b.row_i;
      if (a.col_i != b.col_i) return a.col_i < b.col_i;
      return a.angle_i < b.angle_i;
    });
    return true;
  }
};

}  // namespace shm2d_detail
