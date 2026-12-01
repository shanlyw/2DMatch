#pragma once
#include "source_seed_assembly.hpp"
#include "direction_maps.hpp"
#include "geometry.hpp"
#include "delta_cache.hpp"
namespace shm2d_detail {
// Named current full/nog entry only; frozen and unified Find defaults stay intact.
struct CompactResponseSource : ParallelLabelSource {
  bool linear_seed_assembly = false; // FR26: opt-in exact assembly.
  bool compact_responses = true;
  bool compact_coordinates = true;
  bool geometry_enabled=false;G238::Cache geometry;
  bool delta_enabled=false;G242::Cache delta;

  bool Generate(const LayerModel& lm, const SceneLayer& sl,
                const std::vector<double>& angles, const std::vector<double>& scales,
                const std::vector<std::vector<PackedFeature>>& bank,
                int stride, int step, int cap, double gate, int par,
                std::vector<RankedPose>& seeds) override {
    if (!compact_responses) {
      return ParallelLabelSource::Generate(lm, sl, angles, scales, bank,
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
    const auto* geo=geometry_enabled&&compact_coordinates?geometry.Lookup(field,angles,scales,bank,stride):nullptr;
    G231::Field maps;if(G231::enabled&&compact_coordinates)maps.Build(field);
    const int na = (int(angles.size()) + stride - 1) / stride;
    const int nx = (labels.cols - 1) / 2, ny = (labels.rows - 1) / 2;
    std::vector<std::vector<RankedPose>> planes(na);
    // One immutable exact threshold table per source invocation, shared by angles.
    const integer_peak::Table peak_table(integer_peaks ? int(bank[0].size()) : 0);
    if(maps.valid)G231::stats.planes+=na;
    #pragma omp parallel for schedule(dynamic,1) num_threads(4)
    for (int k = 0; k < na; ++k) {
      int ai = k * stride;
      auto scores = geo ? G238::Row(field,(*geo)[k]) : (maps.valid ? compact_response::row_direction_maps(maps, bank[ai]) : (compact_coordinates ? compact_response::row_compact_coordinates(field, bank[ai]) : compact_response::row(field, bank[ai])));
      auto peaks = integer_peaks
          ? compact_response::peaks(scores, nx, ny, int(bank[ai].size()), peak_table)
          : compact_response::original_peaks(scores, nx, ny, int(bank[ai].size()));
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
    if (linear_seed_assembly && SHF::source_seed_assembly::Try(planes,seeds,nx,ny,stride,1)) return true;
    for (auto& plane : planes) seeds.insert(seeds.end(), plane.begin(), plane.end());
    std::sort(seeds.begin(), seeds.end(), [](const RankedPose& a, const RankedPose& b) {
      if (a.row_i != b.row_i) return a.row_i < b.row_i;
      if (a.col_i != b.col_i) return a.col_i < b.col_i;
      return a.angle_i < b.angle_i;
    });
    return true;
  }
};

}
