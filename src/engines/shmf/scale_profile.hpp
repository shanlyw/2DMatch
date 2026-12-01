#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace shm2d_detail {
// G172: current full/nog share Otsu ICP; historical audit modes remain intact.
inline constexpr int AuditMode(bool nog) { return nog ? 7 : 6; }

// Greedy non-transitive duplicate suppression. Keep final V2 score winner,
// stable on ties; retain original relative order in the returned list.
template<class Pred>
void Deduplicate(std::vector<Pred>& poses) {
  std::vector<size_t> order(poses.size());
  std::iota(order.begin(), order.end(), size_t{0});
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return poses[a].score > poses[b].score;
  });
  std::vector<size_t> kept;
  for (size_t i : order) {
    bool duplicate = false;
    for (size_t j : kept) {
      const double dr = double(poses[i].row) - double(poses[j].row);
      const double dc = double(poses[i].col) - double(poses[j].col);
      const double da = std::abs(std::remainder(double(poses[i].ang) - double(poses[j].ang), 360.0));
      if (poses[i].scale == poses[j].scale && std::hypot(dr, dc) <= 2.0 && da <= 5.0) { duplicate = true; break; }
    }
    if (!duplicate) kept.push_back(i);
  }
  std::sort(kept.begin(), kept.end());
  size_t n = 0;
  for (size_t i : kept) { if (n != i) poses[n] = poses[i]; ++n; }
  poses.resize(n);
}
}
