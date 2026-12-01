#pragma once
#include <climits>
#include <cstdint>
#include <vector>

namespace SHF { namespace source_seed_assembly {

// Private helper for the named current sources. All checks precede output
// mutation. Unsupported layouts keep their source's original comparator.
// Two uint32 grids consume at most 16 MiB; no second full seed array is kept.
template<class T>
bool Try(const std::vector<std::vector<T>>& planes, std::vector<T>& out,
         int nx, int ny, int stride, int ns, size_t minimum = 8192) {
  if (!out.empty() || nx <= 0 || ny <= 0 || stride <= 0 || ns <= 0 ||
      planes.size() % size_t(ns) || planes.size() > size_t(INT_MAX)) return false;
  const size_t cells = size_t(nx) * size_t(ny);
  if (cells > size_t(16) * 1024 * 1024 / (2 * sizeof(uint32_t))) return false;
  size_t total = 0;
  for (const auto& plane : planes) {
    if (plane.size() > size_t(UINT32_MAX) - total) return false;
    total += plane.size();
  }
  if (total < minimum || total > out.max_size()) return false;
  if (!planes.empty() && (planes.size() - 1) / size_t(ns) >
      size_t(INT_MAX) / size_t(stride)) return false;
  std::vector<uint32_t> cursor(cells, 0), stamp(cells, UINT32_MAX);
  for (size_t k = 0; k < planes.size(); ++k) {
    for (const auto& r : planes[k]) {
      if (r.col_i < 1 || r.row_i < 1 || !(r.col_i & 1) || !(r.row_i & 1) ||
          r.col_i / 2 >= nx || r.row_i / 2 >= ny ||
          r.angle_i != int(k / ns) * stride || r.scale_i != int(k % ns)) return false;
      const size_t q = size_t(r.row_i / 2) * size_t(nx) + size_t(r.col_i / 2);
      if (stamp[q] == k) return false;
      stamp[q] = uint32_t(k);
      ++cursor[q];
    }
  }
  uint32_t offset = 0;
  for (auto& n : cursor) {
    const uint32_t count = n;
    n = offset;
    offset += count;
  }
  out.resize(total);
  for (const auto& plane : planes) {
    for (const auto& r : plane) {
      const size_t q = size_t(r.row_i / 2) * size_t(nx) + size_t(r.col_i / 2);
      out[cursor[q]++] = r;
    }
  }
  return true;
}

}} // namespace SHF::source_seed_assembly
