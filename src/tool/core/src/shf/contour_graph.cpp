#include "shf/contour_graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <utility>

namespace SHF {
namespace {

struct UF {
  std::vector<int> p;
  explicit UF(int n) : p(size_t(n)) {
    for (int i = 0; i < n; ++i) p[size_t(i)] = i;
  }
  int find(int x) {
    while (p[size_t(x)] != x) {
      p[size_t(x)] = p[size_t(p[size_t(x)])];
      x = p[size_t(x)];
    }
    return x;
  }
  void unite(int a, int b) {
    a = find(a);
    b = find(b);
    if (a != b) p[size_t(b)] = a;
  }
};

inline int Pack(int x, int y) { return (y << 16) ^ x; }

bool IsEdge(const cv::Mat& e, int x, int y) {
  if (x < 0 || y < 0 || x >= e.cols || y >= e.rows) return false;
  return e.ptr<uchar>(y)[x] != 0;
}

// Diagonal allowed only if neither ortho bridge pixel is an edge (no shortcut).
bool AllowDiag(const cv::Mat& e, int x, int y, int nx, int ny) {
  const int bx = x;
  const int by = ny;
  const int cx = nx;
  const int cy = y;
  return !(IsEdge(e, bx, by) || IsEdge(e, cx, cy));
}

}  // namespace

ContourGraphResult BuildContourGraph(const cv::Mat& edges_u8) {
  ContourGraphResult out;
  if (edges_u8.empty() || edges_u8.type() != CV_8UC1) return out;

  std::vector<ContourPoint> pix;
  pix.reserve(size_t(edges_u8.rows * edges_u8.cols / 8));
  for (int y = 0; y < edges_u8.rows; ++y) {
    const uchar* row = edges_u8.ptr<uchar>(y);
    for (int x = 0; x < edges_u8.cols; ++x) {
      if (row[x]) pix.push_back({x, y});
    }
  }
  out.edge_pixel_count = int(pix.size());
  if (pix.empty()) return out;

  std::map<int, int> index;
  for (int i = 0; i < int(pix.size()); ++i) {
    index[Pack(pix[size_t(i)].x, pix[size_t(i)].y)] = i;
  }

  UF uf(int(pix.size()));
  // Unique undirected edges: store min-max endpoint key -> length
  std::map<std::uint64_t, double> edge_len;

  auto add_edge = [&](int i, int j, double len) {
    if (i == j) return;
    if (i > j) std::swap(i, j);
    const std::uint64_t key = (std::uint64_t(i) << 32) | std::uint64_t(j);
    if (edge_len.find(key) != edge_len.end()) return;
    edge_len[key] = len;
    uf.unite(i, j);
  };

  const int n4[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
  const int n8d[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};

  for (int i = 0; i < int(pix.size()); ++i) {
    const int x = pix[size_t(i)].x;
    const int y = pix[size_t(i)].y;
    for (auto& d : n4) {
      const int nx = x + d[0], ny = y + d[1];
      auto it = index.find(Pack(nx, ny));
      if (it == index.end()) continue;
      if (it->second > i) add_edge(i, it->second, 1.0);
    }
    for (auto& d : n8d) {
      const int nx = x + d[0], ny = y + d[1];
      if (!AllowDiag(edges_u8, x, y, nx, ny)) continue;
      auto it = index.find(Pack(nx, ny));
      if (it == index.end()) continue;
      if (it->second > i) add_edge(i, it->second, std::sqrt(2.0));
    }
  }

  std::map<int, int> root_to_cid;
  for (int i = 0; i < int(pix.size()); ++i) {
    const int r = uf.find(i);
    if (root_to_cid.find(r) == root_to_cid.end()) {
      const int cid = int(out.components.size());
      root_to_cid[r] = cid;
      ContourComponent c;
      c.id = cid;
      c.min_x = c.max_x = pix[size_t(i)].x;
      c.min_y = c.max_y = pix[size_t(i)].y;
      out.components.push_back(c);
    }
    ContourComponent& c = out.components[size_t(root_to_cid[r])];
    c.pixels.push_back(pix[size_t(i)]);
    c.pixel_count = int(c.pixels.size());
    c.min_x = std::min(c.min_x, pix[size_t(i)].x);
    c.max_x = std::max(c.max_x, pix[size_t(i)].x);
    c.min_y = std::min(c.min_y, pix[size_t(i)].y);
    c.max_y = std::max(c.max_y, pix[size_t(i)].y);
  }

  for (const auto& kv : edge_len) {
    const int i = int(kv.first >> 32);
    const int r = uf.find(i);
    out.components[size_t(root_to_cid[r])].arc_length += kv.second;
  }

  for (auto& c : out.components) {
    std::sort(c.pixels.begin(), c.pixels.end(), [](const ContourPoint& a, const ContourPoint& b) {
      if (a.y != b.y) return a.y < b.y;
      return a.x < b.x;
    });
  }
  return out;
}

void FilterByArcLength(ContourGraphResult& g, double min_length) {
  g.n_kept = 0;
  g.n_removed = 0;
  g.total_kept_length = 0;
  for (auto& c : g.components) {
    if (min_length > 0 && c.arc_length < min_length) {
      c.kept = false;
      ++g.n_removed;
    } else {
      c.kept = true;
      ++g.n_kept;
      g.total_kept_length += c.arc_length;
    }
  }
}

std::vector<int> AllocateBudgetByLength(const ContourGraphResult& g, int budget) {
  std::vector<int> quotas(g.components.size(), 0);
  if (budget <= 0 || g.n_kept <= 0) return quotas;

  std::vector<int> kept_ids;
  for (const auto& c : g.components) {
    if (c.kept) kept_ids.push_back(c.id);
  }
  if (kept_ids.empty()) return quotas;

  if (budget < int(kept_ids.size())) {
    // Not enough for 1 each: give 1 to longest components only.
    std::vector<int> order = kept_ids;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      return g.components[size_t(a)].arc_length > g.components[size_t(b)].arc_length;
    });
    for (int i = 0; i < budget; ++i) quotas[size_t(order[size_t(i)])] = 1;
    return quotas;
  }

  // First give 1 each, then distribute remainder by length.
  int remain = budget - int(kept_ids.size());
  for (int id : kept_ids) quotas[size_t(id)] = 1;
  if (remain <= 0 || g.total_kept_length <= 0) return quotas;

  double acc = 0;
  for (int id : kept_ids) {
    const double share = double(remain) * (g.components[size_t(id)].arc_length / g.total_kept_length);
    const int extra = int(std::floor(share + 1e-9));
    quotas[size_t(id)] += extra;
    acc += share - double(extra);
  }
  // Hand out leftover by largest fractional / longest.
  int leftover = budget;
  for (int id : kept_ids) leftover -= quotas[size_t(id)];
  std::vector<int> order = kept_ids;
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return g.components[size_t(a)].arc_length > g.components[size_t(b)].arc_length;
  });
  for (int k = 0; leftover > 0 && k < int(order.size()); ++k) {
    quotas[size_t(order[size_t(k)])] += 1;
    --leftover;
  }
  return quotas;
}

}  // namespace SHF
