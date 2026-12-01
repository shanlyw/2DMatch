#pragma once

#include <opencv2/core.hpp>
#include <vector>

namespace SHF {

struct ContourPoint {
  int x = 0;
  int y = 0;
};

struct ContourComponent {
  int id = -1;
  double arc_length = 0;      // unique undirected edges; ortho=1, diag=sqrt(2)
  int pixel_count = 0;
  int min_x = 0, min_y = 0, max_x = 0, max_y = 0;
  std::vector<ContourPoint> pixels;  // deterministic (y,x) order
  bool kept = true;
};

struct ContourGraphResult {
  std::vector<ContourComponent> components;
  int edge_pixel_count = 0;
  double total_kept_length = 0;
  int n_kept = 0;
  int n_removed = 0;
};

// Build components from binary edge map (nonzero = edge).
// Adjacency: 8-connected with diagonal shortcuts removed when an ortho bridge exists.
// Length metric: each unique undirected graph edge counted once.
ContourGraphResult BuildContourGraph(const cv::Mat& edges_u8);

// Filter: remove components with arc_length < min_length (L0 px). min_length<=0 keeps all.
void FilterByArcLength(ContourGraphResult& g, double min_length);

// Allocate quotas summing to <= budget, proportional to arc_length among kept components.
// Each kept component gets at least 1 if budget >= n_kept.
std::vector<int> AllocateBudgetByLength(const ContourGraphResult& g, int budget);

}  // namespace SHF
