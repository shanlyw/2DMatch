#pragma once

#include <cstddef>
#include <utility>
#include <vector>

namespace SHF {

struct AssocEdge {
  int gt_index = 0;
  int pred_index = 0;
  double cost = 0;  // lower better (e.g. xy error)
};

struct AssocResult {
  std::vector<std::pair<int, int>> matches;  // (gt, pred)
  double total_cost = 0;
};

// Max-cardinality matching on bipartite edges; among max-cardinality solutions,
// minimize sum(cost). Exact DFS for both sides <=12; larger N uses min-cost
// successive shortest augmenting paths (deterministic). Never silently returns empty.
AssocResult MaxCardMinCost(int n_gt, int n_pred, const std::vector<AssocEdge>& edges);

}  // namespace SHF
