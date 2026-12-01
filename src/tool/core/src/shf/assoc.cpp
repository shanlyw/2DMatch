#include "shf/assoc.hpp"

#include <algorithm>
#include <limits>
#include <vector>

namespace SHF {
namespace {

struct Best {
  int card = -1;
  double cost = std::numeric_limits<double>::infinity();
  std::vector<int> pred_of_gt;
};

void SearchExact(int gti, int n_gt, int n_pred,
                 const std::vector<std::vector<std::pair<int, double>>>& adj,
                 std::vector<char>& used_pred, std::vector<int>& pred_of_gt, int card, double cost,
                 Best& best) {
  if (gti == n_gt) {
    if (card > best.card || (card == best.card && cost < best.cost)) {
      best.card = card;
      best.cost = cost;
      best.pred_of_gt = pred_of_gt;
    }
    return;
  }
  const int remain = n_gt - gti;
  if (card + remain < best.card) return;

  pred_of_gt[size_t(gti)] = -1;
  SearchExact(gti + 1, n_gt, n_pred, adj, used_pred, pred_of_gt, card, cost, best);

  for (const auto& e : adj[size_t(gti)]) {
    const int p = e.first;
    if (used_pred[size_t(p)]) continue;
    used_pred[size_t(p)] = 1;
    pred_of_gt[size_t(gti)] = p;
    SearchExact(gti + 1, n_gt, n_pred, adj, used_pred, pred_of_gt, card + 1, cost + e.second,
                best);
    used_pred[size_t(p)] = 0;
    pred_of_gt[size_t(gti)] = -1;
  }
}

AssocResult ExactSmall(int n_gt, int n_pred,
                       const std::vector<std::vector<std::pair<int, double>>>& adj_list) {
  AssocResult out;
  Best best;
  best.pred_of_gt.assign(size_t(n_gt), -1);
  std::vector<char> used(size_t(n_pred), 0);
  std::vector<int> cur(size_t(n_gt), -1);
  SearchExact(0, n_gt, n_pred, adj_list, used, cur, 0, 0.0, best);

  out.total_cost = (best.card >= 0) ? best.cost : 0;
  for (int gi = 0; gi < n_gt; ++gi) {
    const int p = best.pred_of_gt[size_t(gi)];
    if (p >= 0) out.matches.push_back({gi, p});
  }
  std::sort(out.matches.begin(), out.matches.end());
  return out;
}

struct FlowEdge {
  int to = 0;
  int rev = 0;
  int cap = 0;
  double cost = 0;
};

AssocResult SuccessiveShortest(int n_gt, int n_pred,
                               const std::vector<std::vector<std::pair<int, double>>>& adj_list) {
  AssocResult out;
  if (n_gt == 0 || n_pred == 0) return out;

  const int src = 0;
  const int sink = n_gt + n_pred + 1;
  const int n_nodes = sink + 1;
  std::vector<std::vector<FlowEdge>> graph;
  graph.resize(size_t(n_nodes));
  auto add_edge = [&](int u, int v, int cap, double cost) {
    FlowEdge forward;
    forward.to = v;
    forward.rev = int(graph[size_t(v)].size());
    forward.cap = cap;
    forward.cost = cost;
    FlowEdge backward;
    backward.to = u;
    backward.rev = int(graph[size_t(u)].size());
    backward.cap = 0;
    backward.cost = -cost;
    graph[size_t(u)].push_back(forward);
    graph[size_t(v)].push_back(backward);
  };

  for (int gi = 0; gi < n_gt; ++gi) add_edge(src, 1 + gi, 1, 0.0);
  for (int pi = 0; pi < n_pred; ++pi) add_edge(1 + n_gt + pi, sink, 1, 0.0);
  for (int gi = 0; gi < n_gt; ++gi) {
    for (size_t j = 0; j < adj_list[size_t(gi)].size(); ++j) {
      const int pred = adj_list[size_t(gi)][j].first;
      const double cost = adj_list[size_t(gi)][j].second;
      add_edge(1 + gi, 1 + n_gt + pred, 1, cost);
    }
  }

  const double kInf = 1e100;
  double total = 0;
  while (true) {
    std::vector<double> dist(size_t(n_nodes), kInf);
    std::vector<int> pv(size_t(n_nodes), -1);
    std::vector<int> pe(size_t(n_nodes), -1);
    dist[size_t(src)] = 0;
    for (int iter = 0; iter < n_nodes; ++iter) {
      bool upd = false;
      for (int u = 0; u < n_nodes; ++u) {
        if (dist[size_t(u)] >= kInf / 2) continue;
        for (int i = 0; i < int(graph[size_t(u)].size()); ++i) {
          const FlowEdge& e = graph[size_t(u)][size_t(i)];
          if (e.cap <= 0) continue;
          const double nd = dist[size_t(u)] + e.cost;
          if (nd + 1e-15 < dist[size_t(e.to)]) {
            dist[size_t(e.to)] = nd;
            pv[size_t(e.to)] = u;
            pe[size_t(e.to)] = i;
            upd = true;
          }
        }
      }
      if (!upd) break;
    }
    if (dist[size_t(sink)] >= kInf / 2) break;

    int v = sink;
    while (v != src) {
      const int u = pv[size_t(v)];
      FlowEdge& e = graph[size_t(u)][size_t(pe[size_t(v)])];
      FlowEdge& rev = graph[size_t(e.to)][size_t(e.rev)];
      e.cap -= 1;
      rev.cap += 1;
      v = u;
    }
    total += dist[size_t(sink)];
  }

  std::vector<int> match_gt(size_t(n_gt), -1);
  for (int gi = 0; gi < n_gt; ++gi) {
    const std::vector<FlowEdge>& outs = graph[size_t(1 + gi)];
    for (size_t i = 0; i < outs.size(); ++i) {
      const FlowEdge& e = outs[i];
      if (e.cap == 0 && e.to >= 1 + n_gt && e.to <= n_gt + n_pred) {
        match_gt[size_t(gi)] = e.to - (1 + n_gt);
        break;
      }
    }
  }

  out.total_cost = total;
  for (int gi = 0; gi < n_gt; ++gi) {
    if (match_gt[size_t(gi)] >= 0) out.matches.push_back({gi, match_gt[size_t(gi)]});
  }
  std::sort(out.matches.begin(), out.matches.end());
  return out;
}

}  // namespace

AssocResult MaxCardMinCost(int n_gt, int n_pred, const std::vector<AssocEdge>& edges) {
  AssocResult out;
  if (n_gt < 0 || n_pred < 0) return out;

  std::vector<std::vector<std::pair<int, double>>> adj_list;
  adj_list.resize(size_t(n_gt));
  for (size_t i = 0; i < edges.size(); ++i) {
    const AssocEdge& e = edges[i];
    if (e.gt_index < 0 || e.gt_index >= n_gt) continue;
    if (e.pred_index < 0 || e.pred_index >= n_pred) continue;
    adj_list[size_t(e.gt_index)].push_back({e.pred_index, e.cost});
  }
  for (size_t r = 0; r < adj_list.size(); ++r) {
    auto& row = adj_list[r];
    std::sort(row.begin(), row.end(), [](const std::pair<int, double>& a,
                                         const std::pair<int, double>& b) {
      if (a.first != b.first) return a.first < b.first;
      return a.second < b.second;
    });
    std::vector<std::pair<int, double>> uniq;
    for (size_t i = 0; i < row.size(); ++i) {
      if (!uniq.empty() && uniq.back().first == row[i].first) continue;
      uniq.push_back(row[i]);
    }
    row.swap(uniq);
  }

  if (n_gt <= 12 && n_pred <= 12) return ExactSmall(n_gt, n_pred, adj_list);
  return SuccessiveShortest(n_gt, n_pred, adj_list);
}

}  // namespace SHF
