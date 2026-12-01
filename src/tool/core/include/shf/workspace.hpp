#pragma once

#include "shf/types.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>

namespace SHF {

struct PoseCacheEntry {
  double score = 0;
  double support = 0;
  bool complete = false;
  bool early_reject = false;
};

// Discrete pose key — no float hashing. Profile string must change when
// polarity / scene gate / reject gate / model config / score backend changes.
struct PoseCacheKey {
  int frame_id = 0;
  int level = 0;
  int col_i = 0;
  int row_i = 0;
  int angle_i = 0;
  int scale_i = 0;

  bool operator==(const PoseCacheKey& o) const {
    return frame_id == o.frame_id && level == o.level && col_i == o.col_i &&
           row_i == o.row_i && angle_i == o.angle_i && scale_i == o.scale_i;
  }
};

struct PoseCacheKeyHash {
  size_t operator()(const PoseCacheKey& k) const {
    // Splitmix-ish combine
    size_t h = size_t(k.frame_id);
    h ^= size_t(k.level) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= size_t(k.col_i) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= size_t(k.row_i) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= size_t(k.angle_i) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= size_t(k.scale_i) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
};

// Per-Find / per-thread scratch. Never share across concurrent Finds.
struct SearchWorkspace {
  std::string profile_id;  // bound score/model profile
  int frame_id = -1;
  std::unordered_map<PoseCacheKey, PoseCacheEntry, PoseCacheKeyHash> pose_cache;
  int n_hits = 0;
  int n_misses = 0;
  int n_inserts_skipped_budget = 0;
  size_t max_entries = 200000;  // soft cap (~resource boundary)

  // Always clear pose scores: cache keys are discrete indices into the *current*
  // Find's angle/scale tables; reusing across Finds (even same frame) is unsafe.
  void Reset(int new_frame_id, const std::string& new_profile) {
    pose_cache.clear();
    frame_id = new_frame_id;
    profile_id = new_profile;
    n_hits = 0;
    n_misses = 0;
    n_inserts_skipped_budget = 0;
  }

  void Clear() {
    pose_cache.clear();
    frame_id = -1;
    profile_id.clear();
    n_hits = n_misses = n_inserts_skipped_budget = 0;
  }

  bool Lookup(const PoseCacheKey& key, PoseCacheEntry& out) {
    auto it = pose_cache.find(key);
    if (it == pose_cache.end()) {
      ++n_misses;
      return false;
    }
    ++n_hits;
    out = it->second;
    return true;
  }

  void Store(const PoseCacheKey& key, const PoseCacheEntry& e) {
    if (pose_cache.size() >= max_entries) {
      ++n_inserts_skipped_budget;
      return;
    }
    pose_cache[key] = e;
  }
};

}  // namespace SHF
