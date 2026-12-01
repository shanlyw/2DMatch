#pragma once

#include "shf/matcher.hpp"
#include <cmath>

namespace SHF {
namespace detail {

// Only for a matcher-owned beam that starts empty, with fixed quota/cell
// settings. Every update must use the same TopKInsertDiverse operation.
// This does not replace the public insertion function or its bool result.
struct SourceBeamFloor {
  int capacity;
  bool trusted;

  SourceBeamFloor(const std::vector<RankedPose>& beam, int cap, double cell, int per_cell)
      : capacity(cap),
        trusted(beam.empty() && cap > 0 && cap <= 128 && per_cell >= 1 && per_cell <= 128 &&
                std::isfinite(cell) && cell >= 0.0) {}

  bool Skip(const std::vector<RankedPose>& beam, const RankedPose& candidate) {
    if (!std::isfinite(candidate.score)) trusted = false;
    // Equal scores still need the original angle/scale/position tie breakers.
    return trusted && beam.size() == size_t(capacity) && candidate.score < beam.back().score;
  }
};

} // namespace detail
} // namespace SHF
