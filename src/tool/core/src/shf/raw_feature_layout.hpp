#pragma once

#include "shf/model.hpp"
#include <algorithm>
#include <cstddef>
#include <vector>

namespace SHF::raw_feature_layout {

struct alignas(32) Block {
  float x[8], y[8], dx[8], dy[8], w[8];
};

struct Bank {
  const std::vector<FeaturePoint>* key = nullptr;
  const FeaturePoint* data = nullptr;
  size_t size = 0;
  double W = 0;
  bool built = false;
  std::vector<Block> blocks;
};

struct Context {
  std::vector<Bank> banks;
  size_t bytes = 0;
};

inline thread_local Context* context = nullptr;

// One request owns these immutable-model views and all derived float data.
// A disabled nested Find suspends the outer binding until its own return.
class Frame {
 public:
  Context local;
  explicit Frame(const ModelPyramid& model, bool enabled) : old_(context) {
    if (enabled) {
      for (const auto& layer : model.layers) {
        for (const auto* features : {&layer.search_features, &layer.verify_features}) {
          Bank bank;
          bank.key = features;
          bank.data = features->data();
          bank.size = features->size();
          local.banks.push_back(std::move(bank));
        }
      }
      context = &local;
    } else {
      context = nullptr;
    }
  }
  Frame(const Frame&) = delete;
  Frame& operator=(const Frame&) = delete;
  ~Frame() { context = old_; }

 private:
  Context* old_;
};

inline const Bank* Lookup(const std::vector<FeaturePoint>& features) {
  if (!context) return nullptr;
  Bank* bank = nullptr;
  for (auto& candidate : context->banks) {
    if (candidate.key == &features && candidate.data == features.data() &&
        candidate.size == features.size()) {
      bank = &candidate;
      break;
    }
  }
  if (!bank || features.size() < 8) return nullptr;
  if (bank->built) return bank;
  const size_t bytes = (features.size() / 8) * sizeof(Block);
  if (bytes > 65536 - context->bytes) return nullptr;
  bank->blocks.resize(features.size() / 8);
  for (const auto& point : features) bank->W += std::max(0.0, point.weight);
  for (size_t i = 0; i < bank->blocks.size(); ++i) {
    for (int k = 0; k < 8; ++k) {
      const auto& point = features[i * 8 + k];
      auto& block = bank->blocks[i];
      block.x[k] = float(point.x);
      block.y[k] = float(point.y);
      block.dx[k] = float(point.dx);
      block.dy[k] = float(point.dy);
      block.w[k] = float(std::max(0.0, point.weight));
    }
  }
  bank->built = true;
  context->bytes += bytes;
  return bank;
}

}  // namespace SHF::raw_feature_layout
