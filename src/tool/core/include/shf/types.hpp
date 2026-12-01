#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace SHF {

enum class Status : int {
  Ok = 0,
  InvalidInput = 1,
  ModelInsufficient = 2,
  BudgetExceeded = 3,
  NotImplemented = 100,
};

enum class PolarityMode : int {
  UsePolarity = 0,           // S_signed
  IgnoreGlobalPolarity = 1,  // abs(sum)/W
};

enum class PixelFormat : int {
  Gray8 = 0,
  Bgr8 = 1,
  Bgra8 = 2,
  Unsupported = 99,
};

struct Anchor {
  double col = 0;  // x
  double row = 0;  // y
};

struct Pose {
  double col = 0;          // scene location of template anchor
  double row = 0;
  double angle_deg = 0;    // image clockwise degrees
  double scale = 1.0;
};

struct Vec2 {
  double x = 0;
  double y = 0;
};

// Contract constants (frozen).
constexpr const char* kReferencePoint = "template_image_center";
constexpr const char* kAnchorFormula = "W/2_H/2";
constexpr const char* kAngleConvention = "image_clockwise_deg";
constexpr const char* kScoreVersion = "shf.m1.scalar_fixedW";
constexpr const char* kGradientUnit = "sobel3_l2_u8_raw";

inline Anchor TemplateImageCenter(int width, int height) {
  return Anchor{0.5 * double(width), 0.5 * double(height)};
}

struct ScoreBreakdown {
  double score = 0;     // S_signed or |sum|/W depending on polarity
  double support = 0;   // sum(w*valid)/W
  double W = 0;
  int n_points = 0;
  int n_visited = 0;
  int n_valid = 0;
  bool complete = false;  // true only if all points visited (accept path)
  const char* score_version = kScoreVersion;
};

struct FeaturePoint {
  double x = 0;  // relative to template anchor (col)
  double y = 0;  // relative to template anchor (row)
  double dx = 0; // unit direction at 0 deg (template frame)
  double dy = 0;
  double weight = 1.0;
  int contour_id = -1;  // component id after contour filter; -1 if none
};

}  // namespace SHF
