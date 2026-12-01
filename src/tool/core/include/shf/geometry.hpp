#pragma once

#include "shf/types.hpp"

#include <cmath>

namespace SHF {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDeg2Rad = kPi / 180.0;
constexpr double kRad2Deg = 180.0 / kPi;

// Image-clockwise degrees -> rotation applied to (col,row) offsets.
// R_cw(theta) = [ cos, -sin; sin, cos ] with theta in radians (clockwise).
inline void RotCw(double angle_deg, double& cos_out, double& sin_out) {
  const double th = angle_deg * kDeg2Rad;
  cos_out = std::cos(th);
  sin_out = std::sin(th);
}

double Wrap180(double angle_deg);

// scene = pose_anchor + scale * R_cw(theta) * (template_point - anchor)
Vec2 TemplateToScene(const Vec2& template_pt, const Anchor& anchor, const Pose& pose);

// Inverse: template = anchor + (1/scale) * R_cw(-theta) * (scene - pose_anchor)
Vec2 SceneToTemplate(const Vec2& scene_pt, const Anchor& anchor, const Pose& pose);

// Pyramid coordinate contract: T_l(x) = x / 2^l (same for row/col).
double PyramidScale(int level);
Vec2 ToLevel(const Vec2& l0, int level);
Vec2 FromLevel(const Vec2& lvl, int level);

// Explicit ceil-half size: ceil(n/2) for n>=1; 0 stays 0.
int CeilHalf(int n);

// Legacy COG pose -> image-center pose (same angle/scale).
// geom = cog_scene + R_cw(ang) * (geom_tpl - cog_tpl)
Pose CogPoseToAnchorPose(const Pose& cog_pose, const Anchor& cog_tpl, const Anchor& geom_tpl);

}  // namespace SHF
