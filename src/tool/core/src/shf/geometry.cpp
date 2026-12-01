#include "shf/geometry.hpp"

#include <cmath>
#include <limits>

namespace SHF {

double Wrap180(double angle_deg) {
  if (!std::isfinite(angle_deg)) return std::numeric_limits<double>::quiet_NaN();
  // Bound the work even for very large finite angles (subtraction may not progress).
  if (angle_deg > 360.0 || angle_deg < -360.0) angle_deg = std::fmod(angle_deg, 360.0);
  while (angle_deg > 180.0) angle_deg -= 360.0;
  while (angle_deg <= -180.0) angle_deg += 360.0;
  return angle_deg;
}

Vec2 TemplateToScene(const Vec2& template_pt, const Anchor& anchor, const Pose& pose) {
  double c, s;
  RotCw(pose.angle_deg, c, s);
  const double dx = template_pt.x - anchor.col;
  const double dy = template_pt.y - anchor.row;
  const double rx = pose.scale * (c * dx - s * dy);
  const double ry = pose.scale * (s * dx + c * dy);
  return Vec2{pose.col + rx, pose.row + ry};
}

Vec2 SceneToTemplate(const Vec2& scene_pt, const Anchor& anchor, const Pose& pose) {
  double c, s;
  RotCw(-pose.angle_deg, c, s);
  const double dx = scene_pt.x - pose.col;
  const double dy = scene_pt.y - pose.row;
  const double inv = (pose.scale != 0.0) ? (1.0 / pose.scale) : 0.0;
  const double rx = inv * (c * dx - s * dy);
  const double ry = inv * (s * dx + c * dy);
  return Vec2{anchor.col + rx, anchor.row + ry};
}

double PyramidScale(int level) {
  if (level <= 0) return 1.0;
  return 1.0 / double(1 << level);
}

Vec2 ToLevel(const Vec2& l0, int level) {
  const double s = PyramidScale(level);
  return Vec2{l0.x * s, l0.y * s};
}

Vec2 FromLevel(const Vec2& lvl, int level) {
  const double s = PyramidScale(level);
  if (s == 0.0) return Vec2{0, 0};
  return Vec2{lvl.x / s, lvl.y / s};
}

int CeilHalf(int n) {
  if (n <= 0) return 0;
  return (n + 1) / 2;
}

Pose CogPoseToAnchorPose(const Pose& cog_pose, const Anchor& cog_tpl, const Anchor& geom_tpl) {
  Pose out = cog_pose;
  double c, s;
  RotCw(cog_pose.angle_deg, c, s);
  const double ox = geom_tpl.col - cog_tpl.col;
  const double oy = geom_tpl.row - cog_tpl.row;
  out.col = cog_pose.col + cog_pose.scale * (c * ox - s * oy);
  out.row = cog_pose.row + cog_pose.scale * (s * ox + c * oy);
  return out;
}

}  // namespace SHF
