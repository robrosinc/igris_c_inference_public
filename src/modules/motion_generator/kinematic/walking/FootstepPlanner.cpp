#include "modules/motion_generator/kinematic/walking/FootstepPlanner.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace igris_c_inference::kinematic::footstep {
namespace {
double wrap(double angle) {
  return std::atan2(std::sin(angle), std::cos(angle));
}
Eigen::Matrix2d rz(double a) {
  Eigen::Matrix2d r;
  r << std::cos(a), -std::sin(a), std::sin(a), std::cos(a);
  return r;
}
} // namespace
bool FootstepPlanner::overlap(const Feet &feet) const {
  const auto bounds = config_["sole_half_extent"];
  const double x = bounds[0].as<double>(), y = bounds[1].as<double>();
  Eigen::Matrix<double, 4, 2> corners;
  corners << -x, -y, x, -y, x, y, -x, y;
  std::array<Eigen::Matrix<double, 4, 2>, 2> polygons;
  for (int f = 0; f < 2; ++f) {
    polygons[f] = corners * rz(feet(f, 2)).transpose();
    polygons[f].rowwise() += feet.row(f).head<2>();
  }
  for (int f = 0; f < 2; ++f)
    for (int k = 0; k < 2; ++k) {
      const auto axis = rz(feet(f, 2)).col(k).eval();
      const Eigen::Vector4d a = polygons[0] * axis, b = polygons[1] * axis;
      if (a.maxCoeff() <= b.minCoeff() || b.maxCoeff() <= a.minCoeff())
        return false;
    }
  return true;
}
std::optional<FootstepCommand>
FootstepPlanner::update(const PlannerContext &context) {
  const auto &command = context.velocity;
  const double dt = context.dt, facing = context.contacts.facing;
  const bool walking = context.walking;
  const int nextFoot = int(contactIndex(context.nextSwing));
  Feet feet;
  for (int f = 0; f < 2; ++f) {
    const auto &t = context.contacts.world_T_contact[f];
    feet.row(f) << t.translation().x(), t.translation().y(),
        std::atan2(t.linear()(1, 0), t.linear()(0, 0));
  }
  const auto &cfg = config_;
  Eigen::Vector3d velocity;
  for (int k = 0; k < 3; ++k) {
    const double bound = cfg["max_velocity"][k].as<double>();
    velocity[k] = std::clamp(command[k], -bound, bound);
  }
  auto moving = [](const Eigen::Vector3d &v) {
    return v.head<2>().norm() > .008 || std::abs(v[2]) > .015;
  };
  if (walking)
    heading_ += velocity[2] * dt;
  else
    heading_ = facing;
  if (!moving(velocity))
    return std::nullopt;
  int swing = nextFoot;
  if (!walking && std::abs(velocity[1]) > .008)
    swing = velocity[1] > 0 ? 0 : 1;
  const int stance = 1 - swing;
  const double sign = swing == 0 ? 1 : -1;
  const double width = cfg["foot_width"].as<double>();
  const double limit = cfg["max_foot_torso_yaw"].as<double>();
  const double dyaw = std::clamp(
                   wrap(heading_ +
                        velocity[2] * context.contacts.nominalStepDuration -
                        feet(stance, 2)),
                   -limit, limit),
               heading = feet(stance, 2) + dyaw / 2.;
  const double sinc =
      std::abs(dyaw) < 1e-12 ? 1. : std::sin(dyaw / 2) / (dyaw / 2);
  Eigen::Vector2d displacement =
      context.contacts.nominalStepDuration * sinc * velocity.head<2>();
  const double closing = std::min(std::abs(displacement.y()), width - .2);
  displacement.y() =
      sign * (2 * std::max(sign * displacement.y(), 0.) - closing) +
      sign * width * std::cos(dyaw / 2);
  displacement.x() =
      std::clamp(displacement.x(), -cfg["max_step_length"].as<double>(),
                 cfg["max_step_length"].as<double>());
  displacement.y() = sign * std::clamp(sign * displacement.y(),
                                       cfg["min_foot_width"].as<double>(),
                                       cfg["max_foot_width"].as<double>());
  Feet after = feet;
  after.row(swing).head<2>() =
      feet.row(stance).head<2>() + (rz(heading) * displacement).transpose();
  after(swing, 2) = feet(stance, 2) + dyaw;
  if (overlap(after)) {
    const double start = std::abs(displacement.y()),
                 end = cfg["max_foot_width"].as<double>();
    bool found = false;
    for (int k = 0; k < 12; ++k) {
      displacement.y() = sign * (start + (end - start) * k / 11.);
      after.row(swing).head<2>() =
          feet.row(stance).head<2>() + (rz(heading) * displacement).transpose();
      if (!overlap(after)) {
        found = true;
        break;
      }
    }
    if (!found)
      throw std::runtime_error("No non-overlapping source foothold");
  }
  FootstepCommand result;
  result.swing = swing == 0 ? ContactId::LeftFoot : ContactId::RightFoot;
  result.stance = opposite(result.swing);
  Eigen::Isometry3d target = Eigen::Isometry3d::Identity();
  target.translation() << after(swing, 0), after(swing, 1),
      context.contacts.world_T_contact[stance].translation().z();
  target.linear() = Eigen::AngleAxisd(after(swing, 2), Eigen::Vector3d::UnitZ())
                        .toRotationMatrix();
  result.stance_T_swing_target =
      context.contacts.world_T_contact[stance].inverse() * target;
  return result;
}
} // namespace igris_c_inference::kinematic::footstep
