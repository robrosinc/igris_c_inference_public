#include "modules/motion_generator/kinematic/walking/FootTrajectory.h"

#include <algorithm>
#include <stdexcept>

namespace igris_c_inference::kinematic {
double smoothPhase(double u) {
  u = std::clamp(u, 0., 1.);
  return u * u * u * (10 + u * (-15 + 6 * u));
}
FootTrajectory::FootTrajectory(const YAML::Node &config,
                               const Eigen::Vector2d &halfLengths)
    : config_(config), halfLengths_(halfLengths) {}
void FootTrajectory::reset(const Feet &initial) {
  feet = initial;
  step.reset();
  time = 0;
  pitch_.setZero();
  centerVelocity_.setZero();
  first_ = true;
  nextSwing_ = 0;
  boundaryTime_ = 0;
}
void FootTrajectory::advanceBoundary() {
  if (!step || time < step->end - 1e-9)
    return;
  feet = step->after;
  nextSwing_ = 1 - step->swing;
  boundaryTime_ = step->end;
  pitch_.setConstant(step->toePitch);
  pitch_[step->swing] = step->heelPitch;
  if (step->stopping) {
    pitch_.setZero();
    centerVelocity_.setZero();
    first_ = true;
  }
  step.reset();
}
void FootTrajectory::begin(
    const std::optional<footstep::FootstepCommand> &command,
    const Eigen::Vector3d &velocity) {
  if (step)
    throw std::runtime_error("Cannot replace an executing kinematic step");
  Step p;
  p.before = p.after = feet;
  p.initialPitch = pitch_;
  p.stopping = !command;
  p.swing = command ? int(footstep::contactIndex(command->swing)) : nextSwing_;
  const int stance = 1 - p.swing;
  if (command)
    p.after[p.swing] = feet[stance] * command->stance_T_swing_target;
  else {
    p.after[p.swing] = feet[stance];
    p.after[p.swing].translation() +=
        feet[stance].linear() *
        Eigen::Vector3d(
            0, (p.swing == 0 ? 1 : -1) * config_["foot_width"].as<double>(), 0);
  }
  for (auto &f : p.after) {
    f.linear() = yawRotation(yaw(f.linear())).toRotationMatrix();
    f.translation().z() = 0;
  }
  const double transfer =
      config_[first_ ? "start_transfer" : "double_support"].as<double>();
  p.start = first_ ? time : boundaryTime_;
  p.end = p.start + transfer + config_["step_time"].as<double>() -
          config_["double_support"].as<double>();
  p.swingStart = p.start + transfer;
  double roll = std::clamp(
      velocity.x() / config_["foot_roll_speed"].as<double>(), -1., 1.);
  if (roll < 0)
    roll *= config_["backward_roll_scale"].as<double>();
  if (p.stopping)
    roll = 0;
  p.toePitch = config_["toe_off_pitch"].as<double>() * roll;
  p.heelPitch = -config_["heel_strike_pitch"].as<double>() * roll;
  p.liftOffPitch = first_ ? p.toePitch : pitch_[p.swing];
  p.clearance = config_["swing_height"].as<double>();
  p.startVelocity = centerVelocity_;
  p.endVelocity = p.stopping
                      ? Eigen::Vector2d::Zero().eval()
                      : ((p.after[0].translation() + p.after[1].translation() -
                          p.before[0].translation() - p.before[1].translation())
                             .head<2>() /
                         (2 * (p.end - p.start)))
                            .eval();
  centerVelocity_ = p.endVelocity;
  step = p;
  first_ = false;
}
Transform FootTrajectory::rolled(Transform flat, int side, double pitch,
                                 double lift) const {
  const double sine = std::sin(pitch), vertical = std::hypot(sine, .04 * lift);
  const double pivot =
      vertical > 1e-12 ? halfLengths_[side] * sine / vertical : 0;
  flat.translation() +=
      flat.linear() * Eigen::Vector3d(pivot * (1 - std::cos(pitch)), 0,
                                      halfLengths_[side] * vertical);
  flat.linear() *=
      Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()).toRotationMatrix();
  return flat;
}
FootTrajectory::Feet FootTrajectory::sample() const {
  if (!step)
    return feet;
  const auto &p = *step;
  Feet out = p.before;
  const double phase = std::clamp((time - p.start) / (p.end - p.start), 0., 1.);
  const int stance = 1 - p.swing;
  const double pitch =
      p.initialPitch[stance] *
          (1 -
           smoothPhase(phase / config_["heel_settle_fraction"].as<double>())) +
      p.toePitch *
          smoothPhase((phase - config_["heel_lift_start"].as<double>()) /
                      (1 - config_["heel_lift_start"].as<double>()));
  out[stance] = rolled(p.before[stance], stance, pitch);
  const double transfer =
      smoothPhase((time - p.start) / (p.swingStart - p.start));
  const double takeoff =
      (1 - transfer) * p.initialPitch[p.swing] + transfer * p.liftOffPitch;
  const double u =
      std::clamp((time - p.swingStart) / (p.end - p.swingStart), 0., 1.);
  // Integral of a Beta(4, b) speed profile: zero velocity, acceleration and
  // jerk at both ends.
  const double b = 3 / config_["planar_peak_phase"].as<double>() - 2;
  const double a = std::clamp(1 - std::pow(1 - u, b) *
                                      (1 + b * u + b * (b + 1) * u * u / 2 +
                                       b * (b + 1) * (b + 2) * u * u * u / 6),
                              0., 1.);
  Transform flat = Transform::Identity();
  flat.translation() = (1 - a) * p.before[p.swing].translation() +
                       a * p.after[p.swing].translation();
  const double y0 = yaw(p.before[p.swing].linear()),
               dyaw = wrap(yaw(p.after[p.swing].linear()) - y0);
  flat.linear() = yawRotation(y0 + a * dyaw).toRotationMatrix();
  const double lift = 64 * std::pow(u, 3) * std::pow(1 - u, 3),
               swingPitch = config_["swing_pitch"].as<double>();
  const double flyingPitch =
      time <= p.swingStart ? takeoff
      : u < .4             ? (1 - smoothPhase(u / .4)) * p.liftOffPitch +
                     smoothPhase(u / .4) * swingPitch
               : (1 - smoothPhase((u - .4) / .6)) * swingPitch +
                     smoothPhase((u - .4) / .6) * p.heelPitch;
  out[p.swing] = rolled(flat, p.swing, flyingPitch, lift);
  const double rollHeight =
      out[p.swing].translation().z() - flat.translation().z();
  out[p.swing].translation().z() +=
      std::max(0., p.clearance - rollHeight) * lift;
  return out;
}
Eigen::Vector3d FootTrajectory::pelvis(double height) const {
  Eigen::Vector2d center =
      (feet[0].translation() + feet[1].translation()).head<2>() / 2;
  if (step) {
    const auto &p = *step;
    const double duration = p.end - p.start,
                 u = std::clamp((time - p.start) / duration, 0., 1.);
    const Eigen::Vector2d before =
        (p.before[0].translation() + p.before[1].translation()).head<2>() / 2;
    const Eigen::Vector2d after =
        (p.after[0].translation() + p.after[1].translation()).head<2>() / 2;
    center = (2 * u * u * u - 3 * u * u + 1) * before +
             (-2 * u * u * u + 3 * u * u) * after +
             (u * u * u - 2 * u * u + u) * duration * p.startVelocity +
             (u * u * u - u * u) * duration * p.endVelocity;
  }
  return {center.x(), center.y(), height};
}
double FootTrajectory::heading() const {
  const auto sampled = sample();
  const double a = yaw(sampled[0].linear()), b = yaw(sampled[1].linear());
  return std::atan2(std::sin(a) + std::sin(b), std::cos(a) + std::cos(b));
}
void FootTrajectory::rebase(const Eigen::Vector3d &offset) {
  for (auto &f : feet)
    f.translation() -= offset;
  if (step)
    for (int f = 0; f < 2; ++f) {
      step->before[f].translation() -= offset;
      step->after[f].translation() -= offset;
    }
}
} // namespace igris_c_inference::kinematic
