#include "modules/motion_generator/kinematic/WalkingPattern.h"

#include <stdexcept>

namespace igris_c_inference::kinematic {
namespace {

FootTrajectory::Feet standingFeet(double width) {
  FootTrajectory::Feet feet{Transform::Identity(), Transform::Identity()};
  feet[0].translation().y() = width / 2;
  feet[1].translation().y() = -width / 2;
  return feet;
}

YAML::Node loadPlanner(const YAML::Node &settings, const LegIK &solver,
                       double foot_width) {
  auto planner = YAML::Clone(settings);
  for (const char *key : {"min_foot_width", "max_foot_width", "max_step_length",
                          "max_foot_torso_yaw"}) {
    const double value = planner[key].as<double>();
    if (!std::isfinite(value) || value <= 0)
      throw std::runtime_error("Invalid kinematic planner setting: " +
                               std::string(key));
  }
  if (!std::isfinite(foot_width) ||
      planner["min_foot_width"].as<double>() > foot_width ||
      planner["max_foot_width"].as<double>() < foot_width)
    throw std::runtime_error("Kinematic planner and gait foot widths disagree");
  const auto velocity = planner["max_velocity"];
  if (!velocity.IsSequence() || velocity.size() != 3)
    throw std::runtime_error(
        "Kinematic planner requires three velocity limits");
  for (const auto &axis : velocity)
    if (!std::isfinite(axis.as<double>()) || axis.as<double>() <= 0)
      throw std::runtime_error("Invalid kinematic planner velocity limit");
  const Eigen::Vector2d sole =
      solver.contacts()[0].halfExtent.cwiseMax(solver.contacts()[1].halfExtent);
  planner["foot_width"] = foot_width;
  planner["sole_half_extent"].push_back(sole.x());
  planner["sole_half_extent"].push_back(sole.y());
  return planner;
}

} // namespace

WalkingPattern::WalkingPattern(const RobotModel &model, const YAML::Node &rig,
                               const YAML::Node &walking,
                               const RobotConfig &robot)
    : ik_(model, rig, walking["ik"], robot, LegIK::PelvisMode::Adjustable),
      trajectory_(walking["trajectory"], {ik_.contacts()[0].halfExtent.x(),
                                          ik_.contacts()[1].halfExtent.x()}),
      planner_(loadPlanner(walking["planner"], ik_,
                           walking["trajectory"]["foot_width"].as<double>())),
      nominal_height_(walking["trajectory"]["pelvis_height"].as<double>()),
      minimum_height_(walking["ik"]["min_pelvis_height"].as<double>()),
      step_duration_(walking["trajectory"]["step_time"].as<double>()),
      foot_width_(walking["trajectory"]["foot_width"].as<double>()),
      knee_transition_(walking["trajectory"]["knee_transition"].as<double>()) {
  const auto trajectory = walking["trajectory"];
  for (const auto &foot : ik_.contacts())
    if ((foot.halfExtent.array() <= 0).any())
      throw std::runtime_error("Contact frames need positive sole dimensions");
  for (const auto &entry : trajectory)
    if (!std::isfinite(entry.second.as<double>()))
      throw std::runtime_error("Non-finite kinematic trajectory setting");
  if (step_duration_ <= trajectory["double_support"].as<double>() ||
      trajectory["double_support"].as<double>() <= 0 ||
      trajectory["start_transfer"].as<double>() <= 0 ||
      trajectory["planar_peak_phase"].as<double>() < 0.1 ||
      trajectory["planar_peak_phase"].as<double>() > 0.5 ||
      trajectory["heel_lift_start"].as<double>() < 0 ||
      trajectory["heel_lift_start"].as<double>() >= 1 ||
      trajectory["heel_settle_fraction"].as<double>() <= 0 ||
      trajectory["foot_roll_speed"].as<double>() <= 0 ||
      trajectory["swing_height"].as<double>() < 0 ||
      !std::isfinite(minimum_height_) || minimum_height_ <= 0 ||
      nominal_height_ < minimum_height_ ||
      nominal_height_ > walking["ik"]["max_pelvis_height"].as<double>() ||
      knee_transition_ <= 0 || knee_transition_ > 0.5)
    throw std::runtime_error(
        "Invalid walking trajectory or pelvis height bounds");

  reset();
}

void WalkingPattern::reset() {
  trajectory_.reset(standingFeet(foot_width_));
  next_swing_ = footstep::ContactId::LeftFoot;
}

LegIKSolution WalkingPattern::initialStance() {
  LegIKProblem problem{feet(), {0, 0, nominal_height_}};
  problem.minimumHeight = minimum_height_;
  const auto standing = ik_.solve(problem, ik_.defaultPose(),
                                  Eigen::Vector2d::Zero(), nominal_height_);
  if (!standing.converged)
    throw std::runtime_error("Kinematic initial standing pose is unreachable");
  return standing;
}

std::optional<WalkingPattern::Sample>
WalkingPattern::sample(const Eigen::Vector3d &velocity, double dt) {
  // Only commit the trajectory once both the leg and landing checks pass.
  auto next = trajectory_;
  next.advanceBoundary();
  const bool closed = stopping() && !next.step;
  const auto command =
      planner_.update({velocity,
                       {next.feet, next.heading(), step_duration_},
                       dt,
                       active() && !closed,
                       next_swing_});
  if (!active() && !command)
    return std::nullopt;

  std::optional<footstep::ContactId> new_swing;
  if (!next.step && command) {
    next.begin(command, velocity);
    new_swing = command->swing;
  } else if (!next.step && !closed) {
    next.begin(std::nullopt, Eigen::Vector3d::Zero());
  }
  const double heading = next.heading();
  LegIKProblem problem{next.sample(), next.pelvis(nominal_height_)};
  problem.rotation = yawRotation(heading).toRotationMatrix();
  problem.minimumHeight = minimum_height_;
  double torso_blend = closed ? 0. : 1.;
  if (next.step) {
    const auto &step = *next.step;
    const double phase = (next.time - step.start) / (step.end - step.start);
    problem.kneeWeights[step.swing] =
        1 - smoothPhase(phase / knee_transition_) +
        smoothPhase((phase - (1 - knee_transition_)) / knee_transition_);
    if (step.starting)
      problem.kneeWeights *= smoothPhase(phase / knee_transition_);
    torso_blend = step.stopping ? 1. - smoothPhase(phase) : 1.;
  }

  return Sample{std::move(next),    new_swing, closed,
                std::move(problem), heading,   torso_blend};
}

LegIKSolution WalkingPattern::solve(const Sample &sample,
                                    const LegIKSolution &previous) {
  return ik_.solve(sample.target, previous.pose, previous.offset,
                   previous.height);
}

void WalkingPattern::accept(Sample &&sample, double dt,
                            const Eigen::Vector3d &origin_shift) {
  if (sample.new_swing)
    next_swing_ = footstep::opposite(*sample.new_swing);
  if (sample.closed)
    sample.trajectory.rebase(origin_shift);
  sample.trajectory.time += dt;
  trajectory_ = std::move(sample.trajectory);
}

} // namespace igris_c_inference::kinematic
