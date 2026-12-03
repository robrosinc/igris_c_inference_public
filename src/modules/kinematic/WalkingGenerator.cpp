#include "WalkingGenerator.h"

#include <stdexcept>

namespace igris_c_inference::kinematic {
namespace {

FootTrajectory::Feet standingFeet(double width) {
  FootTrajectory::Feet feet{Transform::Identity(), Transform::Identity()};
  feet[0].translation().y() = width / 2;
  feet[1].translation().y() = -width / 2;
  return feet;
}

YAML::Node loadPlanner(const std::filesystem::path &path,
                       const ContactPoseSolver &solver, double foot_width) {
  auto config = YAML::LoadFile(path.string());
  const auto planner = config["planner"];
  for (const char *key : {"foot_width", "min_foot_width", "max_foot_width",
                          "max_step_length", "max_foot_torso_yaw"}) {
    const double value = planner[key].as<double>();
    if (!std::isfinite(value) || value <= 0)
      throw std::runtime_error("Invalid kinematic planner setting: " +
                               std::string(key));
  }
  if (planner["foot_width"].as<double>() != foot_width ||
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
  config["sole_half_extent"].push_back(sole.x());
  config["sole_half_extent"].push_back(sole.y());
  return config;
}

} // namespace

WalkingGenerator::WalkingGenerator(const std::filesystem::path &generator_path,
                                   const std::filesystem::path &planner_path,
                                   const RobotConfig &robot)
    : config_(YAML::LoadFile(generator_path.string())),
      model_((generator_path.parent_path() / config_["model"].as<std::string>())
                 .string()),
      solver_(model_, config_["rig"], config_["kinematic"], robot),
      trajectory_(config_["trajectory"],
                  {solver_.contacts()[0].halfExtent.x(),
                   solver_.contacts()[1].halfExtent.x()}),
      planner_(loadPlanner(planner_path, solver_,
                           config_["trajectory"]["foot_width"].as<double>())),
      nominal_height_(config_["trajectory"]["pelvis_height"].as<double>()),
      minimum_height_(config_["kinematic"]["min_pelvis_height"].as<double>()),
      step_duration_(config_["trajectory"]["step_time"].as<double>()),
      knee_transition_(config_["kinematic"]["knee_transition"].as<double>()) {
  const auto t = config_["trajectory"], k = config_["kinematic"];
  for (const auto &foot : solver_.contacts())
    if ((foot.halfExtent.array() <= 0).any())
      throw std::runtime_error("Contact frames need positive sole dimensions");
  for (const auto &entry : t)
    if (!std::isfinite(entry.second.as<double>()))
      throw std::runtime_error("Non-finite kinematic trajectory setting");
  for (const auto &entry : k)
    if (entry.first.as<std::string>() != "joint_limits" &&
        !std::isfinite(entry.second.as<double>()))
      throw std::runtime_error("Non-finite kinematic solver setting");

  if (step_duration_ <= t["double_support"].as<double>() ||
      t["double_support"].as<double>() <= 0 ||
      t["start_transfer"].as<double>() <= 0 ||
      t["planar_peak_phase"].as<double>() < 0.1 ||
      t["planar_peak_phase"].as<double>() > 0.5 ||
      t["heel_lift_start"].as<double>() < 0 ||
      t["heel_lift_start"].as<double>() >= 1 ||
      t["heel_settle_fraction"].as<double>() <= 0 ||
      t["foot_roll_speed"].as<double>() <= 0 ||
      t["swing_height"].as<double>() < 0 || minimum_height_ <= 0 ||
      nominal_height_ < minimum_height_ ||
      nominal_height_ > k["max_pelvis_height"].as<double>() ||
      k["pelvis_xy_adjustment"].as<double>() < 0 ||
      k["knee_weight"].as<double>() < 0 ||
      k["joint_regularization"].as<double>() < 0 ||
      k["pelvis_position_weight"].as<double>() < 0 ||
      k["lateral_pelvis_scale"].as<double>() < 0 ||
      k["lateral_pelvis_scale"].as<double>() > 1 || knee_transition_ <= 0 ||
      knee_transition_ > 0.5 || k["max_iterations"].as<int>() <= 0 ||
      k["max_iterations"].as<int>() > 100)
    throw std::runtime_error(
        "Invalid kinematic timing, trajectory or IK bounds");

  ContactPoseProblem problem{standingFeet(t["foot_width"].as<double>()),
                             {0, 0, nominal_height_}};
  problem.minimumHeight = minimum_height_;
  const auto standing = solver_.solve(problem, solver_.defaultPose(),
                                      Eigen::Vector2d::Zero(), nominal_height_);
  if (!standing.converged)
    throw std::runtime_error("Kinematic initial standing pose is unreachable");
  initial_pose_ = standing.pose;
  initial_offset_ = standing.offset;
  initial_height_ = standing.height;
  reset();
}

void WalkingGenerator::reset() {
  trajectory_.reset(
      standingFeet(config_["trajectory"]["foot_width"].as<double>()));
  pose_ = initial_pose_;
  offset_ = initial_offset_;
  height_ = initial_height_;
  next_swing_ = footstep::ContactId::LeftFoot;
  walking_ = false;
}

const Pose &WalkingGenerator::advance(const Eigen::Vector3d &velocity,
                                      double dt,
                                      Eigen::Vector3d &origin_shift) {
  origin_shift.setZero();
  // Keep an accepted landing fixed until the step completes. An unreachable
  // sample rolls the trajectory back so the next tick can retry it.
  const auto saved = trajectory_;
  trajectory_.advanceBoundary();
  const bool stopped = saved.step && saved.step->stopping && !trajectory_.step;
  const bool was_walking = walking_ && !stopped;
  const auto plan = planner_.update(
      {velocity,
       {trajectory_.feet, trajectory_.heading(), step_duration_},
       dt,
       was_walking,
       next_swing_});
  const bool starting_step = !trajectory_.step && plan.has_value();
  if (starting_step)
    trajectory_.begin(plan, velocity);
  else if (!trajectory_.step && was_walking)
    trajectory_.begin(std::nullopt, Eigen::Vector3d::Zero());

  if (!trajectory_.step && !saved.step)
    return pose_;
  ContactPoseProblem problem{trajectory_.sample(),
                             trajectory_.pelvis(nominal_height_)};
  problem.rotation = yawRotation(trajectory_.heading()).toRotationMatrix();
  problem.minimumHeight = minimum_height_;
  if (trajectory_.step) {
    const auto &step = *trajectory_.step;
    const double phase =
        (trajectory_.time - step.start) / (step.end - step.start);
    problem.kneeWeights[step.swing] =
        1 - smoothPhase(phase / knee_transition_) +
        smoothPhase((phase - (1 - knee_transition_)) / knee_transition_);
  }
  const auto solved = solver_.solve(problem, pose_, offset_, height_);
  if (!solved.converged) {
    trajectory_ = saved;
    return pose_;
  }

  pose_ = solved.pose;
  offset_ = solved.offset;
  height_ = solved.height;
  walking_ = trajectory_.step.has_value();
  if (starting_step)
    next_swing_ = footstep::opposite(plan->swing);
  if (stopped) {
    origin_shift = pose_.head<3>();
    origin_shift.z() = 0;
    trajectory_.rebase(origin_shift);
    pose_.head<3>() -= origin_shift;
  }
  trajectory_.time += dt;
  return pose_;
}

} // namespace igris_c_inference::kinematic
