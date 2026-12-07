#pragma once

#include "modules/motion_generator/kinematic/StandingPattern.h"
#include "modules/motion_generator/kinematic/WalkingPattern.h"

namespace igris_c_inference::kinematic {

class KinematicGenerator {
public:
  enum class Mode { Standing, Walking, Transition };

  KinematicGenerator(const std::filesystem::path &generator_path,
                     const RobotConfig &robot, const std::string &torso,
                     const std::vector<std::string> &waist_joints,
                     bool load_standing_seeds = true);
  void reset();
  void cancelPendingStep() { pending_velocity_.setZero(); }
  const Pose &
  advance(const Eigen::Vector3d &velocity,
          const std::optional<Eigen::Quaterniond> &torso,
          std::optional<double> height_target, double dt, double waist_rate,
          Eigen::Vector3d &origin_shift,
          std::optional<StandingCommand> standing_command = std::nullopt);
  Mode mode() const { return mode_; }
  // A closing step in Transition also runs the gait.
  bool walking() const { return walking_.active(); }
  StandingPattern &standing() { return standing_; }
  const StandingPattern &standing() const { return standing_; }
  const LegIKSolution &state() const { return state_; }
  const WaistIK &waist() const { return waist_; }
  const RobotModel &model() const { return model_; }
  int pelvisBody() const { return walking_.pelvisBody(); }

private:
  bool solveWalkingSample(const WalkingPattern::Sample &sample,
                          const std::optional<Eigen::Quaterniond> &torso,
                          double waist_change);

  YAML::Node config_;
  RobotModel model_;
  RobotModel::DataPtr data_;
  WalkingPattern walking_;
  WaistIK waist_;
  StandingPattern standing_;
  LegIKSolution initial_, state_;
  Eigen::Vector3d pending_velocity_ = Eigen::Vector3d::Zero();
  Mode mode_ = Mode::Standing;
};

} // namespace igris_c_inference::kinematic
