#pragma once

#include "ContactPoseSolver.h"
#include "FootTrajectory.h"
#include "VelocityFootstepPlanner.h"

#include <filesystem>

namespace igris_c_inference::kinematic {

class WalkingGenerator {
public:
  WalkingGenerator(const std::filesystem::path &generator_path,
                   const std::filesystem::path &planner_path,
                   const RobotConfig &robot);
  void reset();
  const Pose &advance(const Eigen::Vector3d &velocity, double dt,
                      Eigen::Vector3d &origin_shift);
  const RobotModel &model() const { return model_; }
  int pelvisBody() const { return solver_.pelvisBody(); }

private:
  YAML::Node config_;
  RobotModel model_;
  ContactPoseSolver solver_;
  FootTrajectory trajectory_;
  footstep::VelocityFootstepPlanner planner_;
  Pose initial_pose_, pose_;
  Eigen::Vector2d initial_offset_, offset_;
  double nominal_height_, minimum_height_, height_, initial_height_;
  double step_duration_, knee_transition_;
  footstep::ContactId next_swing_ = footstep::ContactId::LeftFoot;
  bool walking_ = false;
};

} // namespace igris_c_inference::kinematic
