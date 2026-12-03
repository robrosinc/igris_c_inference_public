#pragma once

#include "modules/motion_generator/kinematic/utils/LegIK.h"
#include "modules/motion_generator/kinematic/walking/FootTrajectory.h"

namespace igris_c_inference::kinematic {

class WalkingPattern {
public:
  struct Sample {
    FootTrajectory trajectory;
    std::optional<footstep::ContactId> new_swing;
    bool closed;
    LegIKProblem target;
    double heading, torso_blend;
  };

  WalkingPattern(const RobotModel &model, const YAML::Node &rig,
                 const YAML::Node &walking, const RobotConfig &robot);
  void reset();
  LegIKSolution initialStance();
  std::optional<Sample> sample(const Eigen::Vector3d &velocity, double dt);
  LegIKSolution solve(const Sample &sample, const LegIKSolution &previous);
  void accept(Sample &&sample, double dt, const Eigen::Vector3d &origin_shift);

  bool active() const { return trajectory_.step.has_value(); }
  bool stopping() const { return active() && trajectory_.step->stopping; }
  const FootTrajectory::Feet &feet() const { return trajectory_.feet; }
  double heading() const { return trajectory_.heading(); }
  double nominalHeight() const { return nominal_height_; }
  int pelvisBody() const { return ik_.pelvisBody(); }

private:
  LegIK ik_;
  FootTrajectory trajectory_;
  footstep::FootstepPlanner planner_;
  double nominal_height_, minimum_height_, step_duration_, foot_width_,
      knee_transition_;
  footstep::ContactId next_swing_ = footstep::ContactId::LeftFoot;
};

} // namespace igris_c_inference::kinematic
