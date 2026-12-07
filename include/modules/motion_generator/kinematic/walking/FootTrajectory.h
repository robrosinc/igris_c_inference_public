#pragma once
#include "modules/motion_generator/kinematic/utils/PoseMath.h"
#include "modules/motion_generator/kinematic/walking/FootstepPlanner.h"

#include <optional>
#include <yaml-cpp/yaml.h>

namespace igris_c_inference::kinematic {
class FootTrajectory {
public:
  using Feet = std::array<Transform, 2>;
  struct Step {
    Feet before, after;
    Eigen::Vector2d initialPitch;
    Eigen::Vector2d startVelocity, endVelocity;
    double start, end, swingStart, toePitch, heelPitch, liftOffPitch, clearance;
    int swing;
    bool stopping;
  };
  FootTrajectory(const YAML::Node &config, const Eigen::Vector2d &halfLengths);
  void reset(const Feet &feet);
  void advanceBoundary();
  void begin(const std::optional<footstep::FootstepCommand> &command,
             const Eigen::Vector3d &velocity);
  Feet sample() const;
  Eigen::Vector3d pelvis(double height) const;
  double heading() const;
  void rebase(const Eigen::Vector3d &offset);
  Feet feet;
  std::optional<Step> step;
  double time{0};

private:
  YAML::Node config_;
  Eigen::Vector2d halfLengths_, pitch_{Eigen::Vector2d::Zero()},
      centerVelocity_{Eigen::Vector2d::Zero()};
  bool first_{true};
  int nextSwing_{0};
  double boundaryTime_{0};
  Transform rolled(Transform flat, int side, double pitch,
                   double lift = 0) const;
};
double smoothPhase(double u);
} // namespace igris_c_inference::kinematic
