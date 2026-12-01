#pragma once
#include "RobotModel.h"
#include "igris_c_inference/core/config.hpp"

#include <array>
#include <yaml-cpp/yaml.h>

namespace igris_c_inference::kinematic {
struct ContactPoseProblem {
  std::array<Transform, 2> feet;
  Eigen::Vector3d pelvis;
  Eigen::Matrix3d rotation{Eigen::Matrix3d::Identity()};
  Eigen::Vector2d kneeWeights{Eigen::Vector2d::Ones()};
  double minimumHeight{0};
};
struct ContactPoseSolution {
  Pose pose;
  Eigen::Vector2d offset{Eigen::Vector2d::Zero()};
  double height{0}, positionError{0}, orientationError{0};
  int iterations{0};
  bool converged{false};
};
// Bounded geometric IK. Joint chains, reference bounds and sole frames are
// model/config data.
class ContactPoseSolver {
public:
  ContactPoseSolver(const RobotModel &model, const YAML::Node &rig,
                    const YAML::Node &options, const RobotConfig &robot);
  ContactPoseSolution solve(const ContactPoseProblem &problem,
                            const Pose &previous, const Eigen::Vector2d &offset,
                            double height);
  int pelvisBody() const { return pelvis_; }
  const std::array<RobotModel::FrameInfo, 2> &contacts() const { return feet_; }
  Pose defaultPose() const { return initial_; }

private:
  const RobotModel &model_;
  RobotModel::DataPtr data_;
  YAML::Node options_;
  double positionTolerance_, orientationTolerance_;
  int pelvis_;
  std::array<RobotModel::FrameInfo, 2> feet_;
  std::vector<int> joints_;
  std::array<int, 2> knees_;
  Eigen::VectorXd low_, high_;
  Pose initial_;
};
} // namespace igris_c_inference::kinematic
