#pragma once
#include "core/config.hpp"
#include "modules/motion_generator/kinematic/utils/RobotModel.h"

#include <array>
#include <optional>
#include <yaml-cpp/yaml.h>

namespace igris_c_inference::kinematic {
struct LegIKProblem {
  std::array<Transform, 2> feet;
  Eigen::Vector3d pelvis;
  Eigen::Matrix3d rotation{Eigen::Matrix3d::Identity()};
  Eigen::Vector2d kneeWeights{Eigen::Vector2d::Ones()};
  double minimumHeight{0};
};
struct LegIKSolution {
  Pose pose;
  Eigen::Vector2d offset{Eigen::Vector2d::Zero()};
  double height{0}, positionError{0}, orientationError{0};
  int iterations{0};
  bool converged{false};
};
// Bounded geometric IK. Joint chains, reference bounds and sole frames are
// model/config data.
class LegIK {
public:
  enum class PelvisMode { Adjustable, Fixed };
  LegIK(const RobotModel &model, const YAML::Node &rig,
        const YAML::Node &options, const RobotConfig &robot,
        PelvisMode pelvisMode);
  LegIKSolution solve(const LegIKProblem &problem, const Pose &previous,
                      const Eigen::Vector2d &offset, double height);
  int pelvisBody() const { return pelvis_; }
  const std::array<RobotModel::FrameInfo, 2> &contacts() const { return feet_; }
  double lower(int address) const { return low_[address]; }
  double upper(int address) const { return high_[address]; }
  Pose defaultPose() const { return initial_; }

private:
  struct WalkingOptions {
    double maxHeight, pelvisAdjustment, stanceKnee, kneeWeight,
        pelvisPositionWeight, lateralPelvisScale;
  };

  const RobotModel &model_;
  RobotModel::DataPtr data_;
  std::optional<WalkingOptions> walking_;
  double positionTolerance_, orientationTolerance_, jointRegularization_;
  int maxIterations_;
  int pelvis_;
  std::array<RobotModel::FrameInfo, 2> feet_;
  std::vector<int> joints_;
  std::array<int, 2> knees_;
  Eigen::VectorXd low_, high_;
  Pose initial_;
};
} // namespace igris_c_inference::kinematic
