#pragma once

#include "core/config.hpp"
#include "modules/motion_generator/kinematic/utils/RobotModel.h"

#include <array>
#include <optional>

namespace igris_c_inference::kinematic {

class WaistIK {
public:
  WaistIK(const RobotModel &model, const RobotConfig &robot,
          const std::string &torso, int pelvis,
          const std::vector<std::string> &joints);

  const std::array<int, 3> &addresses() const { return addresses_; }
  double backwardPitch() const { return rest_.z() - upper_.z(); }
  double forwardPitch() const { return rest_.z() - lower_.z(); }

  void applyJoints(Pose &pose, const Transform &pelvis, Eigen::Vector3d joints,
                   const Pose &previous, double maxChange,
                   RobotModel::Data *data,
                   std::optional<double> world_heading = std::nullopt) const;
  double pitchReference() const { return rest_.z(); }
  void apply(Pose &pose, const Transform &pelvis,
             const Eigen::Quaterniond &torso, const Pose &previous,
             double maxChange, RobotModel::Data *data) const;

private:
  Eigen::Vector3d solve(const Eigen::Matrix3d &target) const;

  const RobotModel &model_;
  int pelvis_;
  std::array<int, 3> addresses_;
  Eigen::Vector3d rest_, lower_, upper_;
};

} // namespace igris_c_inference::kinematic
