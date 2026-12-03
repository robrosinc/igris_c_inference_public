#pragma once

#include "Footstep.h"

#include <optional>
#include <yaml-cpp/yaml.h>

namespace igris_c_inference::kinematic::footstep {
class VelocityFootstepPlanner {
public:
  explicit VelocityFootstepPlanner(const YAML::Node &config)
      : config_(config) {}
  std::optional<FootstepCommand> update(const PlannerContext &context);

private:
  using Feet = Eigen::Matrix<double, 2, 3>;
  bool overlap(const Feet &feet) const;
  YAML::Node config_;
  double heading_{0};
};
} // namespace igris_c_inference::kinematic::footstep
