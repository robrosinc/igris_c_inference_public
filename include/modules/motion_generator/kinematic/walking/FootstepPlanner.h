#pragma once

#include <Eigen/Geometry>
#include <array>
#include <optional>
#include <stdexcept>
#include <yaml-cpp/yaml.h>

namespace igris_c_inference::kinematic::footstep {
enum class ContactId { LeftFoot, RightFoot };
inline size_t contactIndex(ContactId contact) {
  switch (contact) {
  case ContactId::LeftFoot:
    return 0;
  case ContactId::RightFoot:
    return 1;
  }
  throw std::runtime_error("Unknown foot contact");
}
inline ContactId opposite(ContactId contact) {
  return contactIndex(contact) == 0 ? ContactId::RightFoot
                                    : ContactId::LeftFoot;
}
struct FootstepCommand {
  ContactId stance{ContactId::RightFoot}, swing{ContactId::LeftFoot};
  Eigen::Isometry3d stance_T_swing_target{Eigen::Isometry3d::Identity()};
};
struct ContactState {
  std::array<Eigen::Isometry3d, 2> world_T_contact{
      Eigen::Isometry3d::Identity(), Eigen::Isometry3d::Identity()};
  double facing{0}, nominalStepDuration{0};
};
struct PlannerContext {
  Eigen::Vector3d velocity;
  ContactState contacts;
  double dt;
  bool walking;
  ContactId nextSwing;
};
class FootstepPlanner {
public:
  explicit FootstepPlanner(const YAML::Node &config) : config_(config) {}
  std::optional<FootstepCommand> update(const PlannerContext &context);

private:
  using Feet = Eigen::Matrix<double, 2, 3>;
  bool overlap(const Feet &feet) const;
  YAML::Node config_;
  double heading_{0};
};
} // namespace igris_c_inference::kinematic::footstep
