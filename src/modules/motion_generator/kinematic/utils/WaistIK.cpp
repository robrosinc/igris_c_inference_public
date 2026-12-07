#include "modules/motion_generator/kinematic/utils/WaistIK.h"

#include <Eigen/Cholesky>
#include <stdexcept>

namespace igris_c_inference::kinematic {

WaistIK::WaistIK(const RobotModel &model, const RobotConfig &robot,
                 const std::string &torso, int pelvis,
                 const std::vector<std::string> &joints)
    : model_(model), pelvis_(pelvis) {
  if (joints.size() != addresses_.size())
    throw std::runtime_error("Expected waist yaw, roll and pitch");
  const std::array<Eigen::Vector3d, 3> axes{Eigen::Vector3d::UnitZ(),
                                            Eigen::Vector3d::UnitX(),
                                            Eigen::Vector3d::UnitY()};
  int parent = model.body(torso);
  for (std::size_t i = 0; i < addresses_.size(); ++i) {
    const auto &joint = model.jointInfo(model.joint(joints[i]));
    const auto &body = model.bodyInfo(joint.body);
    if (joint.type != RobotModel::JointType::Hinge || !joint.limited ||
        body.parent != parent || body.joints.size() != 1 ||
        !joint.axis.isApprox(axes[i]) ||
        !body.orientation.isApprox(Eigen::Quaterniond::Identity()))
      throw std::runtime_error("Expected a Z-X-Y torso-to-pelvis chain");
    const auto &deployment = robot.jointByModelName(joint.name);
    addresses_[i] = joint.positionIndex;
    rest_[i] = joint.reference;
    lower_[i] = std::max(joint.lower, deployment.position_min);
    upper_[i] = std::min(joint.upper, deployment.position_max);
    parent = joint.body;
  }
  if (parent != pelvis || (lower_.array() > upper_.array()).any())
    throw std::runtime_error("Invalid waist chain or bounds");
}

Eigen::Vector3d WaistIK::solve(const Eigen::Matrix3d &target) const {
  const Eigen::Vector3d exact(std::atan2(-target(0, 1), target(1, 1)),
                              std::asin(std::clamp(target(2, 1), -1., 1.)),
                              std::atan2(-target(2, 0), target(2, 2)));
  Eigen::Vector3d result = exact + rest_;
  if ((result.array() >= lower_.array()).all() &&
      (result.array() <= upper_.array()).all())
    return result;

  const auto residual = [&](const Eigen::Vector3d &value) {
    const Eigen::Vector3d angles = value - rest_;
    const Eigen::Matrix3d waist =
        (yawRotation(angles.x()) *
         Eigen::AngleAxisd(angles.y(), Eigen::Vector3d::UnitX()) *
         Eigen::AngleAxisd(angles.z(), Eigen::Vector3d::UnitY()))
            .toRotationMatrix();
    return logSO3(waist * target.transpose());
  };
  result = result.cwiseMax(lower_).cwiseMin(upper_);
  for (int iteration = 0; iteration < 12; ++iteration) {
    const Eigen::Vector3d error = residual(result);
    Eigen::Matrix3d jacobian;
    for (int axis = 0; axis < 3; ++axis) {
      Eigen::Vector3d sample = result;
      sample[axis] += 1e-6;
      jacobian.col(axis) = (residual(sample) - error) / 1e-6;
    }
    const Eigen::Vector3d delta =
        -(jacobian.transpose() * jacobian + 1e-6 * Eigen::Matrix3d::Identity())
             .ldlt()
             .solve(jacobian.transpose() * error);
    bool improved = false;
    for (double scale : {1., .5, .25, .125, .0625}) {
      const Eigen::Vector3d trial =
          (result + scale * delta).cwiseMax(lower_).cwiseMin(upper_);
      if (residual(trial).squaredNorm() < error.squaredNorm()) {
        result = trial;
        improved = true;
        break;
      }
    }
    if (!improved || delta.norm() < 1e-7)
      break;
  }
  return result;
}

void WaistIK::apply(Pose &pose, const Transform &pelvis,
                    const Eigen::Quaterniond &torso, const Pose &previous,
                    double maxChange, RobotModel::Data *data) const {
  const auto target =
      (yawRotation(yaw(pelvis.linear())) * torso).toRotationMatrix();
  applyJoints(pose, pelvis, solve(target.transpose() * pelvis.linear()),
              previous, maxChange, data);
}

void WaistIK::applyJoints(Pose &pose, const Transform &pelvis,
                          Eigen::Vector3d waist, const Pose &previous,
                          double maxChange, RobotModel::Data *data,
                          std::optional<double> world_heading) const {
  const auto setJoint = [&](int i, double goal) {
    const int address = addresses_[i];
    const double last = previous[address];
    goal = std::clamp(goal, lower_[i], upper_[i]);
    pose[address] =
        std::clamp(last + std::clamp(goal - last, -maxChange, maxChange),
                   lower_[i], upper_[i]);
  };
  setJoint(1, waist.y());
  setJoint(2, waist.z());
  if (world_heading) {
    // Invert the torso-to-pelvis Z-X-Y chain using the achievable pitch and
    // roll. The remaining joint subtracts its angle from the vertical twist.
    const auto tilt = Eigen::Quaterniond(pelvis.linear()) *
                      Eigen::AngleAxisd(rest_.z() - pose[addresses_[2]],
                                        Eigen::Vector3d::UnitY()) *
                      Eigen::AngleAxisd(rest_.y() - pose[addresses_[1]],
                                        Eigen::Vector3d::UnitX());
    waist.x() = rest_.x() + wrap(verticalTwist(tilt) - *world_heading);
  }
  setJoint(0, waist.x());
  pose.head<3>().setZero();
  setQuaternion(pose, Eigen::Quaterniond::Identity());
  model_.forward(data, pose);
  const Transform root = pelvis * model_.transform(data, pelvis_).inverse();
  pose.head<3>() = root.translation();
  setQuaternion(pose, Eigen::Quaterniond(root.linear()));
}

} // namespace igris_c_inference::kinematic
