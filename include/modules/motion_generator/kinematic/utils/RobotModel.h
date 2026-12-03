#pragma once
#include "modules/motion_generator/kinematic/utils/PoseMath.h"

#include <memory>
#include <string>
#include <vector>

namespace igris_c_inference::kinematic {
class RobotModel {
public:
  enum class JointType { Floating, Hinge, Slide };
  struct JointInfo {
    std::string name;
    JointType type;
    int body, positionIndex, velocityIndex;
    Eigen::Vector3d position{Eigen::Vector3d::Zero()},
        axis{Eigen::Vector3d::Zero()};
    double reference{0}, lower{0}, upper{0};
    bool limited{false};
  };
  struct BodyInfo {
    std::string name;
    int parent;
    Eigen::Vector3d position{Eigen::Vector3d::Zero()};
    Eigen::Quaterniond orientation{Eigen::Quaterniond::Identity()};
    std::vector<int> joints;
  };
  struct FrameInfo {
    int body;
    Transform offset{Transform::Identity()};
    Eigen::Vector2d halfExtent{Eigen::Vector2d::Zero()};
  };
  struct Data;
  struct DataDeleter {
    void operator()(Data *data) const;
  };
  using DataPtr = std::unique_ptr<Data, DataDeleter>;

  explicit RobotModel(const std::string &path);
  ~RobotModel();
  DataPtr makeData() const;
  int configurationSize() const;
  int velocitySize() const;
  const std::vector<JointInfo> &joints() const;
  const JointInfo &jointInfo(int id) const;
  const BodyInfo &bodyInfo(int id) const;
  const std::vector<BodyInfo> &bodies() const;
  Pose defaultPose() const;
  void forward(Data *data, const Pose &q) const;
  int body(const std::string &name) const;
  int joint(const std::string &name) const;
  Transform transform(Data *data, int body) const;
  Eigen::MatrixXd bodyJacobian(Data *data, int body) const;
  const FrameInfo &frame(const std::string &name) const;
  Transform frameTransform(Data *data, const FrameInfo &frame) const;
  Eigen::MatrixXd
  frameJacobian(Data *data,
                const FrameInfo &frame) const; // World linear, then angular.

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void validate(const Pose &q) const;
  void validate(const Data *data) const;
};
} // namespace igris_c_inference::kinematic
