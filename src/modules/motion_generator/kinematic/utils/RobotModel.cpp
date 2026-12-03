#include "modules/motion_generator/kinematic/utils/RobotModel.h"

#include <rbdl/rbdl.h>
#include <stdexcept>
#include <unordered_map>
#include <yaml-cpp/yaml.h>

namespace igris_c_inference::kinematic {
namespace {
template <int Size>
Eigen::Matrix<double, Size, 1> vector(const YAML::Node &node) {
  if (!node.IsSequence() || node.size() != Size)
    throw std::runtime_error("Invalid kinematic model vector");
  Eigen::Matrix<double, Size, 1> result;
  for (int k = 0; k < Size; ++k)
    result[k] = node[k].as<double>();
  if (!result.allFinite())
    throw std::runtime_error("Non-finite kinematic model vector");
  return result;
}
RigidBodyDynamics::Math::SpatialTransform
spatial(const Eigen::Matrix3d &rotation, const Eigen::Vector3d &position) {
  return {rotation.transpose(), position};
}
} // namespace
struct RobotModel::Impl {
  RigidBodyDynamics::Model model;
  std::vector<JointInfo> joints;
  std::vector<BodyInfo> bodies;
  std::unordered_map<std::string, int> bodyNames, jointNames;
  std::vector<unsigned int> bodyIds, jointIds;
  std::vector<int> velocityIndices;
  std::unordered_map<std::string, FrameInfo> frames;
  Pose initial;
  int nq{0}, nv{0}, floating{-1};
};
struct RobotModel::Data {
  const Impl *owner;
  RigidBodyDynamics::Model model;
  Pose q;
  Eigen::MatrixXd jacobian;
  explicit Data(const Impl *source)
      : owner(source), model(source->model), q(Pose::Zero(model.q_size)),
        jacobian(6, model.qdot_size) {}
};
void RobotModel::DataDeleter::operator()(Data *data) const { delete data; }
RobotModel::~RobotModel() = default;
RobotModel::RobotModel(const std::string &path)
    : impl_(std::make_unique<Impl>()) {
  using namespace RigidBodyDynamics;
  const auto config = YAML::LoadFile(path);
  if (!config.IsMap() || !config["format"] ||
      config["format"].as<std::string>() != "kinematic_tree_v1" ||
      !config["bodies"].IsSequence())
    throw std::runtime_error("Unsupported kinematic model format: " + path);
  auto &m = *impl_;
  BodyInfo world;
  world.name = "world";
  world.parent = -1;
  m.bodies.push_back(std::move(world));
  m.bodyNames.emplace("world", 0);
  m.bodyIds.push_back(0);
  for (const auto &node : config["bodies"]) {
    BodyInfo body;
    body.name = node["name"].as<std::string>();
    const auto parent = m.bodyNames.find(node["parent"].as<std::string>());
    if (body.name.empty() || parent == m.bodyNames.end())
      throw std::runtime_error(
          "Kinematic bodies must have names and follow their parents");
    body.parent = parent->second;
    if (!m.bodyNames.emplace(body.name, m.bodies.size()).second)
      throw std::runtime_error("Kinematic bodies must have unique names");
    body.position = vector<3>(node["position"]);
    const auto quat = vector<4>(node["orientation"]);
    body.orientation = Eigen::Quaterniond(quat[0], quat[1], quat[2], quat[3]);
    if (std::abs(body.orientation.norm() - 1.) > 1e-8)
      throw std::runtime_error(
          "Kinematic body orientation must be a unit quaternion");
    body.orientation.normalize();
    auto parentId = m.bodyIds[body.parent];
    auto rotation = body.orientation.toRotationMatrix();
    Eigen::Vector3d position = body.position,
                    previous = Eigen::Vector3d::Zero();
    for (const auto &entry : node["joints"]) {
      JointInfo joint;
      joint.name = entry["name"].as<std::string>();
      joint.body = m.bodies.size();
      joint.positionIndex = m.nq;
      joint.velocityIndex = m.nv;
      if (joint.name.empty() ||
          !m.jointNames.emplace(joint.name, m.joints.size()).second)
        throw std::runtime_error("Kinematic joints must have unique names");
      const auto type = entry["type"].as<std::string>();
      if (type == "floating") {
        if (m.nq != 0 || body.parent != 0 || m.floating != -1 ||
            node["joints"].size() != 1)
          throw std::runtime_error(
              "A floating joint must be the sole joint of the first root body");
        joint.type = JointType::Floating;
        m.floating = m.joints.size();
        // Floating coordinates express the absolute root pose, including its
        // default transform.
        parentId = m.model.AddBody(0, Math::SpatialTransform(),
                                   Joint(JointTypeFloatingBase), Body());
        const int start = m.model.mJoints[parentId].q_index - 3;
        for (int k = 0; k < 6; ++k)
          m.velocityIndices.push_back(start + k);
        m.nq += 7;
        m.nv += 6;
      } else {
        if (type != "hinge" && type != "slide")
          throw std::runtime_error("Unsupported kinematic joint type: " + type);
        joint.type = type == "hinge" ? JointType::Hinge : JointType::Slide;
        joint.position = vector<3>(entry["position"]);
        joint.axis = vector<3>(entry["axis"]);
        joint.reference = entry["reference"].as<double>();
        if (std::abs(joint.axis.norm() - 1.) > 1e-8 ||
            !std::isfinite(joint.reference))
          throw std::runtime_error("Invalid kinematic joint axis or reference");
        joint.axis.normalize();
        if (entry["range"]) {
          const auto range = vector<2>(entry["range"]);
          joint.limited = true;
          joint.lower = range[0];
          joint.upper = range[1];
          if (joint.lower > joint.upper)
            throw std::runtime_error("Invalid kinematic joint range");
        }
        const auto frame = spatial(
            rotation, position + rotation * (joint.position - previous));
        const Joint rbdlJoint =
            type == "hinge"
                ? Joint(JointTypeRevolute, joint.axis)
                : Joint(Math::SpatialVector(0, 0, 0, joint.axis.x(),
                                            joint.axis.y(), joint.axis.z()));
        parentId = m.model.AddBody(parentId, frame, rbdlJoint, Body());
        m.velocityIndices.push_back(m.model.mJoints[parentId].q_index);
        ++m.nq;
        ++m.nv;
      }
      m.jointIds.push_back(parentId);
      body.joints.push_back(m.joints.size());
      m.joints.push_back(joint);
      previous = joint.position;
      position.setZero();
      rotation.setIdentity();
    }
    const auto bodyId = m.model.AddBody(
        parentId, spatial(rotation, position - rotation * previous),
        Joint(JointTypeFixed), Body(), body.name);
    m.bodyIds.push_back(bodyId);
    m.bodies.push_back(std::move(body));
  }
  if (!config["default_pose"].IsSequence() ||
      config["default_pose"].size() != static_cast<size_t>(m.nq))
    throw std::runtime_error(
        "Kinematic default pose does not match its joint layout");
  m.initial.resize(m.nq);
  for (int k = 0; k < m.nq; ++k)
    m.initial[k] = config["default_pose"][k].as<double>();
  if (m.model.q_size != static_cast<unsigned int>(m.nq) ||
      m.model.qdot_size != static_cast<unsigned int>(m.nv))
    throw std::runtime_error("Kinematic model coordinate count mismatch");
  validate(m.initial);
  for (const auto &entry : config["frames"]) {
    FrameInfo frame;
    frame.body = body(entry["body"].as<std::string>());
    frame.offset.translation() = vector<3>(entry["position"]);
    const auto q = vector<4>(entry["orientation"]);
    Eigen::Quaterniond rotation(q[0], q[1], q[2], q[3]);
    if (std::abs(rotation.norm() - 1) > 1e-8)
      throw std::runtime_error("Model frame requires a unit orientation");
    frame.offset.linear() = rotation.toRotationMatrix();
    if (entry["half_extent"]) {
      frame.halfExtent = vector<2>(entry["half_extent"]);
      if ((frame.halfExtent.array() <= 0).any())
        throw std::runtime_error("Invalid contact half extent");
    }
    if (!m.frames.emplace(entry["name"].as<std::string>(), frame).second)
      throw std::runtime_error("Duplicate model frame");
  }
}
RobotModel::DataPtr RobotModel::makeData() const {
  DataPtr data(new Data(impl_.get()));
  forward(data.get(), impl_->initial);
  return data;
}
int RobotModel::configurationSize() const { return impl_->nq; }
int RobotModel::velocitySize() const { return impl_->nv; }
const std::vector<RobotModel::JointInfo> &RobotModel::joints() const {
  return impl_->joints;
}
const RobotModel::JointInfo &RobotModel::jointInfo(int id) const {
  return impl_->joints.at(id);
}
const RobotModel::BodyInfo &RobotModel::bodyInfo(int id) const {
  return impl_->bodies.at(id);
}
const std::vector<RobotModel::BodyInfo> &RobotModel::bodies() const {
  return impl_->bodies;
}
Pose RobotModel::defaultPose() const { return impl_->initial; }
void RobotModel::validate(const Pose &q) const {
  if (q.size() != impl_->nq || !q.allFinite())
    throw std::runtime_error("Invalid model configuration");
  if (impl_->floating >= 0 &&
      q.segment<4>(jointInfo(impl_->floating).positionIndex + 3).norm() < 1e-12)
    throw std::runtime_error("Model root orientation must be nonzero");
}
void RobotModel::validate(const Data *data) const {
  if (!data || data->owner != impl_.get())
    throw std::runtime_error("Kinematic state belongs to a different model");
}
void RobotModel::forward(Data *data, const Pose &q) const {
  validate(data);
  validate(q);
  for (size_t k = 0; k < impl_->joints.size(); ++k) {
    const auto &joint = impl_->joints[k];
    const auto id = impl_->jointIds[k];
    const int internal = data->model.mJoints[id].q_index,
              p = joint.positionIndex;
    if (joint.type == JointType::Floating) {
      data->q.segment<3>(internal - 3) = q.segment<3>(p);
      const auto rotation =
          Eigen::Quaterniond(q[p + 3], q[p + 4], q[p + 5], q[p + 6])
              .normalized();
      data->model.SetQuaternion(
          id,
          RigidBodyDynamics::Math::Quaternion(rotation.x(), rotation.y(),
                                              rotation.z(), rotation.w()),
          data->q);
    } else
      data->q[internal] = q[p] - joint.reference;
  }
  RigidBodyDynamics::UpdateKinematicsCustom(data->model, &data->q, nullptr,
                                            nullptr);
}
int RobotModel::body(const std::string &name) const {
  const auto it = impl_->bodyNames.find(name);
  if (it == impl_->bodyNames.end())
    throw std::runtime_error("Unknown body " + name);
  return it->second;
}
int RobotModel::joint(const std::string &name) const {
  const auto it = impl_->jointNames.find(name);
  if (it == impl_->jointNames.end())
    throw std::runtime_error("Unknown joint " + name);
  return it->second;
}
Transform RobotModel::transform(Data *data, int body) const {
  validate(data);
  const auto id = impl_->bodyIds.at(body);
  Transform result = Transform::Identity();
  result.translation() = RigidBodyDynamics::CalcBodyToBaseCoordinates(
      data->model, data->q, id, Eigen::Vector3d::Zero(), false);
  result.linear() = RigidBodyDynamics::CalcBodyWorldOrientation(
                        data->model, data->q, id, false)
                        .transpose();
  return result;
}
Eigen::MatrixXd RobotModel::bodyJacobian(Data *data, int body) const {
  validate(data);
  data->jacobian.setZero();
  RigidBodyDynamics::CalcPointJacobian6D(
      data->model, data->q, impl_->bodyIds.at(body), Eigen::Vector3d::Zero(),
      data->jacobian, false);
  const Eigen::Matrix3d rotation = transform(data, body).linear().transpose();
  Eigen::MatrixXd result(6, impl_->nv);
  for (int k = 0; k < impl_->nv; ++k) {
    result.col(k).head<3>() =
        rotation * data->jacobian.col(impl_->velocityIndices[k]).tail<3>();
    result.col(k).tail<3>() =
        rotation * data->jacobian.col(impl_->velocityIndices[k]).head<3>();
  }
  return result;
}
const RobotModel::FrameInfo &RobotModel::frame(const std::string &name) const {
  return impl_->frames.at(name);
}
Transform RobotModel::frameTransform(Data *data, const FrameInfo &frame) const {
  return transform(data, frame.body) * frame.offset;
}
Eigen::MatrixXd RobotModel::frameJacobian(Data *data,
                                          const FrameInfo &frame) const {
  const auto r = transform(data, frame.body).linear().eval();
  const auto j = bodyJacobian(data, frame.body);
  Eigen::MatrixXd result(6, velocitySize());
  result.topRows(3) =
      r * (j.topRows(3) - skew(frame.offset.translation()) * j.bottomRows(3));
  result.bottomRows(3) = r * j.bottomRows(3);
  return result;
}
} // namespace igris_c_inference::kinematic
