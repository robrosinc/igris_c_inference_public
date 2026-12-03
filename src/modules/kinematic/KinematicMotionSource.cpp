#include "WalkingGenerator.h"

#include "igris_c_inference/modules/policy/RlEnvModule.h"
#include "igris_c_inference/modules/policy/mdp/commands/utils/MotionReferenceSource.h"
#include "igris_c_inference/modules/policy/utils/YamlConfig.h"

#include <Eigen/Cholesky>

#include <deque>
#include <optional>

namespace igris_c_inference::policy::command {
namespace {

using namespace kinematic;

class KinematicMotionSource final : public MotionReferenceSource {
public:
  KinematicMotionSource(const YAML::Node &params, const FactoryContext &context,
                        const std::string &where)
      : generator_(std::filesystem::path(context.profileDirectory) /
                       yaml::required<std::string>(params, "generator", where),
                   std::filesystem::path(context.profileDirectory) /
                       yaml::required<std::string>(params, "planner", where),
                   context.env.robotConfig()),
        model_(generator_.model()), data_(model_.makeData()),
        torso_name_(yaml::required<std::string>(params, "torso_body", where)),
        torso_(model_.body(torso_name_)), pelvis_(generator_.pelvisBody()),
        velocity_(yaml::required<std::string>(params, "velocity", where)),
        upper_timeout_(yaml::required<int>(params, "upper_timeout_ms", where)),
        yaw_limit_(yaml::required<double>(params, "torso_yaw_limit", where)),
        upper_rate_(yaml::required<double>(params, "upper_rate", where)),
        dt_(1.0 / context.policyHz) {
    yaml::checkKeys(params,
                    {"generator", "planner", "torso_body", "waist_joints",
                     "velocity", "upper_timeout_ms", "torso_yaw_limit",
                     "upper_rate", "upper"},
                    where);
    if (upper_timeout_.count() <= 0 || !std::isfinite(yaw_limit_) ||
        yaw_limit_ < 0 || yaw_limit_ > std::acos(-1.0) ||
        !std::isfinite(upper_rate_) || upper_rate_ <= 0 || dt_ > 0.1)
      throw std::runtime_error(where + ": invalid upper limits or policy rate");

    const auto upper = params["upper"];
    if (!upper || !upper["type"] || upper["type"].as<std::string>() != "dds")
      throw std::runtime_error(where + ": upper source must be DDS");
    const auto dds_params = upper["params"];
    const auto input_names = yaml::readNames(
        dds_params["joint_names"], where + ".upper.params.joint_names");
    const auto input_anchor = dds_params["anchor_body"]
                                  ? dds_params["anchor_body"].as<std::string>()
                                  : "base_link";
    if (input_anchor != torso_name_)
      throw std::runtime_error(where + ": DDS anchor must match torso_body");

    const auto waist_names =
        yaml::readNames(params["waist_joints"], where + ".waist_joints");
    if (waist_names.size() != waist_.size())
      throw std::runtime_error(where + ": expected waist yaw, roll and pitch");
    const std::array<Eigen::Vector3d, 3> axes{Eigen::Vector3d::UnitZ(),
                                              Eigen::Vector3d::UnitX(),
                                              Eigen::Vector3d::UnitY()};
    int parent = torso_;
    for (std::size_t i = 0; i < waist_.size(); ++i) {
      const auto &joint = model_.jointInfo(model_.joint(waist_names[i]));
      const auto &body = model_.bodyInfo(joint.body);
      if (joint.type != RobotModel::JointType::Hinge || !joint.limited ||
          body.parent != parent || body.joints.size() != 1 ||
          !joint.axis.isApprox(axes[i]) ||
          !body.orientation.isApprox(Eigen::Quaterniond::Identity()))
        throw std::runtime_error(where +
                                 ": expected a Z-X-Y torso-to-pelvis chain");
      const auto &deployment =
          context.env.robotConfig().jointByModelName(joint.name);
      waist_[i] = joint.positionIndex;
      waist_rest_[i] = joint.reference;
      waist_min_[i] = std::max(joint.lower, deployment.position_min);
      waist_max_[i] = std::min(joint.upper, deployment.position_max);
      parent = joint.body;
    }
    if (parent != pelvis_ || (waist_min_.array() > waist_max_.array()).any())
      throw std::runtime_error(where + ": invalid waist chain or bounds");

    for (const auto &joint : context.env.robotConfig().joints) {
      joint_names_.push_back(joint.model_joint);
      const auto &rig_joint = model_.jointInfo(model_.joint(joint.model_joint));
      joint_addresses_.push_back(rig_joint.positionIndex);
      if (std::find(waist_.begin(), waist_.end(), rig_joint.positionIndex) !=
          waist_.end())
        continue;
      int body = rig_joint.body;
      while (body > 0 && body != pelvis_)
        body = model_.bodyInfo(body).parent;
      if (body == pelvis_)
        continue;
      const auto input =
          std::find(input_names.begin(), input_names.end(), joint.model_joint);
      if (input == input_names.end())
        throw std::runtime_error(where + ": missing upper joint " +
                                 joint.model_joint);
      const double low = rig_joint.limited
                             ? std::max(joint.position_min, rig_joint.lower)
                             : joint.position_min;
      const double high = rig_joint.limited
                              ? std::min(joint.position_max, rig_joint.upper)
                              : joint.position_max;
      if (low > high)
        throw std::runtime_error(where + ": empty upper joint bounds for " +
                                 joint.model_joint);
      upper_joints_.push_back(
          {rig_joint.positionIndex, input - input_names.begin(), low, high});
    }

    for (int id = 1; id < static_cast<int>(model_.bodies().size()); ++id)
      body_names_.push_back(model_.bodyInfo(id).name);
    upper_ = createMotionReferenceSource(upper, context, where + ".upper");
    upper_->configureResume(upper_timeout_, 1);
  }

  bool start() override { return upper_->start(); }
  void stop() override { upper_->stop(); }

  void reset() override {
    upper_->reset();
    generator_.reset();
    history_.clear();
    operator_epoch_.reset();
    torso_yaw_ = 0;
    torso_command_.setIdentity();
    previous_pose_.resize(0);
    sequence_ = 0;
  }

  bool waitUntilReady(std::size_t, std::chrono::milliseconds timeout) override {
    return upper_->waitUntilReady(1, timeout) &&
           !upper_->stale(Clock::now(), upper_timeout_);
  }

  bool stale(Clock::time_point, std::chrono::milliseconds) const override {
    return history_.empty();
  }

  void advance(const StepContext &, const PrepareContext &context,
               std::size_t frame_count) override {
    if (!context.preparedSignals)
      throw std::runtime_error("Kinematic motion requires a velocity command");
    const auto velocity = context.preparedSignals->find(velocity_);
    if (velocity == context.preparedSignals->end() ||
        velocity->second.value.size() != 3)
      throw std::runtime_error(
          "Kinematic motion requires three planar velocity values");

    std::vector<MotionReferenceFrame> upper_frames;
    const bool ready = upper_->frames(context.policyStep, 1, upper_frames);
    const bool fresh =
        ready &&
        Clock::now() - upper_frames.front().received_at <= upper_timeout_;
    const MotionReferenceFrame *input = fresh ? &upper_frames.front() : nullptr;
    Eigen::Vector3d command = Eigen::Vector3d::Zero();
    if (input) {
      command = velocity->second.value;
      updateTorso(*input);
    }

    Eigen::Vector3d origin_shift;
    Pose pose = generator_.advance(command, dt_, origin_shift);
    compose(pose, input);
    if (previous_pose_.size() != 0)
      previous_anchor_.translation() -= origin_shift;
    auto frame = buildFrame(pose);
    previous_pose_ = std::move(pose);
    if (history_.empty())
      history_.resize(frame_count - 1, frame);
    history_.push_back(std::move(frame));
    if (history_.size() > frame_count)
      history_.pop_front();
  }

  bool frames(uint64_t, std::size_t frame_count,
              std::vector<MotionReferenceFrame> &output) override {
    if (history_.size() < frame_count)
      return false;
    output.assign(history_.end() - frame_count, history_.end());
    return true;
  }

private:
  struct UpperJoint {
    int address;
    Eigen::Index input;
    double low, high;
  };

  void updateTorso(const MotionReferenceFrame &frame) {
    const auto anchor = std::find(frame.body_names.begin(),
                                  frame.body_names.end(), torso_name_);
    const auto &rotation =
        frame.world_from_body.at(anchor - frame.body_names.begin());
    const double raw_yaw = yaw(rotation.toRotationMatrix());
    if (operator_epoch_ != frame.stream_epoch) {
      operator_epoch_ = frame.stream_epoch;
      operator_heading_ = raw_yaw - torso_yaw_;
    }
    torso_yaw_ =
        std::clamp(wrap(raw_yaw - operator_heading_), -yaw_limit_, yaw_limit_);
    // Use the operator's tilt and bounded relative yaw in the walking frame.
    torso_command_ = yawRotation(torso_yaw_ - raw_yaw) * rotation;
  }

  Eigen::Vector3d solveWaist(const Eigen::Matrix3d &target) const {
    const Eigen::Vector3d exact(std::atan2(-target(0, 1), target(1, 1)),
                                std::asin(std::clamp(target(2, 1), -1., 1.)),
                                std::atan2(-target(2, 0), target(2, 2)));
    Eigen::Vector3d result = exact + waist_rest_;
    if ((result.array() >= waist_min_.array()).all() &&
        (result.array() <= waist_max_.array()).all())
      return result;

    const auto residual = [&](const Eigen::Vector3d &value) {
      const Eigen::Vector3d angles = value - waist_rest_;
      const Eigen::Matrix3d waist =
          (yawRotation(angles.x()) *
           Eigen::AngleAxisd(angles.y(), Eigen::Vector3d::UnitX()) *
           Eigen::AngleAxisd(angles.z(), Eigen::Vector3d::UnitY()))
              .toRotationMatrix();
      return logSO3(waist * target.transpose());
    };
    result = result.cwiseMax(waist_min_).cwiseMin(waist_max_);
    for (int iteration = 0; iteration < 12; ++iteration) {
      const Eigen::Vector3d error = residual(result);
      Eigen::Matrix3d jacobian;
      for (int axis = 0; axis < 3; ++axis) {
        Eigen::Vector3d sample = result;
        sample[axis] += 1e-6;
        jacobian.col(axis) = (residual(sample) - error) / 1e-6;
      }
      const Eigen::Vector3d delta = -(jacobian.transpose() * jacobian +
                                      1e-6 * Eigen::Matrix3d::Identity())
                                         .ldlt()
                                         .solve(jacobian.transpose() * error);
      bool improved = false;
      for (double scale : {1., .5, .25, .125, .0625}) {
        const Eigen::Vector3d trial =
            (result + scale * delta).cwiseMax(waist_min_).cwiseMin(waist_max_);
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

  void compose(Pose &pose, const MotionReferenceFrame *input) {
    model_.forward(data_.get(), pose);
    const auto pelvis = model_.transform(data_.get(), pelvis_);
    const Eigen::Matrix3d target =
        (yawRotation(yaw(pelvis.linear())) * torso_command_).toRotationMatrix();
    const Eigen::Vector3d waist =
        solveWaist(target.transpose() * pelvis.linear());
    const auto rate_limit = [&](int address, double goal) {
      const double last =
          previous_pose_.size() != 0 ? previous_pose_[address] : pose[address];
      return last +
             std::clamp(goal - last, -upper_rate_ * dt_, upper_rate_ * dt_);
    };
    for (std::size_t i = 0; i < waist_.size(); ++i)
      pose[waist_[i]] = std::clamp(rate_limit(waist_[i], waist[i]),
                                   waist_min_[i], waist_max_[i]);
    for (const auto &joint : upper_joints_) {
      const double goal = input ? input->joint_position[joint.input]
                          : previous_pose_.size() != 0
                              ? previous_pose_[joint.address]
                              : pose[joint.address];
      pose[joint.address] =
          std::clamp(rate_limit(joint.address, goal), joint.low, joint.high);
    }

    pose.head<3>().setZero();
    setQuaternion(pose, Eigen::Quaterniond::Identity());
    model_.forward(data_.get(), pose);
    const Transform root =
        pelvis * model_.transform(data_.get(), pelvis_).inverse();
    pose.head<3>() = root.translation();
    setQuaternion(pose, Eigen::Quaterniond(root.linear()));
  }

  MotionReferenceFrame buildFrame(const Pose &pose) {
    model_.forward(data_.get(), pose);
    const auto anchor = model_.transform(data_.get(), torso_);
    const auto inverse = anchor.inverse();
    MotionReferenceFrame frame;
    frame.sequence = ++sequence_;
    frame.anchor_body_name = torso_name_;
    frame.world_anchor_position = anchor.translation();
    frame.world_anchor_position_valid = true;
    frame.anchor_linear_velocity_valid = true;
    frame.anchor_angular_velocity_valid = true;
    frame.joint_names = joint_names_;
    frame.body_names = body_names_;
    frame.joint_position.resize(joint_names_.size());
    frame.joint_velocity = Eigen::VectorXd::Zero(joint_names_.size());
    for (std::size_t i = 0; i < joint_addresses_.size(); ++i) {
      const int address = joint_addresses_[i];
      frame.joint_position[i] = pose[address];
      if (previous_pose_.size() != 0)
        frame.joint_velocity[i] =
            (pose[address] - previous_pose_[address]) / dt_;
    }
    for (int id = 1; id <= static_cast<int>(body_names_.size()); ++id) {
      const auto body = model_.transform(data_.get(), id);
      frame.anchor_from_body_position.push_back(inverse * body.translation());
      frame.world_from_body.emplace_back(body.linear());
    }
    if (previous_pose_.size() != 0) {
      frame.anchor_linear_velocity =
          inverse.linear() *
          (anchor.translation() - previous_anchor_.translation()) / dt_;
      frame.anchor_angular_velocity =
          inverse.linear() *
          logSO3(anchor.linear() * previous_anchor_.linear().transpose()) / dt_;
    }
    previous_anchor_ = anchor;
    return frame;
  }

  WalkingGenerator generator_;
  const RobotModel &model_;
  RobotModel::DataPtr data_;
  std::string torso_name_;
  int torso_, pelvis_;
  std::string velocity_;
  std::chrono::milliseconds upper_timeout_;
  double yaw_limit_, upper_rate_, dt_;
  std::unique_ptr<MotionReferenceSource> upper_;
  std::array<int, 3> waist_;
  Eigen::Vector3d waist_rest_, waist_min_, waist_max_;
  std::vector<UpperJoint> upper_joints_;
  std::vector<std::string> joint_names_, body_names_;
  std::vector<int> joint_addresses_;
  std::deque<MotionReferenceFrame> history_;
  std::optional<uint64_t> operator_epoch_;
  double operator_heading_ = 0, torso_yaw_ = 0;
  Eigen::Quaterniond torso_command_ = Eigen::Quaterniond::Identity();
  Pose previous_pose_;
  Transform previous_anchor_ = Transform::Identity();
  uint64_t sequence_ = 0;
};

} // namespace

std::unique_ptr<MotionReferenceSource>
createKinematicMotionSource(const YAML::Node &params,
                            const FactoryContext &context,
                            const std::string &where) {
  return std::make_unique<KinematicMotionSource>(params, context, where);
}

} // namespace igris_c_inference::policy::command
