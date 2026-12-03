#include "modules/motion_generator/kinematic/KinematicGenerator.h"

#include "modules/policy/RlEnvModule.h"
#include "modules/policy/mdp/commands/utils/MotionReferenceSource.h"
#include "modules/policy/utils/YamlConfig.h"

#include "igris_c_sdk/igris_c_msgs.hpp"
#include "igris_c_sdk/publisher.hpp"
#include "igris_c_sdk/subscriber.hpp"

#include <deque>
#include <mutex>
#include <optional>

namespace igris_c_inference::policy::command {
namespace {

using namespace kinematic;
using Joy = sensor_msgs::msg::dds_::Joy_;
constexpr char kPelvisHeightTag[] = "igris_c.pelvis_height.v1";

class KinematicMotionSource final : public MotionReferenceSource {
public:
  KinematicMotionSource(const YAML::Node &params, const FactoryContext &context,
                        const std::string &where)
      : generator_(
            std::filesystem::path(context.profileDirectory) /
                yaml::required<std::string>(params, "generator", where),
            context.env.robotConfig(),
            yaml::required<std::string>(params, "torso_body", where),
            yaml::readNames(params["waist_joints"], where + ".waist_joints")),
        model_(generator_.model()), data_(model_.makeData()),
        torso_name_(yaml::required<std::string>(params, "torso_body", where)),
        torso_(model_.body(torso_name_)), pelvis_(generator_.pelvisBody()),
        velocity_(yaml::required<std::string>(params, "velocity", where)),
        upper_timeout_(yaml::required<int>(params, "upper_timeout_ms", where)),
        yaw_limit_(yaml::required<double>(params, "torso_yaw_limit", where)),
        upper_rate_(yaml::required<double>(params, "upper_rate", where)),
        dt_(1.0 / context.policyHz) {
    yaml::checkKeys(params,
                    {"generator", "torso_body", "waist_joints", "velocity",
                     "upper_timeout_ms", "torso_yaw_limit", "upper_rate",
                     "upper", "pelvis_height", "reference_topic"},
                    where);
    if (upper_timeout_.count() <= 0 || !std::isfinite(yaw_limit_) ||
        yaw_limit_ < 0 || yaw_limit_ > std::acos(-1.0) ||
        !std::isfinite(upper_rate_) || upper_rate_ <= 0 || dt_ > 0.1)
      throw std::runtime_error(where + ": invalid upper limits or policy rate");
    if (const auto height = params["pelvis_height"]) {
      const std::string location = where + ".pelvis_height";
      yaml::checkKeys(height, {"topic", "stale_after_ms"}, location);
      height_topic_ = yaml::required<std::string>(height, "topic", location);
      height_timeout_ = std::chrono::milliseconds(
          yaml::required<int>(height, "stale_after_ms", location));
      if (height_topic_.empty() || height_timeout_.count() <= 0)
        throw std::runtime_error(location + ": invalid DDS topic or timeout");
    }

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

    const auto &waist = generator_.waist().addresses();
    for (const auto &joint : context.env.robotConfig().joints) {
      joint_names_.push_back(joint.model_joint);
      const auto &rig_joint = model_.jointInfo(model_.joint(joint.model_joint));
      joint_addresses_.push_back(rig_joint.positionIndex);
      if (std::find(waist.begin(), waist.end(), rig_joint.positionIndex) !=
          waist.end())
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
    if (params["reference_topic"]) {
      reference_topic_ =
          yaml::required<std::string>(params, "reference_topic", where);
      // The viewer reads the SDK retarget v1 layout. Body order is constant.
      std::string header = "igris_c.retarget_frame.v1:";
      for (const auto &name : body_names_)
        header += name + ",";
      header.pop_back();
      reference_message_.header().frame_id(header);
      reference_message_.buttons(
          {1, 0, static_cast<int32_t>(body_names_.size()), 15});
    }
    upper_ = createMotionReferenceSource(upper, context, where + ".upper");
    upper_->configureResume(upper_timeout_, 1);
  }

  bool start() override {
    if (!height_topic_.empty()) {
      auto qos = igris_c_sdk::QosProfile::Default();
      qos.depth = 1;
      height_subscriber_ =
          std::make_unique<igris_c_sdk::Subscriber<Joy>>(height_topic_, qos);
      if (!height_subscriber_->init(
              [this](const Joy &sample) { ingestHeight(sample); }))
        return false;
    }
    if (!reference_topic_.empty()) {
      auto qos = igris_c_sdk::QosProfile::SensorData();
      qos.depth = 1;
      reference_publisher_ =
          std::make_unique<igris_c_sdk::Publisher<Joy>>(reference_topic_, qos);
      if (!reference_publisher_->init())
        return false;
    }
    return upper_->start();
  }

  void stop() override {
    upper_->stop();
    height_subscriber_.reset();
    reference_publisher_.reset();
  }

  void reset() override {
    upper_->reset();
    generator_.reset();
    height_accept_after_ = Clock::now();
    history_.clear();
    operator_epoch_.reset();
    torso_yaw_ = 0;
    torso_command_.setIdentity();
    previous_pose_.resize(0);
    world_origin_.setZero();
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
    std::optional<Eigen::Quaterniond> torso;
    if (input) {
      command = velocity->second.value;
      updateTorso(*input);
      torso = torso_command_;
    }

    const bool accepts_height =
        height_subscriber_ && input && command.isZero(0.) &&
        generator_.mode() == KinematicGenerator::Mode::Standing;
    const auto height =
        accepts_height ? latestHeight(Clock::now()) : std::nullopt;
    if (!input || velocity->second.timeout_stop)
      generator_.cancelPendingStep();
    Eigen::Vector3d origin_shift;
    Pose pose = generator_.advance(command, torso, height, dt_, upper_rate_,
                                   origin_shift);
    // A packet received before the gait settles cannot become a standing
    // target.
    if (!accepts_height)
      height_accept_after_ = Clock::now();
    composeUpperJoints(pose, input);
    world_origin_ += origin_shift;
    if (previous_pose_.size() != 0)
      previous_anchor_.translation() -= origin_shift;
    auto frame = buildFrame(pose);
    if (reference_publisher_)
      publishReference(frame);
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
  void publishReference(const MotionReferenceFrame &frame) {
    auto &axes = reference_message_.axes();
    axes.clear();
    const auto append = [&axes](const auto &values) {
      for (const double value : values)
        axes.push_back(static_cast<float>(value));
    };
    const auto append_rotation = [&](const Eigen::Quaterniond &q) {
      append(std::array<double, 4>{q.w(), q.x(), q.y(), q.z()});
    };
    const auto &anchor = frame.world_from_body.at(torso_ - 1);
    axes.push_back(static_cast<float>(1. / dt_));
    append(frame.joint_position);
    append(frame.joint_velocity);
    append_rotation(anchor);
    for (const auto &rotation : frame.world_from_body)
      append_rotation(anchor.conjugate() * rotation);
    for (const auto &position : frame.anchor_from_body_position)
      append(position);
    append(frame.world_anchor_position);
    append(anchor * frame.anchor_linear_velocity);
    append(anchor * frame.anchor_angular_velocity);
    reference_message_.buttons()[1] =
        static_cast<int32_t>(frame.sequence & 0x7fffffff);
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
    reference_message_.header().stamp().sec(
        static_cast<int32_t>(ns / 1000000000));
    reference_message_.header().stamp().nanosec(
        static_cast<uint32_t>(ns % 1000000000));
    reference_publisher_->write(reference_message_);
  }

  void ingestHeight(const Joy &sample) {
    if (sample.header().frame_id() != kPelvisHeightTag ||
        sample.axes().size() != 1 || !sample.buttons().empty() ||
        !std::isfinite(sample.axes().front()))
      return;
    std::lock_guard<std::mutex> lock(height_mutex_);
    latest_height_ = sample.axes().front();
    height_received_at_ = Clock::now();
  }

  std::optional<double> latestHeight(Clock::time_point now) {
    std::lock_guard<std::mutex> lock(height_mutex_);
    if (height_received_at_ <= height_accept_after_ ||
        now - height_received_at_ > height_timeout_)
      return std::nullopt;
    return latest_height_;
  }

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

  void composeUpperJoints(Pose &pose, const MotionReferenceFrame *input) {
    const auto rate_limit = [&](int address, double goal) {
      const double last =
          previous_pose_.size() != 0 ? previous_pose_[address] : pose[address];
      return last +
             std::clamp(goal - last, -upper_rate_ * dt_, upper_rate_ * dt_);
    };
    for (const auto &joint : upper_joints_) {
      const double goal = input ? input->joint_position[joint.input]
                          : previous_pose_.size() != 0
                              ? previous_pose_[joint.address]
                              : pose[joint.address];
      pose[joint.address] =
          std::clamp(rate_limit(joint.address, goal), joint.low, joint.high);
    }
  }

  MotionReferenceFrame buildFrame(const Pose &pose) {
    model_.forward(data_.get(), pose);
    const auto anchor = model_.transform(data_.get(), torso_);
    const auto inverse = anchor.inverse();
    MotionReferenceFrame frame;
    frame.sequence = ++sequence_;
    frame.anchor_body_name = torso_name_;
    // FK and velocity differences use the local IK frame. Publish a continuous
    // world position.
    frame.world_anchor_position = world_origin_ + anchor.translation();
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

  KinematicGenerator generator_;
  const RobotModel &model_;
  RobotModel::DataPtr data_;
  std::string torso_name_;
  int torso_, pelvis_;
  std::string velocity_, height_topic_, reference_topic_;
  Joy reference_message_;
  std::unique_ptr<igris_c_sdk::Publisher<Joy>> reference_publisher_;
  std::chrono::milliseconds upper_timeout_;
  std::chrono::milliseconds height_timeout_{0};
  double yaw_limit_, upper_rate_, dt_;
  std::unique_ptr<MotionReferenceSource> upper_;
  std::vector<UpperJoint> upper_joints_;
  std::vector<std::string> joint_names_, body_names_;
  std::vector<int> joint_addresses_;
  std::deque<MotionReferenceFrame> history_;
  std::optional<uint64_t> operator_epoch_;
  double operator_heading_ = 0, torso_yaw_ = 0;
  Eigen::Quaterniond torso_command_ = Eigen::Quaterniond::Identity();
  Pose previous_pose_;
  Eigen::Vector3d world_origin_ = Eigen::Vector3d::Zero();
  Transform previous_anchor_ = Transform::Identity();
  uint64_t sequence_ = 0;
  std::mutex height_mutex_;
  double latest_height_ = 0;
  Clock::time_point height_received_at_{}, height_accept_after_{};
  std::unique_ptr<igris_c_sdk::Subscriber<Joy>> height_subscriber_;
};

} // namespace

std::unique_ptr<MotionReferenceSource>
createKinematicMotionSource(const YAML::Node &params,
                            const FactoryContext &context,
                            const std::string &where) {
  return std::make_unique<KinematicMotionSource>(params, context, where);
}

} // namespace igris_c_inference::policy::command
