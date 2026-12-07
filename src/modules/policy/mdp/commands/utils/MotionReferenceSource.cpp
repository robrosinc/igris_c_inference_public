#include "modules/policy/mdp/commands/utils/MotionReferenceSource.h"
#include "modules/policy/mdp/commands/utils/MotionReferenceHistory.h"

#include "modules/policy/utils/YamlConfig.h"
#include "utils/timing_statistics.hpp"

#include "onnxruntime_cxx_api.h"

#include "igris_c_sdk/igris_c_msgs.hpp"
#include "igris_c_sdk/subscriber.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace igris_c_inference::policy::command {
namespace {

template <typename T>
T Required(const YAML::Node &node, const char *key, const std::string &where) {
  if (!node || !node[key])
    throw std::runtime_error(where + ": missing '" + key + "'");
  return node[key].as<T>();
}

std::string ResolvePath(const FactoryContext &context,
                        const std::string &value) {
  const std::filesystem::path path(value);
  return (path.is_absolute()
              ? path
              : std::filesystem::path(context.profileDirectory) / path)
      .lexically_normal()
      .string();
}

std::vector<std::string> SplitCommaSeparated(const std::string &value) {
  std::vector<std::string> values;
  std::stringstream stream(value);
  std::string token;
  while (std::getline(stream, token, ',')) {
    const auto begin =
        std::find_if_not(token.begin(), token.end(), [](unsigned char ch) {
          return std::isspace(ch) != 0;
        });
    const auto end =
        std::find_if_not(token.rbegin(), token.rend(), [](unsigned char ch) {
          return std::isspace(ch) != 0;
        }).base();
    if (begin < end)
      values.emplace_back(begin, end);
  }
  return values;
}

std::string Metadata(const Ort::ModelMetadata &metadata,
                     Ort::AllocatorWithDefaultOptions &allocator,
                     const char *key) {
  Ort::AllocatedStringPtr value =
      metadata.LookupCustomMetadataMapAllocated(key, allocator);
  return value ? std::string(value.get()) : std::string();
}

std::size_t PositiveSize(const std::string &value, const std::string &label) {
  char *end = nullptr;
  const unsigned long parsed = std::strtoul(value.c_str(), &end, 10);
  if (end == value.c_str() || *end != '\0' || parsed == 0)
    throw std::runtime_error("invalid " + label + " metadata: " + value);
  return static_cast<std::size_t>(parsed);
}

double PositiveDouble(const std::string &value, const std::string &label) {
  char *end = nullptr;
  const double parsed = std::strtod(value.c_str(), &end);
  if (end == value.c_str() || *end != '\0' || !std::isfinite(parsed) ||
      parsed <= 0.0)
    throw std::runtime_error("invalid " + label + " metadata: " + value);
  return parsed;
}

std::size_t ElementCount(const Ort::Value &value) {
  return value.GetTensorTypeAndShapeInfo().GetElementCount();
}

class OnnxMotionSource final : public MotionReferenceSource {
public:
  OnnxMotionSource(const YAML::Node &params, const FactoryContext &context,
                   const std::string &where)
      : env_(ORT_LOGGING_LEVEL_WARNING, "igris_c_motion_reference") {
    path_ = ResolvePath(
        context, Required<std::string>(params, "path", where + ".params"));
    loop_ = params["loop"] ? params["loop"].as<bool>() : true;
    const std::string quaternion_order =
        params["quaternion_order"]
            ? params["quaternion_order"].as<std::string>()
            : "wxyz";
    if (quaternion_order == "wxyz")
      quaternion_order_ = QuaternionOrder::Wxyz;
    else if (quaternion_order == "xyzw")
      quaternion_order_ = QuaternionOrder::Xyzw;
    else
      throw std::runtime_error(where +
                               ".source.params.quaternion_order must be "
                               "wxyz or xyzw");
    if (!std::filesystem::exists(path_))
      throw std::runtime_error("motion ONNX does not exist: " + path_);
    options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    options_.AddConfigEntry("session.use_deterministic_compute", "1");
    session_ = std::make_unique<Ort::Session>(env_, path_.c_str(), options_);
    loadContract();
    if (std::abs(frame_rate_ - context.policyHz) > 1.0e-6)
      throw std::runtime_error(
          "motion ONNX motion_fps must match the configured policy_hz");
  }

  bool start() override { return true; }
  void stop() override {}
  void reset() override {
    cached_.clear();
    cache_start_ = 0;
    cache_valid_ = false;
  }
  bool waitUntilReady(std::size_t, std::chrono::milliseconds) override {
    return true;
  }
  bool stale(Clock::time_point, std::chrono::milliseconds) const override {
    return false;
  }

  bool frames(uint64_t policy_step, std::size_t frame_count,
              std::vector<MotionReferenceFrame> &output) override {
    if (frame_count == 0)
      return false;
    if (cache_valid_ && cached_.size() == frame_count &&
        policy_step == cache_start_) {
      // A failed policy step is prepared again from the identical window.
    } else if (cache_valid_ && cached_.size() == frame_count &&
               policy_step == cache_start_ + 1) {
      cached_.pop_front();
      cached_.push_back(run(policy_step + frame_count - 1));
    } else {
      cached_.clear();
      for (std::size_t i = 0; i < frame_count; ++i)
        cached_.push_back(run(policy_step + i));
    }
    cache_start_ = policy_step;
    cache_valid_ = true;
    output.assign(cached_.begin(), cached_.end());
    return true;
  }

private:
  void loadContract() {
    if (session_->GetInputCount() != 1)
      throw std::runtime_error("motion ONNX must have exactly one input");
    Ort::AllocatedStringPtr input =
        session_->GetInputNameAllocated(0, allocator_);
    input_name_ = input.get();
    if (input_name_ != "time_step")
      throw std::runtime_error("motion ONNX input must be named time_step");
    const Ort::TypeInfo input_type = session_->GetInputTypeInfo(0);
    const auto input_info = input_type.GetTensorTypeAndShapeInfo();
    if (input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)
      throw std::runtime_error("motion ONNX time_step input must be int64");
    for (std::size_t i = 0; i < session_->GetOutputCount(); ++i) {
      Ort::AllocatedStringPtr name =
          session_->GetOutputNameAllocated(i, allocator_);
      output_names_.emplace_back(name.get());
      output_indices_.emplace(output_names_.back(), i);
      const Ort::TypeInfo output_type = session_->GetOutputTypeInfo(i);
      const auto output_info = output_type.GetTensorTypeAndShapeInfo();
      if (output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::runtime_error("motion ONNX outputs must be float tensors");
    }
    for (const char *required : {"joint_pos", "joint_vel", "body_quat_w"})
      if (output_indices_.find(required) == output_indices_.end())
        throw std::runtime_error("motion ONNX is missing output '" +
                                 std::string(required) + "'");
    Ort::ModelMetadata metadata = session_->GetModelMetadata();
    joint_names_ =
        SplitCommaSeparated(Metadata(metadata, allocator_, "joint_names"));
    body_names_ =
        SplitCommaSeparated(Metadata(metadata, allocator_, "body_names"));
    anchor_body_name_ = Metadata(metadata, allocator_, "local_frame_body_name");
    const std::string frames =
        Metadata(metadata, allocator_, "motion_num_frames");
    const std::string fps = Metadata(metadata, allocator_, "motion_fps");
    if (joint_names_.empty() || body_names_.empty() || frames.empty() ||
        fps.empty())
      throw std::runtime_error(
          "motion ONNX metadata requires joint_names, body_names, and "
          "motion_num_frames and motion_fps");
    frame_count_ = PositiveSize(frames, "motion_num_frames");
    frame_rate_ = PositiveDouble(fps, "motion_fps");
    if (anchor_body_name_.empty() &&
        std::find(body_names_.begin(), body_names_.end(), "base_link") !=
            body_names_.end())
      anchor_body_name_ = "base_link";
    const auto anchor =
        std::find(body_names_.begin(), body_names_.end(), anchor_body_name_);
    if (anchor != body_names_.end())
      anchor_body_index_ =
          static_cast<std::size_t>(std::distance(body_names_.begin(), anchor));
  }

  MotionReferenceFrame run(uint64_t step) {
    const int64_t index = static_cast<int64_t>(
        loop_ ? step % frame_count_
              : std::min<uint64_t>(step, frame_count_ - 1));
    std::array<int64_t, 1> data{index};
    std::array<int64_t, 2> shape{1, 1};
    Ort::Value input = Ort::Value::CreateTensor<int64_t>(
        memory_, data.data(), data.size(), shape.data(), shape.size());
    std::vector<const char *> output_ptrs;
    for (const auto &name : output_names_)
      output_ptrs.push_back(name.c_str());
    const char *input_ptr = input_name_.c_str();
    auto outputs = session_->Run(Ort::RunOptions{nullptr}, &input_ptr, &input,
                                 1, output_ptrs.data(), output_ptrs.size());
    MotionReferenceFrame frame;
    frame.sequence = step;
    frame.joint_names = joint_names_;
    copyVector(outputs.at(output_indices_.at("joint_pos")), joint_names_.size(),
               frame.joint_position, "joint_pos");
    copyVector(outputs.at(output_indices_.at("joint_vel")), joint_names_.size(),
               frame.joint_velocity, "joint_vel");
    const Ort::Value &quat = outputs.at(output_indices_.at("body_quat_w"));
    if (ElementCount(quat) < body_names_.size() * 4)
      throw std::runtime_error("body_quat_w is smaller than body_names");
    frame.body_names = body_names_;
    const float *q = quat.GetTensorData<float>();
    frame.world_from_body.reserve(body_names_.size());
    for (std::size_t i = 0; i < body_names_.size(); ++i) {
      const std::size_t offset = i * 4;
      Eigen::Quaterniond value =
          quaternion_order_ == QuaternionOrder::Wxyz
              ? Eigen::Quaterniond(q[offset], q[offset + 1], q[offset + 2],
                                   q[offset + 3])
              : Eigen::Quaterniond(q[offset + 3], q[offset], q[offset + 1],
                                   q[offset + 2]);
      if (!std::isfinite(value.norm()) || value.norm() < 1.0e-12)
        throw std::runtime_error("motion ONNX contains an invalid quaternion");
      frame.world_from_body.push_back(value.normalized());
    }
    frame.anchor_body_name = anchor_body_name_;
    if (hasOutput("body_pos_b")) {
      const Ort::Value &position = outputs.at(output_indices_.at("body_pos_b"));
      if (ElementCount(position) < body_names_.size() * 3)
        throw std::runtime_error("body_pos_b is smaller than body_names");
      const float *data = position.GetTensorData<float>();
      frame.anchor_from_body_position.reserve(body_names_.size());
      for (std::size_t i = 0; i < body_names_.size(); ++i)
        frame.anchor_from_body_position.emplace_back(
            static_cast<double>(data[i * 3]),
            static_cast<double>(data[i * 3 + 1]),
            static_cast<double>(data[i * 3 + 2]));
    }
    if (anchor_body_index_ < body_names_.size()) {
      copyAnchorVector(outputs, "body_pos_w", frame.world_anchor_position,
                       frame.world_anchor_position_valid);
      copyAnchorVector(outputs, "body_lin_vel_b", frame.anchor_linear_velocity,
                       frame.anchor_linear_velocity_valid);
      copyAnchorVector(outputs, "body_ang_vel_b", frame.anchor_angular_velocity,
                       frame.anchor_angular_velocity_valid);
    }
    return frame;
  }

  bool hasOutput(const std::string &name) const {
    return output_indices_.find(name) != output_indices_.end();
  }

  void copyAnchorVector(const std::vector<Ort::Value> &outputs,
                        const std::string &name, Eigen::Vector3d &target,
                        bool &valid) const {
    if (!hasOutput(name))
      return;
    const Ort::Value &value = outputs.at(output_indices_.at(name));
    const std::size_t offset = anchor_body_index_ * 3;
    if (ElementCount(value) < offset + 3)
      throw std::runtime_error("motion ONNX output '" + name +
                               "' is smaller than its anchor body");
    const float *data = value.GetTensorData<float>() + offset;
    target = Eigen::Vector3d(static_cast<double>(data[0]),
                             static_cast<double>(data[1]),
                             static_cast<double>(data[2]));
    valid = target.allFinite();
  }

  static void copyVector(const Ort::Value &value, std::size_t size,
                         Eigen::VectorXd &target, const std::string &name) {
    if (ElementCount(value) < size)
      throw std::runtime_error("motion ONNX output '" + name +
                               "' is too small");
    target.resize(static_cast<Eigen::Index>(size));
    const float *data = value.GetTensorData<float>();
    for (std::size_t i = 0; i < size; ++i)
      target(static_cast<Eigen::Index>(i)) = data[i];
  }

  std::string path_;
  bool loop_ = true;
  std::size_t frame_count_ = 0;
  double frame_rate_ = 0.0;
  std::string input_name_;
  std::vector<std::string> output_names_;
  std::unordered_map<std::string, std::size_t> output_indices_;
  std::vector<std::string> joint_names_;
  std::vector<std::string> body_names_;
  std::string anchor_body_name_;
  enum class QuaternionOrder { Wxyz, Xyzw };
  QuaternionOrder quaternion_order_ = QuaternionOrder::Wxyz;
  std::size_t anchor_body_index_ = std::numeric_limits<std::size_t>::max();
  std::deque<MotionReferenceFrame> cached_;
  uint64_t cache_start_ = 0;
  bool cache_valid_ = false;
  Ort::Env env_;
  Ort::SessionOptions options_;
  Ort::AllocatorWithDefaultOptions allocator_;
  Ort::MemoryInfo memory_ =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::unique_ptr<Ort::Session> session_;
};

using sensor_msgs::msg::dds_::Joy_;
constexpr std::string_view kReferenceTag = "igris_c.retarget_frame.v2:";
constexpr std::size_t kJointCount = 31;
enum ReferenceField {
  BodyPosition = 1,
  RootPosition = 2,
  RootVelocity = 4,
  RootAngularVelocity = 8
};

MotionReferenceHistory::SourceStamp SourceStamp(const YAML::Node &meta) {
  const int64_t unix_ms = meta["unix_ms"].as<int64_t>();
  const uint64_t index = meta["frame_idx"].as<uint64_t>();
  if (unix_ms <= 0 || unix_ms > 8000000000000LL)
    throw std::runtime_error("invalid reference publication time");
  MotionReferenceHistory::SourceStamp stamp{
      meta["session_id"] ? meta["session_id"].as<std::string>()
                         : "legacy-public-teleop",
      meta["session_id"] ? index : static_cast<uint64_t>(unix_ms), unix_ms};
  if (stamp.session.empty())
    throw std::runtime_error("empty reference session");
  if (meta["source_timestamp_ns"]) {
    const int64_t timestamp = meta["source_timestamp_ns"].as<int64_t>();
    const auto session = meta["source_session_id"].as<std::string>();
    if (timestamp <= 0 || session.empty())
      throw std::runtime_error("invalid reference device timestamp or session");
    stamp.source_timestamp_ns = timestamp;
    stamp.session += ":" + session;
  }
  return stamp;
}

MotionReferenceFrame DecodeFrame(const Joy_ &sample,
                                 std::vector<std::string> names,
                                 const std::vector<std::string> &joint_names,
                                 const std::string &anchor_name) {
  const auto &axes = sample.axes();
  const auto &buttons = sample.buttons();
  const auto count = names.size();
  if (buttons.size() != 4 || (buttons[0] != 0 && buttons[0] != 1) ||
      buttons[2] != static_cast<int32_t>(count) || buttons[3] < 0 ||
      buttons[3] > 15)
    throw std::runtime_error("invalid reference flags or body count");
  const int flags = buttons[3];
  const std::size_t required = 1 + 2 * kJointCount + 4 + 4 * count;
  const std::size_t size = required + (flags & BodyPosition ? 3 * count : 0) +
                           (flags & RootPosition ? 3 : 0) +
                           (flags & RootVelocity ? 3 : 0) +
                           (flags & RootAngularVelocity ? 3 : 0);
  if (axes.size() != size ||
      !std::all_of(axes.begin(), axes.end(),
                   [](float value) { return std::isfinite(value); }))
    throw std::runtime_error("invalid reference axes");

  std::size_t offset = 1;
  const auto readQuaternion = [&]() {
    Eigen::Quaterniond rotation(axes[offset], axes[offset + 1],
                                axes[offset + 2], axes[offset + 3]);
    offset += 4;
    if (rotation.norm() < 1e-12)
      throw std::runtime_error("invalid reference quaternion");
    return rotation.normalized();
  };
  const auto readVector3 = [&]() {
    Eigen::Vector3d value(axes[offset], axes[offset + 1], axes[offset + 2]);
    offset += 3;
    return value;
  };

  MotionReferenceFrame frame;
  frame.joint_names = joint_names;
  frame.joint_position =
      Eigen::Map<const Eigen::VectorXf>(axes.data() + offset, kJointCount)
          .cast<double>();
  offset += kJointCount;
  frame.joint_velocity =
      Eigen::Map<const Eigen::VectorXf>(axes.data() + offset, kJointCount)
          .cast<double>();
  offset += kJointCount;
  const auto root = readQuaternion();
  frame.anchor_body_name = anchor_name;
  frame.body_names = std::move(names);
  frame.world_from_body.reserve(count + 1);
  for (std::size_t i = 0; i < count; ++i)
    frame.world_from_body.push_back((root * readQuaternion()).normalized());
  if (flags & BodyPosition) {
    frame.anchor_from_body_position.reserve(count + 1);
    for (std::size_t i = 0; i < count; ++i)
      frame.anchor_from_body_position.push_back(readVector3());
  }
  const auto anchor =
      std::find(frame.body_names.begin(), frame.body_names.end(), anchor_name);
  if (anchor == frame.body_names.end()) {
    frame.body_names.insert(frame.body_names.begin(), anchor_name);
    frame.world_from_body.insert(frame.world_from_body.begin(), root);
    if (flags & BodyPosition)
      frame.anchor_from_body_position.insert(
          frame.anchor_from_body_position.begin(), Eigen::Vector3d::Zero());
  } else {
    const auto index = anchor - frame.body_names.begin();
    frame.world_from_body[index] = root;
    if (flags & BodyPosition)
      frame.anchor_from_body_position[index].setZero();
  }

  if (flags & RootPosition) {
    frame.world_anchor_position = readVector3();
    frame.world_anchor_position_valid = true;
  }
  if (flags & RootVelocity) {
    frame.anchor_linear_velocity = root.conjugate() * readVector3();
    frame.anchor_linear_velocity_valid = true;
  }
  if (flags & RootAngularVelocity) {
    frame.anchor_angular_velocity = root.conjugate() * readVector3();
    frame.anchor_angular_velocity_valid = true;
  }
  return frame;
}

class DdsMotionSource final : public MotionReferenceSource {
public:
  DdsMotionSource(const YAML::Node &params, const FactoryContext &context,
                  const std::string &where)
      : topic_(Required<std::string>(params, "topic", where)),
        anchor_name_(params["anchor_body"]
                         ? params["anchor_body"].as<std::string>()
                         : "base_link"),
        joint_names_(
            yaml::readNames(params["joint_names"], where + ".joint_names")),
        history_(context.policyHz,
                 params["smoothing_time_constant_ms"]
                     ? params["smoothing_time_constant_ms"].as<double>()
                     : 0.0) {
    yaml::checkKeys(params,
                    {"topic", "anchor_body", "joint_names",
                     "smoothing_time_constant_ms", "qos_depth", "best_effort"},
                    where);
    qos_.depth = params["qos_depth"] ? params["qos_depth"].as<uint32_t>() : 1;
    if (params["best_effort"] && !params["best_effort"].as<bool>())
      qos_.reliability = igris_c_sdk::QosProfile::Reliability::Reliable;
    if (topic_.empty() || anchor_name_.empty() ||
        joint_names_.size() != kJointCount || qos_.depth == 0)
      throw std::runtime_error(
          where +
          ": expected a topic, anchor, 31 joints and positive QoS depth");
  }

  ~DdsMotionSource() override { stop(); }

  void configureResume(std::chrono::milliseconds timeout,
                       std::size_t frame_count, GapRecovery recovery) override {
    if (timeout.count() <= 0 || frame_count == 0 || frame_count > 512)
      throw std::runtime_error("invalid motion resume timeout/history size");
    resume_after_ = timeout;
    resume_frame_count_ = frame_count;
    gap_recovery_ = recovery;
  }

  bool start() override {
    timing_started_at_ = Clock::now();
    subscription_ =
        std::make_unique<igris_c_sdk::Subscriber<Joy_>>(topic_, qos_);
    return subscription_->init([this](const Joy_ &sample) {
      try {
        ingest(sample);
      } catch (const std::exception &) {
        // An invalid packet must not replace a valid reference or extend its
        // lifetime.
      }
    });
  }

  void stop() override {
    if (subscription_) {
      subscription_->stop();
      subscription_.reset();
    }
  }

  void reset() override {
    std::lock_guard<std::mutex> lock(mutex_);
    history_.clear();
    stream_epoch_ = 0;
    stream_state_ = StreamState::STOPPED;
    received_at_ = {};
    timing_source_stamp_.reset();
  }

  bool waitUntilReady(std::size_t frame_count,
                      std::chrono::milliseconds timeout) override {
    reportTiming();
    std::unique_lock<std::mutex> lock(mutex_);
    return ready_.wait_for(lock, timeout,
                           [&] { return history_.ready(frame_count); });
  }

  bool frames(uint64_t, std::size_t frame_count,
              std::vector<MotionReferenceFrame> &output) override {
    reportTiming();
    std::lock_guard<std::mutex> lock(mutex_);
    updateStreamTimeout(Clock::now());
    return history_.frames(frame_count, output);
  }

  bool stale(Clock::time_point now,
             std::chrono::milliseconds maximum_age) const override {
    std::lock_guard<std::mutex> lock(mutex_);
    updateStreamTimeout(now);
    return history_.empty() || now - received_at_ > maximum_age;
  }

private:
  enum class StreamState { STOPPED, RUNNING };

  void ingest(const Joy_ &sample) {
    const auto received_at = Clock::now();
    const std::string_view tag(sample.header().frame_id());
    if (tag.size() > 16384 ||
        tag.substr(0, kReferenceTag.size()) != kReferenceTag)
      return;

    const auto metadata =
        YAML::Load(std::string(tag.substr(kReferenceTag.size())));
    const auto stamp = SourceStamp(metadata["record_meta"]);
    auto bodies =
        yaml::readNames(metadata["link_body_list"], "reference body names");
    if (bodies.size() > 256)
      return;
    auto frame =
        DecodeFrame(sample, std::move(bodies), joint_names_, anchor_name_);
    const auto receipt_unix_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count();

    std::lock_guard<std::mutex> lock(mutex_);
    updateStreamTimeout(received_at);
    if (!history_.accepts(stamp)) {
      ++timing_duplicates_;
      return;
    }
    const bool timeline_changed = history_.timelineChanged(stamp);
    if (timeline_changed) {
      ++timing_session_changes_;
      if (stream_state_ == StreamState::RUNNING)
        ++timing_stops_;
      stream_state_ = StreamState::STOPPED;
      std::clog << "[Reference RESET] Source session/clock changed.\n";
    }
    const bool starting = history_.empty();
    const bool resumed = !starting && stream_state_ == StreamState::STOPPED;
    frame.sequence = stamp.frame_index;
    frame.received_at = received_at;
    const bool rebuild =
        resumed &&
        (timeline_changed || gap_recovery_ == GapRecovery::RebuildHistory);
    frame.stream_epoch = rebuild ? ++stream_epoch_ : stream_epoch_;
    if (rebuild) {
      history_.reseed(std::move(frame), received_at, stamp,
                      resume_frame_count_);
      std::clog
          << "[Reference RESUMED #" << stream_epoch_
          << "] History rebuilt; heading will align on next policy step.\n";
    } else {
      history_.append(std::move(frame), received_at, stamp);
    }
    if (resumed) {
      ++timing_resumes_;
      if (!rebuild)
        std::clog
            << "[Reference RESUMED] Same session; continuing pose tracking.\n";
    }
    if (starting)
      std::clog << "[Reference STARTED] Collecting initial history.\n";
    stream_state_ = StreamState::RUNNING;
    recordTiming(received_at, stamp, receipt_unix_ms);
    received_at_ = received_at;
    ready_.notify_all();
  }

  void reportTiming() {
    std::string line;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const auto now = Clock::now();
      updateStreamTimeout(now);
      const double elapsed =
          std::chrono::duration<double>(now - timing_started_at_).count();
      if (elapsed < 5.0)
        return;
      const double age =
          history_.empty()
              ? -1.
              : std::chrono::duration<double, std::milli>(now - received_at_)
                    .count();
      std::ostringstream out;
      out << std::fixed << std::setprecision(1) << "[Reference timing | "
          << (stream_state_ == StreamState::RUNNING ? "RUNNING" : "STOPPED")
          << " | last " << elapsed << " s]\n"
          << "  Accepted: " << timing_accepted_ / elapsed
          << " Hz | Last frame: ";
      if (age < 0.)
        out << "none yet";
      else
        out << age << " ms ago";
      if (resume_after_.count() > 0)
        out << " | Timeout: " << resume_after_.count() << " ms";
      out << "\n  History: "
          << (history_.ready(resume_frame_count_) ? "READY" : "WARMING")
          << " | Stored " << history_.coverageMs() << " ms | Required "
          << history_.requiredCoverageMs(resume_frame_count_) << " ms\n"
          << "  Totals: " << timing_stops_ << " stops | " << timing_resumes_
          << " resumes | " << timing_session_changes_ << " session changes\n"
          << "  Ignored this window: " << timing_duplicates_
          << " repeats / out-of-order\n"
          << TimingStatistics::header() << '\n'
          << timing_arrivals_.row("Reference arrival gap") << '\n'
          << timing_source_gaps_.row("Source timestamp gap") << '\n'
          << timing_publish_age_.row("Producer -> DDS age") << '\n';
      line = out.str();
      timing_arrivals_.clear();
      timing_source_gaps_.clear();
      timing_publish_age_.clear();
      timing_accepted_ = timing_duplicates_ = 0;
      timing_started_at_ = now;
    }
    std::clog << line;
  }

  void recordTiming(Clock::time_point received_at,
                    const MotionReferenceHistory::SourceStamp &stamp,
                    int64_t receipt_unix_ms) {
    ++timing_accepted_;
    if (received_at_ != Clock::time_point{})
      timing_arrivals_.add(
          std::chrono::duration<double, std::milli>(received_at - received_at_)
              .count());
    timing_publish_age_.add(
        static_cast<double>(receipt_unix_ms - stamp.unix_ms));
    if (timing_source_stamp_ &&
        stamp.session == timing_source_stamp_->session &&
        stamp.source_timestamp_ns.has_value() ==
            timing_source_stamp_->source_timestamp_ns.has_value()) {
      const auto current =
          stamp.source_timestamp_ns.value_or(stamp.unix_ms * 1000000LL);
      const auto previous = timing_source_stamp_->source_timestamp_ns.value_or(
          timing_source_stamp_->unix_ms * 1000000LL);
      timing_source_gaps_.add((current - previous) / 1e6);
    }
    timing_source_stamp_ = stamp;
  }

  // Called under mutex, including on ingestion: recovery must work even when
  // no policy read happened during the outage. Only accepted unique frames
  // advance received_at_; repeated deliveries never extend RUNNING.
  void updateStreamTimeout(Clock::time_point now) const {
    if (resume_after_.count() > 0 && stream_state_ == StreamState::RUNNING &&
        now - received_at_ > resume_after_) {
      stream_state_ = StreamState::STOPPED;
      ++timing_stops_;
      std::clog << "[Reference STOPPED] No new frame for "
                << std::chrono::duration_cast<std::chrono::milliseconds>(
                       now - received_at_)
                       .count()
                << " ms (limit " << resume_after_.count()
                << "). Holding references.\n";
    }
  }

  std::string topic_, anchor_name_;
  std::vector<std::string> joint_names_;
  igris_c_sdk::QosProfile qos_ = igris_c_sdk::QosProfile::SensorData();
  mutable std::mutex mutex_;
  std::condition_variable ready_;
  MotionReferenceHistory history_;
  GapRecovery gap_recovery_{GapRecovery::RebuildHistory};
  std::chrono::milliseconds resume_after_{0};
  std::size_t resume_frame_count_{1};
  uint64_t stream_epoch_{0};
  mutable StreamState stream_state_{StreamState::STOPPED};
  Clock::time_point received_at_{}, timing_started_at_{};
  uint64_t timing_accepted_{0}, timing_duplicates_{0}, timing_resumes_{0};
  uint64_t timing_session_changes_{0};
  mutable uint64_t timing_stops_{0};
  TimingStatistics timing_arrivals_, timing_source_gaps_, timing_publish_age_;
  std::optional<MotionReferenceHistory::SourceStamp> timing_source_stamp_;
  std::unique_ptr<igris_c_sdk::Subscriber<Joy_>> subscription_;
};

} // namespace

std::unique_ptr<MotionReferenceSource>
createMotionReferenceSource(const YAML::Node &source,
                            const FactoryContext &context,
                            const std::string &where) {
  if (!source || !source.IsMap())
    throw std::runtime_error(where + ".source must be a map");
  const std::string type =
      Required<std::string>(source, "type", where + ".source");
  const YAML::Node params = source["params"];
  if (!params || !params.IsMap())
    throw std::runtime_error(where + ".source.params must be a map");
  if (type == "onnx")
    return std::make_unique<OnnxMotionSource>(params, context,
                                              where + ".source");
  if (type == "dds")
    return std::make_unique<DdsMotionSource>(params, context,
                                             where + ".source.params");
  throw std::runtime_error(where +
                           ": motion-reference commands support source types "
                           "'onnx' and 'dds', got '" +
                           type + "'");
}

} // namespace igris_c_inference::policy::command
