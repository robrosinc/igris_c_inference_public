#pragma once

#include "igris_c_inference/modules/policy/mdp/commands/utils/MotionReferenceSource.h"

#include <cmath>
#include <deque>
#include <optional>
#include <stdexcept>
#include <utility>

namespace igris_c_inference::policy::command {

// Resample at policy-rate intervals, preferring device time over legacy GMR
// host timestamps. Source clocks are anchored to the first steady receipt;
// publishers without metadata use steady receipt time directly.
// The caller owns synchronization. Never extrapolate beyond the newest pose.
class MotionReferenceHistory {
public:
  struct SourceStamp {
    std::string session;
    uint64_t frame_index;
    int64_t unix_ms;
    // Optional device clock. Keep host Unix time for legacy publishers only.
    std::optional<int64_t> source_timestamp_ns = std::nullopt;
  };

  explicit MotionReferenceHistory(int policy_hz,
                                  double smoothing_time_constant_ms = 0.0)
      : smoothing_seconds_(smoothing_time_constant_ms / 1000.0) {
    if (policy_hz <= 0)
      throw std::invalid_argument("motion history requires positive policy_hz");
    if (!std::isfinite(smoothing_time_constant_ms) ||
        smoothing_time_constant_ms < 0.0)
      throw std::invalid_argument(
          "smoothing_time_constant_ms must be finite and nonnegative");
    period_ = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(1.0 / policy_hz));
    if (period_ <= Clock::duration::zero())
      throw std::invalid_argument("motion history policy period is too small");
  }

  void clear() {
    frames_.clear();
    source_stamp_.reset();
  }
  bool empty() const { return frames_.empty(); }

  double coverageMs() const {
    return empty() ? 0.0
                   : std::chrono::duration<double, std::milli>(
                         frames_.back().time - frames_.front().time)
                         .count();
  }

  double requiredCoverageMs(std::size_t count) const {
    return count > 0
               ? std::chrono::duration<double, std::milli>(span(count - 1))
                     .count()
               : 0.0;
  }

  bool accepts(const std::optional<SourceStamp> &stamp) const {
    if (!stamp || !source_stamp_ || stamp->session != source_stamp_->session)
      return true;
    if (stamp->frame_index <= source_stamp_->frame_index)
      return false;
    return !stamp->source_timestamp_ns || !source_stamp_->source_timestamp_ns ||
           *stamp->source_timestamp_ns > *source_stamp_->source_timestamp_ns;
  }

  // A different clock/session cannot share this timeline. Forward source
  // gaps are missing samples, not evidence of a local reception timeout.
  bool timelineChanged(const std::optional<SourceStamp> &stamp) const {
    if (empty())
      return false;
    if (bool(stamp) != bool(source_stamp_))
      return true;
    if (!stamp)
      return false;
    if (stamp->session != source_stamp_->session ||
        stamp->source_timestamp_ns.has_value() !=
            source_stamp_->source_timestamp_ns.has_value())
      return true;
    const int64_t current =
        stamp->source_timestamp_ns.value_or(stamp->unix_ms * 1000000LL);
    const int64_t previous = source_stamp_->source_timestamp_ns.value_or(
        source_stamp_->unix_ms * 1000000LL);
    return current < previous;
  }

  // A resumed pose is held backwards over the required horizon. This explicit
  // padding is replaced naturally by real samples; no interpolation spans loss.
  void reseed(MotionReferenceFrame frame, Clock::time_point received_at,
              std::optional<SourceStamp> stamp, std::size_t count) {
    if (count == 0 || count > capacity)
      throw std::invalid_argument("invalid resume history size");
    clear();
    frame.joint_velocity.setZero();
    frame.anchor_linear_velocity.setZero();
    frame.anchor_angular_velocity.setZero();
    append(std::move(frame), received_at, std::move(stamp));
    if (count > 1) {
      const Sample padding{frames_.back().time - span(count - 1),
                           frames_.back().frame};
      frames_.push_front(padding);
    }
  }

  // False means a duplicate or out-of-order source frame. Such a receipt
  // must not refresh source freshness in the caller.
  bool append(MotionReferenceFrame frame, Clock::time_point received_at,
              std::optional<SourceStamp> stamp = std::nullopt) {
    auto sample_at = received_at;
    if (!accepts(stamp))
      return false;
    if (stamp) {
      const bool same_session =
          source_stamp_ && source_stamp_->session == stamp->session &&
          source_stamp_->source_timestamp_ns.has_value() ==
              stamp->source_timestamp_ns.has_value();
      const int64_t source_ns =
          stamp->source_timestamp_ns.value_or(stamp->unix_ms * 1000000LL);
      if (!same_session || (!stamp->source_timestamp_ns &&
                            stamp->unix_ms < source_stamp_->unix_ms)) {
        // Restart, switch from receipt timing, or a backwards source-clock
        // adjustment: warm a new window rather than bridge a discontinuity.
        frames_.clear();
        source_origin_ns_ = source_ns;
        receipt_origin_ = received_at;
      }
      sample_at = receipt_origin_ +
                  std::chrono::duration_cast<Clock::duration>(
                      std::chrono::nanoseconds(source_ns - source_origin_ns_));
      source_stamp_ = std::move(stamp);
    } else if (source_stamp_) {
      clear();
    }
    if (!empty() && !compatible(frames_.back().frame, frame))
      frames_.clear();
    if (!empty() && sample_at < frames_.back().time)
      throw std::invalid_argument(
          "motion history timestamps must be monotonic");
    if (!empty() && smoothing_seconds_ > 0.0) {
      const double dt =
          std::chrono::duration<double>(sample_at - frames_.back().time)
              .count();
      frame = smooth(frames_.back().frame, frame,
                     -std::expm1(-dt / smoothing_seconds_));
    }
    // Millisecond source timestamps can coincide. Keep the newest pose at
    // that instant without introducing a zero-duration interpolation segment.
    if (!empty() && sample_at == frames_.back().time)
      frames_.back().frame = std::move(frame);
    else
      frames_.push_back({sample_at, std::move(frame)});
    // Retain one predecessor of the longest supported window, independent of
    // publisher rate, so interpolation can straddle its start.
    const auto cutoff = sample_at - span(capacity - 1);
    while (frames_.size() > 2 && frames_[1].time <= cutoff)
      frames_.pop_front();
    return true;
  }

  bool ready(std::size_t count) const {
    return count > 0 && count <= capacity && !empty() &&
           frames_.back().time - frames_.front().time >= span(count - 1);
  }

  bool frames(std::size_t count,
              std::vector<MotionReferenceFrame> &output) const {
    output.clear();
    if (!ready(count))
      return false;
    output.reserve(count);
    const auto start = frames_.back().time - span(count - 1);
    std::size_t index = 0;
    for (std::size_t i = 0; i < count; ++i) {
      const auto target = start + span(i);
      while (index + 1 < frames_.size() && frames_[index + 1].time <= target)
        ++index;
      if (target == frames_[index].time || index + 1 == frames_.size()) {
        output.push_back(frames_[index].frame);
      } else {
        const double alpha =
            std::chrono::duration<double>(target - frames_[index].time)
                .count() /
            std::chrono::duration<double>(frames_[index + 1].time -
                                          frames_[index].time)
                .count();
        output.push_back(
            interpolate(frames_[index].frame, frames_[index + 1].frame, alpha));
      }
    }
    return true;
  }

private:
  // Filter once per accepted source update, before storing history. Reads and
  // duplicate bridge deliveries never advance the filter. Use the same alpha
  // for all fields; SLERP and velocity-frame handling live in interpolate().
  static MotionReferenceFrame smooth(const MotionReferenceFrame &previous,
                                     const MotionReferenceFrame &current,
                                     double alpha) {
    auto initial = previous;
    // Optional fields may become available after startup. Seed them from the
    // first valid value rather than blending with zeros or staying invalid.
    if (!previous.world_anchor_position_valid) {
      initial.world_anchor_position = current.world_anchor_position;
      initial.world_anchor_position_valid = current.world_anchor_position_valid;
    }
    for (std::size_t i = 0; i < current.body_names.size(); ++i) {
      if (current.body_names[i] != current.anchor_body_name)
        continue;
      if (!previous.anchor_linear_velocity_valid) {
        initial.anchor_linear_velocity =
            previous.world_from_body[i].conjugate() *
            (current.world_from_body[i] * current.anchor_linear_velocity);
        initial.anchor_linear_velocity_valid =
            current.anchor_linear_velocity_valid;
      }
      if (!previous.anchor_angular_velocity_valid) {
        initial.anchor_angular_velocity =
            previous.world_from_body[i].conjugate() *
            (current.world_from_body[i] * current.anchor_angular_velocity);
        initial.anchor_angular_velocity_valid =
            current.anchor_angular_velocity_valid;
      }
      break;
    }
    auto result = interpolate(initial, current, alpha);
    result.sequence = current.sequence;
    result.received_at = current.received_at;
    return result;
  }

  static bool compatible(const MotionReferenceFrame &a,
                         const MotionReferenceFrame &b) {
    return a.joint_names == b.joint_names && a.body_names == b.body_names &&
           a.anchor_body_name == b.anchor_body_name &&
           a.joint_position.size() == b.joint_position.size() &&
           a.joint_velocity.size() == b.joint_velocity.size() &&
           a.world_from_body.size() == b.world_from_body.size() &&
           a.anchor_from_body_position.size() ==
               b.anchor_from_body_position.size();
  }

  static MotionReferenceFrame interpolate(const MotionReferenceFrame &a,
                                          const MotionReferenceFrame &b,
                                          double alpha) {
    MotionReferenceFrame result = a;
    result.joint_position =
        (1.0 - alpha) * a.joint_position + alpha * b.joint_position;
    result.joint_velocity =
        (1.0 - alpha) * a.joint_velocity + alpha * b.joint_velocity;
    for (std::size_t i = 0; i < a.world_from_body.size(); ++i)
      result.world_from_body[i] =
          a.world_from_body[i].slerp(alpha, b.world_from_body[i]).normalized();
    for (std::size_t i = 0; i < a.anchor_from_body_position.size(); ++i)
      result.anchor_from_body_position[i] =
          (1.0 - alpha) * a.anchor_from_body_position[i] +
          alpha * b.anchor_from_body_position[i];
    result.world_anchor_position_valid =
        a.world_anchor_position_valid && b.world_anchor_position_valid;
    result.world_anchor_position.setZero();
    if (result.world_anchor_position_valid)
      result.world_anchor_position = (1.0 - alpha) * a.world_anchor_position +
                                     alpha * b.world_anchor_position;
    result.anchor_linear_velocity_valid =
        a.anchor_linear_velocity_valid && b.anchor_linear_velocity_valid;
    result.anchor_angular_velocity_valid =
        a.anchor_angular_velocity_valid && b.anchor_angular_velocity_valid;
    result.anchor_linear_velocity.setZero();
    result.anchor_angular_velocity.setZero();
    // Endpoint velocities are expressed in different anchor frames. Blend
    // them in world coordinates, then express them in the interpolated anchor.
    for (std::size_t i = 0; i < a.body_names.size(); ++i) {
      if (a.body_names[i] != a.anchor_body_name)
        continue;
      if (result.anchor_linear_velocity_valid)
        result.anchor_linear_velocity =
            result.world_from_body[i].conjugate() *
            ((1.0 - alpha) * (a.world_from_body[i] * a.anchor_linear_velocity) +
             alpha * (b.world_from_body[i] * b.anchor_linear_velocity));
      if (result.anchor_angular_velocity_valid)
        result.anchor_angular_velocity =
            result.world_from_body[i].conjugate() *
            ((1.0 - alpha) *
                 (a.world_from_body[i] * a.anchor_angular_velocity) +
             alpha * (b.world_from_body[i] * b.anchor_angular_velocity));
      break;
    }
    return result;
  }

  Clock::duration span(std::size_t intervals) const {
    return period_ * static_cast<Clock::duration::rep>(intervals);
  }
  static constexpr std::size_t capacity = 512;
  struct Sample {
    Clock::time_point time;
    MotionReferenceFrame frame;
  };
  Clock::duration period_;
  double smoothing_seconds_;
  std::deque<Sample> frames_;
  std::optional<SourceStamp> source_stamp_;
  int64_t source_origin_ns_{0};
  Clock::time_point receipt_origin_{};
};

} // namespace igris_c_inference::policy::command
