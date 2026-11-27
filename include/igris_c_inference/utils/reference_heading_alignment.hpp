#pragma once

#include <Eigen/Geometry>

#include <cmath>
#include <stdexcept>
#include <string>

namespace igris_c_inference {

class ReferenceHeadingAlignment {
public:
  void configure(const std::string &mode, const std::string &where) {
    if (mode == "raw")
      mode_ = Mode::Raw;
    else if (mode == "initial")
      mode_ = Mode::Initial;
    else
      throw std::runtime_error(where + " must be 'raw' or 'initial', got '" +
                               mode + "'");
    reset();
  }

  void reset() {
    latched_ = false;
    world_heading_offset_.setIdentity();
  }

  bool requiresLatch() const { return mode_ == Mode::Initial && !latched_; }

  Eigen::Matrix3d apply(const Eigen::Matrix3d &world_from_robot,
                        const Eigen::Matrix3d &world_from_reference) {
    if (!world_from_robot.allFinite() || !world_from_reference.allFinite())
      throw std::runtime_error(
          "reference heading alignment received a non-finite rotation");
    if (mode_ == Mode::Raw)
      return world_from_reference;
    if (!latched_) {
      // Align world headings identically at startup, reset and recovery,
      // including when robot/reference roll and pitch differ.
      const double yaw =
          std::atan2(world_from_robot(1, 0), world_from_robot(0, 0)) -
          std::atan2(world_from_reference(1, 0), world_from_reference(0, 0));
      if (!std::isfinite(yaw))
        throw std::runtime_error(
            "reference heading alignment produced a non-finite yaw");
      world_heading_offset_ =
          Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
      latched_ = true;
    }
    return world_heading_offset_ * world_from_reference;
  }

private:
  enum class Mode { Raw, Initial };

  Mode mode_ = Mode::Raw;
  bool latched_ = false;
  Eigen::Matrix3d world_heading_offset_ = Eigen::Matrix3d::Identity();
};

} // namespace igris_c_inference
