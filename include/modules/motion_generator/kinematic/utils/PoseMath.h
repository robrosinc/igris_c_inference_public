#pragma once
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
namespace igris_c_inference::kinematic {
using Transform = Eigen::Isometry3d;
using Pose = Eigen::VectorXd;
inline Eigen::Matrix3d skew(const Eigen::Vector3d &v) {
  Eigen::Matrix3d m;
  m << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
  return m;
}
inline Eigen::Vector3d logSO3(const Eigen::Matrix3d &r) {
  Eigen::AngleAxisd a(r);
  return a.angle() * a.axis();
}
inline Eigen::Quaterniond yawRotation(double yaw) {
  return Eigen::Quaterniond(Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()));
}
inline double yaw(const Eigen::Matrix3d &r) {
  return std::atan2(r(1, 0), r(0, 0));
}
inline double wrap(double a) { return std::atan2(std::sin(a), std::cos(a)); }
// Twist about world vertical stays defined through a 90-degree forward bow.
inline double verticalTwist(const Eigen::Quaterniond &q) {
  return wrap(2. * std::atan2(q.z(), q.w()));
}
inline double pitch(const Eigen::Matrix3d &rotation) {
  return std::atan2(-rotation(2, 0),
                    std::hypot(rotation(0, 0), rotation(1, 0)));
}

inline Eigen::Quaterniond torsoRotation(double heading, double tilt,
                                        double roll) {
  return yawRotation(heading) *
         Eigen::AngleAxisd(tilt, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX());
}

inline void setQuaternion(Eigen::VectorXd &q, const Eigen::Quaterniond &r) {
  q.segment<4>(3) << r.w(), r.x(), r.y(), r.z();
}
} // namespace igris_c_inference::kinematic
