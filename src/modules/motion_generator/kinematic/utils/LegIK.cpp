#include "modules/motion_generator/kinematic/utils/LegIK.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <qpOASES.hpp>
#include <set>
#include <stdexcept>

namespace igris_c_inference::kinematic {
LegIK::LegIK(const RobotModel &model, const YAML::Node &rig,
             const YAML::Node &options, const RobotConfig &robot,
             PelvisMode pelvisMode)
    : model_(model), data_(model.makeData()),
      positionTolerance_(options["position_tolerance_m"]
                             ? options["position_tolerance_m"].as<double>()
                             : .005),
      orientationTolerance_(
          options["orientation_tolerance_rad"]
              ? options["orientation_tolerance_rad"].as<double>()
              : .03),
      jointRegularization_(options["joint_regularization"].as<double>()),
      maxIterations_(options["max_iterations"].as<int>()),
      pelvis_(model.body(rig["pelvis_body"].as<std::string>())),
      initial_(model.defaultPose()) {
  if (!std::isfinite(positionTolerance_) || positionTolerance_ <= 0)
    throw std::runtime_error(
        "Contact IK position_tolerance_m must be finite and positive");
  if (!std::isfinite(orientationTolerance_) || orientationTolerance_ <= 0)
    throw std::runtime_error(
        "Contact IK orientation_tolerance_rad must be finite and positive");
  if (!std::isfinite(jointRegularization_) || jointRegularization_ < 0 ||
      maxIterations_ <= 0 || maxIterations_ > 100)
    throw std::runtime_error(
        "Invalid contact IK regularization or iteration limit");
  if (pelvisMode == PelvisMode::Adjustable) {
    const auto adjustment = options["pelvis_xy_adjustment"];
    walking_ =
        WalkingOptions{options["max_pelvis_height"].as<double>(),
                       adjustment ? adjustment.as<double>()
                                  : std::numeric_limits<double>::infinity(),
                       options["stance_knee"].as<double>(),
                       options["knee_weight"].as<double>(),
                       options["pelvis_position_weight"].as<double>(),
                       options["lateral_pelvis_scale"].as<double>()};
    for (const double value :
         {walking_->maxHeight, walking_->stanceKnee, walking_->kneeWeight,
          walking_->pelvisPositionWeight, walking_->lateralPelvisScale})
      if (!std::isfinite(value))
        throw std::runtime_error("Non-finite walking IK setting");
    if ((adjustment && !std::isfinite(walking_->pelvisAdjustment)) ||
        walking_->pelvisAdjustment < 0 || walking_->kneeWeight < 0 ||
        walking_->pelvisPositionWeight < 0 ||
        walking_->lateralPelvisScale < 0 || walking_->lateralPelvisScale > 1)
      throw std::runtime_error("Invalid walking IK cost or pelvis adjustment");
  }
  if (model.joints().empty() ||
      model.joints()[0].type != RobotModel::JointType::Floating)
    throw std::runtime_error("Contact IK requires a floating model root");
  low_ = Eigen::VectorXd::Constant(model.configurationSize(), -1e10);
  high_ = -low_;
  for (const auto &joint : model.joints())
    if (joint.limited) {
      low_[joint.positionIndex] = joint.lower;
      high_[joint.positionIndex] = joint.upper;
    }
  for (const auto &joint : robot.joints) {
    const int p = model.jointInfo(model.joint(joint.model_joint)).positionIndex;
    low_[p] = std::max(low_[p], joint.position_min);
    high_[p] = std::min(high_[p], joint.position_max);
    initial_[p] = joint.default_position;
  }
  for (const auto &entry : options["joint_limits"]) {
    const int p = model.jointInfo(model.joint(entry.first.as<std::string>()))
                      .positionIndex;
    low_[p] = std::max(low_[p], entry.second[0].as<double>());
    high_[p] = std::min(high_[p], entry.second[1].as<double>());
  }
  if ((low_.array() > high_.array()).any())
    throw std::runtime_error("Empty reference joint bounds");
  std::set<int> seen;
  for (int side = 0; side < 2; ++side) {
    const auto name = side == 0 ? "left_foot" : "right_foot";
    feet_[side] = model.frame(rig["contacts"][name].as<std::string>());
    int body = feet_[side].body;
    while (body != pelvis_) {
      if (body <= 0)
        throw std::runtime_error(
            "Contact is not a descendant of the configured pelvis");
      for (int id : model.bodyInfo(body).joints) {
        if (model.jointInfo(id).type == RobotModel::JointType::Floating ||
            !seen.insert(id).second)
          throw std::runtime_error(
              "Contact chains must have independent scalar joints");
        joints_.push_back(id);
      }
      body = model.bodyInfo(body).parent;
    }
    if (walking_) {
      const int knee = model.joint(rig["knees"][side].as<std::string>());
      auto it = std::find(joints_.begin(), joints_.end(), knee);
      if (it == joints_.end())
        throw std::runtime_error("Knee is outside its contact chain");
      knees_[side] = int(it - joints_.begin());
      const int p = model.jointInfo(knee).positionIndex;
      const double target = walking_->stanceKnee;
      if (target < low_[p] || target > high_[p])
        throw std::runtime_error("Stance knee is outside reference bounds");
    }
  }
  initial_ = initial_.cwiseMax(low_).cwiseMin(high_);
}
LegIKSolution LegIK::solve(const LegIKProblem &problem, const Pose &previous,
                           const Eigen::Vector2d &offset, double height) {
  const int n = int(joints_.size()), nv = n + 3, rows = 12 + 2 + 2 + n;
  if (previous.size() != model_.configurationSize() || !previous.allFinite() ||
      !problem.pelvis.allFinite() || !problem.rotation.allFinite())
    throw std::runtime_error("Invalid contact IK seed/target");
  Eigen::VectorXd low(nv), high(nv), x(nv), prior(n);
  for (int k = 0; k < n; ++k) {
    const int p = model_.jointInfo(joints_[k]).positionIndex;
    low[k] = low_[p];
    high[k] = high_[p];
    prior[k] = previous[p];
    x[k] = prior[k];
  }
  low.segment<2>(n).setConstant(walking_ ? -walking_->pelvisAdjustment : 0.);
  high.segment<2>(n) = -low.segment<2>(n);
  low[n + 2] = walking_ ? problem.minimumHeight : problem.pelvis.z();
  high[n + 2] = walking_ ? walking_->maxHeight : problem.pelvis.z();
  if (low[n + 2] > high[n + 2])
    throw std::runtime_error("Empty pelvis-height bounds");
  x.segment<2>(n) = offset;
  x[n + 2] = height;
  x = x.cwiseMax(low).cwiseMin(high);
  Eigen::Matrix3d basis = yawRotation(yaw(problem.rotation)).toRotationMatrix();
  Pose pose = previous;
  LegIKSolution result;
  auto evaluate = [&](const Eigen::VectorXd &v, double weight,
                      Eigen::MatrixXd *jac) {
    pose = previous;
    for (int k = 0; k < n; ++k)
      pose[model_.jointInfo(joints_[k]).positionIndex] = v[k];
    pose.head<3>().setZero();
    setQuaternion(pose, Eigen::Quaterniond::Identity());
    model_.forward(data_.get(), pose);
    const Transform local = model_.transform(data_.get(), pelvis_);
    const Eigen::Matrix3d rotation =
        problem.rotation * local.linear().transpose();
    Eigen::Vector3d position =
        problem.pelvis + basis * Eigen::Vector3d(v[n], v[n + 1], 0);
    position.z() = v[n + 2];
    pose.head<3>() = position - rotation * local.translation();
    setQuaternion(pose, Eigen::Quaterniond(rotation));
    model_.forward(data_.get(), pose);
    Eigen::VectorXd e = Eigen::VectorXd::Zero(rows);
    if (jac)
      jac->setZero(rows, nv);
    for (int f = 0; f < 2; ++f) {
      const Transform actual = model_.frameTransform(data_.get(), feet_[f]);
      const Eigen::Vector3d er =
          logSO3(actual.linear() * problem.feet[f].linear().transpose());
      e.segment<3>(6 * f) =
          20 * weight * (actual.translation() - problem.feet[f].translation());
      e.segment<3>(6 * f + 3) = 4 * weight * er;
      if (jac) {
        const auto full = model_.frameJacobian(data_.get(), feet_[f]);
        const double a = er.norm();
        const auto w = skew(er);
        const Eigen::Matrix3d inverse =
            Eigen::Matrix3d::Identity() - .5 * w +
            (a < 1e-5 ? 1. / 12. + a * a / 720.
                      : (1 - a / (2 * std::tan(a / 2))) / (a * a)) *
                w * w;
        for (int k = 0; k < n; ++k) {
          const int col = model_.jointInfo(joints_[k]).velocityIndex;
          jac->block<3, 1>(6 * f, k) = 20 * weight * full.col(col).head<3>();
          jac->block<3, 1>(6 * f + 3, k) =
              4 * weight * inverse * full.col(col).tail<3>();
        }
        jac->block(6 * f, n, 3, 3) = 20 * weight * basis;
      }
    }
    if (walking_) {
      for (int f = 0; f < 2; ++f) {
        const double w = walking_->kneeWeight * problem.kneeWeights[f];
        e[12 + f] = w * (v[knees_[f]] - walking_->stanceKnee);
        if (jac)
          (*jac)(12 + f, knees_[f]) = w;
      }
      const double center = walking_->pelvisPositionWeight;
      e.segment<2>(14) = center * v.segment<2>(n);
      if (jac)
        jac->block<2, 2>(14, n) = center * Eigen::Matrix2d::Identity();
    }
    e.tail(n) = jointRegularization_ * (v.head(n) - prior);
    if (jac)
      jac->block(16, 0, n, n).diagonal().setConstant(jointRegularization_);
    return e;
  };
  auto optimize = [&](double weight) {
    double damping = 1e-6;
    for (int iter = 0; iter < maxIterations_; ++iter) {
      ++result.iterations;
      Eigen::MatrixXd j;
      const Eigen::VectorXd e = evaluate(x, weight, &j);
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> h =
          j.transpose() * j;
      h.diagonal().array() += damping;
      const Eigen::VectorXd g = j.transpose() * e;
      Eigen::VectorXd lb = low - x, ub = high - x;
      for (int k = 0; k < nv; ++k) {
        lb[k] = std::max(lb[k], k < n ? -.3 : -.04);
        ub[k] = std::min(ub[k], k < n ? .3 : .04);
      }
      qpOASES::QProblemB qp(nv);
      qpOASES::Options opt;
      opt.setToReliable();
      opt.printLevel = qpOASES::PL_NONE;
      qp.setOptions(opt);
      int count = 100;
      if (qp.init(h.data(), g.data(), lb.data(), ub.data(), count) !=
          qpOASES::SUCCESSFUL_RETURN)
        throw std::runtime_error("Contact IK bounded QP failed");
      Eigen::VectorXd delta(nv);
      qp.getPrimalSolution(delta.data());
      if (!delta.allFinite())
        throw std::runtime_error("Non-finite contact IK update");
      bool improved = false;
      for (double scale : {1., .5, .25, .125, .0625}) {
        const Eigen::VectorXd candidate =
            (x + scale * delta).cwiseMax(low).cwiseMin(high);
        if (evaluate(candidate, weight, nullptr).squaredNorm() <
            e.squaredNorm()) {
          x = candidate;
          improved = true;
          break;
        }
      }
      if (delta.norm() < 1e-7)
        break;
      if (!improved) {
        damping *= 10;
        if (damping > 1e4)
          break;
      } else
        damping = std::max(1e-8, damping * .5);
    }
  };
  optimize(walking_ ? 1 : 10);
  if (walking_ && walking_->lateralPelvisScale != 1) {
    low[n + 1] = high[n + 1] = walking_->lateralPelvisScale * x[n + 1];
    x[n + 1] = low[n + 1];
    optimize(1);
  }
  auto errors = [&] {
    const auto e = evaluate(x, 1, nullptr);
    result.positionError =
        std::max(e.head<3>().norm(), e.segment<3>(6).norm()) / 20;
    result.orientationError =
        std::max(e.segment<3>(3).norm(), e.segment<3>(9).norm()) / 4;
  };
  errors();
  if (walking_ &&
      (result.positionError > .001 || result.orientationError > .01)) {
    optimize(10);
    errors();
  }
  result.pose = pose;
  result.offset = x.segment<2>(n);
  result.height = x[n + 2];
  result.converged = result.positionError <= positionTolerance_ &&
                     result.orientationError <= orientationTolerance_;
  return result;
}
} // namespace igris_c_inference::kinematic
