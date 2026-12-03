#include "modules/motion_generator/kinematic/StandingPattern.h"

#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <tinyxml2.h>
#include <unordered_map>

namespace igris_c_inference::kinematic {
namespace {

double approach(double last, double target, double step) {
  return std::clamp(target, last - step, last + step);
}

std::vector<double> searchValues(double target, double low, double high,
                                 double spacing) {
  std::vector<double> values{std::clamp(target, low, high), low, high};
  for (double value = low + spacing; value < high; value += spacing)
    values.push_back(value);
  std::sort(values.begin(), values.end(), [target](double a, double b) {
    return std::abs(a - target) < std::abs(b - target);
  });
  values.erase(std::unique(values.begin(), values.end()), values.end());
  return values;
}

using Complex = std::complex<double>;
Complex sagittal(const Eigen::Vector3d &v) { return {v.x(), v.z()}; }

Complex rotation(double angle) { return std::polar(1., -angle); }

void indexBodies(
    const tinyxml2::XMLElement &parent,
    std::unordered_map<std::string, const tinyxml2::XMLElement *> &bodies) {
  for (auto *body = parent.FirstChildElement("body"); body;
       body = body->NextSiblingElement("body")) {
    if (const char *name = body->Attribute("name");
        name && !bodies.emplace(name, body).second)
      throw std::runtime_error(std::string("Duplicate MJCF body: ") + name);
    indexBodies(*body, bodies);
  }
}

} // namespace

StandingPattern::StandingPattern(const RobotModel &model, const YAML::Node &rig,
                                 const YAML::Node &standing,
                                 const RobotConfig &robot,
                                 const std::filesystem::path &directory,
                                 const WaistIK &waist, int torso,
                                 double walking_height)
    : model_(model), data_(model.makeData()),
      ik_(model, rig, standing["ik"], robot, LegIK::PelvisMode::Fixed),
      waist_(waist), torso_(torso), walking_height_(walking_height),
      pitch_rate_(standing["pitch_rate"].as<double>()),
      min_height_(standing["min_height"].as<double>()),
      max_height_(standing["max_height"].as<double>()),
      height_rate_(standing["height_rate"].as<double>()),
      walk_height_deceleration_(
          standing["walk_height_deceleration"].as<double>(0.4)),
      fore_aft_rate_(standing["fore_aft_rate"].as<double>()),
      waist_fraction_(standing["waist_fraction"].as<double>()),
      com_margin_(standing["com_margin"].as<double>()),
      com_check_below_height_(standing["com_check_below_height"].as<float>(
          std::numeric_limits<float>::max())),
      half_extent_(ik_.contacts()[0].halfExtent) {
  for (const double value :
       {pitch_rate_, min_height_, max_height_, height_rate_,
        walk_height_deceleration_, fore_aft_rate_, waist_fraction_, com_margin_,
        static_cast<double>(com_check_below_height_)})
    if (!std::isfinite(value))
      throw std::runtime_error("Non-finite standing setting");
  if (min_height_ <= 0 || min_height_ > walking_height_ ||
      max_height_ < walking_height_ || pitch_rate_ <= 0 || height_rate_ <= 0 ||
      walk_height_deceleration_ <= 0 || fore_aft_rate_ <= 0 ||
      waist_fraction_ < 0 || waist_fraction_ > 1 || com_margin_ <= 0 ||
      com_check_below_height_ < 0 ||
      com_margin_ >= ik_.contacts()[0].halfExtent.x())
    throw std::runtime_error(
        "Invalid standing settings or walking handoff height");

  loadSagittalModel(directory / standing["mjcf"].as<std::string>());
  deep_stance_ =
      deepStance(min_height_, waist_fraction_ * waist_.backwardPitch(),
                 waist_fraction_ * waist_.forwardPitch(),
                 static_cast<float>(min_height_) < com_check_below_height_
                     ? std::optional<double>(com_margin_ + .0005)
                     : std::nullopt);
}

void StandingPattern::loadSagittalModel(const std::filesystem::path &mjcf) {
  tinyxml2::XMLDocument document;
  if (document.LoadFile(mjcf.c_str()) != tinyxml2::XML_SUCCESS)
    throw std::runtime_error("Cannot read squat MJCF " + mjcf.string() + ": " +
                             document.ErrorStr());
  const auto *root = document.FirstChildElement("mujoco");
  const auto *world = root ? root->FirstChildElement("worldbody") : nullptr;
  if (!world)
    throw std::runtime_error("Missing worldbody in squat MJCF " +
                             mjcf.string());
  std::unordered_map<std::string, const tinyxml2::XMLElement *> bodies;
  indexBodies(*world, bodies);
  const int pelvis = ik_.pelvisBody();
  inertia_.reserve(model_.bodies().size());
  inertia_.push_back({0, Eigen::Vector3d::Zero()});
  for (std::size_t id = 1; id < model_.bodies().size(); ++id) {
    const auto &name = model_.bodyInfo(id).name;
    const auto entry = bodies.find(name);
    const auto *inertial = entry == bodies.end()
                               ? nullptr
                               : entry->second->FirstChildElement("inertial");
    BodyMass body{};
    const char *position = inertial ? inertial->Attribute("pos") : nullptr;
    if (!position || inertial->QueryDoubleAttribute("mass", &body.mass) !=
                         tinyxml2::XML_SUCCESS)
      throw std::runtime_error("Missing explicit MJCF mass or position for " +
                               name);
    std::istringstream coordinates(position);
    coordinates.imbue(std::locale::classic());
    std::string extra;
    if (!(coordinates >> body.center.x() >> body.center.y() >>
          body.center.z()) ||
        (coordinates >> extra) || !body.center.allFinite() ||
        !std::isfinite(body.mass) || body.mass <= 0)
      throw std::runtime_error("Invalid MJCF inertial for " + name);
    inertia_.push_back(body);
    mass_ += body.mass;
  }

  const auto &waist_joints = waist_.addresses();
  Pose neutral = model_.defaultPose();
  for (const auto &joint : model_.joints()) {
    if (joint.type == RobotModel::JointType::Floating ||
        std::find(waist_joints.begin(), waist_joints.end(),
                  joint.positionIndex) != waist_joints.end())
      continue;
    int ancestor = joint.body;
    while (ancestor > 0 && ancestor != pelvis)
      ancestor = model_.bodyInfo(ancestor).parent;
    if (ancestor == pelvis)
      continue;
    const double value = joint.name == "Joint_Elbow_Pitch_Left" ||
                                 joint.name == "Joint_Elbow_Pitch_Right"
                             ? -.5 * std::acos(-1.)
                             : joint.reference;
    neutral[joint.positionIndex] = value;
    balance_joints_.emplace_back(joint.positionIndex, value);
  }
  model_.forward(data_.get(), neutral);
  const auto pelvis_position =
      model_.transform(data_.get(), pelvis).translation().eval();

  std::unordered_map<int, int> groups{{pelvis, 1}};
  lower_.setConstant(-std::numeric_limits<double>::infinity());
  upper_.setConstant(std::numeric_limits<double>::infinity());
  for (std::size_t side = 0; side < addresses_.size(); ++side) {
    const auto &foot = ik_.contacts()[side];
    std::array<Complex, 3> anchors;
    int count = 0;
    for (int body = foot.body; body != pelvis;
         body = model_.bodyInfo(body).parent) {
      for (int id : model_.bodyInfo(body).joints) {
        const auto &joint = model_.jointInfo(id);
        if (!joint.axis.isApprox(Eigen::Vector3d::UnitY()))
          continue;
        if (count == 3 || !joint.position.isZero() || joint.reference != 0 ||
            neutral[joint.positionIndex] != joint.reference)
          throw std::runtime_error(
              "Squat requires a sagittal hip, knee and ankle chain");
        const int index = 2 - count++;
        const int address = joint.positionIndex;
        anchors[index] =
            sagittal(model_.transform(data_.get(), body).translation() -
                     pelvis_position);
        addresses_[side][index] = address;
        lower_[index] = std::max(lower_[index], ik_.lower(address));
        upper_[index] = std::min(upper_[index], ik_.upper(address));
        groups.emplace(body, 2 + index);
      }
    }
    if (count != 3)
      throw std::runtime_error(
          "Squat requires three sagittal leg joints per side");
    const auto sole =
        model_.frameTransform(data_.get(), foot).translation().eval();
    const Complex relative_ankle =
        anchors[2] - sagittal(sole - pelvis_position);
    if (side == 0) {
      hip_ = anchors[0];
      thigh_ = anchors[1] - anchors[0];
      shank_ = anchors[2] - anchors[1];
      ankle_ = relative_ankle;
    } else if (std::abs(anchors[0] - hip_) > 1e-8 ||
               std::abs(anchors[1] - anchors[0] - thigh_) > 1e-8 ||
               std::abs(anchors[2] - anchors[1] - shank_) > 1e-8 ||
               std::abs(relative_ankle - ankle_) > 1e-8 ||
               !foot.halfExtent.isApprox(half_extent_)) {
      throw std::runtime_error(
          "Squat requires matching sagittal leg and sole geometry");
    }
  }
  if ((lower_.array() > upper_.array()).any() || std::abs(thigh_) <= 0 ||
      std::abs(shank_) <= 0)
    throw std::runtime_error("Invalid sagittal leg dimensions or bounds");
  neutral_bend_ = std::arg(shank_ / thigh_);

  for (std::size_t id = 1; id < inertia_.size(); ++id) {
    int parent = static_cast<int>(id);
    while (parent > 0 && groups.find(parent) == groups.end())
      parent = model_.bodyInfo(parent).parent;
    auto &segment = segments_[parent ? groups.at(parent) : 0];
    const auto origin =
        parent ? model_.transform(data_.get(), parent).translation().eval()
               : pelvis_position;
    const auto &body = inertia_[id];
    segment.mass += body.mass;
    segment.moment +=
        body.mass *
        sagittal(model_.transform(data_.get(), static_cast<int>(id)) *
                     body.center -
                 origin);
  }
}

std::optional<Eigen::Vector3d>
StandingPattern::legAngles(double height, double x, double pelvisPitch) const {
  const Complex pelvis{x, height};
  const Complex pelvis_rotation = rotation(pelvisPitch);
  const Complex hip = pelvis + pelvis_rotation * hip_;
  const Complex displacement = ankle_ - hip;
  const double cosine =
      (std::norm(displacement) - std::norm(thigh_) - std::norm(shank_)) /
      (2 * std::abs(thigh_) * std::abs(shank_));
  if (std::abs(cosine) > 1)
    return std::nullopt;
  // Stay on the forward-knee branch through near-straight standing poses.
  const double knee = neutral_bend_ + std::acos(cosine);
  const double hip_pitch = wrap(std::arg(thigh_ + rotation(knee) * shank_) -
                                std::arg(displacement) - pelvisPitch);
  const double ankle_pitch = wrap(-pelvisPitch - hip_pitch - knee);
  const Eigen::Vector3d joints(hip_pitch, knee, ankle_pitch);
  if ((joints.array() < lower_.array()).any() ||
      (joints.array() > upper_.array()).any())
    return std::nullopt;
  return joints;
}

double StandingPattern::sagittalMargin(double height, double x,
                                       double pelvis_pitch, double torso_pitch,
                                       const Eigen::Vector3d &legs) const {
  const Complex pelvis{x, height};
  const Complex pelvis_rotation = rotation(pelvis_pitch);
  const Complex hip = pelvis + pelvis_rotation * hip_;
  const Complex upper_leg = rotation(pelvis_pitch + legs.x());
  const Complex lower_leg = rotation(pelvis_pitch + legs.x() + legs.y());
  const Complex knee_position = hip + upper_leg * thigh_;
  const double com =
      (segments_[0].mass * pelvis +
       segments_[0].moment * rotation(torso_pitch) +
       segments_[1].mass * pelvis + segments_[1].moment * pelvis_rotation +
       segments_[2].mass * hip + segments_[2].moment * upper_leg +
       segments_[3].mass * knee_position + segments_[3].moment * lower_leg +
       segments_[4].mass * ankle_ + segments_[4].moment)
          .real() /
      mass_;
  return half_extent_.x() - std::abs(com);
}

Eigen::Vector2d
StandingPattern::deepStance(double height, double back, double forward,
                            std::optional<double> margin) const {
  const double reach = std::abs(thigh_) + std::abs(shank_);
  const double right_angle = .5 * std::acos(-1.);
  for (double tilt = 0; tilt <= right_angle; tilt += .002) {
    const double pelvis_pitch = tilt - std::clamp(tilt, back, forward);
    const Complex hip = Complex(0, height) + rotation(pelvis_pitch) * hip_;
    const double dz = (ankle_ - hip).imag();
    if (std::abs(dz) >= reach)
      continue;
    const double dx = std::sqrt(reach * reach - dz * dz);
    const double center = (ankle_ - hip).real();
    for (double x = center - dx; x <= center + dx; x += .0005) {
      const auto legs = legAngles(height, x, pelvis_pitch);
      if (legs && (!margin || sagittalMargin(height, x, pelvis_pitch, tilt,
                                             *legs) >= *margin))
        return {tilt, x};
    }
  }
  throw std::runtime_error(
      "Configured minimum squat height has no forward solution");
}

void StandingPattern::seedLegs(Pose &pose,
                               const Eigen::Vector3d &angles) const {
  for (const auto &side : addresses_)
    for (int axis = 0; axis < 3; ++axis)
      pose[side[axis]] = angles[axis];
}

double StandingPattern::supportMargin(Pose pose, const Feet &feet,
                                      double heading,
                                      double *fore_aft_com) const {
  for (const auto &[address, value] : balance_joints_)
    pose[address] = value;
  model_.forward(data_.get(), pose);
  Eigen::Vector3d com = Eigen::Vector3d::Zero();
  for (std::size_t id = 1; id < inertia_.size(); ++id)
    com += inertia_[id].mass *
           (model_.transform(data_.get(), static_cast<int>(id)) *
            inertia_[id].center);
  const auto center = .5 * (feet[0].translation() + feet[1].translation());
  const auto in_stance = yawRotation(-heading);
  const Eigen::Vector3d local = in_stance * (com / mass_ - center);
  if (fore_aft_com)
    *fore_aft_com = local.x();
  const Eigen::Vector3d foot_interval =
      in_stance * (feet[0].translation() - feet[1].translation());
  return std::min(half_extent_.x() - std::abs(local.x()),
                  half_extent_.y() + .5 * std::abs(foot_interval.y()) -
                      std::abs(local.y()));
}

void StandingPattern::reset(double height) {
  commanded_height_.reset();
  descent_yaw_roll_limit_.reset();
  settled_height_ = height;
  torso_pitch_ = 0;
  pelvis_pitch_ = 0;
  needs_walk_preparation_ = false;
}

void StandingPattern::landed(const LegIKSolution &state) {
  descent_yaw_roll_limit_.reset();
  settled_height_ = std::clamp(state.height, min_height_, max_height_);
  pelvis_pitch_ = 0;
  needs_walk_preparation_ = false;
  model_.forward(data_.get(), state.pose);
  torso_pitch_ = pitch(model_.transform(data_.get(), torso_).linear());
}

void StandingPattern::checkInitialStance(const Pose &pose,
                                         const Feet &feet) const {
  if (supportMargin(pose, feet, 0) < com_margin_)
    throw std::runtime_error(
        "Initial HWC stance falls outside the squat CoM margin");
}

bool StandingPattern::supportsLanding(const Pose &pose, const Feet &feet,
                                      double heading) const {
  return supportMargin(pose, feet, heading) >= com_margin_ + .00015;
}

LegIKSolution StandingPattern::centerLanding(LegIKProblem target,
                                             const LegIKSolution &previous) {
  target.pelvis.z() = std::clamp(previous.height, min_height_, max_height_);
  return ik_.solve(target, previous.pose, previous.offset, previous.height);
}

bool StandingPattern::readyToWalk(const LegIKSolution &state) const {
  return !needs_walk_preparation_ ||
         (std::abs(state.height - walking_height_) < 1e-6 &&
          pelvis_pitch_ == 0 && std::abs(state.offset.x()) < .002);
}

void StandingPattern::advance(LegIKSolution &state, const Feet &feet,
                              double heading, const Eigen::Quaterniond &torso,
                              std::optional<double> height_target,
                              bool wants_walk, double dt, double waist_rate) {
  const auto heading_rotation = yawRotation(heading);
  const Eigen::Vector2d midpoint =
      (feet[0].translation() + feet[1].translation()).head<2>() / 2;
  const Eigen::Vector3d center(midpoint.x(), midpoint.y(), 0);
  const auto command = torso.toRotationMatrix();
  const double relative_yaw = yaw(command);
  const double roll = std::atan2(command(2, 1), command(2, 2));
  const double back = waist_fraction_ * waist_.backwardPitch();
  const double forward = waist_fraction_ * waist_.forwardPitch();
  const double desired_pitch =
      wants_walk ? std::clamp(pitch(command), back, forward) : pitch(command);
  if (!wants_walk && height_target)
    commanded_height_ = std::clamp(*height_target, min_height_, max_height_);
  const double target_height =
      wants_walk ? walking_height_
                 : commanded_height_.value_or(settled_height_);
  // DDS transports the height command as a float, including boundary values.
  const bool check_com =
      static_cast<float>(target_height) < com_check_below_height_;
  const bool descending = !wants_walk && target_height < state.height;
  if (!descending || !check_com)
    descent_yaw_roll_limit_.reset();
  const double yaw_roll = std::hypot(relative_yaw, roll);
  const double max_scale =
      descent_yaw_roll_limit_ && yaw_roll > *descent_yaw_roll_limit_
          ? *descent_yaw_roll_limit_ / yaw_roll
          : 1.;
  if (!wants_walk && !needs_walk_preparation_ &&
      target_height == state.height && desired_pitch >= back &&
      desired_pitch <= forward) {
    // Keep the gait's settled leg pose until a squat needs leg motion.
    Pose held = state.pose;
    model_.forward(data_.get(), held);
    const Transform pelvis = model_.transform(data_.get(), ik_.pelvisBody());
    waist_.apply(held, pelvis, torso, state.pose, waist_rate * dt, data_.get());
    if (!check_com || supportMargin(held, feet, heading) >= com_margin_) {
      state.pose = std::move(held);
      model_.forward(data_.get(), state.pose);
      torso_pitch_ =
          kinematic::pitch(model_.transform(data_.get(), torso_).linear());
      return;
    }
  }
  const double pitch_step = pitch_rate_ * dt;
  const double x_step = fore_aft_rate_ * dt;
  double height_step = height_rate_ * dt;
  if (wants_walk) {
    // Follow a constant-deceleration stop near the walking height.
    const double distance = std::abs(target_height - state.height);
    const double stop_time =
        std::sqrt(2 * distance / walk_height_deceleration_);
    const double t = std::min(dt, stop_time);
    height_step = std::min(height_step, walk_height_deceleration_ * t *
                                            (stop_time - 0.5 * t));
  }
  // A newly constrained command may start outside the margin. Restore it
  // progressively within the same per-tick pose limits.
  double fore_aft_com = 0.;
  const double previous_margin =
      check_com ? supportMargin(state.pose, feet, heading, &fore_aft_com) : 0.;
  double previous_sagittal_margin = com_margin_ + .0005;
  if (check_com) {
    if (auto legs = legAngles(state.height, state.offset.x(), pelvis_pitch_))
      previous_sagittal_margin = sagittalMargin(
          state.height, state.offset.x(), pelvis_pitch_, torso_pitch_, *legs);
  }
  const bool recovering = check_com && (previous_margin < com_margin_ ||
                                        previous_sagittal_margin < com_margin_);
  const double next_height =
      recovering ? state.height
                 : approach(state.height, target_height, height_step);
  const double required_margin =
      std::min(com_margin_, previous_margin) + .00015;
  // At a settled height, accept only progress toward the commanded torso.
  const bool holding_height =
      !recovering && !wants_walk && target_height == state.height;
  const Eigen::Quaterniond world_target = heading_rotation * torso;
  const auto torso_error = [&](const Pose &pose) {
    model_.forward(data_.get(), pose);
    return world_target.angularDistance(
        Eigen::Quaterniond(model_.transform(data_.get(), torso_).linear()));
  };
  constexpr double angular_tolerance = 1e-8; // rad
  const double previous_error = holding_height ? torso_error(state.pose) : 0.;
  if (holding_height && previous_error <= angular_tolerance)
    return;
  for (const double fraction : {1., .5, .25, 0.}) {
    const double height =
        state.height + fraction * (next_height - state.height);
    // If height cannot move this tick, find room for the next height step.
    // A deep descent can require forward lean before any further lowering.
    double pitch_goal = desired_pitch;
    double x_goal = wants_walk || !check_com ? 0. : state.offset.x();
    if (recovering)
      x_goal = state.offset.x() - fore_aft_com;
    if (fraction == 0 && next_height < state.height) {
      pitch_goal = deep_stance_.x();
      x_goal = deep_stance_.y();
    } else if (fraction == 0 && next_height > state.height) {
      pitch_goal = 0;
      x_goal = 0;
    }
    const auto pitches = searchValues(pitch_goal, torso_pitch_ - pitch_step,
                                      torso_pitch_ + pitch_step, .0015);
    const auto offsets = searchValues(x_goal, state.offset.x() - x_step,
                                      state.offset.x() + x_step, .00025);
    // Try to balance the requested yaw and roll with the legs and pitch
    // before relaxing either angle at this height.
    for (const double fraction_of_range : {1., .75, .5, .25, 0.}) {
      if (!check_com && fraction_of_range < 1.)
        break;
      const double yaw_roll_scale = fraction_of_range * max_scale;
      int refinements = 0;
      double sagittal_margin =
          std::min(com_margin_, previous_sagittal_margin) + .0005;
      const auto try_pose = [&](double torso_pitch, double x) {
        if (refinements >= 6)
          return false;
        const double overflow =
            torso_pitch - std::clamp(torso_pitch, back, forward);
        const double pelvis_pitch =
            approach(pelvis_pitch_, overflow, pitch_step);
        // Reserve space for the small change caused by the wider 3D stance.
        const auto legs = legAngles(height, x, pelvis_pitch);
        if (!legs ||
            (check_com && sagittalMargin(height, x, pelvis_pitch, torso_pitch,
                                         *legs) < sagittal_margin))
          return false;
        ++refinements;
        LegIKProblem problem{feet, center + heading_rotation *
                                                Eigen::Vector3d(x, 0, height)};
        problem.rotation =
            torsoRotation(heading, pelvis_pitch, 0).toRotationMatrix();
        Pose seed = state.pose;
        seedLegs(seed, *legs);
        auto solution =
            ik_.solve(problem, seed, Eigen::Vector2d::Zero(), height);
        if (!solution.converged || (solution.pose.tail(state.pose.size() - 7) -
                                    state.pose.tail(state.pose.size() - 7))
                                           .cwiseAbs()
                                           .maxCoeff() > 5. * dt)
          return false;
        Transform pelvis = Transform::Identity();
        pelvis.translation() = problem.pelvis;
        pelvis.linear() = problem.rotation;
        waist_.apply(solution.pose, pelvis,
                     torsoRotation(yaw_roll_scale * relative_yaw, torso_pitch,
                                   yaw_roll_scale * roll),
                     state.pose, waist_rate * dt, data_.get());
        if (holding_height &&
            previous_error - torso_error(solution.pose) <= angular_tolerance)
          return false;
        if (check_com) {
          const double shortfall =
              required_margin - supportMargin(solution.pose, feet, heading);
          if (shortfall > 0.) {
            // Use the measured 3D deficit to screen the next sagittal
            // candidate.
            sagittal_margin += shortfall;
            return false;
          }
        }
        // Carry a necessary yaw/roll reduction through the descent so the
        // next tick cannot immediately undo it at the balance boundary.
        if (descending && fraction_of_range < 1.)
          descent_yaw_roll_limit_ = yaw_roll_scale * yaw_roll;
        state = std::move(solution);
        state.height = height;
        torso_pitch_ = torso_pitch;
        pelvis_pitch_ = pelvis_pitch;
        state.offset = {x, 0};
        needs_walk_preparation_ = true;
        return true;
      };
      // Near the gait height, center the pelvis over the feet before stepping.
      if (wants_walk && std::abs(height - walking_height_) < .01) {
        for (const double x : offsets)
          for (const double torso_pitch : pitches)
            if (try_pose(torso_pitch, x))
              return;
      } else {
        for (const double torso_pitch : pitches)
          for (const double x : offsets)
            if (try_pose(torso_pitch, x))
              return;
      }
    }
    if (next_height == state.height)
      break;
  }
}

} // namespace igris_c_inference::kinematic
