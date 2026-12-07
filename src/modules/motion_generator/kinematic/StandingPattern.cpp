#include "modules/motion_generator/kinematic/StandingPattern.h"

#include <fstream>
#include <iomanip>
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

StandingCommand StandingCommand::fromReference(const Eigen::Quaterniond &torso,
                                               double waist_yaw,
                                               double waist_roll,
                                               std::optional<double> heading) {
  // Remove the direct Z-X waist rotations. atan2 retains bends beyond pi/2.
  const Eigen::Matrix3d sagittal =
      (torso * yawRotation(waist_yaw) *
       Eigen::AngleAxisd(waist_roll, Eigen::Vector3d::UnitX()))
          .toRotationMatrix();
  return {std::atan2(-sagittal(2, 0), sagittal(2, 2)), waist_yaw, waist_roll,
          heading};
}

StandingPattern::StandingPattern(const RobotModel &model, const YAML::Node &rig,
                                 const YAML::Node &standing,
                                 const RobotConfig &robot,
                                 const std::filesystem::path &directory,
                                 const WaistIK &waist, double walking_height,
                                 const Feet &seed_feet, bool load_seeds)
    : model_(model), data_(model.makeData()),
      ik_(model, rig, standing["ik"], robot, LegIK::PelvisMode::Fixed),
      waist_(waist), walking_height_(walking_height),
      pitch_rate_(standing["pitch_rate"].as<double>()),
      min_height_(standing["min_hip_height"].as<double>()),
      max_height_(standing["max_hip_height"].as<double>()),
      height_rate_(standing["height_rate"].as<double>()),
      walk_height_deceleration_(
          standing["walk_height_deceleration"].as<double>(0.4)),
      fore_aft_rate_(standing["fore_aft_rate"].as<double>()),
      waist_fraction_(standing["waist_fraction"].as<double>()),
      com_margin_(standing["com_margin"].as<double>()),
      com_check_below_height_(standing["com_check_below_height"].as<float>(
          std::numeric_limits<float>::max())),
      seed_feet_(seed_feet), half_extent_(ik_.contacts()[0].halfExtent) {
  for (const double value :
       {pitch_rate_, min_height_, max_height_, height_rate_,
        walk_height_deceleration_, fore_aft_rate_, waist_fraction_, com_margin_,
        static_cast<double>(com_check_below_height_)})
    if (!std::isfinite(value))
      throw std::runtime_error("Non-finite standing setting");
  if (min_height_ <= 0 || min_height_ > max_height_ || pitch_rate_ <= 0 ||
      height_rate_ <= 0 || walk_height_deceleration_ <= 0 ||
      fore_aft_rate_ <= 0 || waist_fraction_ < 0 || waist_fraction_ > 1 ||
      com_margin_ <= 0 || com_check_below_height_ < 0 ||
      com_margin_ >= ik_.contacts()[0].halfExtent.x())
    throw std::runtime_error(
        "Invalid standing settings or walking handoff height");

  loadSagittalModel(directory / standing["mjcf"].as<std::string>());
  if (walking_height_ + hip_.imag() < min_height_ ||
      walking_height_ + hip_.imag() > max_height_)
    throw std::runtime_error("Walking hip height outside standing range");
  const auto range = standing["bend_range"];
  bend_range_ = {range ? range[0].as<double>() : -.2,
                 range ? range[1].as<double>() : 1.7};
  if (!bend_range_.allFinite() || bend_range_.x() >= bend_range_.y())
    throw std::runtime_error("Invalid standing bend_range");
  if (!load_seeds)
    return;
  const auto path =
      directory / standing["seed_table"].as<std::string>("standing_seeds.csv");
  std::ifstream file(path);
  // A legacy custom profile without a table key can bootstrap its own seeds.
  std::stringstream generated;
  if (!file && !standing["seed_table"])
    sweep(generated, min_height_, max_height_, .01, .02, .001, false, false);
  std::istream &input =
      file.is_open() ? static_cast<std::istream &>(file) : generated;
  std::string line;
  if (!std::getline(input, line) ||
      line != "hip_height_m,torso_bend_rad,hip_fore_aft_m")
    throw std::runtime_error("Cannot read standing seed table: " +
                             path.string());
  while (std::getline(input, line)) {
    std::istringstream row(line);
    double height, bend, x;
    char first, second;
    if (!(row >> height >> first >> bend >> second >> x) || first != ',' ||
        second != ',' || !(row >> std::ws).eof() ||
        !Eigen::Vector3d(height, bend, x).allFinite())
      throw std::runtime_error("Invalid standing seed row in " + path.string());
    auto &points = seeds_[height];
    if (!points.empty() && bend <= points.back().x())
      throw std::runtime_error("Unordered standing seed row");
    points.emplace_back(bend, x);
  }
  if (seeds_.empty())
    throw std::runtime_error("Empty standing seed table");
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
StandingPattern::legAngles(double height, double x, double pelvisPitch,
                           bool enforce_hip_limit) const {
  const Complex hip{x, height};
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
  if ((joints.tail<2>().array() < lower_.tail<2>().array()).any() ||
      (joints.tail<2>().array() > upper_.tail<2>().array()).any() ||
      (enforce_hip_limit && (hip_pitch < lower_[0] || hip_pitch > upper_[0])))
    return std::nullopt;
  return joints;
}

double StandingPattern::sagittalMargin(double height, double x,
                                       double pelvis_pitch, double torso_pitch,
                                       const Eigen::Vector3d &legs) const {
  const Complex hip{x, height};
  const Complex pelvis_rotation = rotation(pelvis_pitch);
  const Complex pelvis = hip - pelvis_rotation * hip_;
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

void StandingPattern::writeSeeds(std::ostream &out, double low, double high,
                                 double dh, double db, double dx,
                                 bool allow_gaps) {
  sweep(out, low, high, dh, db, dx, allow_gaps, true);
}

void StandingPattern::sweep(std::ostream &out, double low, double high,
                            double dh, double db, double dx, bool allow_gaps,
                            bool validate_contacts) {
  if (!(low >= 0 && low <= high && dh > 0 && db > 0 && dx > 0) ||
      !Eigen::Vector3d(dh, db, dx).allFinite() || !std::isfinite(high))
    throw std::invalid_argument("Invalid standing sweep bounds or spacing");

  out << "hip_height_m,torso_bend_rad,hip_fore_aft_m\n"
      << std::fixed << std::setprecision(5);
  const int heights = std::max(1, int(std::ceil((high - low) / dh - 1e-9)));
  const int bends = std::max(
      1, int(std::ceil((bend_range_.y() - bend_range_.x()) / db - 1e-9)));
  const double reach = std::abs(thigh_) + std::abs(shank_);
  for (int hi = 0; hi <= (low == high ? 0 : heights); ++hi) {
    const double h = low + (high - low) * hi / heights;
    bool found = false;
    for (int bi = 0; bi <= bends; ++bi) {
      const double b =
          bend_range_.x() + (bend_range_.y() - bend_range_.x()) * bi / bends;
      const double pp =
          b - std::clamp(b, waist_fraction_ * waist_.backwardPitch(),
                         waist_fraction_ * waist_.forwardPitch());
      struct Point {
        double score, x;
        Eigen::Vector3d legs;
      };
      std::vector<Point> candidates;
      for (int xi = -int(std::ceil(reach / dx));
           xi <= int(std::ceil(reach / dx)); ++xi) {
        const double x = xi * dx;
        const auto legs = legAngles(h, x, pp);
        if (!legs)
          continue;
        const double reserve = sagittalMargin(h, x, pp, b, *legs) - com_margin_;
        if (reserve < 0.)
          continue;
        const double clearance = .12 * std::min((*legs - lower_).minCoeff(),
                                                (upper_ - *legs).minCoeff());
        const double score = std::min(clearance, reserve) - .01 * std::abs(x);
        candidates.push_back({score, x, *legs});
      }
      std::stable_sort(
          candidates.begin(), candidates.end(),
          [](const Point &a, const Point &b) { return a.score > b.score; });
      for (const auto &point : candidates) {
        if (validate_contacts) {
          const Complex pelvis = Complex(point.x, h) - rotation(pp) * hip_;
          LegIKProblem target{seed_feet_, {pelvis.real(), 0, pelvis.imag()}};
          target.rotation = torsoRotation(0, pp, 0).toRotationMatrix();
          Pose prior = ik_.defaultPose();
          seedLegs(prior, point.legs);
          auto solved =
              ik_.solve(target, prior, Eigen::Vector2d::Zero(), pelvis.imag());
          if (!solved.converged)
            continue;
          Transform frame = Transform::Identity();
          frame.linear() = target.rotation;
          frame.translation() = target.pelvis;
          waist_.applyJoints(solved.pose, frame,
                             {0, 0, waist_.pitchReference() - (b - pp)}, prior,
                             10., data_.get());
          if (supportMargin(solved.pose, seed_feet_, 0) < com_margin_)
            continue;
        }
        out << h << ',' << b << ',' << point.x << '\n';
        found = true;
        break;
      }
    }
    if (!found && !allow_gaps)
      throw std::runtime_error("No sagittal seed at height " +
                               std::to_string(h));
  }
}

double StandingPattern::sagittalSupport(const LegIKSolution &state) const {
  Eigen::Vector3d legs;
  for (int i = 0; i < 3; ++i)
    legs[i] = state.pose[addresses_[0][i]];
  const Complex hip = hipPosition(state);
  const auto analytic = legAngles(hip.imag(), hip.real(), pelvis_pitch_);
  return sagittalMargin(hip.imag(), hip.real(), pelvis_pitch_, torso_pitch_,
                        analytic.value_or(legs));
}

Eigen::Vector2d StandingPattern::seed(double height, double bend) const {
  if (seeds_.empty())
    throw std::logic_error("Standing replay requires loaded sweep seeds");
  const auto at = [&](const auto &row) -> Eigen::Vector2d {
    const auto it = std::lower_bound(
        row.begin(), row.end(), bend,
        [](const auto &point, double b) { return point.x() < b; });
    if (it == row.begin())
      return row.front();
    if (it == row.end())
      return row.back();
    const auto &a = *std::prev(it);
    return a + ((*it - a) * ((bend - a.x()) / (it->x() - a.x())));
  };
  const auto hi = seeds_.lower_bound(height);
  if (hi == seeds_.begin())
    return at(hi->second);
  if (hi == seeds_.end())
    return at(seeds_.rbegin()->second);
  const auto lo = std::prev(hi);
  const double mix = (height - lo->first) / (hi->first - lo->first);
  return (1. - mix) * at(lo->second) + mix * at(hi->second);
}

void StandingPattern::seedLegs(Pose &pose,
                               const Eigen::Vector3d &angles) const {
  for (const auto &side : addresses_)
    for (int axis = 0; axis < 3; ++axis)
      pose[side[axis]] = angles[axis];
}

double StandingPattern::supportMargin(Pose pose, const Feet &feet,
                                      double heading) const {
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
  const Eigen::Vector3d foot_interval =
      in_stance * (feet[0].translation() - feet[1].translation());
  return std::min(half_extent_.x() - std::abs(local.x()),
                  half_extent_.y() + .5 * std::abs(foot_interval.y()) -
                      std::abs(local.y()));
}

Complex StandingPattern::hipPosition(const LegIKSolution &state) const {
  return Complex(state.offset.x(), state.height) +
         rotation(pelvis_pitch_) * hip_;
}

void StandingPattern::reset(double pelvis_height) {
  commanded_height_.reset();
  settled_height_ = pelvis_height + hip_.imag();
  torso_pitch_ = 0;
  pelvis_pitch_ = 0;
  needs_walk_preparation_ = false;
}

void StandingPattern::landed(const LegIKSolution &state) {
  pelvis_pitch_ = 0;
  settled_height_ =
      std::clamp(hipPosition(state).imag(), min_height_, max_height_);
  needs_walk_preparation_ = false;
  torso_pitch_ = waist_.pitchReference() - state.pose[waist_.addresses()[2]];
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
  target.pelvis.z() =
      std::clamp(previous.height + hip_.imag(), min_height_, max_height_) -
      hip_.imag();
  return ik_.solve(target, previous.pose, previous.offset, previous.height);
}

bool StandingPattern::readyToWalk(const LegIKSolution &state) const {
  return !needs_walk_preparation_ ||
         (std::abs(state.height - walking_height_) < 1e-6 &&
          pelvis_pitch_ == 0 && std::abs(state.offset.x()) < .002);
}

void StandingPattern::advance(LegIKSolution &state, const Feet &feet,
                              double heading, const StandingCommand &command,
                              std::optional<double> height_target,
                              bool wants_walk, double dt, double waist_rate) {
  const double back = waist_fraction_ * waist_.backwardPitch();
  const double forward = waist_fraction_ * waist_.forwardPitch();
  const auto waistBend = [&](double bend) {
    return std::clamp(bend, back, forward);
  };
  const double requested =
      std::clamp(command.bend, bend_range_.x(), bend_range_.y());
  const double goal = wants_walk ? waistBend(requested) : requested;
  if (!wants_walk && height_target)
    commanded_height_ = std::clamp(*height_target, min_height_, max_height_);
  const Complex hip = hipPosition(state);
  const double height = hip.imag(), x0 = hip.real();
  const double target = wants_walk
                            ? walking_height_ + hip_.imag()
                            : commanded_height_.value_or(settled_height_);
  const bool check = static_cast<float>(target) < com_check_below_height_;
  const auto heading_rotation = yawRotation(heading);
  const auto middle = .5 * (feet[0].translation() + feet[1].translation());
  const Eigen::Vector3d center(middle.x(), middle.y(), 0);
  const double bend_step = std::min(pitch_rate_, waist_rate) * dt;
  const double previous_waist = torso_pitch_ - pelvis_pitch_;
  const auto pelvisBend = [&](double bend, double scale) {
    const double target_pitch = bend - waistBend(bend);
    // Walking can land outside the standing waist allocation. Transfer the
    // excess to the pelvis at the joint rates, including during IK
    // backtracking.
    if (std::abs(previous_waist - waistBend(previous_waist)) < 1e-10)
      return target_pitch;
    const double tilt =
        approach(pelvis_pitch_, target_pitch, scale * bend_step);
    return bend -
           approach(previous_waist, bend - tilt, scale * waist_rate * dt);
  };
  const double x_step = fore_aft_rate_ * dt;
  std::optional<double> world_heading;
  if (command.torsoHeading)
    world_heading = heading + *command.torsoHeading;
  const auto applyWaist = [&](Pose &pose, const Transform &pelvis,
                              double waist_bend) {
    waist_.applyJoints(pose, pelvis,
                       {command.waistYaw, command.waistRoll,
                        waist_.pitchReference() - waist_bend},
                       state.pose, waist_rate * dt, data_.get(), world_heading);
  };
  // Retain the settled walking leg pose when only upper joints are requested.
  if (!needs_walk_preparation_ && target == height && !check &&
      goal == waistBend(goal)) {
    model_.forward(data_.get(), state.pose);
    const Transform pelvis = model_.transform(data_.get(), ik_.pelvisBody());
    Pose next = state.pose;
    torso_pitch_ = approach(torso_pitch_, goal, bend_step);
    if (torso_pitch_ == 0. &&
        command.torsoHeading.value_or(command.waistYaw) == 0. &&
        command.waistRoll == 0.)
      waist_.apply(next, pelvis, Eigen::Quaterniond::Identity(), state.pose,
                   waist_rate * dt, data_.get());
    else
      applyWaist(next, pelvis, torso_pitch_);
    state.pose = std::move(next);
    return;
  }

  double dz = height_rate_ * dt;
  if (wants_walk) {
    const double stop =
        std::sqrt(2. * std::abs(target - height) / walk_height_deceleration_);
    const double t = std::min(stop, dt);
    dz = std::min(dz, walk_height_deceleration_ * t * (stop - .5 * t));
  }
  const auto previous = legAngles(height, x0, pelvis_pitch_);
  const double previous_margin =
      previous
          ? sagittalMargin(height, x0, pelvis_pitch_, torso_pitch_, *previous)
          : com_margin_;
  const bool recovering = check && previous_margin < com_margin_ - 1.e-9;
  const double required =
      recovering ? std::min(com_margin_, previous_margin + .0001) : com_margin_;
  const double next_h = recovering ? height : approach(height, target, dz);
  const double b0 = torso_pitch_;
  // Look ahead in height when preparing. Seeds never set joint or pitch
  // limits.
  const double guide_height = approach(height, target, .025);
  const auto guide = seed(guide_height, goal);
  double guide_x = guide.y();
  // Outside the balanced envelope, shift along the nearest branch to reduce
  // hip-pitch limit error. Knee and ankle limits still bound every probe.
  if (!check && !wants_walk) {
    const double tilt = goal - waistBend(goal);
    const auto error = [&](double x) {
      const auto q = legAngles(guide_height, x, tilt, false);
      return q ? std::abs(q->x() - std::clamp(q->x(), lower_.x(), upper_.x()))
               : std::numeric_limits<double>::infinity();
    };
    double best = error(guide_x);
    for (double step = .01; best > 0 && step >= .000125; step *= .5) {
      while (best > 0) {
        const double left = error(guide_x - step),
                     right = error(guide_x + step);
        if (std::min(left, right) >= best)
          break;
        guide_x += left < right ? -step : step;
        best = std::min(left, right);
      }
    }
  }
  struct Candidate {
    LegIKSolution legs;
    double bend, pelvis_pitch;
  };
  const auto solve = [&](double h, double bend_goal,
                         double x_goal) -> std::optional<Candidate> {
    Eigen::Vector2d best(b0, x0);
    double best_b = std::numeric_limits<double>::infinity(), best_x = best_b;
    double best_shortfall = std::numeric_limits<double>::infinity();
    const auto tryPoint = [&](double b, double x) {
      b = approach(b0, std::clamp(b, bend_range_.x(), bend_range_.y()),
                   bend_step);
      x = approach(x0, x, x_step);
      const double db = std::abs(b - bend_goal), dx = std::abs(x - x_goal);
      if (!recovering && (db > best_b || (db == best_b && dx >= best_x)))
        return;
      const double pp = pelvisBend(b, 1.);
      const auto q = legAngles(h, x, pp);
      if (!q)
        return;
      const double margin =
          check ? sagittalMargin(h, x, pp, b, *q) : com_margin_;
      if (margin < required && check)
        return;
      // A newly active margin takes priority over tracking until restored.
      const double shortfall = std::max(0., com_margin_ - margin);
      if (recovering && (shortfall > best_shortfall ||
                         (shortfall == best_shortfall &&
                          (db > best_b || (db == best_b && dx >= best_x)))))
        return;
      best_shortfall = shortfall;
      best = {b, x};
      best_b = db;
      best_x = dx;
    };
    // Bound-constrained pattern search in (bend,x). Seed from the previous
    // state and the sweep, then refine the best point at the exact requested
    // height.
    tryPoint(bend_goal, x_goal);
    if (!std::isfinite(best_b) || (recovering && best_shortfall > 0.)) {
      const auto warm = seed(h, bend_goal);
      tryPoint(bend_goal, x0);
      tryPoint(warm.x(), warm.y());
      tryPoint(b0, x0);
      for (int i = -2; i <= 2; ++i)
        for (int j = -2; j <= 2; ++j)
          tryPoint(b0 + i * bend_step / 2., x0 + j * x_step / 2.);
      if (!std::isfinite(best_b))
        return std::nullopt;
      for (int level = 0; level < 8; ++level) {
        const auto start = best;
        const double scale = std::ldexp(.5, -level);
        for (double b : {start.x() - bend_step * scale, start.x(),
                         start.x() + bend_step * scale, bend_goal})
          for (double x : {start.y() - x_step * scale, start.y(),
                           start.y() + x_step * scale, x_goal})
            tryPoint(b, x);
      }
    }
    // At a fixed height, prepare a shift if the requested bend is still
    // ahead but the locally optimal step would repeat the previous pose.
    if (h == height && best.x() == b0 && best.y() == x0 &&
        (std::abs(goal - b0) > 1e-8 || h != target) && !recovering)
      return std::nullopt;
    // Near extension a small Cartesian step can require a large knee step.
    // Backtrack all task coordinates and retain the actual wide-stance IK
    // branch.
    for (double scale : {1., .5, .25, .125, .0625, .03125}) {
      // Widening the sagittal seed to the planted stance narrows the feasible
      // x interval near extension. Test both ends if the preferred x fails.
      const std::array offsets{best.y(), x0 - x_step, x0 + x_step};
      for (const double trial_x : offsets) {
        const double b = b0 + scale * (best.x() - b0),
                     x = x0 + scale * (trial_x - x0);
        const double z = height + scale * (h - height),
                     pp = pelvisBend(b, scale);
        const auto legs = legAngles(z, x, pp);
        if (!legs || (check && sagittalMargin(z, x, pp, b, *legs) < required))
          continue;
        const Complex origin = Complex(x, z) - rotation(pp) * hip_;
        LegIKProblem problem{
            feet, center + heading_rotation * Eigen::Vector3d(origin.real(), 0,
                                                              origin.imag())};
        problem.rotation = torsoRotation(heading, pp, 0).toRotationMatrix();
        Pose prior = state.pose;
        seedLegs(prior, *legs);
        auto solution =
            ik_.solve(problem, prior, Eigen::Vector2d::Zero(), origin.imag());
        const auto withinRate = [&](const LegIKSolution &candidate) {
          const auto n = state.pose.size() - 7;
          return candidate.converged &&
                 (candidate.pose.tail(n) - state.pose.tail(n))
                         .cwiseAbs()
                         .maxCoeff() <= 5. * dt;
        };
        if (!withinRate(solution)) {
          // Near knee extension the sagittal seed and the last wide-stance
          // solution can lie on opposite sides of the contact IK singularity.
          solution = ik_.solve(problem, state.pose, Eigen::Vector2d::Zero(),
                               origin.imag());
          if (!withinRate(solution))
            continue;
        }
        Transform pelvis = Transform::Identity();
        pelvis.translation() = problem.pelvis;
        pelvis.linear() = problem.rotation;
        applyWaist(solution.pose, pelvis, b - pp);
        solution.offset = {origin.real(), 0};
        return Candidate{std::move(solution), b, pp};
      }
    }
    return std::nullopt;
  };
  const bool center_for_walk = wants_walk && std::abs(target - height) < .02;
  const double x_goal = center_for_walk ? hip_.real() : guide_x;
  std::optional<Candidate> result;
  for (double fraction : {1., .5, .25}) {
    result = solve(height + fraction * (next_h - height), goal, x_goal);
    if (result || next_h == height)
      break;
  }
  if (!result && recovering && target < height)
    result = solve(approach(height, target, dz), goal, guide.y());
  if (!result && next_h != height)
    result = solve(next_h, b0, x0);
  if (!result && next_h != height) {
    // A descent near full knee extension can require bending farther for
    // one tick even when the operator is straightening.
    for (double b : {b0 + bend_step, b0 - bend_step}) {
      result = solve(next_h, b, guide_x);
      if (result)
        break;
    }
  }
  if (!result)
    result = solve(height, next_h == height ? b0 : guide.x(),
                   center_for_walk ? hip_.real() : guide_x);
  if (result) {
    state = std::move(result->legs);
    torso_pitch_ = result->bend;
    pelvis_pitch_ = result->pelvis_pitch;
    needs_walk_preparation_ = true;
    return;
  }
  // A saturated leg reference still accepts independent waist roll/yaw
  // commands.
  model_.forward(data_.get(), state.pose);
  const Transform pelvis = model_.transform(data_.get(), ik_.pelvisBody());
  Pose held = state.pose;
  applyWaist(held, pelvis, previous_waist);
  state.pose = std::move(held);
}

} // namespace igris_c_inference::kinematic
