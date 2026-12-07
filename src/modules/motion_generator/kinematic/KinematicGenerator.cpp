#include "modules/motion_generator/kinematic/KinematicGenerator.h"

#include <stdexcept>

namespace igris_c_inference::kinematic {
namespace {

YAML::Node loadConfig(const std::filesystem::path &path) {
  const auto config = YAML::LoadFile(path.string());
  const auto is_map = [](const YAML::Node &value) {
    return value && value.IsMap();
  };
  const auto walking = config["walking"];
  const auto standing = config["standing"];
  if (!is_map(walking) || !is_map(walking["planner"]) ||
      !is_map(walking["trajectory"]) || !is_map(walking["ik"]) ||
      !is_map(standing) || !is_map(standing["ik"]))
    throw std::runtime_error(
        "Generator config requires walking.planner, walking.trajectory, "
        "walking.ik and standing.ik: " +
        path.string());
  return config;
}

} // namespace

KinematicGenerator::KinematicGenerator(
    const std::filesystem::path &generator_path, const RobotConfig &robot,
    const std::string &torso, const std::vector<std::string> &waist_joints,
    bool load_standing_seeds)
    : config_(loadConfig(generator_path)),
      model_((generator_path.parent_path() / config_["model"].as<std::string>())
                 .string()),
      data_(model_.makeData()),
      walking_(model_, config_["rig"], config_["walking"], robot),
      waist_(model_, robot, torso, pelvisBody(), waist_joints),
      standing_(model_, config_["rig"], config_["standing"], robot,
                generator_path.parent_path(), waist_, walking_.nominalHeight(),
                walking_.feet(), load_standing_seeds),
      initial_(walking_.initialStance()) {
  standing_.checkInitialStance(initial_.pose, walking_.feet());
  reset();
}

void KinematicGenerator::reset() {
  cancelPendingStep();
  walking_.reset();
  state_ = initial_;
  standing_.reset(state_.height);
  mode_ = Mode::Standing;
}

bool KinematicGenerator::solveWalkingSample(
    const WalkingPattern::Sample &sample,
    const std::optional<Eigen::Quaterniond> &torso, double waist_change) {
  auto solved = walking_.solve(sample, state_);
  if (!solved.converged)
    return false;

  const auto apply_torso = [&](Pose &pose) {
    if (!torso)
      return;
    model_.forward(data_.get(), pose);
    const auto pelvis = model_.transform(data_.get(), pelvisBody());
    waist_.apply(pose, pelvis, *torso, state_.pose, waist_change, data_.get());
  };
  apply_torso(solved.pose);
  if (sample.closed && !standing_.supportsLanding(
                           solved.pose, sample.target.feet, sample.heading)) {
    auto centered = standing_.centerLanding(sample.target, state_);
    if (!centered.converged)
      return false;
    apply_torso(centered.pose);
    if (!standing_.supportsLanding(centered.pose, sample.target.feet,
                                   sample.heading))
      return false;
    solved = std::move(centered);
  }
  state_ = std::move(solved);
  return true;
}

const Pose &
KinematicGenerator::advance(const Eigen::Vector3d &velocity,
                            const std::optional<Eigen::Quaterniond> &torso,
                            std::optional<double> height_target, double dt,
                            double waist_rate, Eigen::Vector3d &origin_shift,
                            std::optional<StandingCommand> standing_command) {
  origin_shift.setZero();
  const auto &requested = velocity.isZero(0.) ? pending_velocity_ : velocity;
  auto sample = walking_.sample(requested, dt);
  if (!walking() && sample)
    pending_velocity_ = requested;
  if (!sample || (!walking() && !standing_.readyToWalk(state_))) {
    mode_ = pending_velocity_.isZero(0.) ? Mode::Standing : Mode::Transition;
    if (!standing_command && torso) {
      const auto r = torso->toRotationMatrix();
      standing_command =
          StandingCommand{pitch(r), -yaw(r), -std::atan2(r(2, 1), r(2, 2))};
    }
    if (standing_command)
      standing_.advance(state_, walking_.feet(), walking_.heading(),
                        *standing_command, height_target,
                        mode_ == Mode::Transition, dt, waist_rate);
    return state_.pose;
  }

  if (!walking())
    mode_ = Mode::Transition;
  if (!solveWalkingSample(*sample, torso, waist_rate * dt))
    return state_.pose;

  if (sample->closed) {
    origin_shift = state_.pose.head<3>();
    origin_shift.z() = 0;
    state_.pose.head<3>() -= origin_shift;
    standing_.landed(state_);
  }
  walking_.accept(std::move(*sample), dt, origin_shift);
  cancelPendingStep();
  if (!walking())
    mode_ = Mode::Standing;
  else if (walking_.stopping())
    mode_ = Mode::Transition;
  else
    mode_ = Mode::Walking;
  return state_.pose;
}

} // namespace igris_c_inference::kinematic
