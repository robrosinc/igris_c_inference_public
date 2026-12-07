#pragma once

#include "modules/motion_generator/kinematic/utils/LegIK.h"
#include "modules/motion_generator/kinematic/utils/WaistIK.h"

#include <complex>
#include <filesystem>
#include <map>

namespace igris_c_inference::kinematic {

struct StandingCommand {
  double bend, waistYaw, waistRoll;
  std::optional<double> torsoHeading = std::nullopt;
  static StandingCommand
  fromReference(const Eigen::Quaterniond &torso, double waist_yaw,
                double waist_roll,
                std::optional<double> heading = std::nullopt);
};

class StandingPattern {
public:
  using Feet = std::array<Transform, 2>;

  StandingPattern(const RobotModel &model, const YAML::Node &rig,
                  const YAML::Node &standing, const RobotConfig &robot,
                  const std::filesystem::path &directory, const WaistIK &waist,
                  double walking_height, const Feet &seed_feet,
                  bool load_seeds = true);
  void writeSeeds(std::ostream &out, double low, double high, double dh = .01,
                  double db = .02, double dx = .001, bool allow_gaps = false);
  std::complex<double> hipPosition(const LegIKSolution &state) const;
  double achievedBend() const { return torso_pitch_; }
  double sagittalSupport(const LegIKSolution &state) const;
  void reset(double pelvis_height);
  void landed(const LegIKSolution &state);
  bool readyToWalk(const LegIKSolution &state) const;
  void advance(LegIKSolution &state, const Feet &feet, double heading,
               const StandingCommand &command,
               std::optional<double> height_target, bool wants_walk, double dt,
               double waist_rate);
  void checkInitialStance(const Pose &pose, const Feet &feet) const;
  bool supportsLanding(const Pose &pose, const Feet &feet,
                       double heading) const;
  LegIKSolution centerLanding(LegIKProblem target,
                              const LegIKSolution &previous);

private:
  void sweep(std::ostream &out, double low, double high, double dh, double db,
             double dx, bool allow_gaps, bool validate_contacts);
  void loadSagittalModel(const std::filesystem::path &mjcf);
  std::optional<Eigen::Vector3d> legAngles(double height, double x,
                                           double pelvis_pitch,
                                           bool enforce_hip_limit = true) const;
  double sagittalMargin(double height, double x, double pelvis_pitch,
                        double torso_pitch, const Eigen::Vector3d &legs) const;
  Eigen::Vector2d seed(double height, double bend) const;
  std::map<double, std::vector<Eigen::Vector2d>> seeds_;
  void seedLegs(Pose &pose, const Eigen::Vector3d &angles) const;
  double supportMargin(Pose pose, const Feet &feet, double heading) const;

  const RobotModel &model_;
  RobotModel::DataPtr data_;
  LegIK ik_;
  const WaistIK &waist_;
  double walking_height_, pitch_rate_, min_height_, max_height_, height_rate_,
      walk_height_deceleration_, fore_aft_rate_, waist_fraction_, com_margin_;
  float com_check_below_height_;
  Eigen::Vector2d bend_range_;
  std::optional<double> commanded_height_;
  double settled_height_ = 0, torso_pitch_ = 0, pelvis_pitch_ = 0;

  bool needs_walk_preparation_ = false;

  struct BodyMass {
    double mass;
    Eigen::Vector3d center;
  };
  struct Segment {
    double mass = 0;
    std::complex<double> moment{0, 0};
  };

  std::vector<BodyMass> inertia_;
  std::vector<std::pair<int, double>> balance_joints_;
  std::array<std::array<int, 3>, 2> addresses_;
  Eigen::Vector3d lower_, upper_;
  std::complex<double> hip_, thigh_, shank_, ankle_;
  std::array<Segment, 5> segments_;
  double neutral_bend_, mass_ = 0;
  Feet seed_feet_;
  Eigen::Vector2d half_extent_;
};

} // namespace igris_c_inference::kinematic
