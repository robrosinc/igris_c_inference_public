// Sweep the symmetric planted stance using the same geometry and limits as HWC.
#include "modules/motion_generator/kinematic/KinematicGenerator.h"

#include <iostream>

using namespace igris_c_inference;
using namespace igris_c_inference::kinematic;

int main(int argc, char **argv) {
  if (argc != 2 && argc != 7) {
    std::cerr << "Usage: standing_sweep PROFILE_DIR [MIN_H MAX_H DH DB DX]\n";
    return 2;
  }
  try {
    const std::filesystem::path profile(argv[1]);
    const auto source =
        YAML::LoadFile((profile / "command.yaml")
                           .string())["igris_c_inference_commands"]["terms"]
                                     ["motion"]["source"]["params"];
    const auto path = profile / source["generator"].as<std::string>();
    const auto standing = YAML::LoadFile(path.string())["standing"];
    KinematicGenerator generator(
        path, LoadRobotConfig((profile / "robot.yaml").string()),
        source["torso_body"].as<std::string>(),
        source["waist_joints"].as<std::vector<std::string>>(), false);
    if (argc == 7)
      generator.standing().writeSeeds(
          std::cout, std::stod(argv[2]), std::stod(argv[3]), std::stod(argv[4]),
          std::stod(argv[5]), std::stod(argv[6]), true);
    else
      generator.standing().writeSeeds(std::cout,
                                      standing["min_hip_height"].as<double>(),
                                      standing["max_hip_height"].as<double>());
    return std::cout.good() ? 0 : 1;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
