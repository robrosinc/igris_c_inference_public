# IGRIS-C inference

`igris_c_inference_public` runs ONNX policies for IGRIS-C and publishes
`LowCmd` when the robot is in `LOW_LEVEL_MODE`.

## Choose a profile

| Use case | Input | Guide |
| --- | --- | --- |
| **GMT motion tracking** | A full-body motion reference from ROS teleop | [GMT user guide and release notes](docs/GMT.md) |
| **HWC walking teleop** | DDS joystick velocity and a separate ROS upper-body reference | [HWC user guide](docs/HWC.md) |

Both guides cover the launch command, network settings, and robot setup for
their profile. For YAML fields and the shared runtime lifecycle, see the
[configuration reference](docs/USER_GUIDE.md).

## Build

Install Git and Pixi. Use Ubuntu 24.04 or a host with glibc 2.39 or newer.
From the repository root, initialize the public SDK submodule, build, and
verify the linked dependencies.

```bash
git submodule update --init
pixi install --locked
pixi run --locked build
pixi run --locked verify
```

With Go Task installed, `task build` runs the three Pixi commands. The build
uses the SDK release pinned in [sdk-version.txt](sdk-version.txt) and installs
the node under `install/`. Pixi supplies ROS 2 Jazzy, ONNX Runtime, OpenSSL,
Eigen, yaml-cpp, RBDL, and qpOASES.

## Network settings

The selected `params.yaml` sets the robot DDS domain, namespace, and CycloneDDS
configuration. The bundled profiles use DDS and ROS domain `0` and robot
namespace `igris_c_IG00`. The node's `--domain-id`, `--namespace`, and
`--cyclonedds-xml` flags override those settings. Set the ROS reference domain
in the selected `command.yaml` and match it on the teleop producer.

For a deployment that uses local loopback, select `lo` in its CycloneDDS XML.
Point `robot.cyclonedds_xml_path` to that XML and set `CYCLONEDDS_URI` for the
teleop process. The standard robot deployment path is
`/robros/configs/cyclonedds/cyclonedds.xml`.

## Before operating the robot

Follow the deployment manual for the matching teleop version and robot-side
settings. Test the exact profile in simulation. For initial hardware checks,
mechanically support the robot and keep the emergency stop available.
