# IGRIS-C inference

`igris_c_inference_public` runs ONNX policies for IGRIS-C and publishes
`LowCmd` when the robot is in `LOW_LEVEL_MODE`.

## Choose a profile

| Use case | Input | Guide |
| --- | --- | --- |
| **GMT motion tracking** | Full-body motion reference over SDK DDS | [GMT v1.1.1 profile](config/gmt_v1.1.1/README.md) · [v1.1.1 guide and release notes](docs/GMT.md) |
| **HWC walking teleop** | Joystick velocity and upper-body reference over SDK DDS | [HWC user guide](docs/HWC.md) |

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
the node at `install/bin/igris_c_inference_node`. The SDK supplies CycloneDDS.
Pixi supplies ONNX Runtime, OpenSSL, Eigen, yaml-cpp, RBDL, and qpOASES.

## Network settings

The selected `params.yaml` sets the DDS domain, namespace, and CycloneDDS
configuration for robot traffic and motion references. The bundled GMT profiles use
domain `0` and HWC uses domain `0`. Both use namespace `igris_c_IG00`. The node's `--domain-id`, `--namespace`,
and `--cyclonedds-xml` flags override those settings. Use the same DDS domain
and namespace on the robot and teleop producer.

For a deployment that uses local loopback, select `lo` in its CycloneDDS XML.
Point `robot.cyclonedds_xml_path` to that XML and set `CYCLONEDDS_URI` for the
teleop process. The standard robot deployment path is
`/robros/configs/cyclonedds/cyclonedds.xml`.

## VR motion viewer

Run the read-only viewer from this repository. Match the DDS domain and
namespace to the publisher. The example uses the GMT defaults.

```bash
pixi run --locked joint-viewer -- --dds-domain-id 0 --dds-namespace igris_c_IG00
```

Open `http://127.0.0.1:8765` to see the incoming pose and frame count. The
viewer accepts both DDS reference formats. For teleop's loopback replay,
pass `--dds-interface lo --dds-namespace igris_c_replay`. Use `--topic` to
override the bare DDS topic.

## Before operating the robot

Follow the deployment manual for the matching teleop version and robot-side
settings. Test the exact profile in simulation. For initial hardware checks,
mechanically support the robot and keep the emergency stop available.
