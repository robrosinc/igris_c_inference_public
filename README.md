# IGRIS-C inference

`igris_c_inference_public` runs configurable ONNX policies on IGRIS-C. A policy
directory selects robot state processing, named command terms, observation
terms, action processing, and the model itself. This release bundles the
`gmt_v1.1.1` motion-tracking policy. Use the corresponding Git release tag for
previous model versions and their instructions. The runtime also supports
other policy configurations with different command sources, ONNX inputs, and
joint subsets.

The bundled policy uses a 300 Hz control path and a 50 Hz policy path:

```text
LowState ──> state processing ──> observation terms ──> ONNX ──> action term
                    ^                    ^                          │
                    │                    │                          v
             named robot frames    command manager              LowCmd
                                      ^
                              DDS / ROS / ONNX source
```

The bundled profile uses `motion_reference` commands with a live ROS retarget
stream. Both `motion_reference` and `sonic_motion_reference` also support
recorded motion ONNX sources.

## Release notes

### 1.1.1

- Updated the motion-tracking model to `1120-v1.0.0-finetune` for improved
  performance, packaged as [`gmt_v1.1.1`](config/gmt_v1.1.1/README.md).
- Retained only the `gmt_v1.1.1` profile. Previous profiles remain available
  in their corresponding Git release tags.
- Updated bundled robot/ROS domains to `91`, robot namespace to
  `igris_c_5e0974f3`, and wrist damping gains to `1.0`.
- Direct arm control can be configured using the commented action block;
  separate direct-mode configuration files are no longer bundled.

### 1.1.0

- Updated the motion-tracking model to a more stable version, packaged as
  `gmt_v1.1.0` (available in its Git release tag).
- Added [recommended network settings](#network-settings) for more stable
  teleoperation communication.
- Added motion streaming with timestamp-based history, reference holding on
  input loss, and automatic recovery when fresh frames arrive.
- Added direct joint overwrite support: wrist/neck control by default, with
  an optional mode that also overwrites arm and waist-yaw targets.

## Safety

**This GMT v1.1.1 release must be used with `igris_c_teleop_public v2.2.0`.**
For previous model versions, check out the corresponding Git release tag
and follow its documented teleop version requirements.

**Use GMT v1.1.1 only with the `igris_c_teleop_public` version specified in the
deployment manual, and follow the exact commands provided there. An
incompatible version or incorrect command can cause sudden robot motion.**

**We strongly recommend enabling walk mode before entering teleop mode.**
Entering teleop mode without walk mode enabled may cause a slight jolt at
startup.

The node starts in `WAIT` and waits without a startup deadline for a valid
LowState and RobotState. It then enters `IDLE` without publishing LowCmd. Once
the command source is ready, `startup.enter_low_level_mode: true` requests
low-level control once; with `false`, another component must enter that mode.
Only a confirmed low-level RobotState starts `RUNNING` and LowCmd publishing.
The first policy step uses a LowState received after that mode entry.
Leaving low-level mode returns the node to `IDLE` and discards the previous
command. A LowState timeout during `RUNNING` stops inference and LowCmd
publishing. If the control loop detects the timeout, it enters `ERROR` and
returns to `IDLE` when a fresh, valid LowState arrives. Another low-level mode
exit and entry is required before running again. If the inference worker
detects the timeout first, it reports an inference failure and `ERROR` remains
latched. Invalid states, other inference failures, and publish failures also
remain latched. State changes are printed in red. `SIGINT` or `SIGTERM` exits
the process.

`loop.state_timeout_ms` defaults to 100 ms. A stale LowState stops execution
while running; in `IDLE`, a fresh LowState is required before initialization
or inference can proceed. `startup.first_state_timeout_ms` and
`startup.command_timeout_ms` remain accepted for existing configurations but
do not end the initial wait. The node does not automatically request low-level
mode again after leaving it; a later external mode transition can resume it.
The bundled policy sets `startup.enter_low_level_mode: false`, so the robot
controller or teleop operator must enter low-level mode.

Test a new policy in simulation, mechanically support the robot, keep the
emergency stop available, and verify joint names, scales, defaults, and output
ranges before enabling motors.

For policy arm control, disable the controller's gravity compensation in the IGRIS-C system
configuration, normally `/robros/configs/robot/robot.yaml`:

```yaml
igris_c:
  controller:
    GravityCompensationModule:
      enabled: false
```

This is the robot controller file, not the policy directory's `robot.yaml`.
Restart IGRIS-C through the normal robot procedure after changing it.
For direct arm control, use the arm-only gravity compensation settings in the
[GMT v1.1.1 profile guide](config/gmt_v1.1.1/README.md).

## Build and run

This repository owns an isolated Pixi environment. Install Git and Pixi first;
Go Task is optional. ROS 2 Jazzy, ONNX Runtime, OpenSSL, Eigen, and yaml-cpp
come from that environment instead of `/usr` or
`/usr/local`. The `igris_c_sdk` submodule points to the public SDK
[`v2.1.1`](https://github.com/robrosinc/igris_c_sdk_public/tree/v2.1.1) release.
Its C++ static library and bundled CycloneDDS archives are linked directly from
`thirdparty/igris_c_sdk/cyclonedds`. Build on Ubuntu 24.04 or a host with
glibc 2.39 or newer; the Pixi toolchain uses a matching 2.39 sysroot.

After cloning, initialize the SDK submodule:

```bash
git submodule update --init
```

Before every build, remove the previous build cache with `rm -rf ./pixi`
from this repository's root. Then build and perform offline dependency
validation:

```bash
rm -rf ./pixi
task build
```

The task runs the following commands. They remain available when Go Task is not
installed:

```bash
rm -rf ./pixi
pixi install --locked
pixi run --locked build
pixi run --locked verify
```

The build checks that the SDK checkout and recorded submodule commit match the
tag in [`sdk-version.txt`](sdk-version.txt). It does not write to `/usr` or
`/usr/local`. The node is installed under `install/`. To run the node after
the required human safety review:

```bash
pixi run --locked run \
  --config "$PWD/config/gmt_v1.1.1/params.yaml"
```

Run this command from the repository root. The bundled `params.yaml` uses DDS
domain `91`, robot namespace `igris_c_5e0974f3`, and a ROS motion-reference
source on domain `91`. Set these values for your robot and producer before use.
The command-line options `--domain-id`, `--namespace`, and `--cyclonedds-xml`
override the corresponding robot transport settings in `params.yaml`; the ROS
source domain is set separately in `command.yaml`.

### Network settings

For teleoperation, we recommend setting `robot.cyclonedds_xml_path` in the
selected `params.yaml` to
`/robros/configs/cyclonedds/cyclonedds.xml`:

```yaml
igris_c_inference:
  robot:
    cyclonedds_xml_path: /robros/configs/cyclonedds/cyclonedds.xml
```

In that XML file, set the network interface (NIC) to **`lo` (loopback)**
instead of a wireless or Ethernet interface such as `wlo*` or `enp*`.
When using `lo`, the `robot.cyclonedds_xml_path` setting above is required.
In the terminal that will run the teleop module, set `CYCLONEDDS_URI` before
launching teleop:

```bash
export CYCLONEDDS_URI=file:///robros/configs/cyclonedds/cyclonedds.xml
```

## Policy directories

[`config/gmt_v1.1.1`](config/gmt_v1.1.1) is the current deployment profile.
`params.yaml` uses policy arms and eight direct wrist/neck joints.
For direct arm control, select the commented 17-joint `motion_command` block
in `action.yaml` in place of the active eight-joint block.
The profile guide documents both modes and their controller settings.
Copy the current profile to create a policy with its own model and
configuration:

```text
my_policy/
├── params.yaml       # transport, control rate, startup, and policy paths
├── policy.yaml       # policy rate, manager files, and ONNX tensor contracts
├── robot.yaml        # all 31 SDK joints, IMU transform, named frames
├── command.yaml      # registered command terms and their sources
├── observation.yaml  # ordered ONNX input groups
├── action.yaml       # named action terms, ordering, gains, and limits
├── termination.yaml  # policy termination terms
├── event.yaml        # startup and reset event terms
├── policy.onnx       # policy model
└── motion.onnx       # optional recorded motion source
```

Paths inside a YAML file are resolved relative to that YAML file. Names under
`policy.inputs` must equal the ONNX input names. Each `policy.outputs` entry
binds a named action output to a slice of an ONNX tensor.

Action configuration follows the controller manager layout:

```yaml
igris_c_inference_actions:
  apply_order: [joint_position]
  terms:
    joint_position:
      function: safe_joint_position
      output: actions
      params:
        unselected_joint_behavior: hold_current
      action_joints: [LSP, RSP]
      action_scale: [0.25, 0.25]
      kp: [100.0, 100.0]
      kd: [5.0, 5.0]
      output_clip: {min: -100.0, max: 100.0}
      lpf_cutoff_hz: 12.8
```

The registry provides `joint_position`, `safe_joint_position`, and
`motion_command_action`. The bundled profile uses `safe_joint_position` for
23 policy joints and `motion_command_action` for six wrist and two neck joints.
`safe_joint_position` can set `params.unselected_joint_behavior` to
`default` or `hold_current`. `motion_command_action` consumes no policy output.
It copies a configured slice of a command signal into selected joint position
targets and applies the `kp` and `kd` values configured for that action term.

### Command terms

Each entry under `terms` has a registered `function`, one `source`, and
term-specific `params`. Observations retrieve its processed vector by name:

```yaml
- function: command
  params: {name: motion}
  update_at: policy
```

See the bundled [`command.yaml`](config/gmt_v1.1.1/command.yaml) for the
`motion` and `motion_command` source definitions.

The generic `motion_reference` composes configured joint, body,
anchor-velocity, orientation, and height fields. Without command history
parameters it produces one current frame, and observation terms can select
independent ranges and own their histories:

```yaml
- function: command
  params: {name: motion, offset: 23, size: 39}
  history_length: 10
  update_at: policy
```

Keeping history in the observation term allows each motion field to have its
own history contract. Each stored orientation remains relative to the robot
pose used when that observation was created.

Set `params.history_length`, `params.history_stride`, and
`params.history_order` on `motion_reference` when the command must own the
source-frame window. The defaults are `1`, `1`, and `oldest_to_newest`.
Command-owned history is packed component-major and evaluates every selected
frame with the current robot state. Consequently, an orientation history is
expressed entirely relative to the current robot frame, matching
`sonic_motion_reference`. Do not also configure observation history for an
already-stacked command component.

### Timestamp-based motion resampling

Motion frames may arrive at an irregular rate. Resampling keeps the time
spacing of the policy's motion history consistent across publisher rates and
arrival jitter. Original timestamps are preserved: the runtime interpolates
between stored frames at `policy.rate_hz`, using device timestamps when
available, otherwise producer Unix timestamps. It does not predict poses
beyond the newest received frame or remove network latency.

At 50 Hz, GMT v1.1.1 resamples at 20 ms intervals, then selects five samples
at stride five: `[-400, -300, -200, -100, 0]` ms relative to the newest accepted
sample. This 400 ms window is the model's past-motion input, not a temporary
resampling buffer or an added 400 ms playback delay. Startup waits for the
full history span; recovery after input loss reseeds history as described
below.

Joint positions and velocities, and body positions use linear interpolation;
quaternions use SLERP. Anchor velocities are blended in world coordinates
before returning to the interpolated anchor frame.
`source.params.smoothing_time_constant_ms` separately smooths accepted source
updates (20 ms for the policy reference, 0 for direct targets).

ROS streams automatically hold references after `stale_after_ms` (default 100)
without a unique local input. Policy inference continues with live robot state.
The first fresh sample after a stop reseeds the window with its pose and zero
reference velocities. Session changes do the same immediately. Startup and
recovery align reference yaw to current robot yaw, preserving subsequent turns.
Source timestamp gaps alone do not trigger recovery. Remove `heading_alignment`,
`on_stale`, and `resume_on_fresh` from ROS command parameters.

ROS payloads identify frames and stream restarts through `record_meta`; see
[Session IDs and stream restarts](#session-ids-and-stream-restarts) below.

`params.current_joint_positions` can export selected `names` under a separate
`signal` from the same history snapshot. `frame: current` uses the newest ROS
sample (ONNX window start); `frame: oldest` uses the chronological window start.
The GMT v1.1.1 profile retains its separate unfiltered, latest-frame direct
command.

Every five seconds, source diagnostics report accepted Hz, history coverage,
repeats, stops/resumes and p50/p95/p99/max arrival gaps, source gaps and producer
publication age. These diagnostics do not measure ONNX inference duration.

ONNX replay retains `heading_alignment: raw` (default) or `initial`, and
`on_stale: reject` (default) or `hold_last`. Command reset clears yaw alignment.

An unsupported source type is a configuration error and stops startup.
Policies without commands may use `terms: {}` and omit `command` observations.

### Session IDs and stream restarts

The inference node reads session metadata from `record_meta` in the ROS
`/gmr/teleop/retarget_frame` payload. These are motion-stream identifiers;
they are separate from the `session_id` on the teleop `vr/controller` topic.
No session ID needs to be set in the inference YAML configuration.

| Field | Meaning and requirements |
|---|---|
| `frame_idx` | Required nonnegative frame counter. With `session_id`, it must strictly increase within a session. |
| `unix_ms` | Required positive producer Unix timestamp in milliseconds; used for resampling when device time is absent and for publication-age diagnostics. |
| `session_id` | Optional nonempty producer session identifier. Keep it stable during a continuous stream and change it when restarting the producer or resetting its frame counter. |
| `source_timestamp_ns` | Optional positive device timestamp in nanoseconds. When present, it supplies the resampling clock and must strictly increase within a session. |
| `source_session_id` | Required and nonempty when `source_timestamp_ns` is present. Change it when restarting the device stream or resetting its clock. |

With device timestamps, inference combines `session_id` (or its legacy
fallback) and `source_session_id` to identify the stream. Changing either
identifier starts a new timeline. `source_session_id` alone has no effect
when `source_timestamp_ns` is absent. Device timestamps keep resampling
independent of host-clock adjustments; `unix_ms` is still required.

For the bundled GMT v1.1.1 profile, the first valid frame of a new session
immediately rebuilds the history from that pose with zero reference
velocities. The next policy step realigns reference yaw to current robot
yaw. This does not wait for the 100 ms input timeout or interpolate between
the old and new sessions. Logs report `[Reference RESET] Source session/clock
changed.` followed by `[Reference RESUMED ...]`. Initial startup instead
collects the full history window.

Within one session, repeated or decreasing `frame_idx` values are rejected;
with device time, repeated or decreasing device timestamps are also rejected.
Rejected frames do not refresh the input timeout. Restarting a frame counter
while reusing the same session ID can therefore leave the reference held
until the counter exceeds its previous value. A producer or bridge must
preserve metadata when retransmitting a frame so repeated deliveries remain
detectable.

For payloads without `session_id`, inference uses `unix_ms` as frame identity
instead of `frame_idx`. This accepts frame-counter restarts as long as Unix
time keeps increasing, but cannot immediately identify a producer restart.
Samples with the same millisecond are treated as repeats, and a backward
host-clock adjustment can cause rejection until time catches up. Unstamped
startup placeholders are ignored by the bundled profile. This protocol
fallback does not change the required teleop versions listed under
[Safety](#safety).

### Observation terms and history

Terms are concatenated in YAML order. A term may define:

- `params`: inputs consumed by its registered factory;
- `history_length`: number of selected policy-rate samples, default `1`;
- `history_stride`: distance between selected samples, default `1`;
- `history_order`: `oldest_to_newest` (default) or `newest_to_oldest`;
- `lpf_cutoff_hz`: first-order filter cutoff at `control_hz`, default `-1`.
- `update_at`: `control` (default) or `policy`; command terms whose values are
  prepared by a policy step should use `policy`.

For example, `history_length: 3`, `history_stride: 2`, and the default order
produces `[t-4, t-2, t]`. At reset, the first value fills the entire history,
matching Isaac Lab's observation-history behavior.

Built-in generic terms include `command`, `base_ang_vel`,
`projected_gravity`, `joint_pos_rel`, `joint_vel`, and `last_actions`. Named
robot-frame terms are `frame_ang_vel` and `frame_projected_gravity`.
`last_actions` requires `params.name` and reads the named term's raw ONNX
action before clipping, filtering, scaling, or safety processing.

## GMT v1.1.1 motion tracking

The bundled [`policy.onnx`](config/gmt_v1.1.1/policy.onnx) runs at 50 Hz with
the following input/output contract:

| Tensor | Direction | Size | Values |
|---|---|---:|---|
| `proprioception` | Input | 750 | Ten-sample history of robot state and previous policy actions |
| `motion_reference` | Input | 485 | Five motion-reference samples spanning the past 400 ms |
| `actions` | Output | 23 | Policy actions for the configured joints |

The model, observation layout, action scales, and gains form a matched
configuration. See the [profile guide](config/gmt_v1.1.1/README.md) for policy
arm control and direct joint overwrite modes. Previous model contracts and
launch instructions are available in their Git release tags.

## Wrist and neck reference actions

The bundled policy predicts 23 joint targets. The `motion_command` action
reads eight more joint positions from the live ROS reference and applies them
to both wrists and the neck. These joints are part of the 31-joint SDK model
but are not ONNX action outputs:

| Action term | Joints | Source |
|---|---:|---|
| `joint_position` | 23 | `actions` from `policy.onnx` |
| `motion_command` | 8 | `motion_command` ROS reference |

The action order and gains are in [`action.yaml`](config/gmt_v1.1.1/action.yaml).
The bundled profile uses `safe_joint_position` for the policy joints and
`motion_command_action` for wrist and neck targets. Before low-level control,
place the robot in a pose compatible with the reference. The node does not
perform a stand-to-motion interpolation.

### Live ROS motion reference

Both command terms in the bundled [`command.yaml`](config/gmt_v1.1.1/command.yaml)
subscribe to `/gmr/teleop/retarget_frame` on ROS domain `91` with best-effort
QoS. Start the teleop producer with `--ros_domain_id 91` to match both
`domain_id` entries in `command.yaml`. The robot DDS domain is configured separately in `params.yaml`.

Use the teleop version and full launch command specified in the deployment
manual. The following example shows the domain and namespace arguments for
the bundled configuration:

```bash
# From the igris_c_teleop_public repository, using the bundled robot namespace:
pixi run teleop -- --dds_namespace igris_c_5e0974f3 \
  --dds_domain_id 91 --ros_domain_id 91 --target robot
```

The ROS `std_msgs/msg/String` payload must contain `dof_pos`, `dof_vel`,
`root_rot` (wxyz), `link_body_list`, and `keybody_rot_local` (wxyz).
`keybody_pos_local`, `root_pos`, `root_vel`, and `root_angvel` supply the body
position, anchor height, and velocity components used by the bundled policy.
The `joint_names` lists in `command.yaml` describe the 31 incoming joint
positions and velocities, including both wrist triplets and neck yaw/pitch.
The `motion` command builds the policy reference from joint and body data;
the separate `motion_command` term supplies direct joint position targets.
By default, the action uses its first eight values for wrists and neck. The
direct mode also applies arm and waist-yaw targets, for 17 joints total; see
the [GMT v1.1.1 profile guide](config/gmt_v1.1.1/README.md).

### VR Motion Viewer

The standalone, read-only viewer subscribes to the teleop ROS topic and draws
the moving robot keybody skeleton in 3D. Drag to orbit and use the wheel or
pinch to zoom. It applies `root_pos` and `root_rot` to `keybody_pos_local`,
then streams the resulting points to the browser. It uses Python's HTTP server
plus `rclpy` and `std_msgs`, which are already in the Pixi environment. It does
not start the inference node or publish commands.

```bash
ROS_DOMAIN_ID=0 pixi run --locked joint-viewer
```

Open `http://127.0.0.1:8765`. Match `ROS_DOMAIN_ID` or `--ros-domain-id` to the
teleop producer's `--ros_domain_id`; this release's ROS source uses domain 0.
Use `--topic` to change the
ROS topic, or `--host 0.0.0.0 --port 8765` to open the page from another
machine. The viewer is in `tools/vr_motion_viewer.py` and can also be run
directly with the Pixi Python interpreter. It shows the streamed keybody
positions as a skeleton, without a robot mesh.

## Extending the runtime

- Add observation terms under `modules/policy/mdp/observations` and register
  them in `ObservationRegistry.cpp`.
- Add action terms under `modules/policy/mdp/actions` and register them in
  `ActionRegistry.cpp`.
- Add command terms under `modules/policy/mdp/commands` and register them in
  `CommandRegistry.cpp`.
- Add lifecycle behavior through `EventManager` or `TerminationManager`, not
  application-specific branches in `main.cpp`.
- Put robot-specific serial frame definitions in `robot.yaml` rather than in
  generic observation code.

Configuration is validated at startup. ROS motion-reference profiles hold their
latest history during source loss while inference continues with current robot
state. ONNX replay retains configurable stale handling.
See [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md) for a compact field reference.
