# GMT motion tracking

Choose GMT to track a full-body motion reference from the SDK DDS teleop producer.
The reference supplies the leg motion as well as the upper-body pose.

The bundled `gmt_v1.1.0` profile requires a version of `igris_c_teleop_public`
that publishes v2 reference messages over DDS. Follow the deployment's robot
setup and place the robot in a pose compatible with the reference before entering teleop.
The GMT v1.1.0 deployment guidance recommends starting from walk mode before
switching to teleop to reduce the startup jolt. [GMT v1.1.0 profile](../config/gmt_v1.1.0/README.md)

## Run GMT

1. Build the node from the inference repository. [Build instructions](../README.md#build)
2. Match the DDS domain and namespace across the robot, the teleop producer,
   and `params.yaml` or `params_direct.yaml`. The bundled defaults are domain
   `0` and namespace `igris_c_IG00`.
3. Start `igris_c_teleop_public` with `--target robot`, then run the command
   below from the inference repository root.

```bash
pixi run --locked run --config config/gmt_v1.1.0/params.yaml
```

Use `params_direct.yaml` from the same directory for direct arm control. The
profile guides cover the corresponding robot-side gravity compensation setup.

| Mode | Policy controls | Direct reference targets |
| --- | --- | --- |
| Policy arm control | Legs, waist, shoulders, elbows | Six wrist joints and two neck joints |
| Direct arm control | Legs, waist roll and pitch | Wrists, neck, shoulders, elbows, and waist yaw |

The node publishes `LowCmd` after the robot reports `LOW_LEVEL_MODE`. See the
startup and recovery details in the configuration reference. [Runtime behavior](USER_GUIDE.md#startup-and-runtime-behavior)

## Model and reference contract

Both arm modes use a 50 Hz policy loop and a 300 Hz control loop. Keep the model
paired with its observation layout, action scales, gains, and reference history.

| Tensor | Direction | Size | Contents |
| --- | --- | ---: | --- |
| `proprioception` | Input | 750 | Ten samples of robot state and previous policy actions |
| `motion_reference` | Input | 485 | Five reference samples spanning 400 ms |
| `actions` | Output | 23 | Joint actions in policy order |

Both motion command terms subscribe to `<namespace>/teleop/retarget_frame`
using best-effort QoS and depth 1. Include `keybody_pos_local`, `root_vel`, and
`root_angvel` for the bundled policy's body position and velocity inputs.
`root_pos` supplies anchor height when a configuration uses it.
The `joint_names` lists in `command.yaml` define the order of the 31 incoming
joint positions and velocities. The separate `motion_command` term uses the
latest unsmoothed frame for direct targets. [SDK reference message format](RETARGET_DDS.md)

## Timestamp-based motion resampling

Motion frames may arrive at an irregular rate. Resampling keeps the time
spacing of the policy's motion history consistent across publisher rates and
arrival jitter. The runtime interpolates stored frames at `policy.rate_hz`,
using device timestamps when available and producer Unix timestamps
otherwise. The newest received frame bounds the interpolation window.

At 50 Hz, both GMT arm modes resample at 20 ms intervals and select five
samples at `[-400, -300, -200, -100, 0]` ms relative to the newest sample. This 400 ms window describes the model's past-motion input relative
to the newest sample. Startup waits for the full history span. Recovery
reseeds history from the first fresh pose.

The runtime uses linear interpolation for joint positions, joint velocities,
and body positions. It uses SLERP for quaternions. Anchor velocities are blended in world coordinates
before returning to the interpolated anchor frame.
`source.params.smoothing_time_constant_ms` separately smooths accepted source
updates (20 ms for the policy reference, 0 for direct targets).

DDS streams hold references after `stale_after_ms` (default 100)
without a unique local input. Policy inference continues with live robot state.
The first fresh sample after a stop reseeds the window with its pose and zero
reference velocities. Session changes do the same immediately. Startup and
recovery align reference yaw to current robot yaw, preserving subsequent turns.
Source timestamp gaps alone do not trigger recovery.

`params.current_joint_positions` can export selected `names` under a separate
`signal` from the same history snapshot. `frame: current` uses the newest DDS
sample (ONNX window start). `frame: oldest` uses the chronological window start.
Both arm modes use a separate command to read direct targets from the latest
unfiltered frame.

Every five seconds, source diagnostics report accepted Hz, history coverage,
repeats, stops and resumes, and timing percentiles for arrival gaps, source
gaps, and producer publication age.

## Session IDs and stream restarts

The teleop producer adds a frame number, publication time, and session IDs
automatically. Custom publishers set these in `record_meta`.
[Timestamp fields](RETARGET_DDS.md#timestamps)

The first valid frame of a new session
immediately rebuilds the history from that pose with zero reference
velocities. The next policy step realigns reference yaw to current robot
yaw. Logs report `[Reference RESET] Source session/clock changed.` followed
by `[Reference RESUMED ...]`. Initial startup collects the full history
window.

Within one session, the source rejects repeated or decreasing `frame_idx`
values and device timestamps.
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
startup placeholders are ignored by the bundled profile.

## VR motion viewer

The read-only viewer runs from `igris_c_teleop_public` and shows the incoming
pose in a browser. Match its DDS settings to the producer.

```bash
pixi run --locked joint-viewer -- --dds-domain-id 0 --dds-namespace igris_c_IG00
```

Open `http://127.0.0.1:8765`. Drag to orbit and scroll or pinch to zoom.
Use `--topic` for a different bare DDS topic or `--host 0.0.0.0` for access
from another machine.

## Release notes

### GMT v1.1.1

- Packages the `1130-bones-augment-newcontact` model and its matching configuration.

### GMT v1.1.0

- Updated the motion-tracking model and documented teleop network setup.
- Added timestamp-based history, reference holding on input loss, and automatic recovery.
- Added direct wrist and neck targets and an optional direct arm and waist-yaw mode.
