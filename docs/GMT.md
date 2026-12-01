# GMT motion tracking

Choose GMT to track a full-body motion reference from the ROS teleop producer.
The reference supplies the leg motion as well as the upper-body pose.

## Select a profile

| Profile | Model and setup |
| --- | --- |
| `gmt_v1.1.1` | `1130-bones-augment-newcontact`. Use the teleop version specified in the deployment manual. [GMT v1.1.1 profile](../config/gmt_v1.1.1/README.md) |
| `gmt_v1.1.0` | Use `igris_c_teleop_public v2.2.0`. [GMT v1.1.0 profile](../config/gmt_v1.1.0/README.md) |

Use the deployment manual's exact commands and compatible teleop version. For
earlier GMT release tags, the original deployment guide specifies
`igris_c_teleop_public v2.1.3`. Follow the deployment's startup procedure and
place the robot in a pose compatible with the reference before entering teleop.
The GMT v1.1.0 deployment guidance recommends starting from walk mode before
switching to teleop to reduce the startup jolt.

## Run GMT

1. Build the node from the inference repository. [Build instructions](../README.md#build)
2. Match the robot DDS domain and namespace in `params.yaml` or
   `params_direct.yaml`. Match both ROS source domains in `command.yaml` to
   the teleop producer's ROS domain. Both domains default to `0` and the
   robot namespace defaults to `igris_c_IG00`.
3. Start the ROS teleop publisher, then run the selected profile. For
   `gmt_v1.1.1`, run the command below from the inference repository root.

```bash
pixi run --locked run --config config/gmt_v1.1.1/params.yaml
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

Both profiles use a 50 Hz policy loop and a 300 Hz control loop. Keep each
model paired with its observation layout, action scales, gains, and reference
history.

| Tensor | Direction | Size | Contents |
| --- | --- | ---: | --- |
| `proprioception` | Input | 750 | Ten samples of robot state and previous policy actions |
| `motion_reference` | Input | 485 | Five reference samples spanning 400 ms |
| `actions` | Output | 23 | Joint actions in policy order |

Both motion command terms subscribe to ROS `/gmr/teleop/retarget_frame` using
best-effort QoS and depth 1. The ROS `std_msgs/msg/String` payload contains
`dof_pos`, `dof_vel`, `root_rot` (WXYZ), `link_body_list`, and
`keybody_rot_local` (WXYZ). Include `keybody_pos_local`, `root_vel`, and
`root_angvel` for the bundled policy's body position and velocity inputs.
`root_pos` supplies anchor height when a configuration uses it.
The `joint_names` lists in `command.yaml` define the order of the 31 incoming
joint positions and velocities. The separate `motion_command` term uses the
latest unsmoothed frame for direct targets.

## Timestamp-based motion resampling

Motion frames may arrive at an irregular rate. Resampling keeps the time
spacing of the policy's motion history consistent across publisher rates and
arrival jitter. The runtime interpolates stored frames at `policy.rate_hz`,
using device timestamps when available and producer Unix timestamps
otherwise. The newest received frame bounds the interpolation window.

At 50 Hz, both GMT profiles resample at 20 ms intervals and select five
samples at `[-400, -300, -200, -100, 0]` ms relative to the newest sample. This 400 ms window describes the model's past-motion input relative
to the newest sample. Startup waits for the full history span. Recovery
reseeds history from the first fresh pose.

The runtime uses linear interpolation for joint positions, joint velocities,
and body positions. It uses SLERP for quaternions. Anchor velocities are blended in world coordinates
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

`params.current_joint_positions` can export selected `names` under a separate
`signal` from the same history snapshot. `frame: current` uses the newest ROS
sample (ONNX window start). `frame: oldest` uses the chronological window start.
Both profiles use a separate command to read direct targets from the latest
unfiltered frame.

Every five seconds, source diagnostics report accepted Hz, history coverage,
repeats, stops and resumes, and timing percentiles for arrival gaps, source
gaps, and producer publication age.

## Session IDs and stream restarts

The ROS `/gmr/teleop/retarget_frame` publisher supplies motion-stream
identifiers in `record_meta`. The inference YAML has no session setting.

| Field | Meaning and requirements |
|---|---|
| `frame_idx` | Required nonnegative frame counter. With `session_id`, it must strictly increase within a session. |
| `unix_ms` | Required positive producer Unix timestamp in milliseconds. Used for resampling when device time is absent and for publication-age diagnostics. |
| `session_id` | Optional nonempty producer session identifier. Keep it stable during a continuous stream and change it when restarting the producer or resetting its frame counter. |
| `source_timestamp_ns` | Optional positive device timestamp in nanoseconds. When present, it supplies the resampling clock and must strictly increase within a session. |
| `source_session_id` | Required and nonempty when `source_timestamp_ns` is present. Change it when restarting the device stream or resetting its clock. |

With device timestamps, inference combines `session_id` (or its legacy
fallback) and `source_session_id` to identify the stream. Changing either
identifier starts a new timeline. `source_session_id` alone has no effect
when `source_timestamp_ns` is absent. Device timestamps keep resampling
independent of host-clock adjustments. Keep `unix_ms` in the payload.

For the bundled GMT profiles, the first valid frame of a new session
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

The read-only viewer subscribes to the ROS reference and draws the keybody
skeleton in the browser. Set `ROS_DOMAIN_ID` to the teleop producer's domain.

```bash
ROS_DOMAIN_ID=0 pixi run --locked joint-viewer
```

Open `http://127.0.0.1:8765`. Drag to orbit and scroll or pinch to zoom.
Use `--topic` for a different ROS topic or `--host 0.0.0.0 --port 8765` for
access from another machine. [Viewer source](../tools/vr_motion_viewer.py)

## Release notes

### GMT v1.1.1

- Packages the `1130-bones-augment-newcontact` model and its matching configuration.

### GMT v1.1.0

- Updated the motion-tracking model and documented teleop network setup.
- Added timestamp-based history, reference holding on input loss, and automatic recovery.
- Added direct wrist and neck targets and an optional direct arm and waist-yaw mode.
