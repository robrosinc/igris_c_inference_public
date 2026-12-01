# HWC walking teleop

Use `hwc_v1.0.0` to walk with joystick commands while controlling the
upper-body pose through teleop.

## Setup and launch

1. Build the inference node and validate the profile in simulation.
   [Build instructions](../README.md#build)
2. Match the robot DDS domain and namespace in `params.yaml`. Match the
   teleop ROS domain to the upper-body source in `command.yaml`. Both
   domains default to `0` and the robot namespace defaults to
   `igris_c_IG00`. [Network settings](../README.md#network-settings)
3. Start `igris_c_teleop_public` with `--target robot` and keep DDS and walk
   publishing enabled. Match `--dds_namespace`, `--dds_domain_id`, and
   `--ros_domain_id` to the selected profile.
4. Run the command below from the inference repository root. Use the robot
   or teleop controls to enter `LOW_LEVEL_MODE`. The node waits for both
   input streams and valid robot state before publishing `LowCmd`.

```bash
pixi run --locked run --config config/hwc_v1.0.0/params.yaml
```

## Command interface

| Direction | Topic | Type and purpose |
| --- | --- | --- |
| Input | Namespaced DDS `cmd_vel` | SDK DDS `geometry_msgs/msg/TwistStamped` for walking and turning |
| Input | ROS `/gmr/teleop/retarget_frame` | `std_msgs/msg/String` for torso orientation and arm and neck targets |
| Output | Namespaced DDS `lowcmd` | SDK `LowCmd` published by the inference node |

Finger commands use the teleop producer's separate `handcmd` topic. Keep
one publisher per command topic.

### Walking commands

| Field | Positive direction | Accepted range |
| --- | --- | --- |
| `twist.linear.x` | Forward | −0.6 to +0.6 m/s |
| `twist.linear.y` | Left | −0.4 to +0.4 m/s |
| `twist.angular.z` | Turn left | −1.0 to +1.0 rad/s |

Send velocities in the walking frame, with X forward, Y left, and Z up.
`header.frame_id` has no effect on the coordinate frame. Each axis has a
deadband of 0.2 in its own units. Send zero velocity for a normal stop.
The robot finishes the current step and closes its stance.

### Upper-body commands

Use `igris_c_teleop_public` as described in Setup and launch. The app numbers
and timestamps commands automatically so HWC can tell new commands from repeats.

Torso yaw is limited to ±0.5 rad relative to the walking heading. Use
`twist.angular.z` to change the walking direction. Upper-body joint targets
are rate-limited to 3 rad/s.

<details>
<summary>For developers writing a custom publisher</summary>

Send `dof_pos`, `dof_vel`, `root_rot` (WXYZ), `link_body_list`,
`keybody_rot_local` (WXYZ), and `record_meta`. Use the 31-joint order in
`command.yaml` and send joint positions in radians. The arm and neck
positions come from `dof_pos`, and the torso orientation comes from `root_rot`.

In `record_meta`, start `frame_idx` at zero and count up for every new frame.
Set `unix_ms` to the time you sent the frame, in milliseconds since
January 1, 1970 UTC. Choose a new `session_id` each time your publisher
starts and keep it the same until it restarts.

</details>

## Arm control

HWC v1.0.0 ships with policy arm control only. The policy tracks shoulder and
elbow targets, and the wrists and neck follow their position references.

For this mode, set the robot's existing `GravityCompensationModule.enabled`
setting to `false`. The robot system configuration is normally
`/robros/configs/robot/robot.yaml`. Restart IGRIS-C through the normal robot
procedure if you change the setting.

## Input loss

- After 200 ms without `cmd_vel`, the node requests a normal stop.
- After 100 ms without a fresh upper-body reference, the node requests a
  normal stop and holds the last upper-body targets. Tracking resumes when
  fresh references arrive. Walking also requires a current velocity command.
- Leaving `LOW_LEVEL_MODE` stops `LowCmd` publication.
  [Runtime behavior](USER_GUIDE.md#startup-and-runtime-behavior)
