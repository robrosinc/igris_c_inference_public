# HWC walking teleop

Use `hwc_v1.0.0` to walk with joystick commands while controlling the
upper-body pose through teleop.

## Setup and launch

1. Build the inference node and validate the profile in simulation.
   [Build instructions](../README.md#build)
2. Match the robot DDS domain and namespace in `params.yaml`. The defaults
   are domain `0` and namespace `igris_c_IG00`. [Network settings](../README.md#network-settings)
3. Use a release of `igris_c_teleop_public` that publishes v2 reference messages over DDS.
   Match the DDS settings to the selected profile. **Include `--walk_stream_idle`
   in the HWC teleop command.**

   ```bash
   pixi run --locked teleop -- --target robot --dds_namespace igris_c_IG00 --dds_domain_id 0 --walk_stream_idle
   ```

4. Run the command below from the inference repository root. Use the robot
   or teleop controls to enter `LOW_LEVEL_MODE`. The node waits for both
   input streams and valid robot state before publishing `LowCmd`.

```bash
pixi run --locked run --config config/hwc_v1.0.0/params.yaml
```

> **Startup with centered thumbsticks.** With the default teleop settings,
> centered sticks send no initial `cmd_vel`. HWC stays in `IDLE` and withholds
> `LowCmd` while waiting for its first velocity sample. `--walk_stream_idle`
> sends zero velocity as soon as the headset is Active, so HWC can start
> with the sticks centered.

## Command interface

| Direction | Topic | Type and purpose |
| --- | --- | --- |
| Input | `<namespace>/cmd_vel` | SDK `TwistStamped` for walking and turning |
| Input | `<namespace>/teleop/retarget_frame` | Upper-body reference for torso orientation, arm positions, and neck positions |
| Output | `<namespace>/lowcmd` | SDK `LowCmd` published by the inference node |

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
The robot finishes the current step and closes its stance. [SDK walking message](WALK_TWIST.md)

### Upper-body commands

`igris_c_teleop_public` supplies the upper-body commands and timestamps them
automatically.

Torso yaw is limited to ±0.5 rad relative to the walking heading. Use
`twist.angular.z` to change the walking direction. Upper-body joint targets
are rate-limited to 3 rad/s.

<details>
<summary>For developers writing a custom publisher</summary>

Use the joint order in `command.yaml`. Send torso orientation as `root_rot`
and arm and neck positions as `dof_pos`. [SDK reference message format](RETARGET_DDS.md)

</details>

## Arm control

HWC v1.0.0 ships with policy arm control only. The policy tracks shoulder and
elbow targets, and the wrists and neck follow their position references.

For this mode, set the robot's existing `GravityCompensationModule.enabled`
setting to `false`. The robot system configuration is normally
`/robros/configs/robot/robot.yaml`. Restart IGRIS-C through the normal robot
procedure if you change the setting.

## Input loss

- Once HWC is running, 200 ms without `cmd_vel` triggers a normal stop.
- After 100 ms without a fresh upper-body reference, the node requests a
  normal stop and holds the last upper-body targets. Tracking resumes when
  fresh references arrive. Walking also requires a current velocity command.
- Leaving `LOW_LEVEL_MODE` stops `LowCmd` publication.
  [Runtime behavior](USER_GUIDE.md#startup-and-runtime-behavior)
