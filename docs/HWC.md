# HWC walking teleop

Use `hwc_v1.0.0` to walk with joystick commands while controlling the
upper-body pose through teleop.

## Setup and launch

1. Build the inference node and validate the profile in simulation.
   [Build instructions](../README.md#build)
2. Match the robot DDS domain and namespace in `params.yaml`. The defaults
   are domain `0` and namespace `igris_c_IG00`. [Network settings](../README.md#network-settings)
3. Use a release of `igris_c_teleop_public` that publishes v2 reference messages over DDS.
   Match the DDS settings to the selected profile.

   ```bash
   pixi run --locked teleop -- --target robot --dds_namespace igris_c_IG00 --dds_domain_id 0
   ```

4. Run the command below from the inference repository root. Use the robot
   or teleop controls to enter `LOW_LEVEL_MODE`. The node waits for valid
   robot state and a fresh upper-body reference before publishing `LowCmd`.

```bash
pixi run --locked run --config config/hwc_v1.0.0/params.yaml
```

## View the fused reference

With the HWC inference node running, start the viewer from the inference
repository. Match the DDS domain and namespace to the inference profile.

```bash
pixi run --locked hwc-viewer --dds-domain-id 0 --dds-namespace igris_c_IG00
```

Open **http://127.0.0.1:8765**. Drag to rotate and scroll to zoom.
The gold outlines show the soles. The colored axes show torso, hand, and
head orientation. The node publishes the composed frame on
`hwc/fused_reference` before adding it to the policy's reference history.

## Command interface

| Direction | Topic | Type and purpose |
| --- | --- | --- |
| Input | `<namespace>/cmd_vel` | SDK `TwistStamped` for walking and turning |
| Input | `<namespace>/pelvis_height` | SDK `Joy_` carrying the absolute standing height in meters |
| Input | `<namespace>/teleop/retarget_frame` | Upper-body reference for torso orientation, arm positions, and neck positions |
| Output | `<namespace>/hwc/fused_reference` | Best-effort SDK `Joy_` carrying the composed reference for visualization |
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

### Standing height

With both feet planted and the walking controls centered, push the PICO
right thumbstick fully up to raise the pelvis or fully down to lower it.
The target moves at 0.20 m/s. The standing height range is 0.50–0.90 m.
Release the stick to hold the selected target. The torso may lean as the
pelvis lowers to keep the robot balanced.

A brief walk input while squatting requests one step. You can release the
stick while the pelvis rises to walking height. Holding the stick continues
walking. After the closing step, the pelvis returns to the last commanded
standing height.

<details>
<summary>For developers writing a custom DDS publisher</summary>

To command height, publish `Joy_` with Default QoS, a timestamped header
with `frame_id = "igris_c.pelvis_height.v1"`, one value in `axes` for the
height in meters above the sole plane, and empty `buttons`. HWC clamps and
rate-limits the target. HWC remembers the last accepted standing height across walks. To change it,
send a new height after the closing step.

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

- After receiving `cmd_vel`, 200 ms without a new velocity sample triggers a
  normal stop. Losing a moving command during squat recovery cancels a pending step.
- After 150 ms without a new height sample, height control holds its
  last target.
- After 100 ms without a fresh upper-body reference, the node requests a
  normal stop and holds the last upper-body targets. Tracking resumes when
  fresh references arrive. Walking also requires a current velocity command.
- Leaving `LOW_LEVEL_MODE` stops `LowCmd` publication.
  [Runtime behavior](USER_GUIDE.md#startup-and-runtime-behavior)
