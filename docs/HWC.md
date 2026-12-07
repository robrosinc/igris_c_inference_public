# Commanding HWC over DDS

The `hwc_v1.0.0` profile accepts walking velocity, standing hip height, and an upper-body pose over DDS. HWC generates the leg motion. See [Commanding HWC directly over DDS](#commanding-hwc-directly-over-dds) for the messages to publish.

This interface is compatible with `igris_c_teleop_public` v2 reference messages.

## Setup and launch

1. Build the inference node and validate the profile in simulation.
   [Build instructions](../README.md#build)
2. Match the robot DDS domain and namespace in `params.yaml`. The defaults
   are domain `0` and namespace `igris_c_IG00`. [Network settings](../README.md#network-settings)
3. Start your DDS publisher on the same domain and namespace. Once the HWC subscriber is ready, send the initial pose on `teleop/retarget_frame`. Send another frame whenever the desired pose changes. [Joy_ v2 pose message format](RETARGET_DDS.md#pose-message)
4. Run the inference node from this repository root and use the robot controls to enter `LOW_LEVEL_MODE`. The node waits for valid robot state and the first valid upper-body reference after a policy reset before publishing `LowCmd`.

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
| Input | `<namespace>/hip_height` | SDK `Joy_` carrying the absolute standing height in meters |
| Input | `<namespace>/teleop/retarget_frame` | Upper-body reference for torso orientation, arm positions, and neck positions |
| Output | `<namespace>/hwc/fused_reference` | Best-effort SDK `Joy_` carrying the composed reference for visualization |
| Output | `<namespace>/lowcmd` | SDK `LowCmd` published by the inference node |

Use one publisher per command topic. Finger commands use the separate `handcmd` topic.

### Walking commands

| Field | Positive direction | Accepted range |
| --- | --- | --- |
| `twist.linear.x` | Forward | −0.6 to +0.6 m/s |
| `twist.linear.y` | Left | −0.4 to +0.4 m/s |
| `twist.angular.z` | Turn left | −1.0 to +1.0 rad/s |

Send velocities in the walking frame, with X forward, Y left, and Z up.
`header.frame_id` has no effect on the coordinate frame. Each axis has a
deadband of 0.2 in its own units. Send zero velocity for a normal stop.
The robot finishes the current step and closes its stance while the waist continues tracking the torso command. Standing resumes from the achieved waist pose. [SDK walking message](WALK_TWIST.md)

### Upper-body commands

While walking, the pelvis stays upright and turns with the gait. The first swing starts after 10 ms of planned double support, and successive landings are spaced 0.50 s apart. Leg IK uses the walking profile’s nominal pelvis height of 0.90 m and can adjust the solved height to place the feet. The waist tracks the torso quaternion relative to the walking heading. Torso yaw is limited to ±1.5 rad. Use `twist.angular.z` to turn the gait. Arms and neck follow their joint-position references. Upper-body joint targets are rate-limited to 3 rad/s. [Command settings](../config/hwc_v1.0.0/command.yaml)

### Standing height

HWC tracks standing hip height commands at up to 0.12 m/s within 0.36–0.76 m. Height is the vertical distance from the sole plane to the midpoint of the two hip-pitch joints. The viewer reports the achieved hip height. HWC holds the last accepted target. To request a squat, lower `hip_height` while keeping the torso reference upright. To request a bow, keep the height target and tilt the torso reference forward.

A brief nonzero walking command while squatting queues one step. You can send zero velocity while the pelvis rises to walking height. To continue walking, keep streaming the desired velocity. You can update the standing height target during a walk. After the closing step, the generator tracks the latest height target and requested bend.

### Commanding HWC directly over DDS

Connect your publisher to the configured domain and namespace. Pass the bare topic names below to the SDK. Each 50 Hz fusion tick reads the latest accepted samples independently. After the first valid pose, you can update any one command while the other publishers are quiet.

1. **Walking velocity** — Publish `TwistStamped` on `cmd_vel` with the three components in the walking table above. Send zero velocity to finish the current step and stand.
2. **Standing height (optional)** — Send a timestamped `Joy_` on `hip_height` with Default QoS, `header.frame_id = "igris_c.hip_height.v1"`, `axes = [0.65]` for a 0.65 m target, and `buttons = []`. HWC stores the latest valid height, including samples received while walking. The standing generator applies it when both feet settle.
3. **Upper-body reference** — Publish a v2 `Joy_` on `teleop/retarget_frame`. A minimal packet names one body, `base_link`, and still carries the two 31-joint arrays in the order listed under `upper.params.joint_names`. Fill the arm and neck targets in `dof_pos`. Send your desired torso heading in the `root_rot` quaternion for both walking and standing. For standing, supply the retargeted waist yaw and roll at indices 0 and 1 so HWC can extract the forward bend. Waist roll also sets the roll joint target. The incoming waist-pitch and leg positions can be zero placeholders because HWC generates those joints. Use zero joint velocities for a held pose. [Joint order](../config/hwc_v1.0.0/command.yaml) · [Joy_ v2 pose message format](RETARGET_DDS.md#pose-message)

For example, to request an upright squat facing the initial heading, send a pose with identity torso orientation and zero waist yaw/roll, command zero velocity, and send the 0.65 m height once.

### How standing bend reaches the legs

With both feet planted, turn the torso reference about world vertical to turn the robot at the waist. The first valid reference establishes the operator’s heading. A 30° turn from there requests a 30° torso turn relative to the stance, even with zero in the waist-yaw joint field. Standing measures the quaternion’s twist about vertical so a straight forward bow through 90° keeps its heading. The heading target is limited to ±1.5 rad and the waist obeys its joint and rate limits.

Standing takes waist roll directly from the joint reference. It removes the incoming waist twist and roll from the torso orientation to recover the signed sagittal bend, including forward bends beyond 90°. HWC chooses the waist-yaw joint target to track heading at the achieved bend. The configured bend range is −0.20 to +1.70 rad, positive forward. HWC computes the waist pitch and pelvis pitch internally.

The waist supplies the bend up to 80% of its available travel in that direction. Within that window the pelvis stays upright. For example, with zero waist yaw and roll, a **1.00 rad forward torso bend** requests **−0.64 rad at the waist-pitch joint** (the robot’s forward-bend sign) and **+0.36 rad of pelvis pitch**. These are the requested angles before rate, reach and balance limits. [Generator settings](../config/hwc_v1.0.0/generator.yaml)

The solver tracks hip height and chooses the fore-aft hip position and the closest feasible bend with both feet planted. When you bow at a constant hip height the pelvis origin moves around the hip midpoint. At a 0.76 m hip height the reference can reach the full 1.70 rad forward bend.

`standing.com_check_below_height` gates the sagittal CoM check on the **commanded hip height**. Below 0.56 m the reference CoM must project at least 0.02 m inside the support interval. If a new low target activates the check while the previous pose is outside that margin, the solver recovers the margin over successive ticks. At or above 0.56 m it tracks the same height and bend objectives with the CoM check inactive. Joint, foot-contact and rate limits apply throughout. The balance calculation uses reference arms and zero waist yaw and roll.

The offline sweep found a balanced stance at 0.358 m and none at 0.357 m on a grid with 1 mm height, 0.002 rad bend and 0.25 mm fore-aft spacing. The configured minimum is 0.36 m. At that depth only about 0.84–0.87 rad of forward bend was feasible on the fine grid, so an upright squat command produces a bent torso. This is kinematic feasibility under the reference mass model.

After changing the standing geometry, mass model, joint limits, margin or waist fraction, rebuild the table from the inference repository root. The default sweep validates planted 3D IK and the support margin for each seed. Runtime interpolates the seeds and solves continuously. The CSV columns are `hip_height_m,torso_bend_rad,hip_fore_aft_m`.

```bash
pixi run --locked build
profile=config/hwc_v1.0.0
pixi run --locked ./build/native/standing_sweep "$profile" > /tmp/standing_seeds.csv &&
  cp /tmp/standing_seeds.csv "$profile/data/standing_seeds.csv"
# Optional feasibility survey. Heights and fore-aft distances are in metres, bend is in radians.
pixi run --locked ./build/native/standing_sweep "$profile" 0.350 0.370 0.001 0.002 0.00025 > /tmp/hip_height_survey.csv
```

Update the HWC subscriber and height publisher together. The previous `pelvis_height` topic and tag used the pelvis origin. Publishers must send hip-midpoint metres on the new topic.

### Standing head pitch

To look forward while squatting, send the usual torso orientation and neck yaw and pitch in the upper-body frame. HWC reconstructs the reference head’s forward direction from those fields. Once it solves the standing torso and applies neck yaw, it adjusts neck pitch to track the reference gaze elevation. An intentional downward look in the reference is preserved within neck travel. The fused reference viewer shows the resulting head orientation.

The HWC profile enables this with `standing_neck_pitch_joint` in `command.yaml`. The neck can tilt about 29.4° in either direction and moves at up to 3 rad/s. A squat that forces a 48° forward torso bend leaves about 19° of downward gaze when the operator looks level with the neck facing forward. During walking and gait transitions, neck pitch follows the incoming joint command. [Command settings](../config/hwc_v1.0.0/command.yaml)

## Arm control

HWC v1.0.0 ships with policy arm control only. The policy tracks shoulder and
elbow targets, and the wrists and neck follow their fused position references.

For this mode, set the robot's existing `GravityCompensationModule.enabled`
setting to `false`. The robot system configuration is normally
`/robros/configs/robot/robot.yaml`. Restart IGRIS-C through the normal robot
procedure if you change the setting.

## Input loss

- Walking requires regular `cmd_vel` updates. After 200 ms of silence, the next policy tick uses zero velocity. This cancels a pending step during squat recovery or lets an active gait finish its closing step.
- The last valid pose and hip height remain targets until replaced or the policy resets. The generator keeps moving toward those targets at its configured rates. After `upper_timeout_ms` (100 ms by default) without a new accepted pose, the DDS reader reports the reference stream as stopped. Fusion continues at 50 Hz, and fresh velocity commands can still drive the gait. Duplicate and out-of-order frames do not refresh the timer. When the pose stream resumes in the same session, heading keeps its original alignment.
- A policy reset clears the input buffers. Send a new initial pose and resend the standing height if you want a custom target. Hip height has no freshness timeout.
- Leaving `LOW_LEVEL_MODE` stops `LowCmd` publication.
  [Runtime behavior](USER_GUIDE.md#startup-and-runtime-behavior)
