# gmt_v1.1.1

GMT v1.1.1 updates the motion-tracking model to `1120-v1.0.0-finetune`
for improved performance. Both motion command sources subscribe to `/gmr/teleop/retarget_frame` on ROS domain 91 with best-effort QoS
and depth 1. Reference history uses initial heading alignment and holds the last
reference after 100 ms without updates.

Use `igris_c_teleop_public v2.2.0` and follow the deployment manual.
See the repository [release notes](../../README.md#111) for the changes.
The bundled robot transport uses domain `91` and namespace `igris_c_5e0974f3`;
match these settings and both ROS source domains to your deployment.

The model inputs are `proprioception` (750 values) and `motion_reference`
(485 values), with 23 action outputs. Control runs at 300 Hz and inference
at 50 Hz. Wrist damping gains are `1.0`; neck damping gains remain `0.1`.

Run from the repository root with the external publisher active:

```bash
pixi run --locked run --config config/gmt_v1.1.1/params.yaml
```

## Arm modes

The bundled `params.yaml`, `policy.yaml`, and `action.yaml` use policy arm
control, with direct targets for six wrist and two neck joints. For direct
arm control, replace the active `motion_command` block in `action.yaml` with
the commented 17-joint block. This also overwrites shoulder/elbow and waist-yaw
targets. Separate `params_direct.yaml`, `policy_direct.yaml`, and
`action_direct.yaml` files are not bundled.

## Robot setup

There are two ways of using this policy - policy arm control mode and direct arm control mode.
The direct arm control mode overwrites robot arm joint commands with the arm joint position references from `/gmr/teleop/retarget_frame`.
The policy arm control mode uses the policy's action for tracking the arm joint position references from `/gmr/teleop/retarget_frame`.

To use the direct arm control mode, you must enable the gravity compensation in igris_c for the arms.
Before running this policy:

1. Enable the existing `GravityCompensationModule` entry in `/robros/configs/robot.yaml`:

   ```yaml
   GravityCompensationModule:
     enabled: true
   ```

2. Set `gravity_comp_gain` in `/robros/configs/controller/params.yaml` to the following values:

   ```yaml
   gravity_comp_gain: [
     0.0,
     0.0, 0.0, # - very important to keep these parts to zero, these indicate turning OFF the waist joints' gravity compensation.
     0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
     0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
     1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
     1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
     1.0, 1.0
   ]
   ```

To use the policy arm control mode, disable the gravity compensation

   ```yaml
   GravityCompensationModule:
     enabled: false
   ```
