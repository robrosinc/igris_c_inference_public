# gmt_v1.1.0

GMT v1.1.0 packages the more stable motion-tracking policy from the
`1109_gpu0_bones-noadapt` export. Both motion command sources subscribe to
`/gmr/teleop/retarget_frame` on ROS domain 0 with best-effort QoS and depth 1.
Reference history uses initial heading alignment and holds the last reference
after 100 ms without updates.

**Use only the `igris_c_teleop_public` version specified in the deployment
manual, and follow the exact commands provided there. An incompatible
version or incorrect command can cause sudden robot motion.**

See the repository [release notes](../../docs/GMT.md#gmt-v110) for the 1.1.0 changes.

Run from the repository root with the external publisher active:

```bash
pixi run --locked run --config config/gmt_v1.1.0/params.yaml
```

## Model contract and arm modes

The ONNX export uses `proprioception` (750 values) and
`motion_reference` (485 values), with 23 action outputs. Control runs at 300 Hz
and inference at 50 Hz. The reference window covers 400 ms (five samples, stride
five); policy reference smoothing is 20 ms. Policy action LPF is 12.8 Hz.
Action scales, PD gains and the 31-joint robot defaults/limits come from the
matching hwc-gmt bones profile.

- `params.yaml` / `policy.yaml` / `action.yaml`: policy controls arms and waist;
  GMR overwrites six wrist and two neck joints.
- `params_direct.yaml` / `policy_direct.yaml` / `action_direct.yaml`: GMR also
  overwrites eight shoulder/elbow joints and waist yaw, for 17 joints total.
  Waist roll/pitch and legs remain controlled by the policy.

Run the direct mode with:

```bash
pixi run --locked run --config config/gmt_v1.1.0/params_direct.yaml
```

Direct targets use the newest unsmoothed frame from a separate source; they
are not delayed to the oldest policy reference. Both sources use domain 0 by
default. Match `params*.yaml` robot namespace/domain and both ROS source domains
in `command.yaml` to the deployment. No controller files are changed by this repo.

ROS sources hold on input loss, reseed history and align heading at recovery.
Public teleop without `record_meta.session_id` uses `unix_ms` for duplicate
identity; modern session/device timestamps offer stronger restart detection.
See the [GMT user guide](../../docs/GMT.md#model-and-reference-contract) for the full input contract.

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
