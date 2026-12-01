# SDK DDS motion reference

`igris_c_teleop_public` publishes this message automatically. Custom publishers
can use the existing SDK `JoyPublisher` (Python) or `Publisher<Joy_>` (C++).
Use the DDS domain and namespace configured for the inference node.

| Setting | Value |
| --- | --- |
| SDK DDS message | `sensor_msgs::msg::dds_::Joy_` |
| Bare topic passed to the SDK | `teleop/retarget_frame` |
| Wire topic with native naming | `<namespace>/teleop/retarget_frame` |
| Writer QoS | Reliable, volatile, keep-last, depth 1 |

The v1 and v2 formats share this topic. Inference reads v2 pose messages and
identifies them by the format prefix in `header.frame_id`.

## Pose message

Set `header.frame_id` to `igris_c.retarget_frame.v2:` followed by a JSON object
with `link_body_list` and `record_meta`. For example, a frame containing only
the anchor body could use this header.

```text
igris_c.retarget_frame.v2:{"link_body_list":["base_link"],"record_meta":{"frame_idx":0,"unix_ms":1796083200000,"session_id":"1620ea74-5309-4d5d-9f35-e97e88baff50"}}
```

Set `buttons` to `[active, sequence, body_count, flags]`. Use `1` for `active`
while sending poses. `sequence` is a transport counter. `body_count` is the
number of unique body names in `link_body_list` (1 to 256). Set one flag bit for
each optional field included. `header.frame_id` can be up to 16,384 bytes.

Pack the following fields into `axes` in order as finite float32 values. Use
the joint order in the controller's `command.yaml` and the body order in the
header. Include only the optional fields required by the controller.

| Field | Length | Units or format | Flag |
| --- | ---: | --- | --- |
| `fps` | 1 | Nominal frames per second | Required |
| `dof_pos` | 31 | rad | Required |
| `dof_vel` | 31 | rad/s | Required |
| `root_rot` | 4 | World orientation, WXYZ quaternion | Required |
| `keybody_rot_local` | 4 per body | Anchor-relative WXYZ quaternions | Required |
| `keybody_pos_local` | 3 per body | Anchor-relative XYZ, m | Bit 0 |
| `root_pos` | 3 | World XYZ, m | Bit 1 |
| `root_vel` | 3 | World XYZ, m/s | Bit 2 |
| `root_angvel` | 3 | World XYZ, rad/s | Bit 3 |

## Timestamps

For each publisher run, generate a new `session_id` (a UUID works), start
`frame_idx` at zero, and count up for every new pose. Set `unix_ms` to the
current Unix time in milliseconds. When resending a pose, keep its original
metadata so the receiver can recognize the repeat.

If the capture device provides a clock, send its positive `source_timestamp_ns`
and a `source_session_id` together. Count forward on that clock and choose a
new device session ID if it resets. The receiver uses `unix_ms` if device time
is unavailable. If you omit `session_id`, each new pose must have a larger
`unix_ms` than the previous one.
