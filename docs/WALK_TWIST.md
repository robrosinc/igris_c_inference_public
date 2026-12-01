# SDK DDS walking command

Publish `geometry_msgs::msg::dds_::TwistStamped_` with SDK
`TwistStampedPublisher` (Python) or `Publisher<TwistStamped_>` (C++).
Use `QosProfile.Default()` (reliable, volatile, keep-last, depth 10).

Pass the configured bare topic `cmd_vel` to the SDK. With native naming, the
SDK resolves it to `<namespace>/cmd_vel`. Match the `domain_id` and `namespace`
of the selected inference profile.

Fill `twist.linear` in m/s and `twist.angular` in rad/s. The profile's
`command.yaml` selects the axes and sets their limits, deadbands, and timeout.
Publish continuously while issuing a command. Inference measures freshness
from arrival time on its host. [HWC walking limits](HWC.md#walking-commands)
