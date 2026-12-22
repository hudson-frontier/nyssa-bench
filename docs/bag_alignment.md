# Align recorded ROS 2 joint states with executed actions

Use a closed, checkpointed SQLite bag (.db3) or one MCAP file with the optional mcap Python package. The reader rejects SQLite bags with an active write-ahead log because committed messages may still be in that log. Supply a trusted CDR decoder for each declared type. The example uses ROS 2 JointState positions in radians for both topics.

```python
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import JointState
from nyssa_bench.real_evidence.bag_alignment import Topic, align

def decode(spec, payload):
    msg = deserialize_message(payload, JointState)
    if len(set(msg.name)) != len(msg.name):
        raise ValueError("duplicate joint")
    return dict(zip(msg.name, msg.position, strict=True))

kind = "sensor_msgs/msg/JointState"
report = align("trial.db3", state=Topic("/state", kind, ("j1",), "rad"),
               executed=Topic("/executed", kind, ("j1",), "rad"),
               decode=decode, max_age_ns=5_000_000)
```

Confirm execution semantics against controller logs before selecting the executed topic. Within each stream timestamps must increase. The latest prior state may serve multiple actions. SQLite IDs are message IDs and MCAP IDs are filtered file-order indices.

The result records the source storage format, SHA-256, mapped message types,
and per-stream sample counts. It rejects recordings that change during
alignment and requested MCAP topics recorded under multiple channel IDs.
The alignment report carries no source path.

The default path adjusts recorder timestamps with signed nanosecond offsets.
When independent timing measurements are available, supply a
`ClockCalibration(source_anchor_ns, reference_anchor_ns, drift_ppb, uncertainty_ns)`
as the `clock` on **both** topics and leave their offsets at zero. The two
reference anchors must use a shared clock. The mapping applies drift relative
to each source anchor and keeps integer nanosecond timestamps. Use an error
bound that includes rounding and holds over the recorded interval.

A pair is `uncertain` when the combined clock error could change which state
precedes the action or whether the state is too old. Uncertain pairs carry
no selected state ID. The reported age measures alignment between the
recorded streams. Inferring physical command latency requires separate
controller timing evidence. Keep the results private while reviewing evidence
for #166. Tests use synthetic decoder payloads.

Run `python -m pytest tests/test_bag_alignment.py` for focused checks.
