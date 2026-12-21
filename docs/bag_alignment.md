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

Confirm execution semantics against controller logs before selecting the executed topic. Do not substitute commands. Adjust recorder timestamps with signed offsets in nanoseconds. Within each stream timestamps must increase. The latest prior state may serve multiple actions. SQLite IDs are message IDs and MCAP IDs are filtered file-order indices. Report age measures recorder skew only. Keep results private until reviewed. This is an alignment intermediate for #166, with no drift correction, governance approval or hardware qualification. Tests use synthetic decoder payloads.

Run `python -m pytest tests/test_bag_alignment.py` for focused checks.
