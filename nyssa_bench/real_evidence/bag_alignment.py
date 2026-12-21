"""Read-only alignment of recorded ROS 2 CDR streams."""

import sqlite3
from bisect import bisect_right
from contextlib import closing
from dataclasses import dataclass
from math import isfinite
from pathlib import Path


@dataclass(frozen=True)
class Topic:
    name: str
    type_name: str
    joints: tuple[str, ...]
    unit: str
    offset_ns: int = 0


def _messages(path, names):
    if path.suffix == ".db3":
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        ) as db:
            yield from db.execute(
                """SELECT m.id,t.name,t.type,t.serialization_format,m.timestamp,m.data
                FROM messages m JOIN topics t ON t.id=m.topic_id
                WHERE t.name IN (?,?) ORDER BY m.id""",
                names,
            )
    elif path.suffix == ".mcap":
        from mcap.reader import make_reader

        with path.open("rb") as stream:
            reader = make_reader(stream, validate_crcs=True)
            for index, (schema, channel, msg) in enumerate(
                reader.iter_messages(topics=names, log_time_order=False)
            ):
                if schema is None:
                    raise ValueError("missing MCAP schema")
                yield (
                    index,
                    channel.topic,
                    schema.name,
                    channel.message_encoding,
                    msg.log_time,
                    msg.data,
                )
    else:
        raise ValueError("expected one finalized db3 or mcap file")


def align(path, *, state, executed, decode, max_age_ns):
    """Decode CDR into a joint-name mapping. Use recorder time plus explicit offsets."""
    if type(max_age_ns) is not int or max_age_ns < 0 or state.name == executed.name:
        raise ValueError("invalid topics or age")
    specs = {state.name: state, executed.name: executed}
    streams = {name: [] for name in specs}
    for spec in specs.values():
        if (
            not spec.joints
            or not all(
                isinstance(x, str) and x.strip()
                for x in (spec.name, spec.type_name, spec.unit, *spec.joints)
            )
            or len(set(spec.joints)) != len(spec.joints)
            or type(spec.offset_ns) is not int
        ):
            raise ValueError("invalid topic mapping")
    for idx, name, kind, encoding, stamp, data in _messages(Path(path), tuple(specs)):
        spec = specs[name]
        if (
            kind != spec.type_name
            or encoding != "cdr"
            or type(stamp) is not int
            or stamp < 0
        ):
            raise ValueError(f"unexpected metadata at record {idx}")
        samples = streams[name]
        t = stamp + spec.offset_ns
        if samples and t <= samples[-1]["time_ns"]:
            raise ValueError(f"duplicate or reversed clock at record {idx}")
        try:
            values = decode(spec, data)
            vector = [values[j] for j in spec.joints]
            if any(type(v) not in (int, float) or not isfinite(v) for v in vector):
                raise ValueError("nonfinite or nonnumeric joint")
        except (ValueError, TypeError, LookupError, OverflowError, RuntimeError):
            raise ValueError(f"cannot decode record {idx}") from None
        samples.append({"id": idx, "time_ns": t, "values": vector})
    states = streams[state.name]
    actions = streams[executed.name]
    times = [x["time_ns"] for x in states]
    pairs = []
    for action in actions:
        i = bisect_right(times, action["time_ns"]) - 1
        age = action["time_ns"] - times[i] if i >= 0 else None
        status = "missing" if i < 0 else "stale" if age > max_age_ns else "matched"
        pairs.append(
            {
                "action_id": action["id"],
                "state_id": states[i]["id"] if status == "matched" else None,
                "age_ns": age,
                "status": status,
            }
        )
    return {
        "states": states,
        "executed": actions,
        "pairs": pairs,
        "missing_streams": [
            role
            for role, data in (("state", states), ("executed", actions))
            if not data
        ],
        "offsets_ns": [state.offset_ns, executed.offset_ns],
        "units": [state.unit, executed.unit],
        "joint_order": [list(state.joints), list(executed.joints)],
        "max_age_ns": max_age_ns,
    }
