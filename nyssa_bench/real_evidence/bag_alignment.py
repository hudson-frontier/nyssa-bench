"""Read-only alignment of recorded ROS 2 CDR streams."""

import sqlite3
from bisect import bisect_right
from collections.abc import Mapping
from contextlib import closing
from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import file_digest
from math import isfinite
from pathlib import Path


@dataclass(frozen=True)
class ClockCalibration:
    """Map source timestamps onto a common clock with a declared error bound."""

    source_anchor_ns: int
    reference_anchor_ns: int
    drift_ppb: int = 0
    uncertainty_ns: int = 0

    def __post_init__(self):
        if (
            any(type(value) is not int for value in (
                self.source_anchor_ns, self.reference_anchor_ns,
                self.drift_ppb, self.uncertainty_ns,
            ))
            or min(self.source_anchor_ns, self.reference_anchor_ns, self.uncertainty_ns) < 0
            or self.drift_ppb <= -1_000_000_000
        ):
            raise ValueError("invalid clock calibration")

    def align(self, stamp):
        elapsed = stamp - self.source_anchor_ns
        return self.reference_anchor_ns + elapsed + round(
            Fraction(elapsed * self.drift_ppb, 1_000_000_000)
        )


@dataclass(frozen=True)
class Topic:
    name: str
    type_name: str
    joints: tuple[str, ...]
    unit: str
    offset_ns: int = 0
    clock: ClockCalibration | None = None


def _messages(path, names):
    if path.suffix == ".db3":
        wal = path.with_name(path.name + "-wal")
        if wal.exists() and wal.stat().st_size:
            raise ValueError("SQLite bag has a write-ahead log. Close and checkpoint the bag first.")
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        ) as db:
            topic_rows = db.execute(
                "SELECT name FROM topics WHERE name IN (?,?)", names
            ).fetchall()
            if len(topic_rows) != len(set(topic_rows)):
                raise ValueError("ambiguous SQLite topic identity")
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
            topic_channels = {}
            for index, (schema, channel, msg) in enumerate(
                reader.iter_messages(topics=names, log_time_order=False)
            ):
                if schema is None:
                    raise ValueError("missing MCAP schema")
                if topic_channels.setdefault(channel.topic, channel.id) != channel.id:
                    raise ValueError("ambiguous MCAP topic identity")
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
    """Decode joint observations and align recorder or explicitly calibrated times."""
    if type(max_age_ns) is not int or max_age_ns < 0 or state.name == executed.name:
        raise ValueError("invalid topics or age")
    specs = {state.name: state, executed.name: executed}
    streams = {name: [] for name in specs}
    if not callable(decode):
        raise TypeError("a decoder is required")
    calibrated = state.clock is not None or executed.clock is not None
    if calibrated and any(
        not isinstance(spec.clock, ClockCalibration) or spec.offset_ns != 0
        for spec in specs.values()
    ):
        raise ValueError("calibrate both streams to the same clock without additional offsets")
    for spec in specs.values():
        if (
            not isinstance(spec.joints, (tuple, list))
            or not spec.joints
            or not all(
                isinstance(x, str) and x.strip()
                for x in (spec.name, spec.type_name, spec.unit, *spec.joints)
            )
            or len(set(spec.joints)) != len(spec.joints)
            or type(spec.offset_ns) is not int
        ):
            raise ValueError("invalid topic mapping")
    path = Path(path)
    if path.suffix not in (".db3", ".mcap"):
        raise ValueError("expected one finalized db3 or mcap file")
    with path.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    for idx, name, kind, encoding, stamp, data in _messages(path, tuple(specs)):
        spec = specs[name]
        if (
            kind != spec.type_name
            or encoding != "cdr"
            or type(stamp) is not int
            or stamp < 0
        ):
            raise ValueError(f"unexpected metadata at record {idx}")
        samples = streams[name]
        t = spec.clock.align(stamp) if calibrated else stamp + spec.offset_ns
        if calibrated and t < 0:
            raise ValueError(f"calibrated clock is negative at record {idx}")
        if samples and t <= samples[-1]["time_ns"]:
            raise ValueError(f"duplicate or reversed clock at record {idx}")
        try:
            values = decode(spec, data)
            if not isinstance(values, Mapping):
                raise TypeError("decoder must return a joint-name mapping")
            vector = [values[j] for j in spec.joints]
            if any(type(v) not in (int, float) or not isfinite(v) for v in vector):
                raise ValueError("nonfinite or nonnumeric joint")
        except (ValueError, TypeError, LookupError, OverflowError, RuntimeError):
            raise ValueError(f"cannot decode record {idx}") from None
        samples.append({"id": idx, "time_ns": t, "values": vector})
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != digest:
            raise ValueError("bag changed during alignment")
    states = streams[state.name]
    actions = streams[executed.name]
    times = [x["time_ns"] for x in states]
    uncertainty = (
        state.clock.uncertainty_ns + executed.clock.uncertainty_ns
        if calibrated else 0
    )
    pairs = []
    for action in actions:
        i = bisect_right(times, action["time_ns"]) - 1
        age = action["time_ns"] - times[i] if i >= 0 else None
        status = "missing" if i < 0 else "stale" if age > max_age_ns else "matched"
        if calibrated and (
            (i >= 0 and (age < uncertainty or age - uncertainty <= max_age_ns < age + uncertainty))
            or (i + 1 < len(times) and times[i + 1] - action["time_ns"] <= uncertainty)
        ):
            status = "uncertain"
        pairs.append(
            {
                "action_id": action["id"],
                "state_id": states[i]["id"] if status == "matched" else None,
                "age_ns": age,
                "status": status,
                **({"age_uncertainty_ns": uncertainty} if calibrated and age is not None else {}),
            }
        )
    return {
        "source": {
            "storage": "sqlite3" if path.suffix == ".db3" else "mcap",
            "sha256": digest,
        },
        "topic_types": {"state": state.type_name, "executed": executed.type_name},
        "sample_counts": {"state": len(states), "executed": len(actions)},
        "states": states,
        "executed": actions,
        "pairs": pairs,
        "missing_streams": [
            role
            for role, data in (("state", states), ("executed", actions))
            if not data
        ],
        "offsets_ns": [state.offset_ns, executed.offset_ns],
        "topics": {"state": state.name, "executed": executed.name},
        "units": [state.unit, executed.unit],
        "joint_order": [list(state.joints), list(executed.joints)],
        "max_age_ns": max_age_ns,
        **({"clock_calibration": {"state": asdict(state.clock), "executed": asdict(executed.clock)}} if calibrated else {}),
    }
