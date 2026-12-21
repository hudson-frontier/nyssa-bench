import json
import sqlite3
import sys
from contextlib import closing
from types import SimpleNamespace as NS

import pytest

from nyssa_bench.real_evidence import bag_alignment as m


def bag(path, times=(10, 20), kind="State"):
    with closing(sqlite3.connect(path)) as db:
        db.executescript(
            "CREATE TABLE topics(id,name,type,serialization_format);CREATE TABLE messages(id INTEGER PRIMARY KEY,topic_id,timestamp,data);"
        )
        db.executemany(
            "INSERT INTO topics VALUES(?,?,?,'cdr')",
            [(1, "s", kind), (2, "executed", "Action"), (3, "command", "Action")],
        )
        for i, ts in enumerate([times, [5, 12, 22, 29], [24]], 1):
            for t in ts:
                db.execute(
                    "INSERT INTO messages(topic_id,timestamp,data) VALUES(?,?,?)",
                    (i, t, b'{"q":2}'),
                )
        db.commit()
    return path


def run(path, decode=lambda spec, b: json.loads(b)):
    return m.align(
        path,
        state=m.Topic("s", "State", ("q",), "rad", 2),
        executed=m.Topic("executed", "Action", ("q",), "Nm"),
        max_age_ns=3,
        decode=decode,
    )


def test_bag(tmp_path):
    path = bag(tmp_path / "a.db3")
    before = path.read_bytes()
    r = run(path)
    assert path.read_bytes() == before
    assert [p["status"] for p in r["pairs"]] == [
        "missing",
        "matched",
        "matched",
        "stale",
    ]
    assert r["pairs"][1]["age_ns"] == 0 and r["pairs"][-1]["state_id"] is None
    assert "command" not in json.dumps(r)
    with pytest.raises(ValueError, match="decode"):
        run(path, lambda s, b: {"q": float("nan")})
    assert run(bag(tmp_path / "b.db3", ()))["missing_streams"] == ["state"]


@pytest.mark.parametrize(
    "times,kind", [((20, 10), "State"), ((10, 10), "State"), ((10, 20), "Wrong")]
)
def test_invalid(tmp_path, times, kind):
    with pytest.raises(ValueError):
        run(bag(tmp_path / "a.db3", times, kind))


def test_uncheckpointed_bag_cannot_silently_drop_records(tmp_path):
    path = bag(tmp_path / "a.db3")
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("INSERT INTO messages(topic_id,timestamp,data) VALUES(2,999,?)", (b'{"q":2}',))
        db.commit()
        with pytest.raises(ValueError, match="write-ahead log"):
            run(path)


def test_reader_contract(tmp_path, monkeypatch):
    path = tmp_path / "x.mcap"
    path.touch()

    def messages(*, topics, log_time_order):
        assert not log_time_order
        for name, kind, t in zip(topics, ["State", "Action"], [2, 5], strict=True):
            yield (
                NS(name=kind),
                NS(topic=name, message_encoding="cdr"),
                NS(log_time=t, data=b'{"q":1}'),
            )

    monkeypatch.setitem(
        sys.modules,
        "mcap.reader",
        NS(make_reader=lambda stream, validate_crcs: NS(iter_messages=messages)),
    )
    assert run(path)["pairs"][0]["age_ns"] == 1


def test_real_mcap(tmp_path):
    writer = pytest.importorskip("mcap.writer")
    path = tmp_path / "sample.mcap"
    with path.open("wb") as f:
        w = writer.Writer(f)
        w.start(profile="ros2")
        for name, kind, t in [("s", "State", 1), ("executed", "Action", 4)]:
            schema = w.register_schema(name=kind, encoding="ros2msg", data=b"float64 q")
            ch = w.register_channel(
                topic=name, message_encoding="cdr", schema_id=schema
            )
            w.add_message(channel_id=ch, log_time=t, publish_time=t, data=b'{"q":2}')
        w.finish()
    assert run(path)["pairs"][0]["age_ns"] == 1


def test_calibrated_drift_changes_pairing(tmp_path):
    path = bag(tmp_path / "a.db3")
    d = m.align(
        path,
        state=m.Topic("s", "State", ("q",), "rad", clock=m.ClockCalibration(10, 12, 200_000_000)),
        executed=m.Topic("executed", "Action", ("q",), "Nm", clock=m.ClockCalibration(0, 0)),
        max_age_ns=3,
        decode=lambda spec, data: json.loads(data),
    )
    assert [row["time_ns"] for row in d["states"]] == [12, 24]
    assert [row["status"] for row in d["pairs"]] == ["missing", "matched", "stale", "stale"]
    assert d["clock_calibration"]["state"]["drift_ppb"] == 200_000_000


def test_clock_uncertainty_marks_ordering_and_age_boundaries(tmp_path):
    d = m.align(
        bag(tmp_path / "a.db3"),
        state=m.Topic("s", "State", ("q",), "rad", clock=m.ClockCalibration(10, 12, uncertainty_ns=2)),
        executed=m.Topic("executed", "Action", ("q",), "Nm", clock=m.ClockCalibration(0, 0)),
        max_age_ns=6,
        decode=lambda spec, data: json.loads(data),
    )
    assert [row["status"] for row in d["pairs"]] == ["missing", "uncertain", "uncertain", "uncertain"]
    assert all(row["state_id"] is None for row in d["pairs"])
    assert d["pairs"][-1]["age_uncertainty_ns"] == 2


def test_calibration_requires_both_topics(tmp_path):
    with pytest.raises(ValueError, match="calibrate both"):
        m.align(
            bag(tmp_path / "a.db3"),
            state=m.Topic("s", "State", ("q",), "rad", clock=m.ClockCalibration(10, 12)),
            executed=m.Topic("executed", "Action", ("q",), "Nm"),
            max_age_ns=3,
            decode=lambda spec, data: json.loads(data),
        )
