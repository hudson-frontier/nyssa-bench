import json

import pytest

from nyssa_bench.core.suite import Suite
from nyssa_bench.core.task import TaskSpec
from nyssa_bench.suite_manifest import dump_suite_manifest, load_suite_manifest


def sample():
    return Suite(
        "demo",
        "",
        tuple(
            TaskSpec(k, "sim", "arm", "room", "pick", action={"axes": [1, 2]})
            for k in ("b", "a")
        ),
    )


def test_round_trip():
    s = sample()
    payload = dump_suite_manifest(s)
    assert load_suite_manifest(payload) == s
    assert load_suite_manifest(payload).tasks[0].action is not s.tasks[0].action
    with pytest.raises(ValueError):
        load_suite_manifest('{"format":1,' + payload[1:])


@pytest.mark.parametrize(
    "patch",
    [
        {"robot": " "},
        {"metrics": "abc"},
        {"objects": [1]},
        {"action": []},
        {"source_path": "here"},
        {"task_id": "a"},
    ],
)
def test_fields(patch):
    data = json.loads(dump_suite_manifest(sample()))
    data["tasks"][0].update(patch)
    with pytest.raises(ValueError):
        load_suite_manifest(json.dumps(data))


@pytest.mark.parametrize("bad", [{1: "x"}, (1,), float("inf")])
def test_loss(bad):
    s = sample()
    s.tasks[0].action["x"] = bad
    with pytest.raises(TypeError if isinstance(bad, dict) else ValueError):
        dump_suite_manifest(s)


@pytest.mark.parametrize(
    "patch", [{"tasks": []}, {"format": "future"}, {"tasks": "abc"}]
)
def test_metadata(patch):
    data = json.loads(dump_suite_manifest(sample()))
    with pytest.raises(ValueError):
        load_suite_manifest(json.dumps(dict(data, **patch)))
