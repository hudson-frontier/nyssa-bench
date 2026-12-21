import json
from dataclasses import replace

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


@pytest.mark.parametrize("scene", ["/local/scene.xml", "C:/local/scene.xml", r"\local\scene.xml",
                                   r"\\server\share\scene.xml", "C:scene.xml", "file:///local/scene.xml"])
def test_machine_local_scene_is_not_portable(scene):
    suite = sample()
    data = json.loads(dump_suite_manifest(suite))
    data["tasks"][0]["scene"] = scene
    with pytest.raises(ValueError, match="task scene.*machine-local"):
        load_suite_manifest(json.dumps(data))
    suite = replace(suite, tasks=(replace(suite.tasks[0], scene=scene),))
    with pytest.raises(ValueError, match="task scene.*machine-local"):
        dump_suite_manifest(suite)


def test_relative_scene_reference_is_preserved():
    suite = sample()
    suite = replace(suite, tasks=(replace(suite.tasks[0], scene="scenes/pick.xml"),))
    assert load_suite_manifest(dump_suite_manifest(suite)) == suite
