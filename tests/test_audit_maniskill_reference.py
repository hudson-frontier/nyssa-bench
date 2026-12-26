from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.audit_maniskill_reference import (
    _partnet_problem,
    audit_tasks,
    missing_registered_assets,
)

ARTICULATION = """<robot name="fixture">
    <link name="body"/><link name="handle"/>
    <joint name="hinge" type="revolute"><parent link="body"/><child link="handle"/></joint>
</robot>"""


def test_preflight_reports_exact_missing_sources_in_stable_order():
    catalog = SimpleNamespace(
        DATA_GROUPS={"Task-v1": ["group"]},
        DATA_SOURCES={
            name: SimpleNamespace(url=f"https://example.com/{name}", checksum=name)
            for name in ("a", "b", "c")
        },
        expand_data_group_into_individual_data_source_ids=lambda _: ["c", "b", "a"],
        is_data_source_downloaded=lambda name: name == "b",
    )
    assert missing_registered_assets("Task-v1", catalog, {}) == [
        {"id": "a", "url": "https://example.com/a", "sha256": "a"},
        {"id": "c", "url": "https://example.com/c", "sha256": "c"},
    ]
    assert missing_registered_assets("Unknown-v1", catalog, {}) == []


def test_door_preflight_reads_model_list_when_registry_group_is_empty(tmp_path):
    env_id = "OpenCabinetDoor-v1"
    models = tmp_path / "door-models.json"
    models.write_text('{"1000": {}, "1001": {}}', encoding="utf-8")
    source = SimpleNamespace(url="https://example.com/1001.zip", checksum=None, output_dir=tmp_path, target_path="1001")
    available = tmp_path / "1000"
    available.mkdir()
    (available / "mobility_fixed.urdf").write_text(ARTICULATION, encoding="utf-8")
    catalog = SimpleNamespace(
        DATA_GROUPS={env_id: []},
        DATA_SOURCES={"partnet_mobility/1000": SimpleNamespace(
            url="https://example.com/1000.zip", checksum=None, output_dir=tmp_path, target_path="1000",
        ), "partnet_mobility/1001": source},
        is_data_source_downloaded=lambda name: name == "partnet_mobility/1000",
    )
    registry = {env_id: SimpleNamespace(cls=SimpleNamespace(TRAIN_JSON=models))}
    assert missing_registered_assets(env_id, catalog, registry) == [
        {"id": "partnet_mobility/1001", "url": source.url, "sha256": None}
    ]


def test_partnet_preflight_requires_the_processed_urdf_even_when_directory_exists(tmp_path):
    asset = "partnet_mobility/5029"
    target = tmp_path / "5029"
    target.mkdir()
    (target / "mobility.urdf").write_text("<robot/>", encoding="utf-8")
    (target / "mobility_cvx.urdf").mkdir()
    catalog = SimpleNamespace(
        DATA_GROUPS={"TurnFaucet-v1": [asset]},
        DATA_SOURCES={asset: SimpleNamespace(
            url="https://example.com/5029.zip", checksum=None, output_dir=tmp_path, target_path=target,
        )},
        expand_data_group_into_individual_data_source_ids=lambda _: [asset],
        is_data_source_downloaded=lambda _: True,
    )
    assert missing_registered_assets("TurnFaucet-v1", catalog, {}) == [
        {"id": asset, "url": "https://example.com/5029.zip", "sha256": None, "reason": "missing ManiSkill-processed URDF"},
    ]
    (target / "mobility_fixed.urdf").write_text(ARTICULATION, encoding="utf-8")
    assert missing_registered_assets("TurnFaucet-v1", catalog, {})[0]["id"] == asset
    preferred = target / "mobility_cvx.urdf"
    preferred.rmdir()
    assert missing_registered_assets("TurnFaucet-v1", catalog, {}) == []
    preferred.touch()
    assert missing_registered_assets("TurnFaucet-v1", catalog, {})[0]["id"] == asset
    preferred.write_text(ARTICULATION, encoding="utf-8")
    assert missing_registered_assets("TurnFaucet-v1", catalog, {}) == []


@pytest.mark.parametrize("invalid", ["<robot/>", "<robot>", "<html>unavailable</html>", "not a robot"])
def test_partnet_rejects_unusable_preferred_file_with_complete_fallback(tmp_path, invalid):
    (tmp_path / "mobility_fixed.urdf").write_text(ARTICULATION)
    (tmp_path / "mobility_cvx.urdf").write_text(invalid)
    assert _partnet_problem(tmp_path) is not None


@pytest.mark.parametrize("tag", ["visual", "collision"])
def test_partnet_requires_each_model_mesh_even_for_unselected_links(tmp_path, tag):
    root = tmp_path / "1000"
    root.mkdir()
    selected = root / "mobility_cvx.urdf"

    def write_mesh(filename):
        geometry = f'<{tag}><geometry><mesh filename="{filename}"/></geometry></{tag}>'
        selected.write_text(ARTICULATION.replace('<link name="handle"/>', f'<link name="handle">{geometry}</link>'))

    write_mesh("assets/handle.obj")
    mesh = root / "assets" / "handle.obj"
    assert _partnet_problem(root) == "missing or empty PartNet mesh"
    mesh.parent.mkdir()
    mesh.touch()
    assert _partnet_problem(root) == "missing or empty PartNet mesh"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    assert _partnet_problem(root) is None
    write_mesh("../1000-other/handle.obj")
    assert _partnet_problem(root) == "PartNet mesh outside the model directory"
    write_mesh("")
    assert _partnet_problem(root) == "invalid PartNet mesh reference"


def _engine():
    engine = Mock()
    engine.reset.return_value = (
        {"action_space": {"low": [-1.0], "high": [1.0], "dtype": "float32"}},
        {"simulator_configuration": {}, "simulator_seed": 7},
    )
    engine.step.return_value = ({}, 0.0, False, False, {"success": False})
    return engine


@pytest.mark.parametrize("stage", ["load", "reset", "step", "cleanup"])
def test_blocked_task_does_not_hide_remaining_coverage(stage):
    tasks = [
        SimpleNamespace(
            task_id=name,
            source_path=None,
            robot="arm",
            success={"maniskill_env_id": name},
        )
        for name in ("first", "second")
    ]
    first, second = _engine(), _engine()
    method = {
        "load": first.load_task,
        "reset": first.reset,
        "step": first.step,
        "cleanup": first.close,
    }[stage]
    method.side_effect = TypeError("missing component")
    rows = audit_tasks(
        SimpleNamespace(tasks=tasks),
        SimpleNamespace(DATA_GROUPS={}),
        {},
        7,
        False,
        Mock(side_effect=[first, second]),
    )
    assert [row["status"] for row in rows] == ["blocked", "passed"]
    if stage == "cleanup":
        assert rows[0]["stage"] == "cleanup"
        assert "missing component" in rows[0]["cleanup_error"]
    else:
        assert rows[0]["stage"] == stage
    assert rows[1]["success"] is False
    first.close.assert_called_once()
    second.close.assert_called_once()
