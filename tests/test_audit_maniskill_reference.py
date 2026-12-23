from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.audit_maniskill_reference import audit_tasks, missing_registered_assets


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
    (available / "mobility_fixed.urdf").write_text("<robot/>", encoding="utf-8")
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
    (target / "mobility_fixed.urdf").write_text("<robot/>", encoding="utf-8")
    assert missing_registered_assets("TurnFaucet-v1", catalog, {})[0]["id"] == asset
    preferred = target / "mobility_cvx.urdf"
    preferred.rmdir()
    assert missing_registered_assets("TurnFaucet-v1", catalog, {}) == []
    preferred.touch()
    assert missing_registered_assets("TurnFaucet-v1", catalog, {})[0]["id"] == asset
    preferred.write_text("<robot/>", encoding="utf-8")
    assert missing_registered_assets("TurnFaucet-v1", catalog, {}) == []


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
