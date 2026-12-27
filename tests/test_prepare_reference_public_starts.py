import json
from pathlib import Path

import pytest

from nyssa_bench.policies.identity import file_digest
from scripts import prepare_reference_public_starts as public

REGISTRY = Path("configs/policy_tracks/nyssa_policy_tracks_v0_1.json")
TASK = "maniskill_pick_cube"
OTHER = "maniskill_push_cube"


@pytest.fixture
def recordings(monkeypatch):
    monkeypatch.setattr(public, "version", lambda _: "3.0.1")

    def inventory(path, bundles):
        return {
            "reference_sha256": file_digest(path),
            "missing_tasks": ["maniskill_turn_faucet"],
            "batches": [
                {"task_id": TASK, "attempted_starts": [7], "audit_sha256": "a" * 64},
                {"task_id": OTHER, "attempted_starts": [8, 9], "audit_sha256": "b" * 64},
            ],
        }

    monkeypatch.setattr(public, "inventory", inventory)

    def screen(task, seeds, delay, *, training_starts, on_flag):
        assert training_starts == {7, 8, 9} and delay == 2
        if task.task_id == TASK:
            on_flag(seeds[0])
        return {"flagged_starts": int(task.task_id == TASK), "checked_starts": len(seeds)}

    monkeypatch.setattr(public.warmup, "check_starts", screen)
    return [Path("audited-bundle")]


def test_public_starts_keep_partitions_disjoint_and_retain_exclusions(tmp_path, recordings):
    out = tmp_path / "draft"
    result = public.prepare(REGISTRY, Path("."), recordings, out, first=900, reserve=2)
    assert result["tasks"][TASK]["excluded_starts"] == [900]
    assert result["training_starts"] == 3 and not result["release_ready"]
    assert result["missing_tasks"] == ["maniskill_turn_faucet"]
    assert set(result["partitions"]) == {"validation", "public_test"}
    assert json.loads((out / "review.json").read_bytes()) == result
    rows = {}
    for key, commitment in result["partitions"].items():
        path = out / f"{key}.json"
        assert file_digest(path) == commitment["content_sha256"]
        payload = json.loads(path.read_bytes())
        assert payload["format"] == "nyssa-public-initial-states-v1"
        assert payload["split_id"] == f"nyssa-reference-v0.1-{key}"
        assert commitment["item_count"] == 200
        rows[key] = payload["task_seeds"]
    assert rows["validation"][TASK] == list(range(901, 1001))
    assert rows["validation"][OTHER] == list(range(900, 1000))
    assert rows["public_test"] == {task: list(range(1002, 1102)) for task in (TASK, OTHER)}
    assert all("hidden" not in path.name for path in out.iterdir())
    with pytest.raises(FileExistsError):
        public.prepare(REGISTRY, Path("."), recordings, out, first=900, reserve=2)


def test_shortfall_preserves_report_without_partial_schedules(tmp_path, recordings):
    out = tmp_path / "short"
    result = public.prepare(REGISTRY, Path("."), recordings, out, first=900, reserve=0)
    assert result["tasks"][TASK]["shortfall"] == 1
    assert not result["partitions"]
    assert list(out.iterdir()) == [out / "review.json"]


@pytest.mark.parametrize(("first", "reserve"), [(9, 2), (2**32 - 199, 1), (-1, 4), (8, -1)])
def test_public_starts_reject_overlap_and_bad_ranges_before_reset(tmp_path, recordings, monkeypatch, first, reserve):
    out = tmp_path / "invalid"
    monkeypatch.setattr(public.warmup, "check_starts", lambda *a, **kw: pytest.fail("unexpected reset"))
    with pytest.raises(ValueError):
        public.prepare(REGISTRY, Path("."), recordings, out, first=first, reserve=reserve)
    assert not out.exists()
