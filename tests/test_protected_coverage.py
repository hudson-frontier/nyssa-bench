from pathlib import Path

import pytest

from nyssa_bench.policy_tracks import evaluator as ev
from nyssa_bench.policy_tracks import load_policy_track_registry
from nyssa_bench.reference_benchmark import load_reference_benchmark

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "partition,episodes,families,reference_status,expected",
    [
        ("hidden_test", 100, 2, "passed", "passed"),
        ("hidden_test", 100, 2, "missing", "missing"),
        ("hidden_test", 100, 2, "failed", "failed its evidence audit"),
        ("public_test", 100, 2, "passed", "protected"),
        ("train", 100, 2, "passed", "protected"),
        ("validation", 100, 2, "passed", "protected"),
        ("hidden_test", 99, 2, "passed", "episode minimum"),
        ("hidden_test", 100, 3, "passed", "family minimum"),
    ],
)
def test_reference_binding(monkeypatch, partition, episodes, families, reference_status, expected):
    registry = load_policy_track_registry(
        ROOT / "configs/policy_tracks/nyssa_policy_tracks_v0_1.json"
    )
    spec = load_reference_benchmark(ROOT / registry.reference_benchmark.path)
    split = next(s for s in spec.splits if s.partition == partition)
    digest = ev._model_sha256(split.model_dump(mode="json"))
    design = spec.experimental_design.model_copy(
        update={"required_learned_policy_families": families}
    )
    # Exercise reference binding in isolation without creating protected evidence.
    released = spec.model_copy(
        update={"status": "release", "experimental_design": design}
    )
    monkeypatch.setattr(ev, "load_reference_benchmark", lambda _: released)
    monkeypatch.setattr(ev, "evaluate_reference_benchmark", lambda *_, **__: {
        "release_ready": reference_status == "passed",
        "status_counts": {"failed": int(reference_status == "failed")},
    })
    tracks = tuple(
        t.model_copy(
            update={
                "evaluation_split_id": split.split_id,
                "evaluation_split_sha256": digest,
            }
        )
        for t in registry.tracks
    )
    registry = registry.model_copy(
        update={"tracks": tracks, "minimum_episodes_per_task": episodes}
    )
    result = ev._reference_check(registry, ROOT)
    if expected in {"passed", "missing"}:
        assert result["status"] == expected
    else:
        assert result["status"] == "failed"
        assert expected in result["reason"]
