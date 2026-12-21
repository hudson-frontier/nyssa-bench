from pathlib import Path

import pytest

from nyssa_bench.policy_tracks import evaluator as ev
from nyssa_bench.policy_tracks import load_policy_track_registry
from nyssa_bench.reference_benchmark import load_reference_benchmark

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "partition,episodes,families,expected",
    [
        ("hidden_test", 100, 2, "passed"),
        ("public_test", 100, 2, "protected"),
        ("train", 100, 2, "protected"),
        ("validation", 100, 2, "protected"),
        ("hidden_test", 99, 2, "episode minimum"),
        ("hidden_test", 100, 3, "family minimum"),
    ],
)
def test_reference_binding(monkeypatch, partition, episodes, families, expected):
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
    if expected == "passed":
        assert result["status"] == "passed"
    else:
        assert result["status"] == "failed"
        assert expected in result["reason"]
