from __future__ import annotations

from importlib.metadata import version
from types import SimpleNamespace

import numpy as np
import pytest

from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.maniskill_adapter import ManiSkillEngine
from nyssa_bench.engines.maniskill_seeds import (
    MANISKILL_SEED_MAPPING,
    MANISKILL_SEED_SPACE,
    maniskill_simulator_seed,
    validate_maniskill_seed_schedule,
)
from nyssa_bench.policy_tracks.candidate import EVALUATION_SEEDS
from nyssa_bench.recovery.state import state_sha256
from nyssa_bench.regression.evidence import _episode_from_dict
from nyssa_bench.runner import _episode_seed


def test_planned_seed_blocks_fit_randomstate_and_keep_pairs_disjoint() -> None:
    logical = [_episode_seed(run, i) for run in EVALUATION_SEEDS for i in range(100)]
    validate_maniskill_seed_schedule([*logical, *logical], training_episode_seeds=range(300))
    mapped = {maniskill_simulator_seed(seed) for seed in logical}
    assert len(mapped) == 300
    for seed in mapped:
        np.random.RandomState(seed)


def test_uint32_boundaries_and_collisions() -> None:
    last = MANISKILL_SEED_SPACE - 1
    assert maniskill_simulator_seed(0) == 0
    assert maniskill_simulator_seed(last) == last
    assert maniskill_simulator_seed(last + 1) == 0
    with pytest.raises(ValueError, match="seed collision"):
        validate_maniskill_seed_schedule([0, last + 1])
    with pytest.raises(ValueError, match="overlaps the training seed schedule"):
        validate_maniskill_seed_schedule([last + 1], training_episode_seeds=[0])
    for invalid in (-1, 1.5, True):
        with pytest.raises(ValueError, match="non-negative integer"):
            maniskill_simulator_seed(invalid)


def test_adapter_passes_backend_seed_and_records_mapping() -> None:
    class Environment:
        action_space = SimpleNamespace(shape=(1,), low=(-1.0,), high=(1.0,))

        def reset(self, *, seed):
            return np.random.RandomState(seed).uniform(size=1), {}

    engine = ManiSkillEngine()
    engine.env = Environment()
    logical = _episode_seed(EVALUATION_SEEDS[0], 99)
    first, info = engine.reset(logical)
    second, _ = engine.reset(logical)
    np.testing.assert_array_equal(first["raw"], second["raw"])
    assert info == {
        "simulator_seed": maniskill_simulator_seed(logical),
        "simulator_seed_mapping": MANISKILL_SEED_MAPPING,
    }
    result = _episode_from_dict({
        "task_id": "pick_cube", "episode_index": 99, "seed": logical,
        "success": False, "metrics": {}, "steps": [], **info,
    })
    assert result.to_dict()["seed"] == logical
    assert result.to_dict()["simulator_seed"] == info["simulator_seed"]
    assert result.to_dict()["simulator_seed_mapping"] == MANISKILL_SEED_MAPPING


def test_branch_reseed_rejects_an_unsupported_setter() -> None:
    engine = ManiSkillEngine()
    engine.env = SimpleNamespace(_set_episode_rng=lambda seed: None)
    assert engine.seed_branch_rng(1) is False
    with pytest.raises(ValueError, match="uint32"):
        engine.seed_branch_rng(MANISKILL_SEED_SPACE)


def test_installed_maniskill_301_repeats_resets_and_restores_rng(monkeypatch) -> None:
    pytest.importorskip("mani_skill")
    assert version("mani-skill") == "3.0.1"
    monkeypatch.setenv("NYSSA_MANISKILL_SIM_BACKEND", "physx_cpu")
    monkeypatch.setenv("NYSSA_MANISKILL_RENDER_BACKEND", "none")
    monkeypatch.setenv("NYSSA_MANISKILL_RENDER_MODE", "none")
    monkeypatch.setenv("NYSSA_MANISKILL_OBS_MODE", "state")
    engine = ManiSkillEngine()
    try:
        engine.load_task(TaskSpec.load("maniskill_pick_cube"))
        target = engine.env.unwrapped
        endpoints = [_episode_seed(run, i) for run in EVALUATION_SEEDS for i in (0, 99)]
        for logical in [0, MANISKILL_SEED_SPACE - 1, *endpoints]:
            engine.reset(logical)
            first = engine.get_state()
            engine.reset(logical)
            assert state_sha256(first) == state_sha256(engine.get_state())

        baseline = engine.get_state()
        baseline_hash = state_sha256(baseline)
        assert engine.seed_branch_rng(17)
        branch = engine.get_state()
        expected = target._episode_rng.randint(2**31, size=3)
        assert engine.seed_branch_rng(18)
        assert not np.array_equal(expected, target._episode_rng.randint(2**31, size=3))
        engine.set_state(branch)
        assert target._episode_rng is target._batched_episode_rng[0]
        np.testing.assert_array_equal(expected, target._episode_rng.randint(2**31, size=3))

        engine.step(np.zeros(engine.env.action_space.shape, dtype=np.float32))
        engine.set_state(baseline)
        assert state_sha256(engine.get_state()) == baseline_hash
    finally:
        engine.close()
