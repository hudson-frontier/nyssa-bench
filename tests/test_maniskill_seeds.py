from __future__ import annotations

from importlib.metadata import version
from types import SimpleNamespace

import numpy as np
import pytest

from nyssa_bench.core.suite import Suite
from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.maniskill_adapter import ManiSkillEngine, _live_episode_limit
from nyssa_bench.engines.maniskill_seeds import (
    MANISKILL_SEED_MAPPING,
    MANISKILL_SEED_SPACE,
    maniskill_simulator_seed,
    validate_maniskill_seed_schedule,
)
from nyssa_bench.policy_tracks.candidate import EVALUATION_SEEDS
from nyssa_bench.recovery.state import state_sha256
from nyssa_bench.regression.evidence import _episode_from_dict
from nyssa_bench.runner import PolicyRunner, _episode_seed
from nyssa_bench.stressors import StressorConfig, StressorSpec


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


def test_live_maniskill_horizon_reads_the_time_limit_wrapper() -> None:
    base = SimpleNamespace(spec=SimpleNamespace(max_episode_steps=None))
    limit = SimpleNamespace(env=base, _max_episode_steps=130)
    outer = SimpleNamespace(env=limit, spec=base.spec)

    assert _live_episode_limit(outer) == 130
    assert _live_episode_limit(base) is None
    base.spec.max_episode_steps = 80
    assert _live_episode_limit(base) == 80
    assert _live_episode_limit(outer) == 130


@pytest.mark.parametrize(
    ("task_id", "backend", "reconfigure"),
    [("maniskill_pick_cube", "physx_cpu", True), ("maniskill_pick_cube", "physx_cuda", False),
     ("maniskill_place_sphere", "physx_cpu", True), ("maniskill_place_sphere", "physx_cuda", False),
     ("maniskill_stack_cube", "physx_cpu", True), ("maniskill_stack_cube", "physx_cuda", False),
     ("maniskill_push_cube", "physx_cpu", True), ("maniskill_push_cube", "physx_cuda", False),
     ("maniskill_pull_cube_tool", "physx_cpu", True), ("maniskill_pull_cube_tool", "physx_cuda", False),
     ("maniskill_push_t", "physx_cpu", True), ("maniskill_push_t", "physx_cuda", False),
     ("maniskill_plug_charger", "physx_cpu", True), ("maniskill_plug_charger", "physx_cuda", False),
     ("maniskill_peg_insertion_side", "physx_cpu", False)],
)
def test_cpu_contact_observations_rebuild_scene_at_reset(monkeypatch, task_id, backend, reconfigure) -> None:
    class Environment:
        action_space = SimpleNamespace(shape=(1,), low=(-1.0,), high=(1.0,))

        def __init__(self):
            self.unwrapped = SimpleNamespace(backend=SimpleNamespace(sim_backend=backend))

        def reset(self, *, seed, options=None):
            return {"is_grasped": options != {"reconfigure": True}}, {}

    engine = ManiSkillEngine()
    engine.env = Environment()
    engine.task_spec = TaskSpec.load(task_id)
    monkeypatch.setattr(engine, "_validate_live_configuration", lambda _: None)
    monkeypatch.setattr(engine, "runtime_configuration", dict)
    observation, info = engine.reset(514000001)
    assert observation["raw"]["is_grasped"] is not reconfigure
    assert info["simulator_configuration"].get("reset_options") == ({"reconfigure": True} if reconfigure else None)


def test_installed_maniskill_301_repeats_resets_and_restores_rng(monkeypatch) -> None:
    pytest.importorskip("mani_skill")
    assert version("mani-skill") == "3.0.1"
    monkeypatch.setenv("NYSSA_MANISKILL_SIM_BACKEND", "physx_cpu")
    monkeypatch.setenv("NYSSA_MANISKILL_RENDER_BACKEND", "cpu")
    monkeypatch.setenv("NYSSA_MANISKILL_RENDER_MODE", "none")
    monkeypatch.setenv("NYSSA_MANISKILL_OBS_MODE", "state")
    engine = ManiSkillEngine()
    try:
        engine.load_task(TaskSpec.load("maniskill_pick_cube"))
        assert engine.runtime_configuration()["horizon_steps"] == engine.max_steps == 80
        target = engine.env.unwrapped
        endpoints = [_episode_seed(run, i) for run in EVALUATION_SEEDS for i in (0, 99)]
        for logical in [0, MANISKILL_SEED_SPACE - 1, *endpoints]:
            engine.reset(logical)
            first = engine.get_state()
            engine.reset(logical)
            assert state_sha256(first) == state_sha256(engine.get_state())

        baseline = engine.get_state()
        baseline_hashes = {name: state_sha256(value) for name, value in baseline.items()}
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
        restored = engine.get_state()
        assert state_sha256(restored["rng"]) == baseline_hashes["rng"]
        assert restored["elapsed_steps"] == baseline["elapsed_steps"]
        for kind, items in baseline["raw"].items():
            for name, initial in items.items():
                np.testing.assert_allclose(restored["raw"][kind][name], initial, rtol=0, atol=1e-6)
    finally:
        engine.close()

    reset_hashes = []
    reset = ManiSkillEngine.reset

    def record_reset(self, seed=None):
        observation, info = reset(self, seed=seed)
        snapshot = self.get_state()
        reset_hashes.append({name: state_sha256(value) for name, value in snapshot.items()})
        return observation, info

    monkeypatch.setattr(ManiSkillEngine, "reset", record_reset)
    suite = Suite.load("maniskill_smoke_v0").filter_tasks(["maniskill_pick_cube"])
    shift = StressorConfig(
        condition_id="seed-parity",
        stressors=(StressorSpec(
            stressor_id="action_gaussian_noise", severity=0.25,
            parameters={"max_std": 0.05}, seed=17,
        ),),
    )
    for condition in (None, shift):
        runner = PolicyRunner(
            policy="random", engine="maniskill", episodes=1, seed=EVALUATION_SEEDS[0],
            max_steps=2, capture_replay=False, stressor_config=condition,
        )
        runner.evaluate(suite)
        episode = runner.episode_results[0]
        assert episode.seed == 10_000_000_000
        assert episode.simulator_seed == 1_410_065_408
        assert bool(episode.metrics["stressor_applied_count"]) == (condition is not None)
    assert reset_hashes[0] == reset_hashes[1]
