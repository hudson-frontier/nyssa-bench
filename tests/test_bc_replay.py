import numpy as np
import pytest

from scripts.bc_replay import compare, load_episodes, load_weights, predict


def example():
    actions = np.full((3, 7), 0.5)
    steps = [
        {
            "info": {"proposed_action": a.tolist()},
            "action": ([0.0] * 7 if i < 2 else a.tolist()),
        }
        for i, a in enumerate(actions)
    ]
    return steps, actions


def test_delay():
    steps, actions = example()
    assert compare(steps, actions, 2) == 0
    assert compare(steps[:1], actions[:1], 2) == 0
    with pytest.raises(ValueError, match="mismatch"):
        compare(steps, actions, 0)


@pytest.mark.parametrize("bad", [[0.6] * 7, [np.nan] * 7, [0.5]])
def test_proposal(bad):
    steps, actions = example()
    steps[0]["info"]["proposed_action"] = bad
    with pytest.raises(ValueError):
        compare(steps, actions, 2)


def test_network():
    torch = pytest.importorskip("torch")
    w = {}
    for key in ("mlp._model.0", "mlp._model.2", "decoder.nets.action"):
        w["policy.nets." + key + ".weight"] = torch.eye(7)
        w["policy.nets." + key + ".bias"] = torch.zeros(7)
    np.testing.assert_allclose(
        predict(w, [[-1.0, 1.0, 0, 0, 0, 0, 0]]), [[0, np.tanh(1), 0, 0, 0, 0, 0]]
    )


def test_changed_checkpoint(tmp_path):
    pytest.importorskip("torch")
    path = tmp_path / "inputs" / "baseline"
    path.mkdir(parents=True)
    (path / "maniskill_pick_cube.pth").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint"):
        load_weights(tmp_path, "baseline")


def test_changed_episode_trace(tmp_path):
    lane = tmp_path / "baseline-clean"
    lane.mkdir()
    (lane / "episodes.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="episode trace for baseline-clean"):
        load_episodes(tmp_path, "baseline-clean")
