import json

import pytest
from test_comparison import _make_run

from nyssa_bench.reports import paired_board as m
from nyssa_bench.reports.comparison import load_comparison_contract, load_run_summary


def fixture(root, policy, seed=0):
    path = _make_run(root / policy, policy=policy, run_seed=seed, episodes_per_task=2)
    rows = [
        {
            "task_id": "task_a",
            "episode_index": i,
            "seed": seed * 10000000 + i,
            "success": i == int(policy == "a"),
        }
        for i in (1, 0)
    ]
    write(path, rows)
    return path


def write(path, rows):
    (path / "episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))


def test_pairs(tmp_path, capsys):
    a, b, c = [fixture(tmp_path, s) for s in "abc"]
    m.main([str(c), str(a), str(b)])
    result = json.loads(capsys.readouterr().out)
    board = result["leaderboard"]
    assert (
        board["format"] == "nyssa-leaderboard-v3"
        and board["comparison_mode"] == "strict"
    )
    assert (
        "metric_vector" in board["ranking"][0]
        and "public_claim_status" in board["ranking"][0]
    )
    first, _, last = result["pairs"]
    assert first["left_only"] == first["right_only"] == 1
    assert last["both_success"] == last["both_failed"] == 1
    assert result == m.build([a, b, c])


def test_wrong_seeds(tmp_path):
    a, b = fixture(tmp_path, "a"), fixture(tmp_path, "b", 1)
    with pytest.raises(ValueError, match="concrete"):
        m.build([a, b])
    with pytest.raises(ValueError):
        m.build([a, a])


def test_maniskill_requires_effective_seed(tmp_path):
    a = fixture(tmp_path, "a")
    contract = load_comparison_contract(a)
    contract["engine_name"] = "maniskill"
    with pytest.raises(ValueError, match="simulator seed"):
        m._outcomes(a, contract, load_run_summary(a))


@pytest.mark.parametrize(
    "bad", ["duplicate", "missing", "index", "rate", "task", "seed", "boolean"]
)
def test_rejections(tmp_path, bad):
    a, b = fixture(tmp_path, "a"), fixture(tmp_path, "b")
    rows = list(map(json.loads, (a / "episodes.jsonl").read_text().splitlines()))
    if bad == "duplicate":
        rows[1] = rows[0]
    if bad == "missing":
        rows.pop()
    if bad == "index":
        rows[0]["episode_index"] = False
    if bad == "rate":
        rows[0]["success"] = False
    if bad == "task":
        rows[0]["task_id"] = "unknown"
    if bad == "seed":
        rows[0]["seed"] = 123
    if bad == "boolean":
        rows[0]["success"] = 1
    write(a, rows)
    with pytest.raises(ValueError):
        m.build([a, b])
