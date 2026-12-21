"""Strict leaderboards with an additional paired task-and-seed audit."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import yaml

from nyssa_bench.reports.comparison import LEADERBOARD_FORMAT, compare_runs


def _outcomes(root, contract, summary):
    meta = yaml.safe_load((root / "run.yaml").read_text(encoding="utf8"))
    protocol = contract["seed_protocol"]
    stride = protocol["episode_seed_stride"]
    n = contract["episodes_per_task"]
    seed = meta["seed"]
    if (
        type(seed) is not int
        or seed < 0
        or type(stride) is not int
        or not 0 < n <= stride
        or protocol["shared_across_tasks"] is not True
        or protocol["format"] not in ("nyssa-episode-seed-v1", "nyssa-episode-seed-v2")
        or protocol["formula"] != "run_seed * episode_seed_stride + episode_index"
        or meta["seed_protocol"].get("run_seed") != seed
    ):
        raise ValueError("unsupported or inconsistent seed schedule")
    maniskill = contract.get("engine_name") == "maniskill"
    if maniskill:
        from nyssa_bench.engines.maniskill_seeds import maniskill_simulator_seed

    results = {t: {} for t in contract["task_ids"]}
    with (root / "episodes.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError("invalid episode")
            task, index, s, ok = (
                row.get(k) for k in ("task_id", "episode_index", "seed", "success")
            )
            if (
                not isinstance(task, str)
                or task not in results
                or type(index) is not int
                or not 0 <= index < n
                or type(s) is not int
                or s != seed * stride + index
                or s in results[task]
                or type(ok) is not bool
            ):
                raise ValueError("invalid or duplicate episode")
            if maniskill and (
                type(row.get("simulator_seed")) is not int
                or row["simulator_seed"] != maniskill_simulator_seed(s)
            ):
                raise ValueError("invalid or missing ManiSkill simulator seed")
            results[task][s] = ok
    if not results or any(len(v) != n for v in results.values()):
        raise ValueError("incomplete coverage")
    total = n * len(results)
    rate = sum(sum(v.values()) for v in results.values()) / total
    if (
        type(summary.get("episodes")) is not int
        or summary["episodes"] != total
        or type(summary.get("success_rate")) not in (float, int)
        or summary["success_rate"] != rate
    ):
        raise ValueError("episode summary mismatch")
    return results


def build(run_dirs):
    roots = [Path(p).resolve() for p in run_dirs]
    if len(roots) < 2 or len(set(roots)) != len(roots):
        raise ValueError("need distinct runs")
    c = compare_runs(roots)
    if not c["comparable"] or c["comparison_mode"] != "strict":
        raise ValueError("strict comparison required")
    contract = c["comparison_contract"]["shared_contract"]
    outcomes = {}
    for root, summary in zip(roots, c["runs"], strict=True):
        name = summary["run_dir"]
        if not isinstance(name, str) or not name.strip() or name in outcomes:
            raise ValueError("ambiguous run identity")
        outcomes[name] = _outcomes(root, contract, summary)
    pairs = []
    for a, b in combinations(sorted(outcomes), 2):
        for task in sorted(outcomes[a]):
            left, right = outcomes[a][task], outcomes[b][task]
            if left.keys() != right.keys():
                raise ValueError("different concrete seeds")
            both = sum(left[k] and right[k] for k in left)
            x, y = sum(left.values()) - both, sum(right.values()) - both
            pairs.append(
                {
                    "left": a,
                    "right": b,
                    "task": task,
                    "n": len(left),
                    "first_seed": min(left),
                    "last_seed": max(left),
                    "left_only": x,
                    "right_only": y,
                    "both_success": both,
                    "both_failed": len(left) - both - x - y,
                    "right_minus_left": (y - x) / len(left),
                }
            )
    board = {k: v for k, v in c.items() if k not in ("runs", "run_contracts")}
    board["format"] = LEADERBOARD_FORMAT
    return {"format": "nyssa-paired-board-v1", "leaderboard": board, "pairs": pairs}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(build(args.runs), allow_nan=False, sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
