"""Matched evaluation of two pinned local policies per task."""

from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

from nyssa_bench.core.episode import EpisodeResult
from nyssa_bench.core.task import TaskSpec
from nyssa_bench.metrics.success import _wilson_ci
from nyssa_bench.policies.distributed_eval import Episode
from nyssa_bench.policies.identity import artifact_bytes
from nyssa_bench.policies.lerobot_local import REQUIRED, LocalCheckpoint, snapshot


@dataclass(frozen=True)
class Checkpoint:
    root: Path
    kind: str
    files: dict[str, str]
    task_id: str
    robot: str

    def identity(self):
        return sha256(
            artifact_bytes(
                {
                    "kind": self.kind,
                    "files": self.files,
                    "robot": self.robot,
                    "task": self.task_id,
                }
            )
        ).hexdigest()


class Matrix:
    """Build cases once. Supply an importable rollout(task, seed, policy) callable."""

    def __init__(self, pairs, seeds, rollout, *, device="cpu"):
        self.seeds = tuple(seeds)
        if (
            not self.seeds
            or any(type(s) is not int or s < 0 for s in self.seeds)
            or len(set(self.seeds)) != len(self.seeds)
        ):
            raise ValueError("expected unique nonnegative seeds")
        self.pairs = {}
        self.bindings = {}
        if not callable(rollout):
            raise ValueError("rollout must be callable")
        self.rollout = rollout
        self.device = device
        for task, left, right in pairs:
            if (
                not isinstance(task, TaskSpec)
                or task.task_id in self.pairs
                or not task.task_id.strip()
                or not task.robot.strip()
            ):
                raise ValueError("invalid or duplicate task")
            ids = []
            for pin in (left, right):
                if (pin.task_id, pin.robot) != (
                    task.task_id,
                    task.robot,
                ) or pin.kind not in ("act", "smolvla"):
                    raise ValueError("incompatible task binding")
                if not REQUIRED <= pin.files.keys() or snapshot(pin.root) != pin.files:
                    raise ValueError("unverified checkpoint")
                key = pin.identity()
                if key in self.bindings:
                    raise ValueError("identical checkpoint pair")
                frozen_pin = replace(pin, root=Path(pin.root).resolve(), files=dict(pin.files))
                self.bindings[key] = (deepcopy(task), frozen_pin)
                ids.append(key)
            self.pairs[task.task_id] = tuple(ids)
        if not self.pairs:
            raise ValueError("empty matrix")
        self.jobs = tuple(
            Episode(t, s, key)
            for t, ids in self.pairs.items()
            for s in self.seeds
            for key in ids
        )
        self.allowed = frozenset(self.jobs)

    def _check(self, case):
        if (
            not isinstance(case, Episode)
            or type(case.seed) is not int
            or case not in self.allowed
        ):
            raise ValueError("unexpected episode")

    def __call__(self, case):
        self._check(case)
        bound_task, pin = self.bindings[case.checkpoint]
        task = deepcopy(bound_task)
        if case.checkpoint != pin.identity():
            raise ValueError("pin changed")
        policy = LocalCheckpoint(
            pin.root,
            expected=pin.files,
            kind=pin.kind,
            task_id=task.task_id,
            robot=task.robot,
            device=self.device,
        )
        try:
            policy.reset(task, case.seed)
            ep = self.rollout(task, case.seed, policy)
            if (
                not isinstance(ep, EpisodeResult)
                or ep.task_id != task.task_id
                or type(ep.seed) is not int
                or ep.seed != case.seed
                or type(ep.success) is not bool
            ):
                raise ValueError("wrong rollout identity or outcome")
            if (
                not ep.steps
                or not (ep.steps[-1].terminated or ep.steps[-1].truncated)
                or any(s.terminated or s.truncated for s in ep.steps[:-1])
            ):
                raise ValueError("incomplete or concatenated episode")
            return {"case": case, "metrics": {"success": ep.success}}
        finally:
            policy.close()

    def report(self, rows):
        outcomes = {}
        for row in rows:
            case = row["case"]
            self._check(case)
            value = row["metrics"]["success"]
            if case in outcomes or type(value) is not bool:
                raise ValueError("duplicate or invalid outcome")
            outcomes[case] = value
        if outcomes.keys() != self.allowed:
            raise ValueError("incomplete comparison")
        result = {}
        for t, (a, b) in self.pairs.items():
            pairs = [
                (outcomes[Episode(t, s, a)], outcomes[Episode(t, s, b)])
                for s in self.seeds
            ]
            wins = pairs.count((False, True))
            losses = pairs.count((True, False))
            both = pairs.count((True, True))
            n = len(pairs)
            result[t] = {
                "baseline": a,
                "candidate": b,
                "n": n,
                "wins": wins,
                "losses": losses,
                "both_success": both,
                "both_failed": n - wins - losses - both,
                "success_delta": (wins - losses) / n,
                "win_share_among_discordant_ci95": _wilson_ci(wins, wins + losses)
                if wins + losses
                else None,
            }
        return result
