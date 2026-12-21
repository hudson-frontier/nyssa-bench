"""Isolated simulation rollouts for a common policy with robot-specific interfaces."""

import re
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class Interface:
    task_id: str
    robot: str
    cameras: tuple[tuple[str, int, int], ...]
    joints: tuple[str, ...]
    actions: tuple[tuple[str, int, str], ...]
    gripper: str
    hz: float
    reset: str
    success_key: str = "success"

    def __post_init__(self):
        names = [
            self.task_id,
            self.robot,
            self.gripper,
            self.reset,
            self.success_key,
            *self.joints,
        ]
        for fields in (self.cameras, self.actions):
            keys = [f[0] for f in fields]
            if not keys or len(set(keys)) != len(keys):
                raise ValueError("invalid fields")
            names.extend(keys)
        names.extend(unit for _, _, unit in self.actions)
        dims = [d for _, h, w in self.cameras for d in (h, w)] + [
            n for _, n, _ in self.actions
        ]
        if any(type(d) is not int or d < 1 for d in dims) or any(
            not isinstance(x, str) or not x.strip() for x in names
        ):
            raise ValueError("invalid interface")
        if (
            len(set(self.joints)) != len(self.joints)
            or type(self.hz) not in (float, int)
            or not isfinite(self.hz)
            or self.hz <= 0
        ):
            raise ValueError("invalid joints or frequency")


def _episode(task, spec, seed, checkpoint, engine_factory, policy_factory, limit):
    with ExitStack() as stack:
        task = deepcopy(task)
        engine = engine_factory()
        stack.callback(engine.close)
        engine.load_task(task)
        obs, meta = engine.reset(seed=seed)
        if engine.interface(meta) != spec:
            raise ValueError("engine interface mismatch")
        policy = policy_factory()
        stack.callback(policy.close)
        policy.reset(task, seed)
        if policy.metadata().get("checkpoint_id") != checkpoint:
            raise ValueError("wrong checkpoint")
        if policy.interface() != spec:
            raise ValueError("policy interface mismatch")
        for step in range(1, limit + 1):
            for name, h, w in spec.cameras:
                rgb = np.asarray(obs.get(name))
                if rgb.shape != (h, w, 3) or rgb.dtype != np.uint8:
                    raise ValueError("invalid RGB")
            action = policy.act(obs)
            if not isinstance(action, dict) or action.keys() != {
                k for k, _, _ in spec.actions
            }:
                raise ValueError("action fields")
            for name, n, _ in spec.actions:
                value = np.asarray(action[name])
                if (
                    value.shape != (n,)
                    or value.dtype.kind not in "fiu"
                    or not np.isfinite(value).all()
                ):
                    raise ValueError("action vector")
            obs, _, done, cut, info = engine.step(action)
            if type(done) is not bool or type(cut) is not bool:
                raise ValueError("invalid termination")
            if done or cut:
                success = info.get(spec.success_key)
                if type(success) is not bool:
                    raise ValueError("missing outcome")
                return {
                    "seed": seed,
                    "steps": step,
                    "success": success,
                    "terminated": done,
                    "truncated": cut,
                }
        return {"seed": seed, "steps": limit, "success": None, "reason": "step_limit"}


def evaluate(bindings, seeds, *, checkpoint, limit):
    """Each binding is (TaskSpec, Interface, engine factory, policy factory)."""
    seeds = tuple(seeds)
    bindings = list(bindings)
    if (
        not isinstance(checkpoint, str)
        or not re.fullmatch("[0-9a-f]{64}", checkpoint)
        or type(limit) is not int
        or limit < 1
    ):
        raise ValueError("invalid checkpoint digest or limit")
    if (
        not seeds
        or any(type(s) is not int or s < 0 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("invalid seeds")
    keys = set()
    for task, spec, _, _ in bindings:
        key = (task.robot, task.task_id)
        if (
            not isinstance(spec, Interface)
            or key != (spec.robot, spec.task_id)
            or key in keys
        ):
            raise ValueError("invalid binding")
        keys.add(key)
    if len({k[0] for k in keys}) < 2:
        raise ValueError("need distinct robots")
    profiles = []
    for task, spec, engine, policy in bindings:
        rows = [
            _episode(task, spec, s, checkpoint, engine, policy, limit) for s in seeds
        ]
        values = [r["success"] for r in rows if r["success"] is not None]
        profiles.append(
            {
                "interface": asdict(spec),
                "engine": task.engine,
                "episodes": rows,
                "observed": len(values),
                "success_rate": sum(values) / len(values) if values else None,
            }
        )
    return {"checkpoint": checkpoint, "profiles": profiles}
