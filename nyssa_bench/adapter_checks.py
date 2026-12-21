"""Strict two-run diagnostic for deterministic Python adapters."""

from contextlib import ExitStack
from math import isfinite
from numbers import Real

import numpy as np


class ConformanceError(ValueError):
    pass


def _snapshot(x):
    # ManiSkill can return tensors. Keep torch optional for other backends.
    if callable(getattr(x, "detach", None)) and callable(getattr(x, "cpu", None)):
        return _snapshot(x.detach().cpu().numpy())
    if isinstance(x, np.ndarray):
        return ("array", x.dtype.str, x.shape, _snapshot(x.tolist()))
    if isinstance(x, np.generic):
        return (
            _snapshot(x.item())
            if not isinstance(x.item(), np.generic)
            else _snapshot(float(x))
        )
    if isinstance(x, dict):
        if not all(isinstance(k, str) for k in x):
            raise ValueError("non-string key")
        return ("dict", tuple((k, _snapshot(v)) for k, v in sorted(x.items())))
    if isinstance(x, (tuple, list)):
        return (type(x).__name__, tuple(map(_snapshot, x)))
    if type(x) in (bool, str, int, type(None)) or (type(x) is float and isfinite(x)):
        return (type(x).__name__, x)
    raise ValueError("unsupported or nonfinite sample")


def check_adapters(engine_factory, policy_factory, task, *, seed=0, steps=10):
    """Return transitions checked. Raise ConformanceError with stage and index."""
    if type(seed) is not int or seed < 0 or type(steps) is not int or steps < 1:
        raise ValueError("invalid seed or step count")
    reference = []
    for run in (1, 2):
        stage = "construct engine"
        index = 0
        try:
            with ExitStack() as stack:
                engine = engine_factory()
                stack.callback(engine.close)
                stage = "construct policy"
                policy = policy_factory()
                if hasattr(policy, "close"):
                    stack.callback(policy.close)
                stage = "load"
                engine.load_task(task)
                stage = "reset"
                result = engine.reset(seed=seed)
                if (
                    not isinstance(result, tuple)
                    or len(result) != 2
                    or not all(isinstance(x, dict) for x in result)
                ):
                    raise ValueError("bad reset")
                obs, info = result
                initial = (_snapshot(obs), _outcome_snapshot(info))
                if run == 1:
                    reference.append(initial)
                elif reference[0] != initial:
                    raise ValueError("reset divergence")
                stage = "policy reset"
                if hasattr(policy, "reset"):
                    policy.reset(task=task, seed=seed)
                for index in range(1, steps + 1):
                    stage = "act"
                    action = policy.act(obs)
                    if action is None:
                        raise ValueError("missing action")
                    before = _snapshot(action)
                    stage = "step"
                    result = engine.step(action)
                    if not isinstance(result, tuple) or len(result) != 5:
                        raise ValueError("bad transition")
                    obs, reward, done, cut, info = result
                    if (
                        not isinstance(obs, dict)
                        or not isinstance(info, dict)
                        or not isinstance(reward, Real)
                        or isinstance(reward, bool)
                        or not isfinite(reward)
                        or not all(isinstance(x, (bool, np.bool_)) for x in (done, cut))
                    ):
                        raise ValueError("bad transition")
                    sample = (
                        before,
                        _snapshot(obs),
                        float(reward),
                        bool(done),
                        bool(cut),
                        _outcome_snapshot(info),
                    )
                    if run == 1:
                        reference.append(sample)
                    elif reference[index] != sample:
                        raise ValueError("replay divergence")
                    if done or cut:
                        break
                stage = "close"
        except Exception as error:
            raise ConformanceError(
                f"run {run} {stage} at step {index}: {error}"
            ) from error
    return len(reference) - 1


def _outcome_snapshot(info: dict):
    keys = ("success", "is_success", "success_once", "failure_label")
    return _snapshot({key: info[key] for key in keys if key in info})
