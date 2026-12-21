"""Bounded execution for flat continuous actions and time-major chunks."""

from collections import deque

import numpy as np


def _array(value):
    a = np.asarray(value)
    if a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("expected finite real actions or limits")
    return a.copy()


class PolicySession:
    def __init__(self, policy, low, high, horizon=1):
        self._low, self._high = _array(low), _array(high)
        if (
            self._low.ndim != 1
            or not self._low.size
            or self._low.shape != self._high.shape
            or np.any(self._low > self._high)
        ):
            raise ValueError("expected ordered vector limits")
        if type(horizon) is not int or horizon < 1:
            raise ValueError("invalid execution horizon")
        if not callable(getattr(policy, "act", None)):
            raise TypeError("expected policy.act")
        self._policy = policy
        self._horizon = horizon
        self._pending = deque()
        self._ready = self._closed = False

    def reset(self, task=None, seed=None):
        if self._closed:
            raise RuntimeError("closed")
        self._pending.clear()
        self._ready = False
        reset = getattr(self._policy, "reset", None)
        if reset is not None:
            reset(task=task, seed=seed)
        self._ready = True

    def act(self, observation):
        if not self._ready:
            raise RuntimeError("reset required")
        if not self._pending:
            self._ready = False
            actions = _array(self._policy.act(observation))
            if actions.ndim == 1:
                actions = actions[None, :]
            if (
                actions.ndim != 2
                or not len(actions)
                or actions.shape[1] != self._low.size
            ):
                raise ValueError("wrong action shape")
            if np.any(actions < self._low) or np.any(actions > self._high):
                raise ValueError("action out of bounds")
            self._pending.extend(actions[: self._horizon])
            self._ready = True
        return self._pending.popleft().copy()

    def close(self):
        if not self._closed:
            self._closed = True
            self._ready = False
            self._pending.clear()
            close = getattr(self._policy, "close", None)
            if close is not None:
                close()
