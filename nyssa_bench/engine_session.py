"""Opt-in lifecycle checks around an existing NyssaEngine."""

from __future__ import annotations

from math import isfinite
from numbers import Real

import numpy as np

from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.base import NyssaEngine


class EngineSession:
    def __init__(self, engine: NyssaEngine, task: TaskSpec):
        self.engine = engine
        self.task = task
        self._state = "new"

    def __enter__(self):
        if self._state != "new":
            raise RuntimeError("single use session")
        self._state = "loaded"
        try:
            self.engine.load_task(self.task)
        except BaseException as error:
            self._close_after_error(error)
            raise
        return self

    def reset(self, seed: int | None = None):
        if self._state not in ("loaded", "ready"):
            raise RuntimeError("enter session first")
        self._state = "loaded"
        if seed is not None and (type(seed) is not int or seed < 0):
            raise ValueError("invalid seed")
        result = self.engine.reset(seed=seed)
        if (
            not isinstance(result, tuple)
            or len(result) != 2
            or not all(isinstance(v, dict) for v in result)
        ):
            raise ValueError("expected observation and info dictionaries")
        self._state = "ready"
        return result

    def step(self, action):
        if self._state != "ready":
            raise RuntimeError("reset before stepping")
        self._state = "loaded"
        result = self.engine.step(action)
        if not isinstance(result, tuple) or len(result) != 5:
            raise ValueError("expected five step fields")
        obs, reward, done, cut, info = result
        if not isinstance(obs, dict) or not isinstance(info, dict):
            raise TypeError("invalid observation or info")
        if (
            isinstance(reward, bool)
            or not isinstance(reward, Real)
            or not isfinite(reward)
        ):
            raise ValueError("invalid reward")
        if not all(isinstance(v, (bool, np.bool_)) for v in (done, cut)):
            raise ValueError("invalid terminal flags")
        if not (done or cut):
            self._state = "ready"
        return obs, float(reward), bool(done), bool(cut), info

    def close(self):
        if self._state != "closed":
            self._state = "closed"
            self.engine.close()

    def __exit__(self, *exc):
        if exc[1] is None:
            self.close()
        else:
            self._close_after_error(exc[1])

    def _close_after_error(self, error: BaseException) -> None:
        try:
            self.close()
        except BaseException as cleanup_error:
            # Keep the original error as the one the context raises on every supported Python version.
            add_note = getattr(error, "add_note", None)
            if callable(add_note):
                add_note(f"Engine cleanup also failed: {cleanup_error!r}")
