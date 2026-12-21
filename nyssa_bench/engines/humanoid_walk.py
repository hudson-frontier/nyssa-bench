"""Experimental H1Walk profile. Optional dependencies load on demand."""

import numpy as np

from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.base import NyssaEngine

NAME = "h1-walk-v0"


def profile():
    return TaskSpec(
        "h1_walk",
        "humanoid_bench",
        "H1",
        NAME,
        "Walk with the native position controller",
        metrics=["return", "steps"],
    )


def _make():
    import gymnasium as gym
    import humanoid_bench

    del humanoid_bench
    return gym.make(NAME, render_mode="rgb_array")


def _vector(x, shape):
    a = np.asarray(x)
    if (
        a.shape != shape
        or a.ndim != 1
        or not a.size
        or a.dtype.kind not in "iuf"
        or not np.isfinite(a).all()
    ):
        raise ValueError("invalid control or state")
    return a.copy()


class H1Walk(NyssaEngine):
    def __init__(self, factory=_make):
        self.factory = factory
        self.env = self.frame = self.task = None
        self.ready = False

    def load_task(self, task_spec):
        self.close()
        self.task = None
        if task_spec != profile():
            raise ValueError("incompatible task profile")
        self.task = task_spec

    def reset(self, seed=None):
        self.close()
        if self.task is None:
            raise RuntimeError("load task first")
        seed = 0 if seed is None else seed
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("invalid seed")
        self.t = 0
        try:
            obs, info = self._start(seed)
            self.ready = True
            return obs, info
        except Exception:
            self.close()
            raise

    def step(self, action):
        if not self.ready:
            raise RuntimeError("reset required")
        self.ready = False
        result = self._advance(action)
        self.ready = not (result[2] or result[3])
        return result

    def get_state(self):
        return {}

    def close(self):
        self.ready = False
        env, self.env = self.env, None
        self.frame = None
        if env is not None:
            self._shutdown(env)

    def _shutdown(self, env):
        env.close()

    def render(self):
        if self.env is None:
            return None
        frame = np.asarray(self.env.render())
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("expected RGB")
        return frame.copy()

    def _obs(self, raw):
        return {
            "raw": _vector(raw, self.env.observation_space.shape),
            "action_space": {
                "type": "box",
                "shape": list(self.low.shape),
                "low": self.low.tolist(),
                "high": self.high.tolist(),
            },
        }

    def _start(self, seed):
        self.env = self.factory()
        raw, info = self.env.reset(seed=seed)
        space = self.env.action_space
        self.low = _vector(space.low, space.shape)
        self.high = _vector(space.high, space.shape)
        if (self.low >= self.high).any():
            raise ValueError("invalid action bounds")
        self.total = 0.0
        return self._obs(raw), {**info, "seed": seed, "control": "pos", "env_id": NAME}

    def _advance(self, action):
        a = _vector(action, self.low.shape)
        if (a < self.low).any() or (a > self.high).any():
            raise ValueError("action outside bounds")
        native_action = a.astype(self.env.action_space.dtype)
        if not self.env.action_space.contains(native_action):
            raise ValueError("converted action outside native bounds")
        raw, reward, done, cut, info = self.env.step(native_action)
        if not all(isinstance(flag, (bool, np.bool_)) for flag in (done, cut)):
            raise TypeError("expected boolean boundaries")
        if np.ndim(reward) != 0 or not np.isfinite(reward):
            raise ValueError("invalid reward")
        self.total += float(reward)
        self.t += 1
        if not np.isfinite(self.total):
            raise ValueError("return overflow")
        ended = bool(done or cut)
        evidence = {
            **info,
            "return": self.total,
            "steps": self.t,
            "fall": bool(done),
            "horizon": bool(cut),
            "success": ended and self.total >= 700,
        }
        return self._obs(raw), float(reward), bool(done), bool(cut), evidence
