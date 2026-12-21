"""Experimental GooglePick profile. Optional dependencies load on demand."""

import numpy as np

from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.base import NyssaEngine

NAME = "google_robot_pick_coke_can"


def profile():
    return TaskSpec(NAME, "simpler", "google_robot_static", NAME, "Pick the coke can")


def _make():
    import simpler_env

    return simpler_env.make(NAME, obs_mode="rgbd")


def _pack(action):
    if not isinstance(action, dict) or action.keys() != {"world_vector", "rot_axangle", "gripper", "terminate_episode"}:
        raise ValueError("expected exactly the four SIMPLER action fields")
    parts = []
    for name, n in (
        ("world_vector", 3),
        ("rot_axangle", 3),
        ("gripper", 1),
        ("terminate_episode", 1),
    ):
        x = np.asarray(action[name])
        if x.shape != (n,) or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
            raise ValueError(name)
        if name != "terminate_episode" and np.any(np.abs(x.astype(np.float64)) > np.finfo(np.float32).max):
            raise ValueError(f"{name} exceeds the float32 action range")
        parts.append(x)
    if not -1 <= parts[2][0] <= 1:
        raise ValueError("gripper")
    return np.concatenate(parts[:3]).astype(np.float32), bool(parts[3][0] > 0)


class GooglePick(NyssaEngine):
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
        return None if self.frame is None else self.frame.copy()

    def _obs(self, raw):
        rgb = np.asarray(raw["image"]["overhead_camera"]["rgb"])
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or not rgb.size or rgb.dtype != np.uint8:
            raise ValueError("invalid overhead RGB")
        prompt = self.env.get_language_instruction()
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("missing instruction")
        self.frame = rgb.copy()
        return {"rgb": self.render(), "instruction": prompt}

    def _start(self, seed):
        self.env = self.factory()
        raw, meta = self.env.reset(seed=seed)
        robot = self.env.unwrapped.robot_uid
        if not robot.startswith("google_robot"):
            raise ValueError("wrong robot")
        self.ever = False
        return self._obs(raw), {"seed": seed, "robot": robot, "native": meta}

    def _advance(self, action):
        vector, stop = _pack(action)
        if not np.isfinite(vector).all() or not self.env.action_space.contains(vector):
            raise ValueError("outside native action space")
        raw, reward, done, cut, info = self.env.step(vector)
        if not np.isfinite(reward):
            raise ValueError("invalid reward")
        self.t += 1
        self.ever = self.ever or bool(done)
        return (
            self._obs(raw),
            float(reward),
            stop,
            bool(cut),
            {
                **info,
                "step": self.t,
                "success": bool(done),
                "ever_success": self.ever,
                "policy_stop": stop,
                "executed": vector.tolist(),
            },
        )
