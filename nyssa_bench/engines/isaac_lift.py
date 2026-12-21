"""Single-environment Isaac Lab adapter. Launch the simulator before loading."""

import numpy as np

from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.base import NyssaEngine

ENV = "Isaac-Lift-Cube-Franka-v0"
ACTION_DIMENSION = 8


def lift_task():
    return TaskSpec(
        "isaac_franka_lift",
        "isaac_lift",
        "Franka",
        ENV,
        "Raise cube center by 10 cm",
        success={"max_steps": 250, "rise_m": 0.10},
        action={"shape": [8], "controller": "joint offset plus binary gripper"},
    )


def _pose(env):
    return env.scene["object"].data.root_pos_w - env.scene.env_origins


def _record(env):
    # Termination terms run before Isaac Lab resets completed vector slots.
    env.nyssa_terminal_pose = _pose(env).clone()
    return env.nyssa_terminal_pose[:, 2] < float("-inf")


def _make(device, render):
    import gymnasium as gym
    import isaaclab_tasks
    import torch
    from isaaclab.managers import TerminationTermCfg
    from isaaclab_tasks.utils import parse_env_cfg

    del isaaclab_tasks
    cfg = parse_env_cfg(ENV, device=device, num_envs=1)
    cfg.terminations.nyssa_record = TerminationTermCfg(func=_record)
    env = gym.make(ENV, cfg=cfg, render_mode="rgb_array" if render else None)
    return env, lambda a: torch.as_tensor(
        a, device=env.unwrapped.device, dtype=torch.float32
    )


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    result = np.asarray(value)
    if result.ndim < 1 or result.shape[0] != 1 or not np.isfinite(result).all():
        raise ValueError("expected one finite environment")
    return result[0].copy()


def _xyz(value):
    x = _array(value)
    if x.shape != (3,):
        raise ValueError("invalid cube pose")
    return x


def _flag(value):
    x = _array(value)
    if not isinstance(x, np.bool_):
        raise TypeError("expected one boolean")
    return bool(x)


def _observation(raw):
    return {"raw": _array(raw["policy"]), "action_space": {
        "type": "box", "shape": [ACTION_DIMENSION], "low": [-1.0] * ACTION_DIMENSION,
        "high": [1.0] * ACTION_DIMENSION, "dtype": "float32",
    }}


class IsaacLift(NyssaEngine):
    def __init__(self, device="cuda:0", render=False, make=_make):
        self.device, self.images, self.make = device, render, make
        self.env = None
        self.ready = self.autoreset = False

    def load_task(self, task_spec):
        self.close()
        if task_spec != lift_task():
            raise ValueError("wrong lift profile")
        self.env, self.tensor = self.make(self.device, self.images)
        try:
            core = self.env.unwrapped
            if (
                core.num_envs != 1
                or core.action_manager.total_action_dim != 8
                or not np.isclose(core.step_dt, 0.02)
                or core.max_episode_length != 250
            ):
                raise ValueError("incompatible Isaac configuration")
        except Exception:
            self.close()
            raise

    def reset(self, seed=None):
        self.ready = False
        if self.env is None:
            raise RuntimeError("load task first")
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
            raise ValueError("invalid seed")
        raw, _ = self.env.reset(seed=seed)
        core = self.env.unwrapped
        self.start = _xyz(_pose(core))
        self.t = 0
        self.autoreset = False
        obs = _observation(raw)
        self.ready = True
        return obs, {
            "seed": seed,
            "physics_device": str(core.device),
            "physics_dt": float(core.physics_dt),
            "control_hz": 1 / core.step_dt,
            "start_m": self.start.tolist(),
            "render_requested": self.images,
        }

    def step(self, action):
        if not self.ready:
            raise RuntimeError("reset required")
        a = np.asarray(action)
        if (
            a.shape != (8,)
            or a.dtype.kind not in "fiu"
            or not np.isfinite(a).all()
            or (a > 1).any()
            or (a < -1).any()
        ):
            raise ValueError("invalid normalized action")
        self.ready = False
        core = self.env.unwrapped
        core.nyssa_terminal_pose = None
        raw, reward, done, cut, _ = self.env.step(self.tensor(a[None, :].copy()))
        self.t += 1
        terminated, truncated = _flag(done), _flag(cut)
        self.autoreset = terminated or truncated
        if core.nyssa_terminal_pose is None:
            raise RuntimeError("missing pre-reset evidence")
        pose = _xyz(core.nyssa_terminal_pose)
        rise = float(pose[2] - self.start[2])
        success = not terminated and rise >= 0.10
        obs = {} if self.autoreset else _observation(raw)
        value = _array(reward)
        if np.ndim(value) != 0:
            raise ValueError("expected scalar reward")
        terminal = terminated or success
        timeout = (truncated or self.t >= 250) and not terminal
        self.ready = not (terminal or timeout)
        return (
            obs,
            float(value),
            terminal,
            timeout,
            {
                "success": success,
                "rise_m": rise,
                "cube_m": pose.tolist(),
                "autoreset": self.autoreset,
                "step": self.t,
                "native_truncated": truncated,
            },
        )

    def get_state(self):
        return {}

    def render(self):
        if self.env is None or not self.images or self.autoreset:
            return None
        return self.env.render()

    def close(self):
        self.ready = False
        env, self.env = self.env, None
        if env is not None:
            env.close()
