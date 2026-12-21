"""Experimental ReachTargetEngine profile. Optional dependencies load on demand."""

from contextlib import contextmanager

import numpy as np

from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.base import NyssaEngine


@contextmanager
def _seed(seed):
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        yield
    finally:
        np.random.set_state(state)


def profile():
    return TaskSpec(
        "rlbench_reach",
        "rlbench",
        "Panda",
        "ReachTarget",
        "Reach the instructed target",
        success={"max_steps": 100},
    )


def _make():
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import JointVelocity
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.environment import Environment
    from rlbench.observation_config import ObservationConfig

    cfg = ObservationConfig()
    cfg.set_all(False)
    cfg.front_camera.rgb = True
    cfg.front_camera.image_size = (128, 128)
    cfg.joint_positions = True
    cfg.gripper_open = True
    return Environment(
        MoveArmThenGripper(JointVelocity(), Discrete()),
        obs_config=cfg,
        headless=True,
        shaped_rewards=False,
    )


def _task(env):
    from rlbench.tasks import ReachTarget

    return env.get_task(ReachTarget)


class ReachTargetEngine(NyssaEngine):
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
        env.shutdown()

    def render(self):
        return None if self.frame is None else self.frame.copy()

    def _obs(self, obs):
        rgb = np.asarray(obs.front_rgb)
        joints = np.asarray(obs.joint_positions)
        if (
            rgb.shape != (128, 128, 3)
            or rgb.dtype != np.uint8
            or joints.shape != (7,)
            or not np.isfinite(joints).all()
            or not 0 <= obs.gripper_open <= 1
        ):
            raise ValueError("invalid sensor data")
        self.frame = rgb.copy()
        return {"raw": {"rgb": self.render(), "instruction": self.prompt,
                        "joints": joints.copy(), "open": float(obs.gripper_open)},
                "action_space": {"type": "box", "shape": [8], "low": [-1.0] * 7 + [0.0],
                                 "high": [1.0] * 8, "dtype": "float64"}}

    def _start(self, seed):
        with _seed(seed):
            self.env = self.factory()
            self.env.launch()
            self.native = _task(self.env)
            n = self.native.variation_count()
            if n <= 0:
                raise ValueError("no target variations")
            variation = seed % n
            self.native.set_variation(variation)
            instructions, raw = self.native.reset()
        if not instructions or not instructions[0].strip():
            raise ValueError("missing instruction")
        self.prompt = instructions[0]
        return self._obs(raw), {"seed": seed, "variation": variation}

    def _advance(self, action):
        a = np.asarray(action)
        if (
            a.shape != (8,)
            or a.dtype.kind not in "fiu"
            or not np.isfinite(a).all()
            or (a > 1).any()
            or (a < -1).any()
            or a[-1] not in (0, 1)
        ):
            raise ValueError("invalid velocity or gripper")
        raw, reward, done = self.native.step(a.astype(float))
        if (isinstance(reward, (bool, np.bool_)) or not isinstance(reward, (int, float, np.integer, np.floating))
                or reward not in (0, 1)):
            raise ValueError("expected sparse reward")
        self.t += 1
        success = bool(reward)
        terminal = success or bool(done)
        return (
            self._obs(raw),
            float(reward),
            terminal,
            self.t >= 100 and not terminal,
            {"success": success, "step": self.t},
        )
