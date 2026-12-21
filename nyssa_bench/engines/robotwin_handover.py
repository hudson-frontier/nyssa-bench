"""Experimental Handover profile. Optional dependencies load on demand."""

import json
import os

import numpy as np

from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.base import NyssaEngine


def profile():
    return TaskSpec(
        "robotwin_handover",
        "robotwin",
        "dual_arm",
        "handover_block",
        "Pass the block to the right gripper and place it on the target",
    )


def _make(seed):
    from envs.handover_block import handover_block

    with open(os.environ["NYSSA_ROBOTWIN_CONFIG"], encoding="utf8") as f:
        cfg = json.load(f)
    cfg.update(seed=seed, task_name="handover_block", is_test=True, eval_mode=True)
    task = handover_block()
    try:
        task.setup_demo(**cfg)
    except Exception:
        task.close_env()
        raise
    return task


def _vector(x, size):
    v = np.asarray(x)
    if v.shape != (size,) or v.dtype.kind not in "fiu" or not np.isfinite(v).all():
        raise ValueError("invalid arm vector")
    return v.copy()


def _contacts(env):
    links = {}
    for side in ("left", "right"):
        for joint in getattr(env.robot, side + "_gripper"):
            key = joint[0].child_link.get_name()
            if key in links and links[key] != side:
                raise ValueError("ambiguous gripper links")
            links[key] = side
    active = set()
    for c in env.scene.get_contacts():
        a, b = [body.entity.name for body in c.bodies]
        if len(c.points) and "box" in (a, b):
            other = a if b == "box" else b
            if other in links:
                active.add(links[other])
    return active


class Handover(NyssaEngine):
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
        env.close_env()

    def render(self):
        return None if self.frame is None else self.frame.copy()

    def _read(self):
        if self.env.take_action_cnt != self.t:
            raise RuntimeError("native clock mismatch")
        data = self.env.get_obs()
        rgb = np.asarray(data["observation"]["head_camera"]["rgb"])
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
            raise ValueError("invalid head camera")
        self.frame = rgb.copy()
        joints = data["joint_action"]
        obs = {"tick": self.t, "rgb": self.render()}
        for side, n in self.widths.items():
            obs[side] = _vector([*joints[side + "_arm"], joints[side + "_gripper"]], n)
        return obs

    def _start(self, seed):
        self.env = self.factory(seed)
        self.widths = {
            side: len(getattr(self.env.robot, "get_" + side + "_arm_jointState")())
            for side in ("left", "right")
        }
        if (
            min(self.widths.values()) < 2
            or not self.env.step_lim
            or self.env.step_lim < 1
        ):
            raise ValueError("missing arm or horizon")
        self.events = []
        return self._read(), {
            "seed": seed,
            "arm_widths": self.widths.copy(),
            "limit": self.env.step_lim,
        }

    def _advance(self, action):
        if not isinstance(action, dict) or action.keys() != self.widths.keys():
            raise ValueError("handover action requires exactly the left and right arm packets")
        values = []
        for side, n in self.widths.items():
            packet = action[side]
            if not isinstance(packet, (list, tuple)) or len(packet) != 2:
                raise ValueError(f"invalid {side} arm packet")
            tick, command = packet
            if type(tick) is not int or tick != self.t:
                raise ValueError("stale or asynchronous arm")
            x = _vector(command, n)
            if not 0 <= x[-1] <= 1:
                raise ValueError("invalid gripper")
            values.extend(x)
        self.env.take_action(np.asarray(values), action_type="qpos")
        self.t += 1
        obs = self._read()
        contacts = _contacts(self.env)
        order = ({"left"}, {"left", "right"}, {"right"})
        if len(self.events) < 3 and contacts == order[len(self.events)]:
            self.events.append(self.t)
        success = bool(self.env.eval_success or self.env.check_success())
        return (
            obs,
            float(success),
            success,
            self.t >= self.env.step_lim and not success,
            {
                "success": success,
                "contacts": sorted(contacts),
                "handoff_ticks": self.events.copy(),
                "handoff_observed": len(self.events) == 3,
            },
        )
