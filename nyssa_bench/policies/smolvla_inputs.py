"""Build a single-stream batch for a task-matched SmolVLA pipeline."""

import numpy as np

from nyssa_bench.policies.base import Policy
from nyssa_bench.policies.loaders import close_model, reset_model


class SmolInputs(Policy):
    def __init__(self, policy, *, task_id, robot, cameras, state_size):
        self.policy = policy
        self.task_id, self.robot = task_id, robot
        if not all(isinstance(value, str) and value.strip() for value in (task_id, robot)):
            raise ValueError("task and robot identifiers are required")
        self.cameras = dict(cameras)
        if (
            not self.cameras
            or len(set(self.cameras.values())) != len(self.cameras)
            or not all(
                isinstance(k, str)
                and k.startswith("observation.images.")
                and k != "observation.images."
                and isinstance(v, str)
                and v.strip()
                for k, v in self.cameras.items()
            )
        ):
            raise ValueError("invalid camera mapping")
        if type(state_size) is not int or state_size <= 0:
            raise ValueError("state size")
        self.size = state_size
        self.ready = self.closed = False

    def reset(self, task=None, seed=None):
        self.ready = False
        if self.closed:
            raise RuntimeError("closed")
        if task is None or (task.task_id, task.robot) != (self.task_id, self.robot):
            raise ValueError("wrong task or embodiment")
        self.last = -1
        self.prompt = None
        reset_model(self.policy, task=task, seed=seed)
        self.ready = True

    def act(self, observation):
        if not self.ready:
            raise RuntimeError("reset required")
        self.ready = False
        tick = observation["tick"]
        prompt = observation["instruction"]
        if type(tick) is not int or tick != self.last + 1:
            raise ValueError("out-of-order observation")
        if (
            not isinstance(prompt, str)
            or not prompt.strip()
            or self.prompt not in (None, prompt)
        ):
            raise ValueError("invalid instruction")
        state = np.asarray(observation["state"])
        if (
            state.shape != (self.size,)
            or state.dtype.kind not in "iuf"
            or not np.isfinite(state).all()
        ):
            raise ValueError("invalid proprioception")
        batch = {"task": [prompt], "observation.state": state.astype(np.float32)[None]}
        if not np.isfinite(batch["observation.state"]).all():
            raise ValueError("state overflow")
        for key, view in self.cameras.items():
            frame = observation["frames"][view]
            if type(frame["tick"]) is not int or frame["tick"] != tick:
                raise ValueError("stale " + view)
            rgb = np.asarray(frame["rgb"])
            if (
                rgb.ndim != 3
                or rgb.shape[-1] != 3
                or rgb.dtype != np.uint8
                or not rgb.size
            ):
                raise ValueError("invalid " + view)
            batch[key] = (
                np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
                / 255.0
            )
        result = self.policy.act(batch)
        self.last, self.prompt = tick, prompt
        self.ready = True
        return result

    def close(self):
        if not self.closed:
            self.closed = True
            self.ready = False
            close_model(self.policy)
