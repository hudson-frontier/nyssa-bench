"""Experimental GrootSpatial adapter for SpatialEngine observations."""

from collections import deque
from time import perf_counter_ns

import numpy as np

from nyssa_bench.policies.base import Policy


def _inputs(obs):
    prompt = obs["instruction"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("empty instruction")
    views = []
    for key in ("agentview_image", "robot0_eye_in_hand_image"):
        image = np.asarray(obs[key])
        if image.dtype != np.uint8 or image.shape != (256, 256, 3):
            raise ValueError(key)
        views.append(image.copy())
    xyz, q, fingers = [
        np.asarray(obs[key], dtype=float)
        for key in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
    ]
    if (
        xyz.shape != (3,)
        or q.shape != (4,)
        or fingers.shape != (2,)
        or not np.isfinite(np.concatenate([xyz, q, fingers])).all()
        or not np.isclose(np.linalg.norm(q), 1, atol=1e-4)
    ):
        raise ValueError("invalid Panda state")
    w = np.clip(q[-1], -1, 1)
    den = np.sqrt(1 - w * w)
    axis = np.zeros(3) if den < 1e-8 else q[:3] * 2 * np.arccos(w) / den
    return views[0], views[1], np.concatenate([xyz, axis, fingers]), prompt


class GrootSpatial(Policy):
    def _configure(self, revision, horizon):
        if (
            not isinstance(revision, str)
            or not revision.strip()
            or type(horizon) is not int
            or horizon < 1
        ):
            raise ValueError("revision and horizon required")
        self.revision, self.horizon = revision, horizon
        self.queue = deque()
        self.ready = self.closed = False
        self.trace = []

    def reset(self, task=None, seed=None):
        self.ready = False
        self.queue.clear()
        self.trace.clear()
        self.prompt = None
        if self.closed:
            raise RuntimeError("closed")
        if (
            task is None
            or task.robot != "Panda"
            or task.engine != "libero_spatial"
            or task.action.get("controller") != "OSC_POSE"
            or task.observation.get("rotation_degrees") != 180
        ):
            raise ValueError("expected Spatial Panda OSC")
        self._reset()
        self.ready = True

    def act(self, observation):
        if not self.ready:
            raise RuntimeError("reset required")
        self.ready = False
        prompt = observation["instruction"]
        if self.prompt is not None and self.prompt != prompt:
            raise ValueError("instruction changed without reset")
        self.prompt = prompt
        if not self.queue:
            started = perf_counter_ns()
            a = np.asarray(self._infer(*_inputs(observation)))
            if (
                a.ndim != 2
                or a.shape[1] != 7
                or len(a) < self.horizon
                or a.dtype.kind not in "fiu"
                or not np.isfinite(a).all()
                or np.any(a > 1)
                or np.any(a < -1)
            ):
                raise ValueError("invalid action chunk")
            self.queue.extend(a[: self.horizon].copy())
            self.trace.append(
                {
                    "start_ns": started,
                    "received_ns": perf_counter_ns(),
                    "predicted": len(a),
                    "emitted": 0,
                }
            )
        self.trace[-1]["emitted"] += 1
        self.ready = True
        return self.queue.popleft().copy()

    def metadata(self):
        return {
            "adapter_id": "groot_spatial",
            "checkpoint_id": self.revision,
            "execution_horizon": self.horizon,
        }

    def close(self):
        if not self.closed:
            self.ready = False
            self.closed = True
            self.queue.clear()
            self._close()

    def __init__(self, client, *, embodiment, revision, horizon=8):
        if embodiment != "LIBERO_PANDA":
            raise ValueError("wrong embodiment")
        self.client = client
        self.axes = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
        self.language = "annotation.human.action.task_description"
        self._configure(revision, horizon)

    def _reset(self):
        self.client.reset()
        cfg = self.client.get_modality_config()
        for name, keys in (
            ("video", ("image", "wrist_image")),
            ("state", self.axes),
            ("language", (self.language,)),
            ("action", self.axes),
        ):
            observed_keys = cfg[name].modality_keys
            if len(observed_keys) != len(keys) or set(observed_keys) != set(keys):
                raise ValueError("unexpected " + name + " keys")
            offsets = list(cfg[name].delta_indices)
            if name != "action" and offsets != [0]:
                raise ValueError("single frame required")
            if name == "action":
                self.count = len(offsets)
                if self.count < self.horizon or offsets != list(range(self.count)):
                    raise ValueError("wrong action horizon")

    def _close(self):
        self.client.close()

    def _infer(self, front, wrist, state, prompt):
        request = {
            "video.image": front[None, None],
            "video.wrist_image": wrist[None, None],
            self.language: [prompt],
        }
        for i, key in enumerate(self.axes):
            request["state." + key] = state[i : i + (2 if i == 6 else 1)].astype(
                np.float32
            )[None, None]
        reply, _ = self.client.get_action(request)
        parts = []
        for key in self.axes:
            a = np.asarray(reply["action." + key])
            if (
                a.shape != (1, self.count, 1)
                or a.dtype.kind not in "fiu"
                or not np.isfinite(a).all()
            ):
                raise ValueError("invalid " + key)
            parts.append(a[0])
        result = np.concatenate(parts, axis=1).astype(float)
        if (result[:, -1] < 0).any() or (result[:, -1] > 1).any():
            raise ValueError("gripper outside [0,1]")
        result[:, -1] = -np.sign(2 * result[:, -1] - 1)
        return result
