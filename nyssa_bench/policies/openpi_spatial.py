"""Experimental OpenPISpatial adapter for SpatialEngine observations."""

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


class OpenPISpatial(Policy):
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
        self.next_tick = 0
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
        tick = observation.get("tick")
        if type(tick) is not int or tick != self.next_tick:
            raise ValueError("stale or out-of-order Spatial observation")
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
        self.next_tick += 1
        self.ready = True
        return self.queue.popleft().copy()

    def metadata(self):
        return {
            "adapter_id": "openpi_spatial",
            "checkpoint_id": self.revision,
            "execution_horizon": self.horizon,
        }

    def close(self):
        if not self.closed:
            self.ready = False
            self.closed = True
            self.queue.clear()
            self._close()

    def __init__(self, client, *, config, revision, horizon=5, resize=None):
        if config not in ("pi0_libero", "pi05_libero"):
            raise ValueError("unsupported OpenPI config")
        self.client, self.config = client, config
        self.resize = resize
        self._configure(revision, horizon)

    def _reset(self):
        meta = self.client.get_server_metadata()
        if meta.get("config") != self.config or meta.get("revision") != self.revision:
            raise ValueError("server metadata mismatch")
        self.client.reset()

    def _close(self):
        close = getattr(self.client, "close", None)
        if close is not None:
            close()

    def _infer(self, front, wrist, state, prompt):
        if self.resize is None:
            from openpi_client import image_tools

            def resize(x):
                return image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(x, 224, 224)
                )
        else:
            resize = self.resize
        a, b = resize(front), resize(wrist)
        if any(x.shape != (224, 224, 3) or x.dtype != np.uint8 for x in (a, b)):
            raise ValueError("bad resized image")
        return self.client.infer(
            {
                "observation/image": a,
                "observation/wrist_image": b,
                "observation/state": state,
                "prompt": prompt,
            }
        )["actions"]
