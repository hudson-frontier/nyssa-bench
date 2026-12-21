"""Experimental OpenVLASpatial adapter for SpatialEngine observations."""

from collections import deque
from pathlib import Path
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


class OpenVLASpatial(Policy):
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
            "adapter_id": "openvla_spatial",
            "normalization": self.key,
            "oft": self.oft,
            "checkpoint_id": self.revision,
            "execution_horizon": self.horizon,
        }

    def close(self):
        if not self.closed:
            self.ready = False
            self.closed = True
            self.queue.clear()
            self._close()

    @classmethod
    def native(cls, checkpoint, revision, *, oft=False, horizon=1):
        checkpoint = Path(checkpoint).resolve()
        if not checkpoint.is_dir():
            raise ValueError("OpenVLA requires a local checkpoint directory")
        from experiments.robot.libero import run_libero_eval as api

        cfg = api.GenerateConfig(
            pretrained_checkpoint=str(checkpoint), task_suite_name="libero_spatial"
        )
        if oft:
            model, head, proprio, noisy, processor = api.initialize_model(cfg)
            extra = {
                "action_head": head,
                "proprio_projector": proprio,
                "noisy_action_projector": noisy,
                "use_film": cfg.use_film,
            }
            resize = api.resize_image_for_policy
        else:
            from experiments.robot.libero.libero_utils import resize_image

            model = api.get_model(cfg)
            processor = api.get_processor(cfg)
            extra = {}
            resize = resize_image
        keys = [
            key
            for key in ("libero_spatial", "libero_spatial_no_noops")
            if key in model.norm_stats
        ]
        if not keys:
            raise ValueError("missing Spatial normalization")
        cfg.unnorm_key = keys[0]

        def predict(obs, prompt):
            return api.get_action(cfg, model, obs, prompt, processor=processor, **extra)

        return cls(
            predict, resize, revision=revision, key=keys[0], oft=oft, horizon=horizon
        )

    def __init__(self, predict, resize, *, revision, key, oft=False, horizon=1):
        if key not in ("libero_spatial", "libero_spatial_no_noops") or (
            not oft and horizon != 1
        ):
            raise ValueError("incompatible normalization or horizon")
        self.predict, self.resize, self.oft, self.key = predict, resize, oft, key
        self._configure(revision, horizon)

    def _reset(self):
        pass

    def _close(self):
        self.predict = None

    def _infer(self, front, wrist, state, prompt):
        obs = {"full_image": self.resize(front, (224, 224)), "state": state}
        if self.oft:
            obs["wrist_image"] = self.resize(wrist, (224, 224))
        for key in ("full_image", "wrist_image") if self.oft else ("full_image",):
            image = np.asarray(obs[key])
            if image.shape != (224, 224, 3) or image.dtype != np.uint8:
                raise ValueError(f"invalid resized {key}")
            obs[key] = image
        a = np.asarray(self.predict(obs, prompt))
        if not self.oft:
            if a.shape != (7,):
                raise ValueError("expected one OpenVLA action")
            a = a[None, :]
        if (
            a.ndim != 2
            or a.shape[1] != 7
            or a.dtype.kind not in "iuf"
            or np.any(a[:, -1] < 0)
            or np.any(a[:, -1] > 1)
        ):
            raise ValueError("invalid unnormalized actions")
        result = a.astype(float)
        result[:, -1] = -np.sign(2 * result[:, -1] - 1)
        return result
