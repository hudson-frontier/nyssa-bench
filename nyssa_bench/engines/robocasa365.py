"""Seeded RoboCasa365 profiles with native success and diagnostic predicates."""

import numpy as np

from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.base import NyssaEngine

PICK = "PickPlaceCounterToCabinet"
TOAST = "PrepareToast"
LIMITS = {PICK: 500, TOAST: 1500}
CAMERAS = ("robot0_agentview_left", "robot0_eye_in_hand")


def kitchen_task(name, layout=1, style=1):
    if name not in LIMITS or any(type(v) is not int or v < 0 for v in (layout, style)):
        raise ValueError("invalid kitchen profile")
    return TaskSpec(
        f"rc365_{name}_{layout}_{style}",
        "robocasa",
        "PandaOmron",
        name,
        name,
        success={"max_steps": LIMITS[name], "layout": layout, "style": style},
        observation={"views": list(CAMERAS)},
        action={"controller": "PandaOmron native composite"},
    )


def _make(**kwargs):
    from robocasa.utils.env_utils import create_env

    return create_env(**kwargs)


def _labels(env, scene):
    import robocasa.utils.object_utils as ou

    if scene == PICK:
        return {
            "inside": ou.obj_inside_of(env, "obj", env.cab),
            "released": ou.gripper_obj_far(env),
        }
    return {
        "bread_on_board": ou.check_obj_in_receptacle(env, "obj", "container"),
        "board_on_counter": ou.check_obj_fixture_contact(env, "container", env.counter),
        "jam_on_counter": ou.check_obj_fixture_contact(env, "obj2", env.counter),
        "closed": env.cab.is_closed(env=env),
        "released": ou.gripper_obj_far(env),
    }


class KitchenEngine(NyssaEngine):
    def __init__(self, make=_make, labels=_labels):
        super().__init__()
        self.make, self.labels = make, labels
        self.env = None
        self.task_spec = None
        self.frame = None
        self.ready = False

    def load_task(self, task_spec):
        self.close()
        self.task_spec = None
        if task_spec != kitchen_task(
            task_spec.scene, task_spec.success["layout"], task_spec.success["style"]
        ):
            raise ValueError("profile mismatch")
        self.task_spec = task_spec
        self.max_steps = LIMITS[task_spec.scene]

    def _obs(self, raw):
        obs = {"instruction": self.prompt}
        for name in CAMERAS:
            image = np.asarray(raw[name + "_image"])
            if image.dtype != np.uint8 or image.shape != (128, 128, 3):
                raise ValueError("missing or invalid RGB")
            obs[name] = image.copy()
        self.frame = obs[CAMERAS[0]].copy()
        return {
            "raw": obs,
            "action_space": {
                "shape": [len(self.low)],
                "low": self.low.tolist(),
                "high": self.high.tolist(),
                "type": "box",
            },
        }

    def reset(self, seed=None):
        self.close()
        task = self.task_spec
        if task is None:
            raise RuntimeError("load task first")
        seed = 0 if seed is None else seed
        if type(seed) is not int or seed < 0:
            raise ValueError("invalid seed")
        layout, style = task.success["layout"], task.success["style"]
        self.env = self.make(
            env_name=task.scene,
            robots=task.robot,
            seed=seed,
            camera_names=list(CAMERAS),
            camera_widths=128,
            camera_heights=128,
            layout_and_style_ids=[(layout, style)],
            randomize_cameras=False,
            horizon=self.max_steps,
        )
        try:
            raw = self.env.reset()
            meta = self.env.get_ep_meta()
            if (self.env.layout_id, self.env.style_id) != (layout, style):
                raise ValueError("scene mismatch")
            self.prompt = meta["lang"]
            if not self.prompt.strip():
                raise ValueError("empty prompt")
            self.low, self.high = map(np.asarray, self.env.action_spec)
            if (
                not self.low.size
                or self.low.ndim != 1
                or self.low.shape != self.high.shape
                or not np.isfinite([self.low, self.high]).all()
                or (self.low > self.high).any()
            ):
                raise ValueError("invalid native bounds")
            self.t = 0
            self.timeline = []
            self.previous = {}
            obs = self._obs(raw)
            self.ready = True
            return obs, {
                "layout": layout,
                "style": style,
                "seed": seed,
                "task": task.scene,
                "controller": "native composite",
            }
        except Exception:
            self.close()
            raise

    def step(self, action):
        if not self.ready:
            raise RuntimeError("reset required")
        a = np.asarray(action)
        if (
            a.shape != self.low.shape
            or a.dtype.kind not in "fiu"
            or not np.isfinite(a).all()
            or (a < self.low).any()
            or (a > self.high).any()
        ):
            raise ValueError("invalid native action")
        self.ready = False
        raw, reward, done, info = self.env.step(a.copy())
        self.t += 1
        if not np.isfinite(reward):
            raise ValueError("invalid reward")
        success = bool(self.env._check_success())
        labels = {
            k: bool(v) for k, v in self.labels(self.env, self.task_spec.scene).items()
        }
        for key, value in labels.items():
            if self.previous.get(key) != value:
                self.timeline.append((self.t, key, value))
        self.previous = labels
        terminal = success or bool(done)
        timeout = self.t >= self.max_steps and not terminal
        obs = self._obs(raw)
        self.ready = not (terminal or timeout)
        return (
            obs,
            float(reward),
            terminal,
            timeout,
            {
                **info,
                "success": success,
                "step": self.t,
                "privileged_predicates": labels.copy(),
                "timeline": self.timeline.copy(),
                "contacts": int(self.env.sim.data.ncon),
                "label_source": "RoboCasa native _check_success and object_utils",
            },
        )

    def render(self):
        return None if self.frame is None else self.frame.copy()

    def get_state(self):
        return {}

    def close(self):
        self.ready = False
        self.frame = None
        env, self.env = self.env, None
        if env is not None:
            env.close()
