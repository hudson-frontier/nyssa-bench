"""Experimental LIBERO Spatial engine with explicit initial state selection."""

import hashlib

import numpy as np

from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.base import NyssaEngine

BOWL = (
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate"
)
TASKS = (BOWL, "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate")
WAIT = [0.0] * 6 + [-1.0]


def spatial_task(name=BOWL, state=0, *, variant=None):
    if name not in TASKS or type(state) is not int or state < 0:
        raise ValueError("invalid Spatial task or state")
    if variant is not None and (
        not isinstance(variant, str) or not variant.startswith(name + "_") or state != 0
    ):
        raise ValueError("invalid Plus case")
    case = variant or name
    return TaskSpec(
        f"spatial_{case}_{state}",
        "libero_spatial",
        "Panda",
        case,
        name.replace("_", " "),
        success={
            "max_steps": 220,
            "initial_state": state,
            "cohort": "plus" if variant else "native",
        },
        action={"shape": [7], "controller": "OSC_POSE"},
        observation={"rotation_degrees": 180},
    )


def open_native(name, index):
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    ids = [i for i in range(suite.n_tasks) if suite.get_task(i).name == name]
    if len(ids) != 1:
        raise ValueError("expected one upstream task, check the LIBERO installation")
    i = ids[0]
    values = suite.get_task_init_states(i)
    if index >= len(values):
        raise ValueError("initial state out of range")
    state = np.asarray(values[index]).copy()
    prompt = suite.get_task(i).language
    return (
        OffScreenRenderEnv(
            bddl_file_name=str(suite.get_task_bddl_file_path(i)),
            camera_heights=256,
            camera_widths=256,
        ),
        state,
        prompt,
    )


class SpatialEngine(NyssaEngine):
    def __init__(self, opener=open_native):
        self.opener = opener
        self.env = self.frame = None
        self.ready = False

    def load_task(self, task_spec):
        self.close()
        index = task_spec.success["initial_state"]
        if task_spec.engine != "libero_spatial" or type(index) is not int or index < 0:
            raise ValueError("invalid task")
        self.env, self.state, self.prompt = self.opener(task_spec.scene, index)
        self.task = task_spec

    def _observe(self, raw):
        result = {"instruction": self.prompt, "tick": self.t}
        for name in ("agentview_image", "robot0_eye_in_hand_image"):
            image = np.asarray(raw[name])
            if image.shape != (256, 256, 3) or image.dtype != np.uint8:
                raise ValueError(name)
            result[name] = image[::-1, ::-1].copy()
        for key, n in (
            ("robot0_eef_pos", 3),
            ("robot0_eef_quat", 4),
            ("robot0_gripper_qpos", 2),
        ):
            x = np.asarray(raw[key])
            if x.shape != (n,) or not np.isfinite(x).all():
                raise ValueError(key)
            result[key] = x.copy()
        self.frame = result["agentview_image"].copy()
        return result

    def reset(self, seed=None):
        self.ready = False
        self.frame = None
        if self.env is None:
            raise RuntimeError("load a task first")
        seed = 0 if seed is None else seed
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed")
        if (
            not self.prompt.strip()
            or self.state.ndim != 1
            or not self.state.size
            or not np.isfinite(self.state).all()
        ):
            raise ValueError("invalid initial data")
        self.env.seed(seed)
        self.env.reset()
        self.env.set_init_state(self.state.copy())
        for _ in range(10):
            raw, _, done, _info = self.env.step(WAIT.copy())
            if done:
                raise RuntimeError("terminal during settling")
        self.t = 0
        obs = self._observe(raw)
        self.ready = True
        return obs, {
            "seed": seed,
            "case": self.task.scene,
            "cohort": self.task.success["cohort"],
            "state_sha256": hashlib.sha256(
                self.state.astype("<f8").tobytes()
            ).hexdigest(),
            "prompt_sha256": hashlib.sha256(self.prompt.encode()).hexdigest(),
            "settle_steps": 10,
        }

    def step(self, action):
        if not self.ready:
            raise RuntimeError("reset required")
        a = np.asarray(action)
        if (
            a.shape != (7,)
            or a.dtype.kind not in "fiu"
            or not np.isfinite(a).all()
            or (a > 1).any()
            or (a < -1).any()
        ):
            raise ValueError("invalid OSC action")
        self.ready = False
        raw, reward, done, info = self.env.step(a.copy())
        self.t += 1
        success = bool(self.env.check_success())
        terminal = bool(done) or success
        timeout = self.t >= 220 and not terminal
        obs = self._observe(raw)
        if not np.isfinite(reward):
            raise ValueError("reward")
        self.ready = not (terminal or timeout)
        return (
            obs,
            float(reward),
            terminal,
            timeout,
            {**info, "success": success, "step": self.t, "action": a.tolist()},
        )

    def render(self):
        return None if self.frame is None else self.frame.copy()

    def get_state(self):
        return {}

    def close(self):
        env, self.env = self.env, None
        self.ready = False
        self.frame = None
        if env is not None:
            env.close()


def compare_replay(native, wrapped, *, atol=0.0):
    """Reset observation then (action, observation, terminal, truncated, success)."""
    if (
        not np.isfinite(atol)
        or atol < 0
        or len(native) != len(wrapped)
        or len(native) < 2
    ):
        raise ValueError("invalid tolerance or length")
    for step, (x, y) in enumerate(zip(native, wrapped)):
        if step:
            if len(x) != 5 or len(y) != 5 or tuple(x[2:]) != tuple(y[2:]):
                raise ValueError(f"outcome mismatch at {step}")
            if step < len(native) - 1 and (x[2] or x[3]):
                raise ValueError("transition after terminal step")
            if (
                np.shape(x[0]) != np.shape(y[0])
                or not np.isfinite(x[0]).all()
                or not np.isfinite(y[0]).all()
            ):
                raise ValueError("invalid replay action")
            np.testing.assert_array_equal(x[0], y[0])
            x, y = x[1], y[1]
        if not x or x.keys() != y.keys():
            raise ValueError("observation keys")
        for key, v in x.items():
            if isinstance(v, str):
                if v != y[key]:
                    raise ValueError("prompt")
            else:
                if (
                    np.shape(v) != np.shape(y[key])
                    or not np.isfinite(v).all()
                    or not np.isfinite(y[key]).all()
                ):
                    raise ValueError(key)
                np.testing.assert_allclose(
                    v, y[key], atol=atol, rtol=0, err_msg=f"{key} at {step}"
                )
