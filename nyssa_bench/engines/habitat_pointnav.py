"""Experimental HabitatPointNav profile. Optional dependencies load on demand."""

import numpy as np

from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.base import NyssaEngine

ACTIONS = ("stop", "move_forward", "turn_left", "turn_right")


def profile():
    return TaskSpec(
        "habitat_pointnav",
        "habitat",
        "agent",
        "habitat_test",
        "Stop at the PointNav goal",
        metrics=["spl", "distance_to_goal"],
    )


def _make():
    import habitat

    cfg = habitat.get_config("benchmark/nav/pointnav/pointnav_habitat_test.yaml")
    return habitat.Env(config=cfg)


def _position(env):
    p = np.asarray(env.sim.get_agent_state().position, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("invalid simulator position")
    return p.copy()


def _distance(metrics):
    d = float(metrics["distance_to_goal"])
    if not np.isfinite(d) or d < 0:
        raise ValueError("goal unreachable")
    return d


class HabitatPointNav(NyssaEngine):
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

    def render(self):
        return None if self.frame is None else self.frame.copy()

    def _shutdown(self, env):
        env.close()

    def _obs(self, raw):
        rgb = np.asarray(raw["rgb"])
        goal = np.asarray(raw["pointgoal_with_gps_compass"])
        if (
            rgb.ndim != 3
            or not rgb.size
            or rgb.shape[-1] != 3
            or rgb.dtype != np.uint8
            or goal.shape != (2,)
            or not np.isfinite(goal).all()
        ):
            raise ValueError("invalid RGB or goal")
        self.frame = rgb.copy()
        return {"rgb": self.render(), "pointgoal_with_gps_compass": goal.copy()}

    def _start(self, seed):
        self.env = self.factory()
        self.env.seed(seed)
        episodes = sorted(self.env.episodes, key=lambda x: (x.scene_id, x.episode_id))
        if not episodes:
            raise ValueError("no navigation episodes")
        episode = episodes[seed % len(episodes)]
        self.env.current_episode = episode
        raw = self.env.reset()
        actual = self.env.current_episode
        if (actual.scene_id, actual.episode_id) != (episode.scene_id, episode.episode_id):
            raise ValueError("Habitat reset did not load the selected episode")
        obs = self._obs(raw)
        self.previous = _position(self.env)
        self.length = 0.0
        self.shortest = _distance(self.env.get_metrics())
        self.collisions = 0
        return obs, {
            "scene": episode.scene_id,
            "episode": episode.episode_id,
            "seed": seed,
            "start_m": self.previous.tolist(),
            "shortest_m": self.shortest,
        }

    def _advance(self, action):
        if not isinstance(action, str) or action not in ACTIONS:
            raise ValueError("invalid navigation command")
        raw = self.env.step(action)
        self.t += 1
        stop = action == "stop"
        pose = _position(self.env)
        self.length += float(np.linalg.norm(pose - self.previous))
        self.previous = pose
        collision = action == "move_forward" and bool(
            self.env.sim.previous_step_collided
        )
        self.collisions += int(collision)
        metrics = self.env.get_metrics()
        if metrics["success"] not in (0, 1):
            raise ValueError("invalid success")
        success = bool(metrics["success"])
        if success and not stop:
            raise ValueError("success without stop")
        spl = float(metrics["spl"])
        if not 0 <= spl <= 1 or (not success and spl != 0):
            raise ValueError("invalid SPL")
        cut = not stop and bool(self.env.episode_over)
        return (
            self._obs(raw),
            float(success),
            stop,
            cut,
            {
                "success": success,
                "spl": spl,
                "distance_to_goal": _distance(metrics),
                "path_m": self.length,
                "pose_m": pose.tolist(),
                "collisions": self.collisions,
                "collision": collision,
                "step": self.t,
            },
        )
