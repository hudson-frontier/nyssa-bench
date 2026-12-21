"""Experimental ThorPointNav profile. Optional dependencies load on demand."""

import itertools

import numpy as np

from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.base import NyssaEngine

SCENE = "FloorPlan1"


def profile():
    return TaskSpec(
        "thor_pointnav",
        "ai2thor",
        "default",
        SCENE,
        "Stop within 10 cm of the selected grid point",
        success={"max_steps": 200},
    )


def _make():
    from ai2thor.controller import Controller

    return Controller(scene=SCENE, gridSize=0.25, rotateStepDegrees=90, snapToGrid=True)


def _path(env, start, target):
    event = env.step(
        action="GetShortestPathToPoint",
        position=start,
        target=target,
        allowedError=0.1,
    )
    if not event.metadata["lastActionSuccess"]:
        raise ValueError("shortest path unavailable: " + event.metadata.get("errorMessage", ""))
    return event.metadata["actionReturn"]["corners"]


def _xyz(p):
    v = np.array([p[k] for k in "xyz"], dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("invalid position")
    return v


def _distance(a, b):
    return float(np.linalg.norm(a - b))


def _endpoint_aligned(corner, position):
    # Unity returns floor-level NavMesh corners and elevated agent coordinates.
    # Match their planar positions while rejecting paths on a different floor.
    return _distance(corner[[0, 2]], position[[0, 2]]) <= 0.1 and abs(
        corner[1] - position[1]
    ) <= 1.0


def _observe(event):
    frame = np.asarray(event.frame)
    if (
        frame.ndim != 3
        or frame.shape[2] != 3
        or frame.dtype != np.uint8
        or not frame.size
    ):
        raise ValueError("invalid RGB")
    agent = event.metadata["agent"]
    yaw = float(agent["rotation"]["y"])
    if not np.isfinite(yaw):
        raise ValueError("invalid yaw")
    return frame.copy(), _xyz(agent["position"]), yaw


class ThorPointNav(NyssaEngine):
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
        env.stop()

    def render(self):
        return None if self.frame is None else self.frame.copy()

    def _obs(self):
        dx, _, dz = self.target - self.position
        theta = np.deg2rad(self.yaw)
        return {
            "rgb": self.render(),
            "goal_right_forward_m": np.array(
                [
                    dx * np.cos(theta) - dz * np.sin(theta),
                    dx * np.sin(theta) + dz * np.cos(theta),
                ]
            ),
        }

    def _start(self, seed):
        self.env = self.factory()
        event = self.env.step(action="GetReachablePositions")
        if not event.metadata["lastActionSuccess"]:
            raise RuntimeError("reachable positions unavailable")
        self.frame, self.position, self.yaw = _observe(event)
        start = event.metadata["agent"]["position"]
        locations = sorted(event.metadata["actionReturn"], key=lambda p: tuple(_xyz(p)))
        if not locations:
            raise ValueError("no reachable points")
        target = locations[seed % len(locations)]
        self.target = _xyz(target)
        self.length = 0.0
        self.blocked = 0
        self.shortest = 0.0
        if _distance(self.position, self.target) > 0.1:
            points = [_xyz(p) for p in _path(self.env, start, target)]
            if (
                len(points) < 2
                or not _endpoint_aligned(points[0], self.position)
                or not _endpoint_aligned(points[-1], self.target)
            ):
                raise ValueError("invalid shortest path")
            self.shortest = sum(_distance(a, b) for a, b in itertools.pairwise(points))
            if self.shortest <= 0:
                raise ValueError("empty route")
        return self._obs(), {
            "seed": seed,
            "scene": SCENE,
            "start_m": self.position.tolist(),
            "goal_m": self.target.tolist(),
            "shortest_m": self.shortest,
        }

    def _advance(self, action):
        if not isinstance(action, str) or action not in (
            "MoveAhead",
            "RotateLeft",
            "RotateRight",
            "Stop",
        ):
            raise ValueError("invalid action")
        self.t += 1
        stop = action == "Stop"
        blocked = False
        reason = ""
        if not stop:
            event = self.env.step(action=action)
            ok = event.metadata["lastActionSuccess"]
            if not ok:
                reason = event.metadata.get("errorMessage", "")
                if action != "MoveAhead" or not any(
                    s in reason.lower()
                    for s in ("colli", "blocked", "obstacle", "out of bounds")
                ):
                    raise RuntimeError(reason or "failed command")
                self.blocked += 1
                blocked = True
            frame, position, yaw = _observe(event)
            self.length += _distance(position, self.position)
            self.frame, self.position, self.yaw = frame, position, yaw
        distance = _distance(self.position, self.target)
        success = stop and distance <= 0.1
        denom = max(self.length, self.shortest)
        spl = float(success) * (self.shortest / denom if denom else 1.0)
        return (
            self._obs(),
            float(success),
            stop,
            self.t >= 200 and not stop,
            {
                "success": success,
                "path_m": self.length,
                "distance_m": distance,
                "pose_m": self.position.tolist(),
                "yaw": self.yaw,
                "spl": spl,
                "blocked": blocked,
                "blocked_count": self.blocked,
                "error": reason,
            },
        )
