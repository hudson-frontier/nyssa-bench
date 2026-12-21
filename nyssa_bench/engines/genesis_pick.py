"""Fixed-start Genesis scene for the existing GenesisEngine factory hook."""

from types import SimpleNamespace

import numpy as np

from nyssa_bench.core.task import TaskSpec

HOME = np.array([0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741, 0.04, 0.04])
JOINTS = tuple(f"joint{i}" for i in range(1, 8)) + ("finger_joint1", "finger_joint2")
START = (0.5, 0.0, 0.025)


def pick_task(friction=1.0):
    if type(friction) not in (int, float) or not 0.01 <= friction <= 5:
        raise ValueError("Genesis friction must be between 0.01 and 5")
    return TaskSpec(
        "genesis_pick_cube",
        "genesis",
        "Franka",
        "plane_cube",
        "Raise cube center by 10 cm",
        success={
            "max_steps": 250,
            "rise_m": 0.10,
            "engine_factory": {"genesis": __name__ + ":make_scene"},
        },
        randomization={"friction": float(friction)},
        action={"shape": [8], "controller": "joint offset plus binary gripper"},
    )


def make_scene(task):
    import genesis as gs

    if gs.backend is None:
        raise RuntimeError("initialize Genesis once with gs.init before loading")
    if task != pick_task(task.randomization["friction"]):
        raise ValueError("wrong profile")
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=0.01), show_viewer=False)
    try:
        plane = scene.add_entity(gs.morphs.Plane())
        robot = scene.add_entity(
            gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml")
        )
        cube = scene.add_entity(gs.morphs.Box(pos=START, size=(0.05, 0.05, 0.05)))
        camera = scene.add_camera(
            res=(256, 256),
            pos=(1.2, -0.8, 0.8),
            lookat=(0.5, 0, 0.15),
            fov=45,
            GUI=False,
        )
        scene.build()
        # Genesis combines contacts using the larger surface coefficient.
        plane.set_friction(task.randomization["friction"])
        return PickCube(
            scene, robot, cube, camera, task.randomization["friction"], str(gs.device)
        )
    except Exception:
        scene.visualizer.destroy()
        raise


def _vector(value, size):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    v = np.asarray(value)
    if v.shape != (size,) or v.dtype.kind not in "iuf" or not np.isfinite(v).all():
        raise ValueError("invalid vector")
    return v.copy()


class PickCube:
    def __init__(self, scene, robot, cube, camera, friction, device):
        self.scene, self.robot, self.cube, self.camera = scene, robot, cube, camera
        self.action_space = SimpleNamespace(shape=(8,), low=np.full(8, -1.0), high=np.ones(8), dtype=np.dtype("float32"))
        self.device, self.friction = device, friction
        self.ids = [robot.get_joint(name).dofs_idx_local[0] for name in JOINTS]
        if len(set(self.ids)) != 9:
            raise ValueError("ambiguous joint map")
        self.ready = self.closed = False

    def _obs(self):
        return {
            "joints": _vector(self.robot.get_dofs_position(self.ids), 9),
            "cube_m": _vector(self.cube.get_pos(), 3),
        }

    def reset(self, seed=None):
        self.ready = False
        if self.closed:
            raise RuntimeError("closed")
        if seed is not None and (type(seed) is not int or seed < 0):
            raise ValueError("seed")
        self.scene.reset()
        self.robot.set_dofs_position(HOME.copy(), self.ids)
        self.robot.set_dofs_kp(
            np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100]), self.ids
        )
        self.robot.set_dofs_kv(
            np.array([450, 450, 350, 350, 200, 200, 200, 10, 10]), self.ids
        )
        self.cube.set_friction(self.friction)
        self.cube.set_pos(np.array(START))
        obs = self._obs()
        self.start = obs["cube_m"].copy()
        if not np.allclose(self.start, START, atol=1e-5, rtol=0):
            raise ValueError("cube reset mismatch")
        self.t = 0
        self.ready = True
        return obs, {
            "seed": seed,
            "reset": "fixed",
            "start_m": self.start.tolist(),
            "physics_device": self.device,
            "control_hz": 50,
            "physics_dt": 0.01,
            "cube_friction": self.friction,
            "cube_side_m": 0.05,
        }

    def step(self, action):
        if not self.ready:
            raise RuntimeError("reset required")
        a = _vector(action, 8)
        if (a < -1).any() or (a > 1).any():
            raise ValueError("action outside normalized envelope")
        self.ready = False
        target = HOME.copy()
        target[:7] += 0.5 * a[:7]
        target[7:] = 0 if a[-1] < 0 else 0.04
        self.robot.control_dofs_position(target, self.ids)
        self.scene.step()
        self.scene.step()
        self.t += 1
        obs = self._obs()
        rise = float(obs["cube_m"][2] - self.start[2])
        success = rise >= 0.1
        timeout = self.t >= 250 and not success
        self.ready = not (success or timeout)
        return (
            obs,
            float(success),
            success,
            timeout,
            {
                "rise_m": rise,
                "step": self.t,
                "success": success,
                "completion_time": self.t * 0.02,
            },
        )

    def render(self):
        if self.closed:
            raise RuntimeError("closed")
        frame = np.asarray(self.camera.render(rgb=True)[0])
        if frame.shape != (256, 256, 3) or frame.dtype != np.uint8:
            raise ValueError("invalid RGB frame")
        return frame.copy()

    def close(self):
        if not self.closed:
            self.closed = True
            self.ready = False
            self.scene.visualizer.destroy()
