"""Causal observations for PlaceSphere and PlugCharger behavior cloning."""

from typing import Any

import numpy as np

SPHERE = "maniskill_place_sphere"
CHARGER = "maniskill_plug_charger"
CONTACT_LAYOUTS = {SPHERE: "sphere-history-v1", CHARGER: "charger-history-v1"}


class ContactHistory:
    """Keep motion and grasp history for one episode, using only measured state."""

    def __init__(self, task_id: str) -> None:
        if task_id not in CONTACT_LAYOUTS:
            raise ValueError("expected PlaceSphere or PlugCharger")
        self.task_id = task_id
        self._state: dict[str, Any] = {}

    def encode(self, raw: dict[str, Any]) -> np.ndarray:
        state = self._state.copy()
        layout = _sphere if self.task_id == SPHERE else _charger
        values = layout(raw, state)
        if values.size > 128 or not np.isfinite(values).all():
            raise ValueError(
                "expected finite contact features within the 128-element layout"
            )
        self._state = state
        return np.pad(values, (0, 128 - values.size))


def _sphere(raw, state):
    from scipy.spatial.transform import Rotation

    extra = raw["extra"]
    tcp = np.asarray(extra["tcp_pose"], float).reshape(7)
    obj = np.asarray(extra["obj_pose"], float).reshape(7)
    goal = np.asarray(extra["bin_pos"], float).reshape(3) + [0, 0, 0.0225]
    q, v = [np.asarray(raw["agent"][key], float).reshape(9) for key in ("qpos", "qvel")]
    held = np.asarray(extra["is_grasped"]).item()
    if (
        type(held) is not bool
        or not np.isfinite(np.concatenate((tcp, obj, goal, q, v))).all()
    ):
        raise ValueError(
            "PlaceSphere requires finite state and a boolean grasp observation"
        )
    width = q[-2:].sum()
    rel = obj[:3] - tcp[:3]
    delta = goal - obj[:3]
    gap = np.linalg.norm(delta[:2])
    offset = np.linalg.norm(rel[:2])
    movement = tcp[:3] - state.get("tcp", tcp[:3])
    sphere_motion = obj[:3] - state.get("obj", obj[:3])
    centered = offset < 0.009 and abs(rel[2] + 0.006) < 0.010
    settled = bool(centered and state.get("centered", False))
    high = max(float(obj[2]), state.get("height", 0.0))
    near = bool(gap < 0.015)
    above = bool(near and high > 0.04)
    stable = np.linalg.norm(movement) < 0.006
    ready = bool(above and stable and np.linalg.norm(delta) < 0.008)
    was_held = bool(held or state.get("held", False))
    wrist = Rotation.from_quat(tcp[[4, 5, 6, 3]])
    error = (Rotation.from_euler("x", np.pi) * wrist.inv()).as_rotvec()
    approach = rel + [0, 0, 0.052]
    grip = rel + [0, 0, 0.006]
    f = np.concatenate(
        (
            q[:7] * 0.30,
            q[7:] * 22,
            v[:7] * 0.12,
            v[7:],
            rel * 20,
            np.clip(rel * 80, -2, 2),
            approach * 20,
            np.clip(approach * 80, -2, 2),
            grip * 30,
            np.clip(grip * 100, -2, 2),
            error * 5,
            delta * 9,
            np.clip(delta * 50, -2, 2),
            np.clip(delta * 140, -2, 2),
            np.clip(movement * 50, -2, 2),
            np.clip(sphere_motion * 50, -2, 2),
            tcp[:3] * 4,
            obj[:3] * 4,
            goal * 4,
            [
                offset * 20,
                gap * 10,
                width * 22,
                high * 15,
                np.linalg.norm(delta) * 10,
                (tcp[2] - 0.106) * 19,
                np.linalg.norm(movement) * 40,
                (obj[2] - 0.02) * 30,
                float(held) * 1.5,
                float(was_held),
                float(centered),
                float(settled) * 1.5,
                float(above),
                float(stable),
                float(ready) * 2,
                float(near),
                float(high > 0.055),
                float(offset < 0.009),
                float(width < 0.058),
                float(np.linalg.norm(delta) < 0.008),
                float(gap < 0.005),
            ],
            np.clip(delta * 80, -2, 2) * float(held),
            np.clip(_relative_height(tcp, obj) * 70, -2, 2),
        )
    ).astype(np.float32)
    state.update(
        tcp=tcp[:3].copy(),
        obj=obj[:3].copy(),
        height=high,
        centered=centered,
        held=was_held,
    )
    return f


def _relative_height(tcp, obj):
    return np.array([0.106 - tcp[2], obj[2] + 0.006 - tcp[2], obj[2] + 0.052 - tcp[2]])


def _charger(raw, state):
    from scipy.spatial.transform import Rotation

    extra = raw["extra"]
    tcp, charger, goal = [
        np.asarray(extra[k], float).reshape(7)
        for k in ("tcp_pose", "charger_pose", "goal_pose")
    ]
    q, v = [np.asarray(raw["agent"][key], float).reshape(9) for key in ("qpos", "qvel")]
    if not np.isfinite(np.concatenate((tcp, charger, goal, q, v))).all():
        raise ValueError("PlugCharger requires finite poses and joints")
    wrist, axes, destination = [
        Rotation.from_quat(p[[4, 5, 6, 3]]) for p in (tcp, charger, goal)
    ]
    if "initial" not in state:
        pick = charger[:3] + axes.apply([-0.02, 0, 0])
        orient = (
            axes
            * Rotation.from_euler("x", np.pi)
            * Rotation.from_euler("y", 15, degrees=True)
        )
        state["initial"] = (pick, orient)
    pick, orient = state["initial"]
    grasp = pick - tcp[:3]
    hover = grasp + orient.apply([0, 0, -0.05])
    motion = tcp[:3] - state.get("tcp", tcp[:3])
    carried = charger[:3] - state.get("charger", charger[:3])
    high = max(float(charger[2]), state.get("height", 0.0))
    state.update(height=high, charger=charger[:3].copy(), tcp=tcp[:3].copy())
    grip_error = (orient * wrist.inv()).as_rotvec()
    held_center = charger[:3] + axes.apply([-0.02, 0, 0]) - tcp[:3]
    width = q[7:].sum()
    aligned = (destination * axes.inv()).as_rotvec()
    local = destination.inv().apply(charger[:3] - goal[:3])
    relative = goal[:3] - charger[:3]
    gap = relative + destination.apply([-0.05, 0, 0])
    grasped = bool(
        width < 0.045 and width > 0.016 and np.linalg.norm(held_center) < 0.024
    )
    lifted = bool(high > 0.047)
    at_face = bool(
        lifted and abs(local[0] + 0.05) < 0.010 and np.linalg.norm(local[1:]) < 0.009
    )
    face = bool(state.get("face", False) or at_face)
    state["face"] = face
    engaged = bool(np.linalg.norm(grasp) < 0.006 and np.linalg.norm(grip_error) < 0.12)
    state["streak"] = state.get("streak", 0) + 1 if engaged else 0
    lateral = np.linalg.norm(local[1:])
    theta = np.linalg.norm(aligned)
    f = np.concatenate(
        (
            q[:7] * 0.3,
            q[7:] * 22,
            v[:7] * 0.1,
            v[7:],
            np.clip(grasp * 22, -2, 2),
            np.clip(grasp * 110, -2, 2),
            np.clip(hover * 20, -2, 2),
            np.clip(hover * 110, -2, 2),
            grip_error * 1.5,
            np.clip(grip_error * 14, -2, 2),
            held_center * 15,
            relative * 8,
            gap * 9,
            np.clip(gap * 80, -2, 2),
            np.clip(local * 40, -2, 2),
            np.clip(local[1:] * 240, -2, 2),
            np.clip(local[1:] * 600, -2, 2),
            aligned * 2,
            np.clip(aligned * 15, -2, 2),
            np.clip(motion * 36, -1.5, 1.5),
            np.clip(carried * 36, -1.5, 1.5),
            np.clip(tcp[:3] * 4, -2, 2),
            charger[:3] * 5,
            goal[:3] * 6,
            [
                float(engaged) * 2,
                min(state["streak"] / 8, 1.0),
                float(width < 0.06),
                float(grasped),
                float(lifted) * 2,
                float(at_face),
                float(face),
                float(engaged and width < 0.05),
                float(engaged and width < 0.04),
                high * 10,
                (width - 0.03) * 25,
                np.clip((charger[2] - 0.012) * 20, -2, 2),
                np.clip((tcp[2] - 0.082) * 20, -2, 2),
                min(2, np.linalg.norm(grasp) * 60),
                min(2, np.linalg.norm(hover) * 60),
                min(2, lateral * 150),
                min(theta * 14, 2),
                np.clip((local[0] + 0.05) * 90, -2, 2),
                float(theta < 0.035),
                float(lateral < 0.003),
            ],
            axes.as_matrix()[:, :2].T.ravel(),
            destination.as_matrix()[:, :2].T.ravel(),
            np.clip((wrist.inv().apply(held_center)) * 80, -2, 2),
            np.clip(destination.inv().apply(carried) * 125, -2, 2),
        )
    ).astype(np.float32)
    return f
