from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import push_cube_route
from scripts.collect_reference_planner_demos import NATIVE_CARTESIAN_ROUTES
from scripts.push_cube_route import push_target, solve_push_cube


def test_push_cube_uses_the_cartesian_route_and_respects_the_step_budget():
    assert NATIVE_CARTESIAN_ROUTES["maniskill_push_cube"] is solve_push_cube
    with pytest.raises(ValueError, match="positive horizon"):
        solve_push_cube(None, seed=1, horizon=0)


def test_controller_descends_only_after_reaching_the_approach_pose():
    cube = np.array([0.05, 0.01, 0.02])
    goal = np.array([0.25, 0.01, 0.0])
    phase, approach = push_target("approach", np.zeros(3), cube, goal)
    assert phase == "approach"
    np.testing.assert_allclose(approach, [-0.018, 0.01, 0.08])
    phase, lowered = push_target(phase, approach, cube, goal)
    assert phase == "descend"
    np.testing.assert_allclose(lowered, [-0.018, 0.01, 0.024])
    phase, push = push_target(phase, lowered, cube, goal)
    assert phase == "push"
    np.testing.assert_allclose(push, [0.006, 0.01, 0.024])


def test_push_steers_from_behind_and_limits_forward_motion_near_target():
    phase, target = push_target(
        "push", np.array([0.21, 0.02, 0.024]), np.array([0.22, 0.02, 0.02]), np.array([0.24, 0.01, 0]),
    )
    assert phase == "push"
    np.testing.assert_allclose(target, [0.225, 0.023, 0.024])


@pytest.mark.parametrize("stop", ["success", "truncated", "terminated", "horizon"])
def test_push_stops_on_first_terminal_step_or_budget(monkeypatch, stop):
    class Field:
        def __init__(self, values):
            self.values = np.array([values])

        def __getitem__(self, key):
            return SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: self.values[key]))

    obs = {"extra": {
        "tcp_pose": Field([0, 0, 0.12, 0, 1, 0, 0]),
        "obj_pose": Field([0.15, 0, 0.02, 1, 0, 0, 0]),
        "goal_pos": Field([0.3, 0, 0]),
    }}
    env = Mock()
    env.reset.return_value = obs, {}
    env.unwrapped.agent.controller.controllers = {"arm": SimpleNamespace(config=SimpleNamespace(rot_lower=-0.1))}
    env.step.return_value = obs, 0.0, stop == "terminated", stop == "truncated", {"success": stop == "success"}
    monkeypatch.setattr(push_cube_route, "controller_bounds", lambda _: (-np.ones(3) * 0.1, np.ones(3) * 0.1))
    monkeypatch.setattr(push_cube_route, "root_frame_delta", lambda a, b: np.r_[b[:3] - a[:3], 0, 0, 0])
    assert solve_push_cube(env, seed=77, horizon=3) is env.step.return_value
    env.reset.assert_called_once_with(seed=77)
    assert env.step.call_count == (3 if stop == "horizon" else 1)
    command = env.step.call_args.args[0]
    assert command.shape == (7,) and command.dtype == np.float32
    assert np.max(np.abs(command)) <= 1 and command[-1] == -1
