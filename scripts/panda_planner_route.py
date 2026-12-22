"""Run upstream Panda motion planners without executing past the reference horizon."""

from functools import partial
from pathlib import Path
from unittest.mock import patch


class PlannerHorizonReached(Exception):
    """The planner requested a command beyond the recorded horizon."""


class PlannerStepBudget:
    def __init__(self, step, horizon):
        self.step = step
        self.horizon = horizon
        self.steps = 0
        self.last = None

    def __call__(self, action):
        if self.steps >= self.horizon:
            raise PlannerHorizonReached
        self.last = self.step(action)
        self.steps += 1
        return self.last


def bound_conversion(convert, horizon):
    def replay(target_mode, actions, source, target, **kwargs):
        budget = PlannerStepBudget(target.step, horizon)
        with patch.object(target, "step", budget):
            try:
                return convert(target_mode, actions, source, target, **kwargs)
            except PlannerHorizonReached:
                return budget.last[-1]

    return replay


def collect_panda(
    out, env_id, seeds, make_env, solve, horizon, *, save_video,
    control_mode="pd_joint_pos", source_type="motionplanning",
):
    from mani_skill.utils.wrappers.record import RecordEpisode

    env = make_env(env_id, control_mode=control_mode, render_mode="rgb_array")
    recorder = RecordEpisode(
        env,
        output_dir=out / "raw",
        trajectory_name="source",
        save_video=save_video,
        save_on_reset=False,
        record_reward=False,
        source_type=source_type,
        source_desc=solve.func.__name__ if isinstance(solve, partial) else solve.__name__,
        video_fps=20,
    )
    source = Path(recorder._h5_file.filename)
    step = recorder.step
    rows = []
    try:
        for seed in seeds:
            budget = PlannerStepBudget(step, horizon)
            recorder.step = budget
            try:
                result = solve(recorder, seed=seed, debug=False, vis=False)
                status = "planner_failed" if isinstance(result, int) and result == -1 else "completed"
            except PlannerHorizonReached:
                status = "horizon_reached"
            except Exception as exc:
                status = "planner_error"
                print(f"{env_id} seed {seed}: {type(exc).__name__}: {exc}", flush=True)
            recorder.flush_trajectory()
            if save_video:
                recorder.flush_video()
            success = budget.last is not None and bool(budget.last[-1]["success"])
            rows.append({
                "seed": seed, "steps": budget.steps, "final_success": success,
                "status": status,
            })
            print(f"{env_id} seed {seed}: {status}, success={success}, steps={budget.steps}", flush=True)
    finally:
        recorder.step = step
        recorder.close()
    return source, rows
