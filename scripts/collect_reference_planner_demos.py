"""Collect ManiSkill planner trajectories for training or development evaluation."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from functools import partial
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.maniskill_adapter import ManiSkillEngine
from nyssa_bench.engines.maniskill_seeds import MANISKILL_SEED_SPACE
from nyssa_bench.policies.identity import file_digest
from nyssa_bench.utils.reproducibility import git_info, package_versions
from scripts import contact_pose_replay, peg_training_delay, pick_clutter_route
from scripts.audit_reference_planner_demos import validate_train_seeds
from scripts.panda_planner_route import bound_conversion, collect_panda
from scripts.peg_insertion_route import solve_peg_insertion
from scripts.pick_cube_route import solve_pick_cube
from scripts.place_sphere_route import solve_place_sphere
from scripts.plug_charger_route import solve_plug_charger
from scripts.pull_cube_tool_route import solve_pull_cube_tool
from scripts.push_cube_route import solve_push_cube
from scripts.push_t_planner_route import (
    APPROACH_HEIGHT_GAINS,
    APPROACH_OFFSETS_DEG,
    MAX_PLANNING_PROPOSALS,
    PROPOSAL_GAINS,
    WEIGHTS_SHA256,
    WEIGHTS_URL,
    collect_push_t,
)
from scripts.stack_cube_route import solve_stack_cube

REFERENCE = Path("configs/reference/nyssa_reference_v0_1.json")
REGISTRY = Path("configs/policy_tracks/nyssa_policy_tracks_v0_1.json")
NATIVE_CARTESIAN_ROUTES = {
    pick_clutter_route.TASK_ID: pick_clutter_route.solve_pick_clutter,
    "maniskill_pick_cube": solve_pick_cube,
    "maniskill_push_cube": solve_push_cube,
    "maniskill_stack_cube": solve_stack_cube,
    "maniskill_place_sphere": solve_place_sphere,
    "maniskill_peg_insertion_side": solve_peg_insertion,
    "maniskill_plug_charger": solve_plug_charger,
    "maniskill_pull_cube_tool": solve_pull_cube_tool,
}
ROUTES = {
    pick_clutter_route.TASK_ID: (pick_clutter_route.ENV_ID, ()),
    "maniskill_pick_cube": ("PickCube-v1", ("tcp_pose", "obj_pose", "goal_pos")),
    "maniskill_push_cube": ("PushCube-v1", ("tcp_pose", "obj_pose", "goal_pos")),
    "maniskill_stack_cube": ("StackCube-v1", ("tcp_pose", "cubeA_pose", "cubeB_pose")),
    "maniskill_push_t": ("PushT-v1", ("tcp_pose", "obj_pose", "goal_pos")),
    "maniskill_place_sphere": ("PlaceSphere-v1", ("tcp_pose", "obj_pose", "bin_pos")),
    "maniskill_peg_insertion_side": ("PegInsertionSide-v1", ("tcp_pose", "peg_pose", "box_hole_pose")),
    "maniskill_plug_charger": ("PlugCharger-v1", ("tcp_pose", "charger_pose", "goal_pose")),
    "maniskill_pull_cube_tool": ("PullCubeTool-v1", ("tcp_pose", "cube_pose", "tool_pose")),
}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def collect(
    out: Path, task_id: str, seed_start: int, attempts: int, checkpoint: Path | None,
    *, partition: str = "train", peg_action_delay: bool = False, clutter_search: bool = False,
    teacher_action_delay: bool = False,
) -> None:
    import gymnasium as gym
    from mani_skill.trajectory import replay_trajectory
    from mani_skill.trajectory.utils.actions import conversion

    if version("mani-skill") != "3.0.1":
        raise ValueError("this recipe requires ManiSkill 3.0.1")
    if not 0 <= seed_start < seed_start + attempts <= MANISKILL_SEED_SPACE:
        raise ValueError("training seeds must form a nonempty uint32 interval")
    env_id, fields = ROUTES[task_id]
    task = TaskSpec.load(task_id)
    entry = next(row for row in json.loads(REFERENCE.read_text())["tasks"] if row["contract"]["task_id"] == task_id)
    contract = entry["contract"]
    registry = json.loads(REGISTRY.read_text())
    development_runs = {512, 513, 514, 515, 527}
    eval_runs = sorted(development_runs | {
        seed for track in registry["tracks"] for seed in track["evaluation_seeds"]
    })
    push_t = task_id == "maniskill_push_t"
    if push_t != (checkpoint is not None):
        raise ValueError("a pinned --checkpoint is required only for PushT")
    target_mode = contract["action_representation"]
    native_solver = NATIVE_CARTESIAN_ROUTES.get(task_id)
    source_mode = target_mode if push_t or native_solver else "pd_joint_pos"
    packages = package_versions()
    if push_t:
        solver = {"upstream_tag": "v3.0.1", "type": "ppo_rollout_planner", "weights_url": WEIGHTS_URL,
                  "weights_sha256": WEIGHTS_SHA256, "license": "Apache-2.0",
                  "observation_order": ["agent/qpos", "agent/qvel", "extra/tcp_pose", "extra/goal_pos", "extra/obj_pose"],
                  "proposal_gains": PROPOSAL_GAINS,
                  "proposal_approach_offsets_deg": APPROACH_OFFSETS_DEG,
                  "proposal_approach_height_and_gain": APPROACH_HEIGHT_GAINS,
                  "maximum_planning_steps": MAX_PLANNING_PROPOSALS * contract["horizon_steps"],
                  "recipe_sha256": file_digest(Path(__file__).with_name("push_t_planner_route.py"))}
    elif native_solver:
        solve = native_solver
        solver = {
            "type": "scripted_cartesian", "entry_point": solve.__name__,
            "source_sha256": file_digest(Path(solve.__code__.co_filename)),
            "controller_math_sha256": file_digest(Path(contact_pose_replay.__file__)),
        }
    else:
        from mani_skill.examples.motionplanning.panda import run

        packages["mplib"] = version("mplib")
        solve = run.MP_SOLUTIONS[env_id]
        solver = {
            "upstream_tag": "v3.0.1", "type": "motionplanning",
            "entry_point": solve.__name__,
            "source_sha256": file_digest(Path(solve.__code__.co_filename)),
        }
    plan = {
        "format": "nyssa-reference-planner-demos-v1", "task_id": task_id, "env_id": env_id,
        "partition": partition, "seeds": list(range(seed_start, seed_start + attempts)),
        "excluded_evaluation_run_seeds": eval_runs, "simulator_seed_space": MANISKILL_SEED_SPACE,
        "source_controller": source_mode, "target_controller": target_mode,
        "position_fields": fields, "position_tolerance_m": 0.005, "initial_tolerance_m": 1e-6,
        "maximum_rotation_error_rad": 0.05, "horizon_steps": contract["horizon_steps"],
        "reference_task": entry["task_spec"], "reference_sha256": file_digest(REFERENCE),
        "robot_uid": contract["robot_id"],
        "evaluation_registry_sha256": file_digest(REGISTRY), "assets": contract["assets"],
        "asset_license_status": entry["asset_provenance_status"],
        "packages": packages, "git": git_info(Path.cwd()), "solver": solver,
        "recipe_sha256": file_digest(Path(__file__)),
    }
    if peg_action_delay and task_id != "maniskill_peg_insertion_side":
        raise ValueError("--peg-action-delay requires PegInsertionSide")
    delayed = peg_action_delay or teacher_action_delay
    if delayed:
        plan[peg_training_delay.delay_key(plan)] = peg_training_delay.DELAY
        peg_training_delay.validate_delay_plan(plan, out)
        solver["delay_recipe_sha256"] = file_digest(Path(peg_training_delay.__file__))
        proposals = {}
        solve = peg_training_delay.delayed_solver(solve, proposals)
    clutter = task_id == pick_clutter_route.TASK_ID
    if clutter_search and not clutter:
        raise ValueError("grasp search is available only for PickClutterYCB")
    traces = {"source": {}, "replay": {}}
    stage = "source"
    if clutter:
        from mani_skill.envs.tasks.tabletop.pick_clutter_ycb import PickClutterYCBEnv

        from nyssa_bench.engines.maniskill_clutter import clutter_success_predicate

        scene = Path(PickClutterYCBEnv.DEFAULT_EPISODE_JSON)
        if file_digest(scene) != pick_clutter_route.SCENE_SHA256:
            raise ValueError("unexpected PickClutterYCB scene file")
        if contract["success_predicate"] != clutter_success_predicate():
            raise ValueError("unexpected PickClutterYCB scoring contract")
        plan.update(scene_sha256=pick_clutter_route.SCENE_SHA256, success_predicate=clutter_success_predicate())
        solver["privilege"] = "simulator_state"
        if clutter_search:
            solver["grasp_search"] = pick_clutter_route.planning_contract()
        solver["scoring_sha256"] = file_digest(Path(clutter_success_predicate.__code__.co_filename))
    validate_train_seeds(plan)
    out.mkdir(parents=True)
    write_json(out / "plan.json", plan)
    configurations = {}
    make = gym.make

    def make_pinned(name, **kwargs):
        requested = dict(kwargs, robot_uids=contract["robot_id"], obs_mode="state_dict", sim_backend="physx_cpu",
                         render_backend="cpu", max_episode_steps=contract["horizon_steps"])
        if push_t or task_id in {
            "maniskill_pick_cube", "maniskill_stack_cube", "maniskill_push_cube", "maniskill_place_sphere",
            "maniskill_pull_cube_tool", "maniskill_plug_charger",
        }:
            # Fresh contact state is required for proposal, execution, and replay resets.
            requested["reconfiguration_freq"] = 1
        env = make(name, **requested)
        probe = ManiSkillEngine()
        probe.env = env
        if requested["control_mode"] == target_mode:
            probe.task_spec = task
        probe._requested_configuration = requested
        try:
            probe._validate_live_configuration(requested)
            actual = probe.runtime_configuration()
            if actual["control_hz"] != 20:
                raise ValueError("planner requires 20 Hz control")
            previous = configurations.get(actual["controller"])
            if previous and any(actual[key] != previous[key] for key in actual if key != "requested"):
                raise ValueError("collection and replay resolved different controller configurations")
        except Exception:
            env.close()
            raise
        configurations[actual["controller"]] = actual
        if clutter:
            return pick_clutter_route.record_placement(env, traces[stage])
        return env

    with ExitStack() as stack, patch.object(gym, "make", make_pinned):
        if clutter_search:
            traces["search"] = {}
            stage = "search"
            planner = make_pinned(env_id, control_mode=target_mode, render_mode="rgb_array")
            stack.callback(planner.close)
            stage = "source"
            plans = {}
            solve = pick_clutter_route.select_grasp_solver(planner, traces["search"], traces["source"], plans)
        if push_t:
            source, solver_outcomes = collect_push_t(
                out, plan["seeds"], make_pinned, plan["horizon_steps"], checkpoint,
                save_video=partition == "development",
            )
        else:
            source, solver_outcomes = collect_panda(
                out, env_id, plan["seeds"], make_pinned,
                partial(solve, horizon=plan["horizon_steps"]) if native_solver else solve,
                plan["horizon_steps"],
                save_video=partition == "development",
                control_mode=source_mode,
                source_type="scripted" if native_solver else "motionplanning",
            )
        if clutter_search:
            del traces["search"]
            for outcome in solver_outcomes:
                outcome.update(plans.get(outcome["seed"], {}))
        write_json(out / "solver-outcomes.json", solver_outcomes)
        if delayed:
            write_json(out / peg_training_delay.ledger_name(plan), proposals)
        stage = "replay"
        bounded = bound_conversion(conversion.from_pd_joint_pos, plan["horizon_steps"])
        with patch.object(conversion, "from_pd_joint_pos", bounded):
            replay_trajectory.main(replay_trajectory.Args(
                traj_path=str(source), obs_mode="state_dict", sim_backend="physx_cpu",
                target_control_mode=None if clutter else target_mode, save_traj=True, allow_failure=True,
            ))
    if clutter:
        write_json(out / "clutter-scoring.json", traces)
    replay = source.with_name(f"{source.stem}.state_dict.{target_mode}.physx_cpu.h5")
    for recording in (source, replay):
        sidecar = recording.with_suffix(".json")
        document = json.loads(sidecar.read_text(encoding="utf-8"))
        document["nyssa_partition"] = partition
        if delayed:
            document["nyssa_" + peg_training_delay.delay_key(plan)] = peg_training_delay.DELAY
        write_json(sidecar, document)
    write_json(out / "configuration.json", configurations)
    write_json(out / "recordings.json", {role: path.relative_to(out).as_posix()
                                       for role, path in (("source", source), ("replay", replay))})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=ROUTES)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--attempts", type=int, default=20)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--partition", choices=("train", "development"), default="train")
    parser.add_argument("--peg-action-delay", action="store_true", help="record two-step delayed PegInsertionSide training")
    parser.add_argument("--teacher-action-delay", action="store_true",
                        help="record two-step delayed Cartesian training on supported tasks")
    parser.add_argument("--clutter-search", action="store_true", help="plan up to eight full-horizon PickClutterYCB grasps")
    args = parser.parse_args()
    collect(
        args.out, args.task, args.seed_start, args.attempts, args.checkpoint,
        partition=args.partition, peg_action_delay=args.peg_action_delay, clutter_search=args.clutter_search,
        teacher_action_delay=args.teacher_action_delay,
    )


if __name__ == "__main__":
    main()
