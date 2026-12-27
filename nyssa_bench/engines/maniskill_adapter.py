from __future__ import annotations

import copy
import inspect
import os
from typing import Any

import numpy as np

from nyssa_bench.core.task import TaskSpec
from nyssa_bench.engines.base import NyssaEngine
from nyssa_bench.engines.maniskill_clutter import (
    CLUTTER_PREDICATE,
    clutter_reset_state_sha256,
    evaluate_clutter_placement,
)
from nyssa_bench.engines.maniskill_peg import PEG_TASK, peg_radius, verify_peg_step
from nyssa_bench.engines.maniskill_seeds import (
    MANISKILL_SEED_MAPPING,
    MANISKILL_SEED_SPACE,
    maniskill_simulator_seed,
)
from nyssa_bench.engines.spaces import action_space_spec, wrap_observation


class ManiSkillEngine(NyssaEngine):
    """Adapter boundary for ManiSkill environments."""

    def __init__(self) -> None:
        self.env: Any | None = None
        self.task_spec: TaskSpec | None = None
        self.max_steps = 1000
        self._requested_configuration: dict[str, Any] = {}
        self._clutter_outcome: dict[str, Any] | None = None
        self._baseline_friction_materials: list[tuple[Any, float, float]] = []

    def load_task(self, task_spec: TaskSpec) -> None:
        self.close()
        self.task_spec = task_spec
        self.max_steps = int(task_spec.success.get("max_steps", self.max_steps))
        try:
            import gymnasium as gym
            import mani_skill  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Install the ManiSkill workflow with: "
                'python -m pip install "nyssa-bench[maniskill]"'
            ) from exc

        env_id = _resolve_env_id(task_spec, "maniskill")
        env_kwargs = _maniskill_env_kwargs(task_spec)
        env_kwargs.setdefault("max_episode_steps", self.max_steps)
        self._requested_configuration = dict(env_kwargs)
        try:
            self.env = gym.make(env_id, **env_kwargs)
        except EOFError as exc:
            raise RuntimeError(
                f"ManiSkill task {task_spec.task_id!r} needs assets that are unavailable. "
                "Install the upstream task assets before running evaluation."
            ) from exc
        try:
            self._validate_live_configuration(env_kwargs)
            horizon = _live_episode_limit(self.env)
            self.max_steps = env_kwargs["max_episode_steps"] if horizon is None else horizon
        except ValueError:
            self.close()
            raise
        self._capture_friction_baseline()

    def _validate_live_configuration(self, env_kwargs: dict[str, Any]) -> None:
        agent = getattr(self.env.unwrapped, "agent", None)
        for option, live in (
            ("robot_uids", getattr(agent, "uid", None)),
            ("control_mode", getattr(agent, "control_mode", None)),
        ):
            requested = env_kwargs.get(option)
            if isinstance(requested, str) and requested != live:
                raise ValueError(f"ManiSkill requested {option}={requested!r}, resolved {live!r}")
        if self.task_spec is None:
            return
        contract = self.task_spec.success
        sensors = getattr(self.env.unwrapped, "_sensors", {})
        missing = sorted(set(contract.get("required_sensor_keys", ())) - sensors.keys())
        if missing:
            raise ValueError(f"ManiSkill task {self.task_spec.task_id!r} is missing sensors: {', '.join(missing)}")
        dimensions = contract.get("action_dimensions")
        space = action_space_spec(self.env) or {}
        if contract.get("strict_action") and space.get("type") != "box":
            raise ValueError(f"ManiSkill task {self.task_spec.task_id!r} requires a Box action space")
        if dimensions is not None and space.get("shape") != [dimensions]:
            raise ValueError(
                f"ManiSkill task {self.task_spec.task_id!r} requires {dimensions} action dimensions, "
                f"resolved {space.get('shape')}"
            )

    def runtime_configuration(self) -> dict[str, Any]:
        """Report the simulator and controller configuration used by a rollout."""
        self._require_env()
        target = self.env.unwrapped
        agent = target.agent
        controllers = getattr(agent.controller, "controllers", None)
        if controllers is None:
            controllers = {"action": agent.controller}
        groups = {}
        for name, controller in controllers.items():
            config = controller.config
            groups[name] = {
                key: _metadata_value(getattr(config, key))
                for key in ("frame", "joint_names", "normalize_action", "pos_lower", "pos_upper",
                            "rot_lower", "rot_upper", "lower", "upper", "use_delta")
                if hasattr(config, key)
            }
            groups[name]["controller_type"] = type(controller).__name__
            if "pos_lower" in groups[name]:
                groups[name]["position_units"] = "metres"
            if "rot_lower" in groups[name]:
                groups[name]["rotation_units"] = "radians"
            if name == "gripper" and agent.uid in {"panda", "panda_wristcam", "fetch"}:
                groups[name]["position_units"] = "metres"
                groups[name]["increasing_command"] = "opens_fingers"
        return {
            "requested": dict(self._requested_configuration),
            "robot_uid": agent.uid,
            "controller": agent.control_mode,
            "action_groups": groups,
            "action_space": action_space_spec(self.env),
            "sensor_keys": sorted(getattr(target, "_sensors", {})),
            "control_hz": target.control_freq,
            "horizon_steps": _live_episode_limit(self.env),
            "simulation_backend": target.backend.sim_backend,
            "render_backend": target.backend.render_backend,
            "runtime_devices": {
                "gpu_physics_enabled": bool(target.gpu_sim_enabled),
                "physics": _sapien_device_metadata(target.backend.sim_device),
                "renderer": _sapien_device_metadata(target.backend.render_device),
            },
        }

    def reset(self, seed: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        self._require_env()
        simulator_seed = None if seed is None else maniskill_simulator_seed(seed)
        target = getattr(self.env, "unwrapped", self.env)
        if simulator_seed is not None:
            _seed_gymnasium_rng(target, simulator_seed)
        self._restore_friction_baseline()
        self._clutter_outcome = None
        reset_options = {}
        if (
            self.task_spec is not None
            and _resolve_env_id(self.task_spec, "maniskill") in {
                "PickCube-v1", "PushCube-v1", "StackCube-v1", "PlaceSphere-v1", "PullCubeTool-v1",
                "PushT-v1", "PlugCharger-v1",
            }
            and target.backend.sim_backend == "physx_cpu"
        ):
            # CPU PhysX can retain contact state across resets. This can also
            # change later commands when initial observations match exactly.
            reset_options["options"] = {"reconfigure": True}
        observation, info = self.env.reset(seed=simulator_seed, **reset_options)
        if self._uses_clutter_predicate():
            self._clutter_outcome = evaluate_clutter_placement(target)
        self._capture_friction_baseline()
        info = dict(info)
        if self._clutter_outcome is not None:
            info["initial_task_state_sha256"] = clutter_reset_state_sha256(target, self._clutter_outcome)
        if self.task_spec is not None:
            self._validate_live_configuration(self._requested_configuration)
            info["simulator_configuration"] = self.runtime_configuration()
            if reset_options:
                info["simulator_configuration"]["reset_options"] = reset_options["options"]
        if simulator_seed is not None:
            info.update(simulator_seed=simulator_seed, simulator_seed_mapping=MANISKILL_SEED_MAPPING)
        return wrap_observation(self.env, observation), info

    def step(
        self, action: Any
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self._require_env()
        score_clutter = self._uses_clutter_predicate()
        if score_clutter and self._clutter_outcome is None:
            raise RuntimeError("Reset PickClutterYCB before scoring a step")
        action = self._coerce_action(action)
        observation, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        if score_clutter:
            self._clutter_outcome = evaluate_clutter_placement(
                self.env.unwrapped, self._clutter_outcome
            )
            info["success"] = self._clutter_outcome["success"]
            info["success_evidence"] = copy.deepcopy(self._clutter_outcome)
        elif (
            self.task_spec is not None and self.task_spec.task_id == PEG_TASK
            and self._requested_configuration.get("obs_mode", "state_dict") == "state_dict"
        ):
            if "success" not in info:
                raise ValueError("missing native PegInsertionSide success verdict")
            info["success"] = _as_bool(info["success"])
            radius = peg_radius(observation)
            verify_peg_step(info, radius)
            info["peg_hole_radius_m"] = radius
        else:
            info["success"] = _extract_success(info, self.task_spec)
        return (
            wrap_observation(self.env, observation),
            float(reward),
            bool(terminated),
            bool(truncated),
            info,
        )

    def _uses_clutter_predicate(self) -> bool:
        return (
            self.task_spec is not None
            and self.task_spec.success.get("predicate") == CLUTTER_PREDICATE
        )

    def render(self) -> Any:
        self._require_env()
        return self.env.render()

    def get_state(self) -> dict[str, Any]:
        target = getattr(self.env, "unwrapped", self.env)
        if target is not None and all(
            hasattr(target, name) for name in ("get_state_dict", "set_state_dict")
        ):
            kind = "state_dict"
            raw = target.get_state_dict()
        elif target is not None and all(
            hasattr(target, name) for name in ("get_state", "set_state")
        ):
            kind = "flat_state"
            raw = target.get_state()
        else:
            return {}
        snapshot = {
            "kind": kind,
            "raw": raw,
            "rng": _capture_maniskill_rng_state(target),
            "elapsed_steps": _capture_wrapper_elapsed_steps(self.env),
            "controller": _capture_controller_state(target),
        }
        if self._uses_clutter_predicate():
            snapshot["clutter_outcome"] = copy.deepcopy(self._clutter_outcome)
        return snapshot

    def state_restore_capability(self) -> dict[str, Any]:
        target = getattr(self.env, "unwrapped", self.env)
        state_dict_supported = target is not None and all(
            hasattr(target, name) for name in ("get_state_dict", "set_state_dict")
        )
        flat_state_supported = target is not None and all(
            hasattr(target, name) for name in ("get_state", "set_state")
        )
        supported = state_dict_supported or flat_state_supported
        captures_rng = bool(target is not None and _maniskill_rng_attributes(target))
        controller_supported = bool(
            target is not None and _controller_restore_supported(target)
        )
        complete = bool(state_dict_supported and captures_rng and controller_supported)
        return {
            "supported": supported,
            "fidelity": (
                "qualified_maniskill_state_dict_and_rng"
                if complete
                else "qualified_maniskill_state"
                if supported
                else "unsupported"
            ),
            "captures_rng": captures_rng,
            "exact": False,
            "reason": "ManiSkill state and RNG restore does not guarantee bitwise physics continuation"
            if complete
            else "ManiSkill restoration lacks a state-dict pair, controller state, or discoverable episode RNG state"
            if supported
            else "loaded ManiSkill environment exposes no matching state restoration API",
        }

    def seed_branch_rng(self, seed: int) -> bool:
        target = getattr(self.env, "unwrapped", self.env)
        if target is None:
            return False
        simulator_seed = maniskill_simulator_seed(seed)
        if seed >= MANISKILL_SEED_SPACE:
            raise ValueError("ManiSkill branch RNG seed must be in the uint32 range")
        setter = getattr(target, "_set_episode_rng", None)
        if callable(setter):
            if not hasattr(target, "num_envs") or not hasattr(target, "device"):
                return False
            import torch

            env_idx = torch.arange(target.num_envs, device=target.device)
            try:
                inspect.signature(setter).bind(simulator_seed, env_idx)
            except (TypeError, ValueError):
                return False
            setter(simulator_seed, env_idx)
            _seed_gymnasium_rng(target, simulator_seed)
            return True
        return _seed_numpy_rng_attributes(target, simulator_seed)

    def failure_signal_capabilities(
        self, *, info: dict[str, Any] | None = None
    ) -> set[str]:
        capabilities = super().failure_signal_capabilities(info=info)
        capabilities.add("info.success")
        return capabilities

    def set_state(self, state: Any) -> dict[str, Any] | None:
        self._require_env()
        target = getattr(self.env, "unwrapped", self.env)
        branch_state = state if isinstance(state, dict) and "kind" in state else None
        state_payload = _to_numpy_state(
            branch_state.get("raw") if branch_state is not None else state
        )
        kind = branch_state.get("kind") if branch_state is not None else None
        if kind == "state_dict" and hasattr(target, "set_state_dict"):
            target.set_state_dict(state_payload)
        elif kind == "flat_state" and hasattr(target, "set_state"):
            target.set_state(state_payload)
        elif (
            kind is None
            and isinstance(state_payload, dict)
            and hasattr(target, "set_state_dict")
        ):
            target.set_state_dict(state_payload)
        elif kind is None and hasattr(target, "set_state"):
            target.set_state(state_payload)
        else:
            raise RuntimeError(
                f"Loaded ManiSkill environment cannot restore state kind {kind!r}."
            )
        if branch_state is not None:
            _restore_maniskill_rng_state(target, branch_state.get("rng", {}))
            _restore_wrapper_elapsed_steps(
                self.env, branch_state.get("elapsed_steps", [])
            )
            _restore_controller_state(target, branch_state.get("controller"))
        if self._uses_clutter_predicate():
            self._clutter_outcome = (
                copy.deepcopy(branch_state["clutter_outcome"])
                if branch_state is not None and branch_state.get("clutter_outcome") is not None
                else evaluate_clutter_placement(target)
            )
        observation = _get_observation_after_state_restore(self.env)
        return (
            wrap_observation(self.env, observation) if observation is not None else None
        )

    def apply_stressor(
        self, stressor_id: str, parameters: dict[str, Any]
    ) -> dict[str, Any]:
        if stressor_id != "friction_scale":
            return super().apply_stressor(stressor_id, parameters)
        self._require_env()
        target = getattr(self.env, "unwrapped", self.env)
        scene = getattr(target, "scene", None)
        if bool(getattr(scene, "gpu_sim_enabled", False)):
            return {
                "status": "unsupported",
                "stressor_id": stressor_id,
                "reason": "ManiSkill GPU simulation cannot safely mutate PhysX materials after scene creation",
            }
        self._capture_friction_baseline()
        if not self._baseline_friction_materials:
            return {
                "status": "unsupported",
                "stressor_id": stressor_id,
                "reason": "ManiSkill scene exposes no mutable collision materials",
            }
        scale = float(parameters["scale"])
        before = []
        after = []
        for (
            material,
            static_friction,
            dynamic_friction,
        ) in self._baseline_friction_materials:
            before.extend([static_friction, dynamic_friction])
            scaled_static = static_friction * scale
            scaled_dynamic = dynamic_friction * scale
            _set_material_friction(
                material, static_friction=scaled_static, dynamic_friction=scaled_dynamic
            )
            after.extend([scaled_static, scaled_dynamic])
        return {
            "status": "applied",
            "stressor_id": stressor_id,
            "backend": "maniskill_cpu",
            "material_count": len(self._baseline_friction_materials),
            "scale": scale,
            "baseline_min": min(before),
            "baseline_max": max(before),
            "applied_min": min(after),
            "applied_max": max(after),
        }

    def close(self) -> None:
        env, self.env = self.env, None
        self._baseline_friction_materials.clear()
        self._clutter_outcome = None
        if env is not None:
            env.close()

    def _require_env(self) -> None:
        if self.env is None:
            raise RuntimeError("No ManiSkill environment loaded. Call load_task first.")

    def _coerce_action(self, action: Any) -> Any:
        if self.env is None or not hasattr(self.env, "action_space"):
            return action
        action_space = self.env.action_space
        if self.task_spec is not None and self.task_spec.success.get("strict_action", False):
            return _validate_box_action(action, action_space)
        if (
            hasattr(action_space, "shape")
            and action_space.shape
            and isinstance(action, (int, float))
        ):
            low = getattr(action_space, "low", None)
            high = getattr(action_space, "high", None)
            value = np.full(
                action_space.shape,
                float(action),
                dtype=getattr(action_space, "dtype", float),
            )
            if low is not None and high is not None:
                value = np.clip(value, low, high)
            return value
        return action

    def _capture_friction_baseline(self) -> None:
        materials = _maniskill_collision_materials(self.env)
        existing = {
            id(material): (material, static, dynamic)
            for material, static, dynamic in self._baseline_friction_materials
        }
        self._baseline_friction_materials = [
            existing.get(id(material), (material, static, dynamic))
            for material, static, dynamic in materials
        ]

    def _restore_friction_baseline(self) -> None:
        for (
            material,
            static_friction,
            dynamic_friction,
        ) in self._baseline_friction_materials:
            _set_material_friction(
                material,
                static_friction=static_friction,
                dynamic_friction=dynamic_friction,
            )


def _metadata_value(value: Any) -> Any:
    return value.tolist() if hasattr(value, "tolist") else value


def _sapien_device_metadata(device: Any) -> dict[str, Any] | None:
    if device is None:
        return None
    cuda = bool(device.is_cuda())
    return {"name": device.name, "is_cpu": bool(device.is_cpu()), "is_cuda": cuda,
            "cuda_index": device.cuda_id if cuda else None, "can_render": bool(device.can_render())}


def _validate_box_action(action: Any, space: Any) -> np.ndarray:
    if hasattr(action, "detach"):
        action = action.detach().cpu().numpy()
    value = np.asarray(action)
    if value.shape != space.shape:
        raise ValueError(f"ManiSkill action shape {value.shape} does not match {space.shape}")
    if value.dtype.kind not in "iuf" or not np.all(np.isfinite(value)):
        raise ValueError("ManiSkill action must contain finite real numbers")
    if np.any(value < space.low) or np.any(value > space.high):
        raise ValueError("ManiSkill action is outside the declared bounds")
    return value.astype(space.dtype, copy=False)


def _resolve_env_id(task_spec: TaskSpec, engine: str) -> str:
    engine_env_ids = task_spec.success.get("engine_env_ids", {})
    if isinstance(engine_env_ids, dict) and engine_env_ids.get(engine):
        return str(engine_env_ids[engine])
    legacy = task_spec.success.get(f"{engine}_env_id")
    if legacy:
        return str(legacy)
    raise RuntimeError(
        f"Task '{task_spec.task_id}' is missing success.engine_env_ids.{engine}. "
        "Real simulator tasks must define explicit environment mappings."
    )


def _maniskill_env_kwargs(task_spec: TaskSpec) -> dict[str, Any]:
    render_mode = _env_or_task_value(
        "NYSSA_MANISKILL_RENDER_MODE",
        task_spec,
        "render_mode",
        "rgb_array",
    )
    env_kwargs: dict[str, Any] = {}
    if str(render_mode).lower() not in {"", "none", "null"}:
        env_kwargs["render_mode"] = render_mode
    render_backend = _env_or_task_value(
        "NYSSA_MANISKILL_RENDER_BACKEND", task_spec, "render_backend", None
    )
    if render_backend is not None:
        env_kwargs["render_backend"] = render_backend
    for env_name, key in (
        ("NYSSA_MANISKILL_OBS_MODE", "obs_mode"),
        ("NYSSA_MANISKILL_CONTROL_MODE", "control_mode"),
        ("NYSSA_MANISKILL_ROBOT_UIDS", "robot_uids"),
        ("NYSSA_MANISKILL_SIM_BACKEND", "sim_backend"),
        ("NYSSA_MANISKILL_RENDER_DEVICE", "render_device"),
        ("NYSSA_MANISKILL_SHADER_DIR", "shader_dir"),
    ):
        default = task_spec.robot if key == "robot_uids" and task_spec.engine == "maniskill" else None
        value = _env_or_task_value(env_name, task_spec, key, default)
        if value is not None and str(value).lower() not in {"", "none", "null"}:
            env_kwargs[key] = value
    max_episode_steps = _env_or_task_value(
        "NYSSA_MANISKILL_MAX_EPISODE_STEPS", task_spec, "max_steps", None
    )
    if max_episode_steps is not None and str(max_episode_steps).lower() not in {
        "",
        "none",
        "null",
    }:
        env_kwargs["max_episode_steps"] = int(max_episode_steps)
    return env_kwargs


def _env_or_task_value(
    env_name: str, task_spec: TaskSpec, key: str, default: Any
) -> Any:
    value = os.getenv(env_name)
    if value is not None:
        return value
    return task_spec.success.get(key, default)


def _extract_success(info: dict[str, Any], task_spec: TaskSpec | None) -> bool:
    configured_keys = []
    if task_spec is not None:
        configured = task_spec.success.get("success_info_keys", [])
        if isinstance(configured, str):
            configured_keys.append(configured)
        elif isinstance(configured, list):
            configured_keys.extend(str(key) for key in configured)
    for key in [*configured_keys, "success", "is_success", "success_once"]:
        if key in info:
            return _as_bool(info[key])
    return False


def _as_bool(value: Any) -> bool:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    if hasattr(value, "item"):
        try:
            return bool(value.item())
        except ValueError:
            pass
    if hasattr(value, "all"):
        return bool(value.all())
    return bool(value)


def _to_numpy_state(value: Any) -> Any:
    if isinstance(value, dict):
        if set(value) == {"raw"}:
            return _to_numpy_state(value["raw"])
        for key in ("env_states", "states", "state"):
            if key in value:
                return _to_numpy_state(value[key])
        return {key: _to_numpy_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return np.asarray(value)
    return value


def _get_observation_after_state_restore(env: Any) -> Any | None:
    for target in (env, getattr(env, "unwrapped", None)):
        if target is None:
            continue
        for name in ("get_obs", "_get_obs"):
            method = getattr(target, name, None)
            if method is None:
                continue
            try:
                return method()
            except TypeError:
                get_info = getattr(target, "get_info", None)
                if callable(get_info):
                    try:
                        return method(get_info())
                    except TypeError:
                        continue
    return None


_MANISKILL_RNG_ATTRIBUTES = (
    "_main_rng",
    "_batched_main_rng",
    "_batched_episode_rng",
    "_episode_rng",
    "np_random",
    "_np_random",
    "_np_random_seed",
    "_main_seed",
    "_episode_seed",
)


def _maniskill_rng_attributes(target: Any) -> tuple[str, ...]:
    has_gymnasium_rng = hasattr(target, "_np_random")
    return tuple(
        name for name in _MANISKILL_RNG_ATTRIBUTES
        if not (has_gymnasium_rng and name == "np_random") and hasattr(target, name)
    )


def _seed_gymnasium_rng(target: Any, seed: int) -> None:
    # ManiSkill's reset seeds its own RNGs without calling Gymnasium Env.reset.
    if hasattr(target, "_np_random"):
        target._np_random = np.random.default_rng(seed)
        target._np_random_seed = seed


def _capture_maniskill_rng_state(target: Any) -> dict[str, Any]:
    state: dict[str, Any] = {}
    memo: dict[int, Any] = {}
    for name in _maniskill_rng_attributes(target):
        value = getattr(target, name)
        if name in {"_batched_main_rng", "_batched_episode_rng"} and isinstance(
            getattr(value, "rngs", None), list
        ):
            # BatchedRNG subclasses RandomState but delegates state to its members.
            state[name] = {
                "kind": "maniskill_batched_rng",
                "states": [rng.get_state() for rng in value.rngs],
            }
            continue
        if name == "_episode_rng" and "_batched_episode_rng" in state:
            batch = getattr(target, "_batched_episode_rng")
            rngs = getattr(batch, "rngs", None)
            if rngs and value is rngs[0]:
                state[name] = {"kind": "maniskill_batched_episode_rng_first"}
                continue
        try:
            state[name] = copy.deepcopy(value, memo)
        except Exception:
            bit_generator = getattr(value, "bit_generator", None)
            if bit_generator is not None:
                state[name] = {
                    "kind": "numpy_bit_generator",
                    "state": copy.deepcopy(bit_generator.state),
                }
    return state


def _restore_maniskill_rng_state(target: Any, state: Any) -> None:
    if not isinstance(state, dict):
        raise ValueError("ManiSkill RNG state must be a mapping")
    memo: dict[int, Any] = {}
    for name, value in state.items():
        kind = value.get("kind") if isinstance(value, dict) else None
        if kind == "maniskill_batched_rng":
            factory = getattr(type(getattr(target, name, None)), "from_rngs", None)
            if not callable(factory):
                raise RuntimeError(f"ManiSkill RNG attribute {name!r} changed type")
            generators = []
            for rng_state in value["states"]:
                generator = np.random.RandomState(0)
                generator.set_state(rng_state)
                generators.append(generator)
            setattr(target, name, factory(generators))
        elif kind == "maniskill_batched_episode_rng_first":
            setattr(target, name, target._batched_episode_rng[0])
        elif kind == "numpy_bit_generator":
            current = getattr(target, name, None)
            bit_generator = getattr(current, "bit_generator", None)
            if bit_generator is None:
                raise RuntimeError(f"ManiSkill RNG attribute {name!r} changed type")
            bit_generator.state = copy.deepcopy(value["state"])
        else:
            setattr(target, name, copy.deepcopy(value, memo))


def _seed_numpy_rng_attributes(target: Any, seed: int) -> bool:
    seeded = False
    for name in ("np_random", "_np_random", "_main_rng", "_episode_rng"):
        value = getattr(target, name, None)
        bit_generator = getattr(value, "bit_generator", None)
        if bit_generator is None:
            continue
        bit_generator.state = copy.deepcopy(
            np.random.default_rng(seed).bit_generator.state
        )
        seeded = True
    return seeded


def _wrapper_chain(env: Any) -> list[Any]:
    chain: list[Any] = []
    seen: set[int] = set()
    current = env
    while current is not None and id(current) not in seen:
        chain.append(current)
        seen.add(id(current))
        current = getattr(current, "env", None)
    return chain


def _live_episode_limit(env: Any) -> int | None:
    # ManiSkill's batched TimeLimitWrapper stores its cap separately from EnvSpec.
    limits = [
        limit for wrapper in _wrapper_chain(env)
        if type(limit := getattr(wrapper, "_max_episode_steps", None)) is int and limit >= 0
    ]
    if limits:
        return min(limits)
    return getattr(getattr(env, "spec", None), "max_episode_steps", None)


def _capture_wrapper_elapsed_steps(env: Any) -> list[Any]:
    return [
        copy.deepcopy(getattr(wrapper, "_elapsed_steps", None))
        for wrapper in _wrapper_chain(env)
    ]


def _restore_wrapper_elapsed_steps(env: Any, values: Any) -> None:
    if not isinstance(values, list):
        raise ValueError("wrapper elapsed-step state must be a list")
    chain = _wrapper_chain(env)
    if len(chain) != len(values):
        raise RuntimeError("ManiSkill wrapper chain changed after state capture")
    for wrapper, value in zip(chain, values, strict=True):
        if value is not None:
            setattr(wrapper, "_elapsed_steps", copy.deepcopy(value))


def _capture_controller_state(target: Any) -> Any:
    controller = getattr(getattr(target, "agent", None), "controller", None)
    if isinstance(controller, dict):
        return {
            key: copy.deepcopy(value.get_state())
            for key, value in controller.items()
            if callable(getattr(value, "get_state", None))
        }
    getter = getattr(controller, "get_state", None)
    return copy.deepcopy(getter()) if callable(getter) else None


def _controller_restore_supported(target: Any) -> bool:
    controller = getattr(getattr(target, "agent", None), "controller", None)
    if controller is None:
        return True
    if isinstance(controller, dict):
        return all(
            callable(getattr(item, "get_state", None))
            and callable(getattr(item, "set_state", None))
            for item in controller.values()
        )
    return callable(getattr(controller, "get_state", None)) and callable(
        getattr(controller, "set_state", None)
    )


def _restore_controller_state(target: Any, state: Any) -> None:
    if state is None:
        return
    controller = getattr(getattr(target, "agent", None), "controller", None)
    if isinstance(controller, dict):
        if not isinstance(state, dict):
            raise ValueError("controller state must be a mapping")
        for key, value in state.items():
            setter = getattr(controller.get(key), "set_state", None)
            if not callable(setter):
                raise RuntimeError(f"controller {key!r} cannot restore state")
            setter(copy.deepcopy(value))
        return
    setter = getattr(controller, "set_state", None)
    if not callable(setter):
        raise RuntimeError("ManiSkill controller cannot restore captured state")
    setter(copy.deepcopy(state))


def _maniskill_collision_materials(env: Any) -> list[tuple[Any, float, float]]:
    target = getattr(env, "unwrapped", env)
    scene = getattr(target, "scene", None)
    if scene is None or bool(getattr(scene, "gpu_sim_enabled", False)):
        return []
    bodies: list[Any] = []
    for collection_name in ("actors", "articulations", "actor_views", "articulation_views"):
        views = getattr(scene, collection_name, {})
        values = views.values() if isinstance(views, dict) else views or []
        for view in values:
            bodies.extend(getattr(view, "_bodies", []) or [])
            for link in getattr(view, "links", []) or []:
                bodies.extend(getattr(link, "_bodies", []) or [])

    materials: dict[int, tuple[Any, float, float]] = {}
    for body in bodies:
        get_shapes = getattr(body, "get_collision_shapes", None)
        shapes = (
            get_shapes()
            if callable(get_shapes)
            else getattr(body, "collision_shapes", [])
        )
        for shape in shapes or []:
            material = _collision_material(shape)
            if material is None or id(material) in materials:
                continue
            static_friction = _get_material_value(material, "static_friction")
            dynamic_friction = _get_material_value(material, "dynamic_friction")
            if static_friction is None or dynamic_friction is None:
                continue
            materials[id(material)] = (material, static_friction, dynamic_friction)
    return list(materials.values())


def _collision_material(shape: Any) -> Any | None:
    for attribute in ("physical_material", "material"):
        material = getattr(shape, attribute, None)
        if material is not None:
            return material
    getter = getattr(shape, "get_physical_material", None)
    return getter() if callable(getter) else None


def _get_material_value(material: Any, name: str) -> float | None:
    value = getattr(material, name, None)
    if value is None:
        getter = getattr(material, f"get_{name}", None)
        value = getter() if callable(getter) else None
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _set_material_friction(
    material: Any, *, static_friction: float, dynamic_friction: float
) -> None:
    for name, value in (
        ("static_friction", static_friction),
        ("dynamic_friction", dynamic_friction),
    ):
        setter = getattr(material, f"set_{name}", None)
        if callable(setter):
            setter(float(value))
        else:
            setattr(material, name, float(value))
