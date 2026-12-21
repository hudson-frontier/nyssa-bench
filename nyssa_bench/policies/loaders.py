from __future__ import annotations

import inspect
import os
from importlib import import_module
from pathlib import Path
from typing import Any

from nyssa_bench.utils.imports import load_module_from_path


def load_callable_from_env(env_var: str) -> Any | None:
    value = os.getenv(env_var)
    if not value:
        return None
    loaded = load_object(value)
    if isinstance(loaded, type):
        return loaded()
    if inspect.isfunction(loaded) or inspect.ismethod(loaded):
        try:
            signature = inspect.signature(loaded)
            signature.bind()
        except (TypeError, ValueError):
            return loaded
        try:
            signature.bind(object())
        except TypeError:
            return loaded()
    return loaded


def load_object(path: str) -> Any:
    if ":" not in path:
        raise ValueError(
            f"Expected object path as module:attribute or file.py:attribute, got {path!r}"
        )
    module_ref, _, attr = path.rpartition(":")
    if not module_ref or not attr:
        raise ValueError(f"Expected a module or file and an attribute, got {path!r}")
    if module_ref.endswith(".py") or Path(module_ref).exists():
        module = load_module_from_path(module_ref)
    else:
        module = import_module(module_ref)
    return getattr(module, attr)


def call_model(
    model: Any, observation: dict[str, Any], method_names: tuple[str, ...]
) -> Any:
    for method_name in method_names:
        method = getattr(model, method_name, None)
        if callable(method):
            return normalize_action(method(observation))
    if callable(model):
        return normalize_action(model(observation))
    raise TypeError(
        f"Model must be callable or implement one of: {', '.join(method_names)}"
    )


def require_model(model: Any | None, *, policy_name: str, env_var: str) -> Any:
    if model is None:
        raise RuntimeError(
            f"{policy_name} requires a real model. Pass one from Python or set "
            f"{env_var}=module:factory for CLI runs."
        )
    return model


def normalize_action(action: Any, *, preserve_shape: bool = False) -> Any:
    if isinstance(action, dict):
        for key in ("action", "actions", "pred_action", "pred_actions"):
            if key in action:
                return normalize_action(action[key], preserve_shape=preserve_shape)
        return action
    if hasattr(action, "detach"):
        action = action.detach()
    if hasattr(action, "cpu"):
        action = action.cpu()
    if hasattr(action, "numpy"):
        return action.numpy()
    if not preserve_shape and hasattr(action, "item"):
        try:
            return action.item()
        except ValueError:
            pass
    return action


def reset_model(model: Any, *, task: Any | None, seed: int | None) -> None:
    reset = getattr(model, "reset", None)
    if not callable(reset):
        return
    try:
        signature = inspect.signature(reset)
    except (TypeError, ValueError):
        reset()
        return
    parameters = signature.parameters
    accepts_kwargs = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    values = {"task": task, "seed": seed}
    positional = [
        values[name]
        for name, parameter in parameters.items()
        if name in values and parameter.kind is inspect.Parameter.POSITIONAL_ONLY
    ]
    kwargs = {}
    if accepts_kwargs or (
        "task" in parameters
        and parameters["task"].kind is not inspect.Parameter.POSITIONAL_ONLY
    ):
        kwargs["task"] = task
    if accepts_kwargs or (
        "seed" in parameters
        and parameters["seed"].kind is not inspect.Parameter.POSITIONAL_ONLY
    ):
        kwargs["seed"] = seed
    reset(*positional, **kwargs)


def close_model(model: Any) -> None:
    close = getattr(model, "close", None)
    if callable(close):
        close()


def model_metadata(model: Any, *, adapter: str) -> dict[str, Any]:
    metadata = getattr(model, "metadata", None)
    value = metadata() if callable(metadata) else {}
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise TypeError("wrapped policy metadata() must return a mapping")
    return {
        **value,
        "adapter": adapter,
        "wrapped_model_class": model.__class__.__name__,
    }
