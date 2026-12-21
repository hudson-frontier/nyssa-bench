"""Opt-in entry points. Only load plugins from trusted installations."""

from importlib import metadata
from threading import RLock

from nyssa_bench.core.registry import ENGINE_REGISTRY, POLICY_REGISTRY
from nyssa_bench.core.suite import list_suites
from nyssa_bench.plugins import PluginRegistry, get_plugin_registry

GROUP = "nyssa_bench.plugins"
_LOCK = RLock()


def _name(name):
    if not isinstance(name, str) or not name or name.strip() != name:
        raise ValueError("invalid plugin or component name")
    return name


def _discover():
    found = {}
    for entry in metadata.entry_points(group=GROUP):
        name = _name(entry.name)
        if name in found:
            raise ValueError(f"ambiguous plugin {name}")
        found[name] = entry
    return found


def discover_plugins() -> tuple[str, ...]:
    return tuple(sorted(_discover()))


def load_plugins(names, *, registry=None) -> PluginRegistry:
    """Load named factories into isolated staging registries before publishing."""
    if isinstance(names, (str, bytes)):
        raise TypeError("pass a collection of trusted names")
    selected = [_name(n) for n in names]
    if len(selected) != len(set(selected)):
        raise ValueError("duplicate selection")
    target = get_plugin_registry() if registry is None else registry
    if not selected:
        return target
    entries = _discover()
    unknown = set(selected) - entries.keys()
    if unknown:
        raise ValueError(f"unknown plugins {sorted(unknown)}")
    reserved = {
        "engines": set(ENGINE_REGISTRY),
        "policies": set(POLICY_REGISTRY),
        "suites": set(list_suites()),
        "reports": set(),
    }
    with _LOCK:
        duplicates = target._loaded_entry_points.intersection(selected)
        if duplicates:
            raise ValueError(f"already registered plugins {sorted(duplicates)}")
        pending = PluginRegistry()
        for name in selected:
            plugin = entries[name].load()()
            if getattr(plugin, "name", None) != name:
                raise ValueError(f"plugin identity mismatch: {name}")
            stage = PluginRegistry()
            plugin.register(stage)
            for kind, builtins in reserved.items():
                batch = getattr(pending, kind)
                additions = getattr(stage, kind)
                if not isinstance(additions, dict):
                    raise TypeError(kind)
                for key, value in additions.items():
                    if (
                        _name(key) in builtins
                        or key in getattr(target, kind)
                        or key in batch
                    ):
                        raise ValueError(f"duplicate {kind} component {key}")
                    if value is None or (
                        kind in ("policies", "engines") and not callable(value)
                    ):
                        raise TypeError(f"invalid {kind} component {key}")
                    batch[key] = value
        for kind in reserved:
            getattr(target, kind).update(getattr(pending, kind))
        target._loaded_entry_points.update(selected)
    return target
