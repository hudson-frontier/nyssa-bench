# Discover and explicitly register installed Nyssa plugins

Expose a zero-argument factory returning a NyssaPlugin named demo. Its register method should add components only to the supplied staging registry.

```toml
[project.entry-points."nyssa_bench.plugins"]
demo = "demo_package:make_plugin"
```

```python
from nyssa_bench.plugin_discovery import discover_plugins, load_plugins
print(discover_plugins())
registry = load_plugins(["demo"])
```

Discovery reads metadata only. Select trusted names explicitly at startup before running workers. Loading executes arbitrary installed Python code. Staging protects registry additions on failure, not external side effects or plugins mutating global state directly. The default target is the registry used by make_engine and make_policy. Existing manual registration is unchanged.

Run `python -m pytest tests/test_plugin_discovery.py` from the repository root.
