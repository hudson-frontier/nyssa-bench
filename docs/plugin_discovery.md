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

Discovery reads metadata only. Select trusted names explicitly at startup before running workers. Each entry point name loads once per target registry. When a batch fails, none of its entries are marked as loaded and the batch can be retried. Loading executes installed Python code, so plugin implementations must use their supplied staging registry and manage their own external side effects. The default target is used by `make_engine` and `make_policy`. Manual registration remains available through `register_plugin`.

Run `python -m pytest tests/test_plugin_discovery.py` from the repository root.
