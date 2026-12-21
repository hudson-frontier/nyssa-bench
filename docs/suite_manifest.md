# Define versioned portable Suite and TaskSpec manifests

Use this JSON representation to transfer task definitions without resolving task IDs on the destination machine.

```python
from nyssa_bench import Suite
from nyssa_bench.suite_manifest import dump_suite_manifest, load_suite_manifest
payload = dump_suite_manifest(Suite.load("mujoco_control_v0"))
suite = load_suite_manifest(payload)
```

nyssa-suite-v1 embeds TaskSpec fields in execution order. It omits source_path metadata. Assets and code referenced inside configurations still need separate installation. Only run trusted configurations. The existing YAML loader is unchanged.

Run `python -m pytest tests/test_suite_manifest.py` from the repository root.
