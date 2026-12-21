# Define versioned portable Suite and TaskSpec manifests

Use this JSON representation to transfer task definitions without resolving task IDs on the destination machine.

```python
from nyssa_bench import Suite
from nyssa_bench.suite_manifest import dump_suite_manifest, load_suite_manifest
payload = dump_suite_manifest(Suite.load("mujoco_control_v0"))
suite = load_suite_manifest(payload)
```

`nyssa-suite-v1` embeds TaskSpec fields in execution order and omits `source_path` metadata. Use a scene identifier or a portable reference such as `scenes/pick.xml`. The reader and writer reject machine-local scene paths. Install referenced assets and code separately and resolve engine-specific references in nested configuration on the destination machine. Only run trusted configurations.

Run `python -m pytest tests/test_suite_manifest.py` from the repository root.
