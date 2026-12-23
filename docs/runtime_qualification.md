# Recheck the reference simulator runtime

Run from the repository root with separate output directories.

```bash
python -m nyssa_bench.simulator_smoke --engine mujoco --capture-replay --out runs/mujoco-smoke
python -m scripts.audit_maniskill_reference --render --out runs/maniskill-live.json
```

The second command requires ManiSkill 3.0.1. Use NYSSA_MANISKILL_SIM_BACKEND=physx_cpu for the CPU check. The command returns a nonzero exit code if a task is blocked. Inspect stage, reason, missing_assets and cleanup_error per task. A passed row means a runtime check completed, even if the midpoint action did not solve the task. A native crash or a missing simulator installation can still stop the entire process.

The PartNet asset preflight checks for `mobility_cvx.urdf` or
`mobility_fixed.urdf` in every required object directory. A directory containing
the raw `mobility.urdf` alone is reported as incomplete. Runtime load, reset
and asset provenance checks still apply to the processed files.

## Local development check

On Windows with Python 3.13.12, the MuJoCo inverted pendulum smoke completed three restoration checks and decoded two of two replays. The run was classified as not_public. On this host the CPU ManiSkill controller could not construct PinocchioModel on eight tasks. The two cabinet tasks, faucet and clutter were blocked during asset checks. All twelve rows were retained. The earlier Linux run in [issue 146](https://github.com/hudson-frontier/nyssa-bench/issues/146) reported eight runtime passes. These checks do not establish success-predicate correctness, GPU qualification or hardware performance.
