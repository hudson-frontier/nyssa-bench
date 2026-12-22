# Simulator-backed continuous integration

NyssaBench separates fast pull-request checks from real simulator evidence.

## Pull requests

Pull-request CI runs source tests, builds the package, inspects the archives,
and installs the wheel on Python 3.12 and 3.13. Its deterministic internal
engine checks lifecycle and artifact contracts. It does not claim that ManiSkill
or MuJoCo executed in those jobs.

## Scheduled MuJoCo

`.github/workflows/installed-simulators.yml` runs every Monday and can also be
dispatched manually. The job:

1. builds and validates the wheel;
2. installs that wheel with its declared `mujoco` extra;
3. runs `pip check` and records the complete installed package set;
4. loads InvertedPendulum through the real Gymnasium/MuJoCo backend;
5. checks three independently seeded reset, step, snapshot, and restore cycles;
6. verifies the proposed action shape and bounds;
7. executes two namespaced evaluation episodes with action noise;
8. checks stressor application and the result-pack contract;
9. uploads the result pack and `simulator_smoke.json`, including failures.

The smoke records NyssaBench, Python, simulator package, platform, and rendering
backend versions. MuJoCo uses OSMesa on the hosted Linux runner and does not
claim replay evidence in this lightweight scheduled job.

## GPU ManiSkill

The `maniskill-gpu` job uses `[self-hosted, linux, x64, gpu]` and runs only when
`workflow_dispatch` explicitly requests it. It installs the built wheel with the
`maniskill` extra in a fresh virtual environment on the self-hosted runner,
including when two builds have the same version. It checks dependencies,
imports the real package, performs the same state/action/stressor/seed checks,
and requires one MP4 per smoke episode.
The job requests `physx_cuda` physics and `sapien_cuda` rendering independently.
The smoke reads back the live PhysX mode and both SAPIEN device records for
each restore check and episode. The credibility gate requires those fields,
matched actions after restoration, and one decodable MP4 per episode. A CUDA
host or a GPU runner label cannot satisfy the check when either device falls
back to CPU. The smoke accepts absolute physical state and observation drift
up to `1e-6` for ManiSkill and still checks exact RNG and controller state.
For GPU PickCube, each snapshot follows five zero-action settling steps at 20 Hz.
The reset-time cube/table contact transient uses PhysX solver state that the
ManiSkill state dictionary does not serialize. The artifact records the settling
steps and compares one live action before and after restoration at the same
tolerance. This qualifies the settled PickCube probe.
The extra pins ManiSkill 3.0.1 and PyTorch 2.13.0. The GPU workflow installs
the CUDA 12.6 build of PyTorch, matching the ManiSkill container.

No hosted CPU fallback is allowed. If Hudson does not have a compatible GPU
runner online, the job remains unexecuted and the claim matrix continues to mark
simulator-backed ManiSkill CI as planned. A WSL runner does not qualify because
upstream ManiSkill does not support GPU simulation or rendering under WSL.

## Failure diagnostics

The smoke module writes `simulator_smoke.json` before re-raising an execution
error. The artifact records the exception type, message, traceback, package
versions, and rendering environment. The workflow uploads the output directory
with `if: always()` and retains the normal result pack on success.

## Flakiness policy

Simulator jobs begin as non-required scheduled evidence. Do not make one a
merge gate until it has at least 20 consecutive completed runs on a pinned
runner class with at least 95% infrastructure-pass rate. Policy/task failures
must remain distinct from dependency, driver, renderer, timeout, and runner
failures. A changed simulator, driver, rendering backend, task, or runner class
starts a new baseline window.

The first MuJoCo baseline is pinned in
[`claims/mujoco_ci_baseline.json`](../claims/mujoco_ci_baseline.json). It records
20 consecutive successful workflow runs, each retained smoke-artifact hash, and
the common execution contract. All runs used Python 3.11.16, MuJoCo 3.12.0,
Gymnasium 1.3.0, OSMesa, the same hosted Azure Linux x86-64 image,
InvertedPendulum, exact state/RNG restoration, action-noise stress, and two
episodes. The observed infrastructure pass rate is 100%.

Validate the committed baseline with:

```bash
uv run python scripts/validate_simulator_ci_baseline.py
```

This completes the MuJoCo flakiness requirement only. It does not provide GPU
ManiSkill execution or authorize the combined simulator-CI claim.

The workflow does not use partial `uv sync` commands. It installs one built
wheel with one complete extra, runs `pip check`, and records `pip freeze`, which
makes accidental dependency removal or undeclared runtime imports visible.

For the ManiSkill seed and recovery regression, install the pinned `maniskill`
and `dev` extras and run `pytest -q tests/test_maniskill_seeds.py`. The live test
uses CPU simulation and a Vulkan renderer to construct the task, with no frame
capture. On Linux with Mesa software Vulkan, set `VK_ICD_FILENAMES` to the
installed lavapipe ICD manifest if needed. It covers the ends of the three
reference seed blocks and checks repeat seeding and live state restoration.
The clean and shifted runs must agree before the disturbance. RNG restoration
is exact and physical state is checked at an absolute tolerance of `1e-6`.
ManiSkill's recovery capability is qualified until future trajectory parity
has been established. This test does not require a GPU or produce replay evidence.
