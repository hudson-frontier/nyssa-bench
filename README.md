<h1 align="center">NyssaBench</h1>

<p align="center">Evaluation and failure analysis for robot policies.</p>

<p align="center">
  <a href="https://github.com/hudson-frontier/nyssa-bench/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/hudson-frontier/nyssa-bench/actions/workflows/ci.yml/badge.svg?branch=main"></a>
</p>

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="docs/index.md">Documentation</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

NyssaBench is an open-source evaluation and audit framework for robot policies.

Evaluate a policy in MuJoCo or ManiSkill with controlled disturbances. Each run
records actions, failure events, recovery attempts, and replay evidence alongside
its metrics, so you can inspect where a policy failed and assess changes to it.

[Choose a simulator](#simulator-support) or [connect a checkpoint](#add-your-policy).
Before comparing runs, check the [evidence required for a claim](#current-evidence-and-limits).

## What you can evaluate

- Run registered policies or your own Python adapter on shared task definitions
  with reproducible episode seeds.
- Apply visual, sensor, action, system, and dynamics stressors. Results record
  which changes the backend actually applied.
- Inspect temporal failure events, including collision, contact loss, and
  stalled progress, with their supporting evidence.
- Compare verifier and recovery interventions. Matched continuation/recovery
  branches measure recovery effects when the components support state restoration.
- Compare checkpoints, audit result validity, and export rollout or recovery
  data for downstream training.

Success, robustness, failure, recovery, safety, compute, and sim-real measurements
remain separate in the [metric vector](docs/metrics.md).

## Installation

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/)
for this MuJoCo example. PyPI and TestPyPI publishing are paused. Start from a
source checkout and install the simulator and report dependencies together.

```bash
git clone https://github.com/hudson-frontier/nyssa-bench.git
cd nyssa-bench
uv sync --locked --python 3.12 --extra mujoco --extra reports
```

## Quickstart

Run three episodes of the inverted-pendulum task:

```bash
uv run nyssa run \
  --suite mujoco_control_v0 \
  --tasks mujoco_inverted_pendulum \
  --engine mujoco \
  --policy random \
  --episodes 3 \
  --seed 0 \
  --out runs/quickstart \
  --no-replay
```

Open `runs/quickstart/report.html` in a browser. The random policy is a control
for checking the evaluation pipeline; use your own policy for performance studies.
Remove `--tasks mujoco_inverted_pendulum` to run the whole MuJoCo control suite.

`--no-replay` lets you check the pipeline before setting up rendering. To record
videos, configure the host graphics libraries described in the
[installation guide](docs/installation.md#rendering-system-packages), then omit
that flag and choose a new output directory. Public result claims require replay
evidence and the relevant validity checks.

Discover the available configurations and commands:

```bash
uv run nyssa list-suites
uv run nyssa list-tasks
uv run nyssa list-policies
uv run nyssa list-stressors
uv run nyssa --help
```

### Python API

The same evaluation is available from Python:

```python
from nyssa_bench import PolicyRunner, Suite

suite = Suite.load("mujoco_control_v0").filter_tasks(["mujoco_inverted_pendulum"])
runner = PolicyRunner(
    policy="random",
    engine="mujoco",
    episodes=3,
    seed=0,
    out="runs/python_quickstart",
    capture_replay=False,
)
report = runner.evaluate(suite)
print(report.summary["success_rate"])
```

## Inspect and reuse a run

Each run keeps its measurements and the evidence used to produce them together.
Start with these files:

| Artifact | Contents |
| --- | --- |
| `report.html` | Metrics, failure summaries, and validation status |
| `metrics.json` | Aggregate metrics, uncertainty, and the metric vector |
| `episodes.json` / `episodes.jsonl` | Episode identities and recorded transitions |
| `failure_ledger.json` | Temporal failure events and supporting evidence |
| `stressor_manifest.json` | Requested conditions, application status, and backend evidence |
| `dataset_manifest.json` | Provenance, task contracts, and artifact hashes |
| `run.yaml` | Run configuration and evaluation settings |

Replay-enabled runs also include videos and replay pages. Recovery and
counterfactual studies add their own records. See the
[report guide](docs/reports.md) and [recovery workflows](docs/recovery_workflows.md).

Regenerate the report or export the quickstart episodes:

```bash
uv run nyssa report runs/quickstart
uv run nyssa export --run runs/quickstart --format jsonl
```

The [dataset export guide](docs/dataset_export.md) covers HDF5, RoboMimic,
Parquet, and the lightweight LeRobot format. For evidence handoff to a learning
system, use the [learning evidence export](docs/learning_evidence_export.md).

## Add your policy

Start with a runnable state-policy example and its contract:

```bash
uv run nyssa write-policy-example --kind state --out runs/policy_example
uv run nyssa conform-policy \
  --policy runs/policy_example/state_policy.py \
  --policy-contract runs/policy_example/state_policy_contract.json \
  --suite mujoco_control_v0 \
  --task mujoco_inverted_pendulum \
  --engine mujoco \
  --episodes 1 \
  --out runs/policy_example/conformance
```

A policy file exposes `create_policy()` or `PolicyAdapter` and returns an
object with `act(observation)`. The conformance check exercises metadata,
reset behavior, observations, actions, and a small rollout before a larger study.

Follow the [external policy quickstart](docs/external_policy_quickstart.md) to
adapt the example to your checkpoint. The [adapter reference](docs/policy_adapters.md)
covers the RoboMimic, LeRobot, diffusion, and VLA hooks. Their checkpoint and
runtime dependencies are installed separately.

For policies that predict multiple actions at once, use the
[policy history hook](docs/runner_lifecycle.md#policy-history) to observe each
control step between predictions. Keep scoring and replay collection in
separate evaluator hooks.

| Policy workflow | Guide |
| --- | --- |
| Load a local checkpoint and check its inputs | [LeRobot processors](docs/lerobot_local.md), [SmolVLA camera and state mapping](docs/smolvla_inputs.md) |
| Check how a policy executes an action sequence | [ACT chunks](docs/act_chunk.md), [Diffusion plans](docs/diffusion_trace.md) |
| Connect a model to LIBERO Spatial | [OpenVLA and OFT](docs/openvla_spatial.md), [OpenPI](docs/openpi_spatial.md), [GR00T](docs/groot_spatial.md) |
| Run inference on another host | [Remote episodes](docs/remote_episode.md) |
| Resume a sharded simulation evaluation | [Restartable evaluations](docs/resume_eval.md) |
| Compare checkpoints on the same tasks and seeds | [Checkpoint matrix](docs/checkpoint_matrix.md) |
| Check cube BC predictions against native inference | [RoboMimic parity check](docs/policy_tracks.md#robomimic-bc) |
| Fit a local insertion model from audited demonstrations | [PegInsertionSide](docs/learned_baselines.md#fit-a-local-insertion-model-for-peginsertionside-bc), [PlugCharger](docs/learned_baselines.md#fit-an-optional-plugcharger-insertion-model) |

## Run a study

Apply a built-in action-delay condition to the quickstart task:

```bash
uv run nyssa run \
  --suite mujoco_control_v0 \
  --tasks mujoco_inverted_pendulum \
  --engine mujoco \
  --policy random \
  --episodes 3 \
  --seed 0 \
  --stressor-config configs/stressors/action_delay_s05.yaml \
  --out runs/action_delay \
  --no-replay
```

Use the same task definitions and episode seeds across conditions. This small
run checks the stressor pipeline; a robustness study also needs a matched clean
condition, severity coverage, and uncertainty estimates.

| Study | Guide |
| --- | --- |
| Clean and shifted performance across stressor severities | [Stressor protocol](docs/stressor_protocol.md) |
| Verifier/recovery ablations and recovery-data collection | [Recovery workflows](docs/recovery_workflows.md) |
| Recovery versus continuation from the same state | [Counterfactual recovery](docs/counterfactual_recovery.md) |
| Policy comparisons with compatible evaluation contracts | [Policy comparison](docs/policy_comparison.md) |
| Prespecified checkpoint pass/fail decisions | [Policy regression gates](docs/policy_regression_gates.md) |
| Searching for failure boundaries | [Stress search](docs/stress_search.md) |
| Training and evaluating the included BC baselines | [Learned baselines](docs/learned_baselines.md) |
| Find combinations of disturbances that cause failures | [Failure discovery](docs/failure_discovery.md), [interaction search](docs/interaction_search.md), [adaptive curriculum](docs/adaptive_curriculum.md) |
| Review a regression with matched seeds or private cases | [Paired leaderboard](docs/paired_board.md), [private verification](docs/private_regression_verification.md) |
| Compare simulator findings with recorded robot data | [Bag alignment](docs/bag_alignment.md), [sim-to-real study](docs/sim_real_study.md) |

## Simulator support

Start with MuJoCo for the quickstart. Use ManiSkill for the manipulation
suite. Check [engine capabilities](docs/engine_capabilities.md) before
choosing a stressor, camera or recovery experiment.

| Engine | Scope | Setup |
| --- | --- | --- |
| MuJoCo | Gymnasium control tasks with installed-wheel smoke tests in CI | [Simulator CI](docs/simulator_ci.md) |
| ManiSkill | Manipulation tasks with planning and replay on compatible hosts | [Installation](docs/installation.md) |
| RoboCasa (experimental) | Two RoboCasa365 task mappings and subgoal timelines | [Scenes and assets](docs/robocasa365.md) |
| Genesis (experimental) | Headless Franka cube scene | [Scene setup](docs/genesis_pick.md) |

### Task-specific integrations

These experimental guides cover individual tasks and upstream environments.
Use each guide's setup and entry point. The guides identify which checks used
fixtures and which ran in the simulator.

| Task | Integration guides |
| --- | --- |
| Language and visual shifts | [LIBERO Spatial](docs/libero_spatial.md), [LIBERO Plus](docs/libero_plus.md), [CALVIN chains](docs/calvin_chain.md) |
| Manipulation | [Isaac Lab lift](docs/isaac_lift.md), [RLBench reach](docs/rlbench_reach.md), [RoboTwin handover](docs/robotwin_handover.md), [SIMPLER can task](docs/simpler_coke.md) |
| Locomotion and navigation | [HumanoidBench walking](docs/humanoid_walk.md), [Habitat PointNav](docs/habitat_pointnav.md), [AI2-THOR point goals](docs/thor_pointnav.md) |

### Runtime requirements

The project pins ManiSkill and PyTorch versions. GPU execution and replay need
a compatible native Linux host with CUDA and Vulkan. The installed-wheel
PickCube smoke passed three settled state-restoration checks and produced two
decodable replays with CUDA physics and rendering on an RTX 3090.
[Simulator CI run](https://github.com/hudson-frontier/nyssa-bench/actions/runs/50989598566)

Eight of the twelve [reference tasks](docs/reference_benchmark.md#candidate-task-set)
loaded, reset, stepped and rendered on the same GPU. The CPU audit covers nine
tasks, including PickClutterYCB with its [verified scene file](docs/reference_benchmark.md#install-the-verified-pickclutterycb-scene-file).
OpenCabinetDoor, OpenCabinetDrawer and TurnFaucet still need 117 distinct
processed PartNet models. The [asset inventory](docs/reference_benchmark.md#review-the-installed-task-and-robot-files)
checks installed files against the locked wheel and lists external dependencies.

Choose a complete dependency profile in the
[installation guide](docs/installation.md#canonical-environments).
Use `uv sync --inexact --extra <name>` when adding extras to an existing environment;
an exact sync can remove extras omitted from the command. The
[Docker guide](docs/docker.md) covers the repository's container definitions.

## Current evidence and limits

NyssaBench is under active development. The measurement implementation has
source and test evidence, while the reference benchmark, validated learned-policy
tracks, and predictive hardware studies still need their required result evidence.
The [claim evidence matrix](docs/claim_evidence.md) currently approves no headline
benchmark result pack.

### Check the reference candidate

Run both audits from a source checkout. Each writes JSON and HTML reports.
The current candidate exits with a nonzero status because evidence is missing.

```bash
nyssa audit-reference configs/reference/nyssa_reference_v0_1.json \
  --repo-root . --out build/reference-audit
nyssa audit-policy-tracks configs/policy_tracks/nyssa_policy_tracks_v0_1.json \
  --repo-root . --out build/policy-track-audit
```

| Question | What to check |
| --- | --- |
| Can a task distinguish success from inaction? | [Replay a known success and two matched controls](docs/reference_benchmark.md#replay-positive-and-negative-task-fixtures). Check whether the task ended on first success. |
| Can the delay affect the policy? | [Check proposed starts](docs/reference_benchmark.md#check-for-starts-that-end-during-the-delay) against training inventories and the initial zero commands before freezing a schedule. |
| Are validation and public test starts separate? | [Prepare public drafts](docs/reference_benchmark.md#public-validation-and-test-drafts) on disjoint ranges. Retain exclusions and leave hidden starts with the independent evaluator. |
| Which commands should the model learn? | [Audit planner demonstrations](docs/learned_baselines.md#collect-controller-aligned-reference-demonstrations) and keep requested and executed commands separate. |
| How many starts are needed? | [Plan a shared schedule](docs/policy_budget.md#size-the-shared-protected-schedule). The current three-task registry needs 300 starts per task. The other nine reference tasks need at least 100 each. |

The [reference release](https://github.com/hudson-frontier/nyssa-bench/issues/17)
requires independently reviewed splits, oracle and control runs, and two
learned policy families across all twelve tasks. The
[policy tracks](https://github.com/hudson-frontier/nyssa-bench/issues/16)
then pin that release and verify their paired evidence.

### Development pilots

Before comparing policies, match the simulator reset settings as well as
the starting observations. CPU PhysX can retain contact state between
episodes. Regenerate affected runs together after a reset change. The
[fixture guide](docs/reference_benchmark.md#replay-positive-and-negative-task-fixtures)
lists the tasks that rebuild their scenes. On PullCubeTool, inspect grasp
and contact evidence before interpreting a distance-based success as tool use.

The original [PickCube pilot](https://github.com/hudson-frontier/nyssa-bench/issues/153)
compares two checkpoints on ten clean and ten delayed starts. Both failed on
every start, so the comparison remains inconclusive. The
[Diffusion pilot](docs/diffusion_trace.md) checks checkpoint identity, commands,
and replay evidence on three ManiSkill tasks. Authorized reviewers can use its
[private evidence archive](https://github.com/hudson-frontier/nyssa-bench-evidence/releases/tag/diffusion-pilot-152-v1).
Predicting performance on a physical robot requires
[matched hardware trials](docs/hardware_calibration.md).

[Run validation](docs/validation_protocol.md) checks completeness and recorded
evidence. [Benchmark audits](docs/benchmark_validity.md) check the evaluation
design, including leakage and shortcuts. The
[Phase 1 credibility gate](docs/phase1_credibility_gate.md) records what evidence
is present and what is missing. A smoke test or passing adapter check does not
establish robot performance or real-world predictive validity.

NyssaBench owns evaluation and evidence contracts. World generation, scene
reconstruction, general policy training, and hosted products belong in external
projects that connect through those contracts. See the
[project scope](docs/project_scope.md) and
[Nyssa Evaluation Protocol](docs/nyssa_evaluation_protocol.md).

## Contribute

Bug reports, task contracts, simulator adapters, and policy integrations are
welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) for the validation requirements
and [API stability](docs/api_stability.md) before changing public contracts.

### Development checks

To add development tools to the quickstart environment and run the baseline checks:

```bash
uv sync --locked --inexact --extra dev
uv run pytest -q
uv run pre-commit run --all-files
```

Pull requests use conventional titles and squash merges after all applicable CI
checks pass.
The [automation guide](docs/github_automation.md) explains version PRs,
dependency updates, and the checks maintainers review before merging.

Report vulnerabilities through [SECURITY.md](SECURITY.md). This project follows
the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

Built by Hudson Frontier. Licensed under [Apache 2.0](LICENSE).
