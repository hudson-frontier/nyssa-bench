# Reference benchmark and protected splits

NyssaBench ships a **candidate**, not a validated benchmark release, at
[`configs/reference/nyssa_reference_v0_1.json`](../configs/reference/nyssa_reference_v0_1.json).
The candidate fixes the intended task and statistical scope while keeping every
uncollected artifact visible as missing evidence.

## Candidate task set

The 12 tasks use registered ManiSkill 3.0.1 environments:

| Mechanism | Tasks |
| --- | --- |
| Grasp and place | PickCube, PlaceSphere |
| Non-prehensile manipulation | PushCube, PushT |
| Stacking | StackCube |
| Contact-rich insertion | PegInsertionSide, PlugCharger |
| Articulated manipulation | OpenCabinetDrawer, OpenCabinetDoor, TurnFaucet |
| Clutter and distractors | PickClutterYCB |
| Multi-stage tool use | PullCubeTool |

These mappings follow the upstream [ManiSkill task inventory](https://maniskill.readthedocs.io/en/latest/tasks/).
Each entry embeds a complete NEP Task Contract and pins its executable Nyssa
TaskSpec by SHA-256. The ManiSkill container smoke verifies that all environment
IDs are registered. Registration is not solvability evidence.

The adapter passes the task's `robot` to ManiSkill by default. The nested
`success.robot_uids` setting takes precedence, followed by an explicit
`NYSSA_MANISKILL_ROBOT_UIDS` override. The adapter rejects a runtime robot or
controller that differs from the requested configuration. StackCube,
PegInsertionSide, and PlugCharger use `panda_wristcam`. PushT uses `panda_stick`
with six action dimensions. The cabinet tasks request `fetch` as required by
their upstream environment. The two cabinet tasks and TurnFaucet are blocked
on processed PartNet assets.

The CPU smoke below uses ManiSkill 3.0.1, Gymnasium 1.4.0, and Mesa Vulkan.
It resets each available task at logical seed `10000000000` and steps a zero
action through `pd_ee_delta_pose`. The observed action bounds are `[-1, 1]`
for each dimension. The three wrist camera tasks also expose `hand_camera`.

| Task | Declared robot | Observed robot | Action dimensions |
| --- | --- | --- | --- |
| PickCube | `panda` | `panda` | 7 |
| PlaceSphere | `panda` | `panda` | 7 |
| StackCube | `panda_wristcam` | `panda_wristcam` | 7 |
| PushCube | `panda` | `panda` | 7 |
| PushT | `panda_stick` | `panda_stick` | 6 |
| PegInsertionSide | `panda_wristcam` | `panda_wristcam` | 7 |
| PlugCharger | `panda_wristcam` | `panda_wristcam` | 7 |
| OpenCabinetDrawer | `fetch` | Cabinet assets required | — |
| OpenCabinetDoor | `fetch` | Cabinet assets required | — |
| TurnFaucet | `panda_wristcam` | Faucet assets required | — |
| PickClutterYCB | `panda` | `panda` | 7 |
| PullCubeTool | `panda` | `panda` | 7 |

### Review the installed task and robot files

With the pinned ManiSkill wheel installed, supply a local copy of the wheel
from `uv.lock`. The command works offline and writes a new review file.

```bash
python -m scripts.inventory_maniskill_assets /path/to/mani_skill-3.0.1-py3-none-any.whl \
  --out installed-assets.json
```

The inventory compares the wheel size and SHA-256 with the lockfile and
checks the installed bytes of selected task modules, robot descriptions,
referenced meshes, table geometry, license files and PartNet sampling lists.
It records package-relative names and per-task digests. The drawer sampler
uses 25 model IDs. Its registered download group covers 57 cabinet IDs,
including all 42 door IDs. TurnFaucet needs 60 more IDs.

The inventory lists external sources separately. Review their actual
contents, licenses, partition assignments and the terms for bundled assets
before accepting provenance. The report leaves review pending.

### Run the configuration audit

To reproduce the configuration audit with the installed ManiSkill extra, run:

```bash
python -m mani_skill.utils.download_asset -y partnet_mobility_cabinet
python -m mani_skill.utils.download_asset -y partnet_mobility_faucet
python -m mani_skill.utils.download_asset -y PickClutterYCB-v1
NYSSA_MANISKILL_SIM_BACKEND=physx_cpu NYSSA_MANISKILL_RENDER_BACKEND=cpu \
  python scripts/audit_maniskill_reference.py --render --out build/maniskill-reference-runtime.json
```

The audit writes all 12 rows even when some assets are missing and exits with
status 1 if any task cannot reset, step, or render as requested. The PartNet
archives are affected by the [upstream asset outage](https://github.com/mani-skill/ManiSkill/issues/1489).

The PartNet check follows the pinned loader's preference for
`mobility_cvx.urdf` over `mobility_fixed.urdf`. It checks the articulation
XML and the presence of each referenced mesh in the model directory.
This catches incomplete installations before selecting a random model.
Archive provenance and the live simulation checks are still required.
The drawer registration requires the combined cabinet group of 57 models,
even though the task samples only the 25 drawer IDs. The door task samples
42 IDs and TurnFaucet samples 60. Together they require 117 distinct models.

### Install the verified PickClutterYCB scene file

If the original download times out, use the [CenterGrasp YCB scene archive](https://github.com/robot-learning-freiburg/CenterGrasp#data-download).
Its `ycb_train_5k.json.gz` matches the checksum in
[ManiSkill 3.0.1's asset catalog](https://maniskill.readthedocs.io/en/latest/_modules/mani_skill/utils/assets/data.html).
Use ManiSkill's separate, official YCB object download for the meshes.

```bash
python -m mani_skill.utils.download_asset -y ycb
mkdir -p build/clutter-assets
curl --fail --location --output build/clutter-assets/maniskill_ycb.tar.gz \
  https://centergrasp.cs.uni-freiburg.de/download/maniskill_ycb.tar.gz
tar -xOzf build/clutter-assets/maniskill_ycb.tar.gz \
  maniskill_ycb/pick_clutter/ycb_train_5k.json.gz > build/clutter-assets/ycb_train_5k.json.gz
(
  cd build/clutter-assets
  echo '70ec176c7036f326ea7813b77f8c03bea9db5960198498957a49b2895a9ec338  ycb_train_5k.json.gz' | sha256sum -c -
) &&
  install -D build/clutter-assets/ycb_train_5k.json.gz \
    "${MS_ASSET_DIR:-$HOME/.maniskill}/data/tasks/pick_clutter/ycb_train_5k.json.gz"
```

The CPU audit with these inputs passed load, reset, step, and RGB rendering on
nine of twelve tasks. The recovered scenes are the upstream training collection.
Protected split provenance and oracle solvability require separate validation.

Reference actions must match the live Box shape and bounds. The result pack
records the live simulator configuration and distinguishes first success from
final success. `terminated_on_first_success` identifies a terminal first
success, after which later failure could not be observed. Runtime checks and a
neutral action do not establish a positive outcome or policy solvability.

### Replay positive and negative task fixtures

Use audited training bundles from the [planner collector](learned_baselines.md#collect-controller-aligned-reference-demonstrations).
Run on the original CPU PhysX backend with the same asset installation.

```bash
NYSSA_MANISKILL_SIM_BACKEND=physx_cpu NYSSA_MANISKILL_RENDER_BACKEND=cpu \
  python -m scripts.check_maniskill_outcomes build/push-cube build/stack-cube \
  --out build/fixture-outcomes.json
```

The check selects the lowest accepted training seed in each bundle and
executes its recorded commands. It resets separate environments on that
start for zero-action and random controls. The report preserves every
success flag, the zero-based first success step, the final result and
whether the environment terminated on first success. An early fixture
endpoint also leaves later failure unobserved when the teacher chose to
stop before the environment terminated. The check fails if the fixture
trace changes, a control succeeds at any point or reset identity differs.
Keep the file local. It contains training starts and cannot qualify a
protected oracle or estimate a policy's success rate.

On CPU PhysX, Nyssa rebuilds the PickCube, PushCube, StackCube, PushT,
PlaceSphere, PlugCharger and PullCubeTool scenes at episode reset.
The pinned simulator can otherwise report a stale
grasp on the first observation or produce different contact responses on
subsequent steps despite identical starts. The run records the reset option
alongside the live simulator configuration. Use the same reset settings for
both conditions and regenerate affected evidence together. The training
collector requests a fresh scene for these tasks as well.

PullCubeTool's native success check uses the planar distance from the cube
to the robot base. A success can occur without grasping the tool. Retain
such control outcomes and check the grasp and interaction trace separately
before interpreting a success as evidence of multi-stage tool use.

### PegInsertionSide scoring

The pinned simulator checks the peg head in the hole frame after each
command. The axial coordinate must be at least −15 mm. Each transverse
coordinate must fall within the hole radius, including the boundaries.
The reference audit recomputes this test on every step and checks the
final verdict. Grasp and alignment estimates are diagnostics only.

The adapter records the unperturbed hole radius in step information.
An older run can supply the fixed radius through its original observation
when no observation noise was applied. Noisy runs require the unperturbed
measurement. The policy receives no new observation fields.

### PickClutterYCB scoring

The `nyssa-maniskill-clutter-placement-v1` predicate uses ManiSkill's selected
target entity and goal position. In world coordinates, the target origin must
stay within 3.5 cm of the goal and move no faster than 5 cm/s for five
consecutive control steps. Reset starts the count at zero. Losing either
condition resets the count. The episode scores the final step at the task's
150-step horizon and records earlier success separately without ending on it.
The adapter records the target identity, position, goal, velocity and streak
as privileged scoring evidence in step info. Missing or changed target
metadata makes the episode unscorable. The policy observation carries none of
the extra scoring fields.
For this pinned state observation, each policy input contains nine joint
positions and nine velocities. The planner audit, training inventory and
reference evaluator reject extra fields in the state. The ManiSkill importer
keeps simulator state outside the policy input and checks the final outcome
against the last of 150 recorded step verdicts. An imported demonstration
alone cannot establish the placement score. Keep the actor recordings and
scoring trace for independent verification.
At reset, the adapter hashes the selected target, goal and scene object poses
separately from the policy observation. Protected replay comparisons use both
digests because the clutter policy observation omits this task state.

The reference audit checks the placement rule against the task contract.
It recomputes distance, speed and the stability count from all 150 recorded
positions and velocities. Each step's verdict must agree with the trace,
including any temporary success before a drop. Missing scoring evidence,
a changed goal or an inconsistent verdict invalidates the run.

The native diagnostic uses two official YCB object meshes and a local one-scene
fixture. It places the target through simulator state to test the predicate
and then drops it. This is a test of the scoring path, not a policy rollout or
a replacement for the original clutter episode list. The benchmark retains
PickClutterYCB with the recovered scene file. Independent review still applies
to its scoring traces and policy rollouts.

```bash
NYSSA_CLUTTER_FIXTURE_OUTPUT=build/clutter-predicate \
  python -m pytest -q -s tests/test_maniskill_clutter.py
python -m scripts.verify_clutter_fixture build/clutter-predicate
```

The second command runs offline with the video dependencies. It recomputes the
outcome from each recorded world position and velocity, checks the streak and
reasons, and decodes all seven RGB frames. Frame 0 shows the target outside
the goal. Frame 5 is the first stable placement. Frame 6 records the drop and
a false final outcome. The verifier emits hashes for the reviewed trace and
replay. Use the same local artifacts for visual review.

Use `python -m scripts.verify_clutter_action_replay <bundle-directory>` for
an action-driven positive replay and its same-start zero-action control from
the original scene collection. The verifier checks pinned hashes, bounded
commands, score and pose agreement, matching initial scene digests, and
distinct videos with 151 frames each. A placement can be lost after five
stable steps, so only a complete 150-step recording yields a final verdict.
Use `--allow-partial` to inspect shorter historical examples. The verifier
reports the first stable step and leaves both final outcomes null for these
diagnostics. Independent review and the committed split runs remain required.

## Split contract

Before constructing the public training inventory, reopen the planner
collection audits with the dataset extra installed.

```bash
python -m scripts.inventory_reference_training \
  configs/reference/nyssa_reference_v0_1.json \
  build/peg-train-a build/peg-train-b --out build/training-review.json
```

The local review file lists attempted starts, accepted trajectory identities,
recording hashes, action hashes and tasks without evidence. Each accepted
recording must explicitly identify its training partition and match the
reference robot, controller and horizon. Overlap checks include failed
collection starts. Keep this review file separate from public commitments.
The collector copies the reference asset contract into each plan. A pending
license or held-out asset label requires provenance review before approval.
The inventory preserves those labels and cannot certify a release.

To prepare draft training files for the evaluator, use a new local directory.

```bash
python -m scripts.prepare_reference_training \
  configs/reference/nyssa_reference_v0_1.json \
  build/peg-train-a build/peg-train-b --out build/training-review
```

The command reopens the original bundles. It lists every attempted start in
`initial_states.json` and only accepted recording groups in
`demonstrations.json`. Each accepted group records its `task_id`,
`episode_seed`, `recording_sha256` and `trajectory_group`. Keep `sources.json` and
`review.json` local for provenance review. The latter includes the file hashes,
item counts, missing tasks and batches requiring asset review. The draft
omits missing tasks, so an incomplete schedule cannot pass the commitment
check. No benchmark file or protected partition is modified.

Every train, validation, public-test, and hidden-test split independently
commits five dimensions:

- assets;
- initial states;
- poses;
- task variants;
- demonstrations and training sources.

Each dimension has an item count, SHA-256 content commitment, and `pending` or
`committed` status. Public committed dimensions must point to a hash-matching
artifact. Hidden-test dimensions must never contain a path. Hidden splits also
require an independent evaluator, unpublished contents, protection enabled,
clean contamination status, unique hashes, and acyclic lineage.

The committed candidate intentionally uses `pending` commitments. Its hashes
are placeholders generated from labels and cannot be promoted. Real split
contents must be created privately, committed cryptographically, and audited
before changing the benchmark status to `release`.

The validator rejects generated placeholder digests on committed dimensions,
verified assets and released task lineage. Verified assets also need a
nonempty identity and license in place of the pending audit label.
These checks catch accidental promotion. An independent reviewer must still
verify the actual source files, license terms and separation of the splits.

## Evidence requirements

`nyssa audit-reference` validates native evidence rather than trusting status
text. A release requires all of the following:

- 12–20 hash-pinned TaskSpecs and NEP Task Contracts;
- verified per-task asset identity, license, and content provenance;
- execution-verified success semantics for every simulator task;
- clean commitments for every split dimension;
- one oracle solvability artifact per task with at least 100 episodes and at
  least 80% success;
- clean zero-action and random control evidence on the same starts;
- passing RunValidity and BenchmarkValidity inside every oracle artifact;
- passing shortcut, leakage, input-ablation, statistical-precision,
  paired-design, rank-stability, and hidden-test audits in each result;
- complete evidence from at least two distinct learned policy families;
- full task coverage by each learned-policy result;
- paired seeds, a worst-case target success interval width of 0.2, and 5,000
  paired bootstrap resamples.

Oracle and learned-policy evidence records for a release include
`run_fingerprints`, a list of repository-root-relative `path` and `sha256`
objects. Generate each fingerprint with `nyssa regression-fingerprint` and
put it alongside or above its run directory in the evaluator workspace.
Each learned evidence record also includes a `training_provenance` reference
with `path` and `sha256` for its `nyssa-policy-training-provenance-v1`
artifact. The audit compares its checkpoint, preprocessing, and datasets with
the policy contract and checks the training seeds against the private schedule,
including aliases under ManiSkill's simulator seed mapping.
When a source names the reference training split, both protected launchers
and release audits also check the exact logical seeds against its public
initial-state inventory. Every listed seed must belong to a named task
and every named task must have at least one listed training start. Use
the exact `<recording_sha256>/<trajectory_group>` strings from that split
for `demonstration_ids`. Each ID must resolve to one accepted trajectory on
a declared task and seed. Every named task must contribute a trajectory.
The seed list may include unsuccessful attempts for exclusion purposes.
Use separate source records for external datasets. Regenerate older training
inventories that omit episode seeds before pinning the files.
The policy-track report publishes the count of distinct training seeds
and omits the seed list.
For each solvability artifact, `negative_controls` maps the control IDs
declared by the design to their pinned run fingerprints. Use the built-in
`zero_action` and `random` adapters. For each control, the independent evaluator
can run one task from the reference suite directly on all its committed starts,
including tasks outside the policy track registry.

```bash
nyssa run --suite nyssa_reference_manipulation_v0_1 --tasks maniskill_stack_cube \
  --engine maniskill --reference-control --policy zero_action \
  --protected-reference /private/evaluation/reference.json \
  --protected-starts /private/evaluation/initial_states.json \
  --evidence-root /private/evaluation --out /private/evaluation/stack-cube-zero \
  --benchmark-validity /private/evaluation/benchmark_validity.json
```

Keep the run and its fingerprint in the private evaluator workspace, because
both record the episode starts. The evaluator reopens each run, checks its
start observations against the oracle, and reproduces the control actions
from the recorded action space and seed. For each task, the evaluator also
recomputes the BenchmarkValidity shortcut audit from the pinned negative
controls. Each trivial policy must succeed on at most 5% of starts, the
default BenchmarkValidity limit. A stronger oracle or a passing summary
cannot offset a failing control. The report includes aggregate control
rates and denominators without episode identifiers. Review individual
successes for shortcuts even when their rate is below the limit.

For a clean reference oracle on any task, including the three registry tasks, use
the same private schedule and replace the control arguments with
`--policy /private/evaluation/oracle.py --reference-oracle-contract /private/evaluation/oracle.json`.
The NEP policy contract pins the implementation and preprocessing identities,
controller, bounds, and single-action horizon. The oracle must expose those
identities and provide each action through the normal runner. Retain the run
fingerprint in the solvability artifact alongside the two negative controls.
Each run must retain its original reference role. The reference audit
checks the negative control's adapter and implementation identity, robot,
controller and horizon. An untyped result or a policy-track binding cannot
stand in for the reference launch record.
`audit-reference` reopens the pinned packs, checks the protected split and
live task configuration, and counts distinct starts per task. Oracle
coverage and success are recomputed from the clean episode files. Learned
packs must pair clean and shifted starts across every task. Result
packs include the native validity reports, failure ledgers, and pinned
replays. Keep those files inside the authorized evaluator workspace.

For a learned family with task-specific checkpoints, use
`nyssa-reference-task-routed-policy-v1` in the learned evidence artifact.
Set `policy_family` and provide a `tasks` mapping whose keys are all reference
task IDs. Each entry contains its own `policy_contract`, pinned
`training_provenance`, and `run_fingerprints` for its clean and shifted runs.
All entries must use the same shift and match the other family's reset
observations. Each task can declare its own action dimensions and horizons.

Run each task with `nyssa run --reference-learned-contract <contract.json>
--reference-training-provenance <training.json>` alongside the usual suite,
task filter, policy adapter, and private schedule arguments. Supply
`--stressor-config` for the shifted run. The launcher checks training seed
separation across the entire protected schedule before loading the policy.
The auditor checks that the pinned training inventory matches the digest
recorded at launch. Both shared checkpoints and task-specific checkpoints
must use protected reference learned runs. Each run must match the declared
controller, action dimensions, bounds, prediction horizon and execution
horizon. A policy-track run alone does not bind the reference training
inventory.
The recorded live horizon must equal the task contract. A task that scores
the final step and disables success termination requires the full horizon
in its episode evidence. In shifted runs the
declared stressor IDs must be supported by each task, and the applied
stressors and requested parameters must match the run configuration. For
action delay the audit also reconstructs the delayed command for each step
and requires observable delay after the zero-action warm-up.

### Check for starts that end during the delay

Before freezing a schedule, the evaluator can run the registry's zero-command
prefix on a proposed list of starts. A PickCube goal close to the initial
cube pose can pass the native success check before any requested action
reaches the controller. Use the intended simulator backend and a local
JSON array of logical seeds for one task.

```bash
python -m scripts.check_delay_warmup configs/policy_tracks/nyssa_policy_tracks_v0_1.json \
  --task maniskill_pick_cube --starts /private/candidate-pick.json \
  --training-bundle build/pick-train --training-bundle build/sphere-train \
  --out /private/pick-warmup-report.json
```

By default the command checks tasks in the policy registry subset. Use
`--scope reference` to check another ManiSkill task that declares action
delay in the pinned reference. For example, pass `--task maniskill_push_t`
with a separate PushT schedule and output path. This uses the same delay
condition and leaves the three-task policy registry unchanged.

Repeat `--training-bundle` for every training source in the comparison.
This reopens the audited recordings and excludes all attempted training
starts across tasks, including failed attempts and simulator seed aliases.
Overlap aborts the check before an environment is created. The v2 report
records the training audit hashes and distinct logical start count. An
empty audit list means that training overlap was not checked.

The command counts starts with any success, termination or truncation in
the initial delay interval. It checks every supplied start and never edits
the schedule. Exit code 2 with a report indicates flagged starts. A failure
before the report is written requires investigation. Keep all inputs and
logs local. The report contains counts and file digests. Predeclare how to
handle these cases before running policies, retain any exclusions and
report the resulting population. Never filter an already committed schedule
or remove failures after evaluating a policy.

### Public validation and test drafts

To prepare new public schedules before running policies, supply the complete
set of audited training bundles. Choose a fresh range and a reserve per
partition before screening. Keep all outputs local for review.

```bash
python -m scripts.prepare_reference_public_starts \
  configs/policy_tracks/nyssa_policy_tracks_v0_1.json \
  build/pick-train build/sphere-train --first 800000000 --reserve 16 \
  --out build/public-start-review
```

The command uses two disjoint consecutive blocks. Each contains the reference
episode minimum plus the reserve. Any overlap with an attempted training
start, including a simulator seed alias, aborts before screening. Each task
uses the first eligible starts from the validation block and then the public
test block. The local `review.json` lists warm-up exclusions, shortfalls,
missing tasks and draft file digests. A shortfall leaves only the report.
Tasks absent from the training inventory are omitted from both drafts.
Rerun after adding missing tasks or changing the simulator. The command
does not read a private schedule, edit commitments or approve a partition.

### Protected commitments

For release audits, pass `--protected-starts /private/initial_states.json`
to both `audit-reference` and `audit-policy-tracks`. The evaluator's JSON
contains `format: nyssa-protected-initial-states-v1`, the hidden `split_id`,
and `task_seeds`, a mapping of every reference task ID to its approved
logical seeds. Commit the exact file bytes to the hidden `initial_states`
dimension by SHA-256 and use the total number of task/seed entries for its
item count. Keep the schedule outside public source and published bundles.
Place `assets.json`, `poses.json`, `task_variants.json` and
`demonstrations.json` next to the private schedule. Each file has
`format: nyssa-private-split-inventory-v1`, the same `split_id`, the
corresponding `dimension`, and an `items` array. Commit each file's exact
bytes and array length to its dimension. Release audits and protected track
preflight reopen these files and verify their digest, identity and count.
Each entry must be a unique non-empty JSON object with finite values. Object
key order has no effect on duplicate detection.
The audit reports commitment digests and counts without including the
private inventory paths or contents.

Use `nyssa-public-split-inventory-v1` for each corresponding public file.
Keep the same `split_id`, `dimension` and `items` structure, with the ID of
the public split. The commitment builder, protected run preflight and release
audit reject overlap between public and protected inventories. They compare
the following identities even if labels, task IDs or other metadata change.

- Each asset requires a lowercase SHA-256 digest in `sha256` for its content.
  In the evaluator's private inventory, each verified task asset must have
  a matching `asset_id`, `asset_version`, `license_id` and digest. List an
  asset shared by multiple tasks once. These fields connect the reviewed
  contract to the exact inventory entry. Checking them does not establish
  that the license permits redistribution.
- Each demonstration requires the recording's lowercase `recording_sha256`
  and a top-level `trajectory_group` such as `traj_12`. Different trajectories
  in one recording are distinct. Reusing a trajectory across public splits
  also fails. The training review command writes these fields.

For poses and task variants, the comparison uses the entire entry with
sorted keys. Keep split labels in the envelope. Independent review must still
check for re-encoded recordings, equivalent poses and renamed variants.
All fields remain covered by the file commitment, including metadata.

Once the public inventories are committed, the independent evaluator
can build the hidden split record from the five private files.

```bash
nyssa commit-reference-split reference.json --repo-root . \
  --protected-starts /private/initial_states.json --out hidden-commitment.json
```

The command checks the private inventory formats, coverage, and separation
from public starts. It writes a new split record with exact byte hashes and
counts. It rejects changed commitments and existing output files. Include
the record in the candidate after review. A newly committed split needs an
independent contamination audit before it can be marked clean.

When the policy tracks will share the protected starts, pass
`--track-registry /path/to/candidate-registry.json` to the same command.
Use a registry that pins the input candidate and its current hidden split.
The check runs before writing anything. It verifies equal, evenly divisible
blocks for every task in the registry and checks the reference precision
floor on the other tasks. It never prints the private starts. Update the
registry pins after reviewing and freezing the reference.

The [paired budget](policy_budget.md) gives the minimum starts per task.
For the current candidate, each of the three cube tasks needs 300 starts
to fill three 100-episode runs. Each remaining task needs 100 starts. Use
the same starts across policies and paired conditions.

For the train, validation, and public-test initial-state dimensions, use
`nyssa-public-initial-states-v1` with the same `split_id` and `task_seeds`
structure. The release audit reopens all three artifacts, checks their item
counts, and rejects per-task overlap between any of the four partitions.
Inventories must have unique JSON keys. ManiSkill seed aliases are checked
using the actual simulator seed. A ManiSkill training start must also be
absent from every protected ManiSkill task, matching the learned-policy
provenance check. Sharing a start across tasks within the same partition
is still allowed.
RunValidity checks the exact scheduled starts in order for each task. The
same task must use those starts in every paired condition.
The audit checks the digest, rejects simulator seed aliases, and checks that
each clean run set covers every committed start for its tasks. Paired
shifted evidence must cover the same starts. The schedule check exposes no
schedule paths or seed values.

Keep complete conformance reports for policy track evaluation. Diagnostic
and release audits check both repetitions of each probe seed (0 and 1).
The recorded observation modalities, predicted shape, live bounds, step
checks and reset evidence must agree with the policy contract and summary.
For a policy exposing a committed window, both the prediction and its
executed slice must have digests.

Policy track evaluation requires the committed reference and the evaluator's
start inventory. Use `--track-diagnostic` for development runs. Run protected
evaluation inside the independent evaluator's workspace.

```bash
nyssa run --suite nyssa_reference_manipulation_v0_1 \
  --track-registry /private/track-registry.json --track robomimic_bc \
  --evidence-root /private \
  --protected-reference /private/reference.json \
  --protected-starts /private/initial_states.json \
  --seed "$PRESPECIFIED_RUN_SEED" --track-condition clean --out /private/clean
```

The registry pins the reference manifest. The reference pins the private
schedule by file digest and count. Before starting a protected run, the runner
reopens the public initial-state inventories under the evidence root and
checks for overlaps with the private schedule. For each task, it sorts the
committed starts and assigns equal consecutive blocks in the registry's declared run-seed
order. All track tasks need equal counts and each block must meet the episode
minimum. Repeat with `--track-condition shifted` and a separate output directory
to use the identical starts. Keep both result packs private because the episode
records include logical and simulator seed identities.
Protected runs also bind their parsed TaskSpecs by digest. The CLI checks the
suite's loaded task definitions against the reference's pinned TaskSpec files.
Both release audits verify these digests in the archived run metadata.
Before a learned run starts, Nyssa verifies the pinned provenance under the
evidence root and rejects overlap between its training seeds and the entire
protected schedule for the committed engine, including distinct logical seeds
that alias in ManiSkill. The policy-track audit repeats both checks when it
opens submitted result packs.
The runner records an observation digest before applying episode stressors.
For PickClutterYCB it also records the privileged reset-state digest.
The protected learned-policy audits require matching digests for paired starts
and reject result packs that omit them.
The audit also binds reset options, physics backend, control rate, horizon,
robot, controller and simulator seed to each observed start. These settings
must match across the reference controls and learned models, as well as
across the protected policy tracks. The comparison stays inside the evaluator.
The reference audit also compares these digests across learned families and
requires the same shifted condition for each family.
Protected oracle evidence must record matching reset digests for every task
and seed used by the learned families.

The 100-episode design is a prespecified starting point based on worst-case
Wilson interval width. It must be recomputed from pilot variance before the
final experiment. A fixture passing this validator does not establish that the
real benchmark is powered.

Use the [paired policy budget](policy_budget.md) to measure resource use,
inspect pilot variance and check the planned confidence interval width.
The budget check compares episode indices, logical and simulator seeds,
initial observations and the live simulator configuration across conditions
and tracks. Recollect all tracks when a reset setting changes. Matching
initial observations alone cannot establish equivalent contact behavior.

## Commands

Regenerate and verify the candidate after changing a task:

```bash
uv run python scripts/generate_reference_candidate.py
uv run python scripts/generate_reference_candidate.py --check
```

Audit the current evidence state:

```bash
uv run nyssa audit-reference \
  configs/reference/nyssa_reference_v0_1.json \
  --repo-root . \
  --out build/reference-audit
```

Exit code `0` means a declared release has complete valid evidence. Exit code
`2` means the report was generated but release evidence is missing. Invalid or
tampered inputs fail. The current candidate reports 12 passing task contracts
and 57 missing asset, success-semantics, split, oracle, and learned-policy checks.

Run the executable suite only after installing ManiSkill and its assets:

```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
uv run nyssa run \
  --suite nyssa_reference_manipulation_v0_1 \
  --engine maniskill \
  --policy random \
  --episodes 1 \
  --out benchmark_results/reference_registration_smoke \
  --capture-replay
```

Random is only a pipeline control. It cannot satisfy oracle solvability or the
learned-policy requirement.

## Promotion boundary

Do not place hidden values, private asset lists, held-out poses, or evaluator
secrets in generated configs, run manifests, logs, or release bundles. Only
content hashes and counts may cross the hidden-test boundary.

The claim matrix keeps `compact_reference_benchmark` at `planned` until a
release-ready report and immutable result packs exist. The Phase 1 credibility
gate consumes the release report directly; a candidate report cannot satisfy
Gate B.
