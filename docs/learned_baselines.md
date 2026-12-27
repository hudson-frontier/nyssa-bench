# Learned Baselines

NyssaBench includes lightweight repository-local behavior-cloning models and
RoboMimic integration. These baselines validate data, checkpoint, routing, and
evaluation contracts. They are not automatically strong robot policies.

## Baseline Matrix

| Model | Checkpoint format | Observation | Action behavior | Intended use |
| --- | --- | --- | --- | --- |
| Linear BC | `nyssa-linear-bc-v1` | Deterministic fixed-length numeric flattening | Environment-space output padded/truncated and clipped | Fast pipeline smoke |
| KNN BC | `nyssa-knn-bc-v1` | Same flattening with standardized features | Weighted neighbor action, padded/truncated and clipped | Non-parametric smoke/baseline |
| Sequence KNN BC | `nyssa-sequence-knn-bc-v1` | Same flattening | Returns an environment-space action chunk | Action-sequence pipeline validation |
| RoboMimic BC | upstream `.pth` plus Nyssa task manifest | Validated fixed-length flat observation | Strict normalized `[-1, 1]` output denormalized to live bounds | Stronger external IL baseline |

Flat preprocessing recursively collects numeric values from `observation.raw`
in sorted key order, removes top-level simulator-state payloads, then truncates
or zero-pads to `feature_dim`. This representation is deterministic but loses
structure and is not a substitute for image/language preprocessing.

Repo-local BC uses permissive action fitting. A checkpoint action is padded or
truncated to the live action size and clipped. Treat action-contract mismatches
as invalid even when this compatibility behavior lets a smoke run continue.

## Data Requirements

Training episodes must contain task IDs, live observations, actions, and action
space contracts. Keep controller/control mode, robot, observation mode, and
action units identical between collection and evaluation.

By default `train-task-bc` and `export-task-robomimic` use successful episodes
only. `--include-failures` changes the training distribution and must be
justified; rejected or failed actions are not automatically corrective targets.

Official ManiSkill Panda motion-planning demonstrations use `pd_joint_pos`.
Evaluate checkpoints trained from them on `maniskill_planner_bc_v0`, not the
end-effector-delta `maniskill_manipulation_v0` suite.

## End-To-End Task-Routed Sequence BC

Assume state-aligned planner demonstrations have been imported under:

```text
benchmark_results/maniskill_manipulation_v0_planner_state_demos
```

Train one sequence checkpoint per task:

```bash
uv run nyssa train-task-bc \
  benchmark_results/maniskill_manipulation_v0_planner_state_demos \
  --out-dir checkpoints/maniskill_sequence_bc_by_task \
  --model sequence-knn \
  --feature-dim 512 \
  --knn-k 1 \
  --action-horizon 16
```

Use a held-out run seed for a one-episode pipeline smoke. The action horizon
declares the returned chunk; the execution horizon commits four actions before
the next model call:

```bash
NYSSA_TASK_BC_DIR=checkpoints/maniskill_sequence_bc_by_task \
uv run nyssa run \
  --suite maniskill_planner_bc_v0 \
  --engine maniskill \
  --policy task_bc_policy \
  --episodes 1 \
  --seed 10000 \
  --policy-action-horizon 16 \
  --policy-execution-horizon 4 \
  --out runs/maniskill_sequence_bc_smoke \
  --no-replay
```

After the smoke succeeds, run the held-out evaluation with replay evidence:

```bash
NYSSA_TASK_BC_DIR=checkpoints/maniskill_sequence_bc_by_task \
uv run nyssa experiment \
  --suite maniskill_planner_bc_v0 \
  --engine maniskill \
  --policies task_bc_policy \
  --seeds 10000 10001 10002 \
  --episodes 100 \
  --policy-action-horizon 16 \
  --policy-execution-horizon 4 \
  --out benchmark_results/maniskill_sequence_bc_heldout \
  --capture-replay
```

Verify that no resulting episode seed appears in the training source. Repo-local
JSON BC does not enforce this automatically. Record the source manifest,
training seeds, feature dimension, checkpoint hashes, and evaluation seeds in
the experiment notes/policy metadata.

Missing task checkpoints fail by default. `NYSSA_TASK_BC_MISSING=zero` is only a
diagnostic pipeline fallback and cannot support a learned-policy claim.

## Train BC

### Collect official ManiSkill demonstrations

On a host with the ManiSkill motion-planning dependencies installed, collect
and import demonstrations in one command:

```bash
uv run nyssa collect-maniskill-demos \
  --env-ids PickCube-v1 PushCube-v1 StackCube-v1 \
  --num-traj 100 \
  --raw-dir demos/maniskill_motionplanning_raw \
  --out benchmark_results/maniskill_manipulation_v0_planner_demos
```

The command runs ManiSkill's Panda motion-planning example and imports the
generated HDF5 files. Override its generator with `--command-template` or
`NYSSA_MANISKILL_DEMO_COMMAND` when an upstream version needs a different
command. Templates accept `{python}`, `{env_id}`, `{task_id}`, `{num_traj}`,
`{raw_dir}`, and `{raw_task_dir}`. Observation coverage requirements still apply
before using the imported data for training.

Keep each ManiSkill HDF5 recording with its JSON sidecar. The importer records
the original file hashes, episode seed, controller and robot when the sidecar
declares them. Replay checks the recorded controller against the task contract.
The official Panda planner produces `pd_joint_pos` actions. Convert and verify
these trajectories before replaying them under `pd_ee_delta_pose`, even when
both controllers accept seven values. Legacy files without controller metadata
are useful for diagnostics and cannot establish a verified control mapping.

### Collect controller-aligned reference demonstrations

Run the following from the repository root with ManiSkill 3.0.1, NumPy 1.26,
and the [motion-planning dependencies](installation.md).
The collector pins PhysX CPU, the reference robot and controller,
the reference horizon, and 20 Hz control.

| Task | Solver | Source and replay controllers | Robot |
| --- | --- | --- | --- |
| PickCube | Nyssa scripted Cartesian route | `pd_ee_delta_pose` | `panda` |
| PushCube | Nyssa scripted Cartesian route | `pd_ee_delta_pose` | `panda` |
| StackCube | Nyssa scripted Cartesian route | `pd_ee_delta_pose` | `panda_wristcam` |
| PushT | Bounded rollout planning with ManiSkill PPO | `pd_ee_delta_pose` → `pd_ee_delta_pose` | `panda_stick` |
| PegInsertionSide | Cartesian grasp, alignment, and insertion | `pd_ee_delta_pose` → `pd_ee_delta_pose` | `panda_wristcam` |
| PickClutterYCB | Privileged Cartesian grasp and placement | `pd_ee_delta_pose` | `panda` |
| OpenCabinetDoor, OpenCabinetDrawer, TurnFaucet | Pending PartNet Mobility assets | — | — |

```bash
python -m scripts.collect_reference_planner_demos maniskill_push_cube build/push-cube --seed-start 201
python -m scripts.collect_reference_planner_demos maniskill_stack_cube build/stack-cube --seed-start 201

curl -fL -o build/push-t-ppo.pt \
  https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations/resolve/d674485bbffdd533914e52d272fdda34c0515608/demos/PushT-v1/rl/ppo_pd_ee_delta_pose_ckpt.pt
python -m scripts.collect_reference_planner_demos maniskill_push_t build/push-t \
  --seed-start 301 --attempts 12 --checkpoint build/push-t-ppo.pt

for bundle in build/push-cube build/stack-cube build/push-t; do
  python -m scripts.audit_reference_planner_demos "$bundle"
  python -m nyssa_bench.cli import-maniskill-demos --input "$bundle/accepted" --out "$bundle/imported"
done
```

PushCube uses the measured tool pose to approach behind the cube, lower the
closed fingers and push toward the goal along the task's positive X axis.
It uses the live pose limits and corrects lateral error as the cube moves.
Earlier joint-space planner bundles retain their original controller and
conversion records. Use a fresh output directory for Cartesian collection.

For a PushCube RoboMimic BC development checkpoint, use the audited
training bundle to export the `push-history-v1` layout. The default CPU
recipe uses 20 epochs of 80 updates, batch size 64 and seed 37.

```bash
python -m scripts.export_push_cube_bc build/push-cube --out build/push-history
nyssa train-robomimic --config build/push-history/configs/maniskill_push_cube_bc.json
```

Load this export with
`nyssa_bench.policies.push_cube_bc.PushCubeRoboMimicPolicy(checkpoint_dir="build/push-history")`.
The adapter expects seven normalized Cartesian commands, 128 features
and a matching encoder digest in the task manifest. Reset it at every
episode boundary. The encoder tracks tool motion, cube displacement and
minimum wrist height from state observations. It uses the same causal
history for each training observation and its successor. Neither the
simulator score nor the stressor condition enters the encoder. A generic
flat checkpoint uses a different representation even at the same width.

The PushT recipe plans from each seeded start with the deterministic mean of
the pinned upstream PPO actor. If the two direct proposals fail, the planner
tries eight approach directions relative to the object's goal direction,
using a fixed schedule of contact heights and action gains.
Each approach lifts the stick, moves behind the object, and lowers it before
handing control back to the actor. Each proposal uses the same seeded start and
projects commands into the live action bounds. CPU collection rebuilds the scene at every reset
to clear residual contact state before planning, execution, and replay.
Collection resets the task and executes one
selected sequence, which must pass the normal replay audit. The episode still
has a 150-step horizon. The plan and solver outcomes record both the separate
planning budget, which is at most 3,900 simulator steps, and outcome of every
proposal. The checkpoint hash is verified
before loading. The
[upstream checkpoint collection](https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations/tree/d674485bbffdd533914e52d272fdda34c0515608/demos/PushT-v1/rl)
declares Apache-2.0. Reference asset provenance is tracked in the benchmark
manifest and remains pending.

For PegInsertionSide, the collector grasps the peg at the tail, carries it
above and behind the receiver, aligns it with the hole, and advances it in
bounded increments. The insertion waypoint compensates for the held peg's
contact deflection with a fixed small offset in the hole frame. The same
seven-dimensional controller runs collection and
replay. The route uses ManiSkill's insertion predicate and the reference
200-step horizon.

PegInsertionSide development checkpoints can use relative geometry from the
state observation. `peg_insertion_features` encodes the peg tail relative to
the gripper and the peg pose and head relative to the hole. Rotation features
use axes, so a sign change in the same quaternion leaves the features
unchanged. Train on this representation before loading the checkpoint through
`PegInsertionRoboMimicPolicy` or `PegInsertionDiffusion`. Both adapters default
to `layout="relative-v1"`. For the contact-aware layout, pass
`layout="contact-v2"` to the feature exporter and the adapter. This layout
includes finger width error, lift, an estimated grasp and transverse offset.
It uses the same 128 input dimensions with different positions and scales.
Record the layout and feature implementation hash with the checkpoint.

For new experiments, `clearance-v3` retains the 81 contact features and adds
12 values in the zero padding. These describe the tip and shaft relative to
the hole entrance, scaled by the available clearance. They activate only
when the observed finger width and peg pose suggest a lifted grasp within
18 cm of the goal along the insertion axis. No simulator grasp flag or
oracle action is used. Use `encode_peg(raw, layout="clearance-v3")` from
`nyssa_bench.baselines.peg_alignment` for both current and next observations
when training RoboMimic. Select that same layout on `PegInsertionRoboMimicPolicy`.

The CPU BC recipe accepts audited bundles in the same order as the
Diffusion trainer. It uses 35 epochs of 120 updates, batch size 64 and seed
37. Include the optional [delayed training batch](#train-the-peginsertionside-diffusion-policy)
only after auditing its recorded requests.

```bash
python -m scripts.export_peg_bc build/peg-train-a build/peg-delay --out build/peg-bc
nyssa train-robomimic --config build/peg-bc/configs/maniskill_peg_insertion_side_bc.json
```

The export keeps the successor state from each trajectory, even at its
last eligible request. It records the feature digest, training starts,
bundle hashes and delay ledger in the manifest. To run the trained model,
use `PegInsertionRoboMimicPolicy(checkpoint_dir="build/peg-bc", layout="clearance-v3")`.

### Fit a local insertion model for PegInsertionSide BC

After the clearance export and BC training above, fit a second regression
model in the same directory. This is a variant of the BC family.

```bash
python -m scripts.fit_peg_local build/peg-bc --out build/peg-bc/local.json
```

The fit uses up to the last 70 eligible labels of each demonstration.
It selects observed grasps near the entrance and rotates both three-component
command groups into the hole frame. It learns all seven outputs, including
the gripper command. On delayed demonstrations the labels are the recorded
teacher requests from the export.

```python
from nyssa_bench.policies.peg_local_bc import LocalPegRoboMimicPolicy

policy = LocalPegRoboMimicPolicy(
    checkpoint_dir="build/peg-bc", head="build/peg-bc/local.json"
)
```

At inference the adapter uses the learned local prediction only when the
observed grasp and alignment meet the same geometry thresholds. Otherwise
it uses the original BC model. It reads neither the remaining episode length
nor the delay setting. Keep the manifest and both fitted models together.
The local model is bound to the training manifest. The run identity records
both checkpoint digests and the implementation of the observation transform.

### Train the PegInsertionSide Diffusion Policy

For delayed training, collect a separate batch on disjoint training starts.

```bash
python -m scripts.collect_reference_planner_demos maniskill_peg_insertion_side \
  build/peg-delay --partition train --peg-action-delay --seed-start 880000000 --attempts 80
python -m scripts.audit_reference_planner_demos build/peg-delay
```

Pass this bundle alongside clean batches to `scripts.train_peg_diffusion`.
The collector resets the queue on each episode and records the teacher's
requests in `peg-requests.json`. The recordings retain the actions actually
applied. The audit checks the two initial zero actions and every subsequent
application against its earlier request, then pins the ledger. The training
reader pairs each pre-action observation with the command requested at that
step. It omits the last two requests because they never reached the robot.
The generic demonstration importer rejects these marked recordings.
Development and protected evaluation use the runner's own stressor configuration.
Recollect older experimental delay bundles with this recipe before training.
The training reader refuses to interpret legacy proposal files as clean labels.

For PickCube, StackCube, PullCubeTool, PlaceSphere and PlugCharger the planner collector also accepts
`--teacher-action-delay` on training starts. This flag uses the same two-step
queue and writes `teacher-requests.json`. The inventory checks each accepted
trajectory against this file and records both the executed action digest
and the eligible request digest. Use the original pre-action state and its
request for supervision. The generic importer refuses these delayed bundles.
The existing `--peg-action-delay` flag and ledger remain valid for PegInsertionSide.

### Package the three cube history policies

Use the task exports from `scripts.export_stack_tool_bc` for PickCube and
StackCube and `scripts.export_push_cube_bc` for PushCube. Each export must
contain its training HDF5, config and manifest. Place the selected trusted
checkpoint at the top of each export with the exact task filename, such
as `build/pick-bc/maniskill_pick_cube.pth`. Preserve earlier checkpoints
separately. Use the original audited training bundles as positional arguments.

```bash
python -m scripts.package_cube_bc \
  --pick build/pick-bc --push build/push-history --stack build/stack-bc \
  --out build/cube-bc \
  build/pick-clean build/pick-delay build/push-cube build/stack-clean build/stack-delay

NYSSA_CUBE_BC_DIR=build/cube-bc nyssa run \
  --suite nyssa_reference_manipulation_v0_1 --engine maniskill \
  --tasks maniskill_pick_cube maniskill_push_cube maniskill_stack_cube \
  --policy cube_robomimic --episodes 3 --seed 659 --capture-replay \
  --out build/cube-bc-development
```

The packager checks the reference digest, rebuilds current and successor
observations from the recordings, and verifies the exported labels against
the action or teacher-request digests. Supply any other audited training
bundles to include their attempted starts in the exclusions. Keep the
generated directory local. It contains training data and model weights.
Its relative training config paths are resolved from the bundle root.

The router rejects training starts from any supplied batch, including
failed attempts and simulator aliases. It resets the selected history on
every episode. The checkpoint and preprocessing digests cover the complete
collection even for a one-task conformance probe. Use `cube_robomimic` as
the adapter ID when preparing a separate diagnostic track. A release still
requires independently reviewed training provenance and protected runs.

### Train Diffusion Policy on the same cube demonstrations

Start from the local cube BC package above. Each task uses the same
128-feature histories, action labels and attempted-start exclusions as its
BC counterpart. The trainer reads the exported HDF5 on CPU and constructs
two-step observation histories and 16-command prediction windows inside
each episode. Use Python 3.12 with LeRobot 0.7.1, the dataset extra and SciPy.

```bash
for task in pick push stack; do
  python -m scripts.train_cube_diffusion build/cube-bc "maniskill_${task}_cube" \
    --out "build/diffusion-$task" --steps 2200 --seed 19
done
python -m scripts.package_cube_diffusion build/cube-bc \
  build/diffusion-pick build/diffusion-push build/diffusion-stack \
  --out build/cube-diffusion

NYSSA_CUBE_DIFFUSION_DIR=build/cube-diffusion \
NYSSA_DIFFUSION_POLICY=nyssa_bench.baselines.cube_diffusion:create_policy \
  nyssa run --suite nyssa_reference_manipulation_v0_1 --engine maniskill \
  --tasks maniskill_pick_cube maniskill_push_cube maniskill_stack_cube \
  --policy diffusion --policy-action-horizon 16 --policy-execution-horizon 4 \
  --episodes 3 --seed 659 --capture-replay --out build/cube-diffusion-development
```

Use new output directories. The packaging command verifies the three
individual checkpoint inventories against the same BC bundle, training
sources and encoders. The routed policy keeps one identity across tasks.
On reset it clears the chosen model's history and seeds its sampler.
The runner records observations on all four execution steps, including
steps that consume cached commands. Keep the results separate from the
earlier flat-observation pilot. This workflow creates development evidence.

### Train history-based BC for Cartesian tasks

Use the ManiSkill, dataset and RoboMimic extras with SciPy. For each task,
collect and audit a clean batch and an optional delayed batch on separate
training starts. Pass the bundles for one task at a time, in training order.

```bash
python -m scripts.export_stack_tool_bc build/pick-clean build/pick-delay --out build/pick-bc
nyssa train-robomimic --config build/pick-bc/configs/maniskill_pick_cube_bc.json
python -m scripts.export_stack_tool_bc build/stack-clean build/stack-delay --out build/stack-bc
nyssa train-robomimic --config build/stack-bc/configs/maniskill_stack_cube_bc.json
python -m scripts.export_stack_tool_bc build/pull-clean build/pull-delay --out build/pull-bc
nyssa train-robomimic --config build/pull-bc/configs/maniskill_pull_cube_tool_bc.json
python -m scripts.export_stack_tool_bc build/sphere-clean build/sphere-delay --out build/sphere-bc
nyssa train-robomimic --config build/sphere-bc/configs/maniskill_place_sphere_bc.json
python -m scripts.export_stack_tool_bc build/charger-clean build/charger-delay --out build/charger-bc
nyssa train-robomimic --config build/charger-bc/configs/maniskill_plug_charger_bc.json
```

PickCube uses 35 epochs and the `pick-history-v1` layout. Load it with
`nyssa_bench.policies.pick_cube_bc.PickCubeRoboMimicPolicy(checkpoint_dir="build/pick-bc")`.
It tracks wrist and cube motion, consecutive centered observations and the
grasp flag exposed by the pinned state observation.

Load the StackCube and PullCubeTool export directories with
`nyssa_bench.policies.stack_tool_bc.StackToolRoboMimicPolicy`. The CPU
recipes use batch size 64, seed 37 and 100 updates per epoch, with 35
epochs for StackCube and 30 for PullCubeTool. The `stack-history-v1` layout
tracks observed cube and wrist motion, the highest lift and the closest
horizontal approach to the base after lifting. The `pull-tool-v1` layout
uses observed handle, hook, cube and wrist poses. Both use 128 features
and seven normalized commands. Reset the policy between episodes.

Load PlaceSphere or PlugCharger with
`nyssa_bench.policies.stack_tool_bc.ContactRoboMimicPolicy(checkpoint_dir="build/sphere-bc")`
or pass `build/charger-bc` for the charger. Both recipes use 35 epochs.
The `sphere-history-v1` layout tracks wrist and object motion, the observed
grasp flag, and displacement to the bin. The `charger-history-v1` layout
tracks a grasp pose derived from the initial charger pose, current alignment
in the socket frame and wrist motion. Both encoders use only the state
observation. Reset the adapter on every episode to clear its history.
The manifest pins the task layout, encoder and seven-action transform.
These are development recipes. Evaluate both clean and delayed conditions
with the same frozen checkpoint and verify matching initial observations.

The manifest records the feature implementation, file digests, task layout,
training starts and source audits. Delayed labels stop at the last command
that reached the actuator. Retain the source bundles for replay review.

### Fit an optional PlugCharger insertion model

Use the same audited source directories as the charger export above.
Keep the original BC checkpoint and its manifest in `build/charger-bc`.

```bash
python -m scripts.fit_charger_local build/charger-bc build/charger-clean build/charger-delay \
  --out build/charger-bc/insertion.json
```

The fitting command reopens each recording, checks the exported states and
requested actions, and fits ridge regression on states near the socket.
The 27 features include position and orientation error, wrist displacement
under alignment, and proximity to the socket face. The target is the
demonstrated seven-component command in the socket frame. Both command
vectors rotate back into the controller frame before applying action bounds.

```python
from nyssa_bench.policies.charger_local_bc import LocalChargerRoboMimicPolicy

def create_policy():
    return LocalChargerRoboMimicPolicy(
        checkpoint_dir="build/charger-bc", head="build/charger-bc/insertion.json"
    )
```

The base model runs throughout the episode so its history stays current.
The local model takes over only when the observed finger separation,
charger height, orientation and offset are consistent with insertion.
It uses no reward, delay setting or simulator-only grasp flag. The weights
change checkpoint identity and the adapter changes preprocessing identity.
Keep both conditions on one frozen configuration and retain failed attempts.

### Train Diffusion from the audited peg bundles

Use the `lerobot`, `diffusion` and `dataset` extras with LeRobot 0.7.1. Supply one or
more training bundles from the planner collector after running the replay
audit on each bundle. Use the same argument order for paired experiments.

```bash
python -m scripts.train_peg_diffusion build/peg-train-a build/peg-train-b \
  --prediction-type sample --seed 11 --steps 2400 --out build/peg-sample
```

The `sample` target trains the network to predict clean action sequences.
The default training layout is `contact-v2`. Add `--layout clearance-v3` to
train with entrance offsets. The loader selects the recorded layout and
checks both encoder files for this variant.
Use `--prediction-type epsilon` with a separate output directory to predict
noise using the same windows and optimizer. Each checkpoint records the
source audit and recording hashes, accepted seeds, geometry implementation,
library versions and training settings. The loader verifies the files
against `parity.json` and rejects evaluation starts that alias training.

```python
from pathlib import Path
from nyssa_bench.baselines.lerobot_diffusion import load_maniskill_diffusion

def create_policy():
    return load_maniskill_diffusion(Path("build/peg-sample"), "maniskill_peg_insertion_side")
```

Save the factory as `peg_policy.py` and pass `--policy peg_policy.py
--policy-action-horizon 16 --policy-execution-horizon 4` to `nyssa run`
for development. Use the committed policy contract for protected runs.

The audit requires successful final states in both recordings, equal lengths
within the reference horizon, and commands within live controller bounds. It
compares the tool and object or goal trajectories within 5 mm and 0.05 rad,
with initial position agreement within 1 μm. StackCube checks both cubes. It
also records first success, rejected attempts, seed exclusions under the
simulator's uint32 mapping, and SHA-256 digests. `conversion-audit.json` names
one accepted seed and the source and replay groups. The verified training copy
keeps policy observations and action and outcome traces. The raw recordings
retain full simulator state for inspecting conversions.

### Train and evaluate the six-command PushT models

Collect and audit clean PushT training demonstrations with the pinned PPO
planner above. Both learners reopen the same accepted trajectories, in the
order of the input bundles. The stick uses six normalized pose commands.
The `push-t-history-v1` encoder places seven joint positions and seven
velocities first, then adds wrist, object and goal geometry and motion.
The 128 inputs come from the current and preceding state observations.

```bash
python -m scripts.export_stack_tool_bc build/push-t --out build/push-t-bc
nyssa train-robomimic --config build/push-t-bc/configs/maniskill_push_t_bc.json
python -m scripts.train_push_t_diffusion build/push-t --out build/push-t-diffusion
```

The BC recipe uses 35 epochs, 100 updates per epoch and seed 37.
The CPU diffusion recipe uses 1,800 updates and seed 19. It predicts 16
six-axis commands and executes four from index one. The runner records
every intermediate observation, including those between predictions.

```python
from pathlib import Path

from nyssa_bench.baselines.lerobot_diffusion import load_maniskill_diffusion
from nyssa_bench.policies.stack_tool_bc import PushTRoboMimicPolicy

bc = PushTRoboMimicPolicy(checkpoint_dir="build/push-t-bc")
diffusion = load_maniskill_diffusion(Path("build/push-t-diffusion"), "maniskill_push_t")
```

Use the same held-out starts and frozen checkpoint for each clean and
delayed pair. Keep all attempted training starts out of the evaluation
schedule, including attempts the planner failed. A sample that reaches
the goal during delay warm-up cannot establish the effect of the shift.

### Run the state-based Diffusion Policy pilot

The pilot uses LeRobot 0.3.3 with local per-task weights fitted to the same
training-only partition as the RoboMimic pilot. It uses the CPU Torch 2.6
runtime, Diffusers 0.43.0, and ManiSkill 3.0.1. The checkpoint directory needs
`config.json`, `model.safetensors`, and `training.json` for each cube task, plus
the `parity.json` manifest with their verified SHA-256 digests.

```bash
export NYSSA_MANISKILL_SIM_BACKEND=physx_cpu NYSSA_MANISKILL_RENDER_BACKEND=cpu
for task in maniskill_pick_cube maniskill_push_cube maniskill_stack_cube; do
  python -m scripts.diffusion_checkpoint_pilot collect "$task" \
    --checkpoints build/diffusion-pilot-152 \
    --training build/three-task-151/task_robomimic_manifest.json \
    --registry configs/policy_tracks/nyssa_policy_tracks_v0_1.json \
    --out "build/diffusion-pilot-152/closed-loop-$task"
  python -m scripts.diffusion_checkpoint_pilot audit "build/diffusion-pilot-152/closed-loop-$task"
done
```

The checkpoint predicts 16 actions using the current and previous observations.
Its first prediction corresponds to the previous observation. The runner
commits the four commands starting at the current observation. The lifecycle
hook records the preceding observation on every step, including steps that
consume cached actions. The runner attaches this hook automatically for the
native pilot policy and for a `NYSSA_DIFFUSION_POLICY` factory returning it.
Reset clears the observation history and sampler state.
During conformance, `last_action_prediction()` supplies the full 16-command
sample and the start index of the executable window. The probe checks every
sampled command against the live bounds and compares the returned commands
with the four entries beginning at index one.
This pilot supports whole-episode evaluation with reset-only restoration.

Each task report audits matched observations and first samples, the applied
two-step delay, and two early-stop controls. It records action-generation and
execution times, peak process RSS on Linux, replay hashes, and episode outcomes.
The three starts per condition are for diagnostic use. In the mixed validation
environment, the LeRobot interpreter supplies its own Torch and NumPy before
loading ManiSkill from the simulator environment's package directory.

### Train from collected episodes

Generate or import demonstrations first. The repo-local `scripted_oracle` is a
lightweight heuristic and should not be used as a strong demo source unless it
clearly solves the target suite. For stronger ManiSkill demos, generate official
motion-planning trajectories and import them:

```bash
uv run nyssa import-maniskill-demos \
  --input demos/maniskill_motionplanning \
  --out benchmark_results/maniskill_manipulation_v0_planner_demos
```

For smoke testing only, you can generate repo-local scripted demonstrations:

```bash
uv run nyssa experiment \
  --suite maniskill_manipulation_v0 \
  --engine maniskill \
  --policies scripted_oracle \
  --seeds 0 1 2 \
  --episodes 100 \
  --out benchmark_results/maniskill_manipulation_v0_demos
```

Then train the checkpoint:

```bash
uv run nyssa train-bc \
  benchmark_results/maniskill_manipulation_v0_demos/scripted_oracle/seed_0/episodes.json \
  benchmark_results/maniskill_manipulation_v0_demos/scripted_oracle/seed_1/episodes.json \
  benchmark_results/maniskill_manipulation_v0_demos/scripted_oracle/seed_2/episodes.json \
  --out checkpoints/bc_policy.json
```

## Evaluate BC

```bash
NYSSA_BC_CHECKPOINT=checkpoints/bc_policy.json \
uv run nyssa experiment \
  --suite maniskill_manipulation_v0 \
  --engine maniskill \
  --policies random scripted_oracle bc_policy \
  --seeds 10000 10001 10002 \
  --episodes 100 \
  --out benchmark_results/maniskill_manipulation_v0 \
  --capture-replay
```

## Interpretation

The training source above uses run seeds 0, 1, and 2; the evaluation deliberately
uses different run seeds. The linear BC baseline is intentionally simple. It is
useful for checking that NyssaBench can train and evaluate a learned policy from
run artifacts. It should
not be described as a strong learned robot policy unless it clearly improves on
random and scripted baselines in validated result artifacts.

## RoboMimic BC

For the nine runnable reference tasks, use
`scripts.collect_reference_planner_demos` and
`scripts.audit_reference_planner_demos`. The collector uses scripted Cartesian
routes and the checkpoint-verified PPO expert for PushT.
Pass `--partition development` when collecting an evaluation start. Those
recordings retain failed attempts and can be audited, and do not produce an
accepted training export. Use disjoint training seeds for any new checkpoint.
The replay audit requires the reference horizon and controller, a matching
state trace, and a successful final verdict before accepting a training
example.
The Panda collector and controller conversion both stop at the reference
step budget and record the outcome at that step. Solver failures are retained in
`solver-outcomes.json` and excluded from accepted training data.

PickClutterYCB requires the [verified scene file](reference_benchmark.md#install-the-verified-pickclutterycb-scene-file).
The teacher uses privileged object geometry to approach, grasp and lift
the selected body, then holds it at the goal. Collection and replay use
the same 150-step placement rule. The audit recomputes each score,
checks the reset scene, target and goal, and compares the tool and object
poses across the two executions. The audit pins `clutter-scoring.json`
separately from training observations. The native state observations omit
the selected target and goal, so this route alone cannot establish that
a state-only student can solve the task.

```bash
python -m scripts.collect_reference_planner_demos maniskill_pick_clutter_ycb \
  build/clutter-train --seed-start 867000000 --attempts 20 --partition train
python -m scripts.audit_reference_planner_demos build/clutter-train
```

For optional privileged planning, add `--clutter-search` to the collection
command and use a fresh output directory. This tries at most eight proposals
on the same start. Each gets the full 150 steps. The first uses the usual
top grasp. Subsequent proposals vary grasp depth, wrist orientation and
holding pressure. The first proposal that passes the final-step rule is
selected. If none pass, the original failure is recorded.

The final two proposals try a smaller finger offset and a steeper approach.
The original six proposals stay in order. The audit checks older collections
against the six-proposal configuration and its 900-step limit.

Planning costs up to 1,200 simulator steps per start, followed by a fresh
150-step source execution and its replay. The planner checks the selected
trace against that execution. The audit checks the budget, initial scene,
target and selected outcome in `solver-outcomes.json`. Report the search
budget and success rate separately from the single-grasp route. Students
receive no proposals or privileged scores.

PlaceSphere, PlugCharger, and PullCubeTool use task-specific scripted controls in
the reference `pd_ee_delta_pose` controller. This avoids changing the contact
trajectory during joint-to-Cartesian conversion. PlaceSphere waits for the
gripper to settle over the sphere, holds the grasp command while closing, and
damps the arm using the measured movement between control steps. PlugCharger aligns to a
pre-insertion pose, then advances in small increments while tracking the
charger's pose. PullCubeTool grasps the handle and positions the hook behind
the cube before pulling. These routes retain the benchmark's success predicates,
horizon, and replay tolerances. The audit checks that same-controller replay
preserves the recorded actions exactly.
PlaceSphere and PlugCharger produced four accepted training replays each on
disjoint CPU simulation starts. Keep the separate development and training audits
with their recorded solver and controller configuration.
PullCubeTool passed all four development replays in 69–97 steps. A separate
training batch also passed all four replays, in 59–111 steps.

The first eight-task development pass used simulator seed `527000000`.
PickCube, PushCube, and StackCube passed controller-aligned replay. PushT
failed at its horizon, the PegInsertionSide replay did not reproduce the
source success, and PlaceSphere, PlugCharger, and PullCubeTool contained
horizon or outcome mismatches. Keep those exclusions when comparing future
planner changes. The trial establishes one development start per task.

RoboMimic is the next learned baseline after the linear smoke test. Export the
state-aligned planner rollouts to one RoboMimic HDF5 and config per task. The
source must contain live observations paired with actions; action-only planner
imports are rejected by observation coverage and feature variance checks.
NyssaBench normalizes bounded environment actions to `[-1, 1]` in the exported
HDF5, stores the original bounds in both HDF5 and the task manifest, and
denormalizes policy outputs against the live action space during evaluation.
This is required for ManiSkill `pd_joint_pos`, whose absolute joint targets are
not naturally confined to `[-1, 1]`.

Exports created before `nyssa-task-robomimic-export-v3` used raw actions. Delete
their generated HDF5/config/checkpoint tree, re-export from the aligned source,
and retrain; the old checkpoint cannot be corrected only at inference time.

Use held-out simulator seeds for evaluation. A result pack can provide aligned
training observations, but evaluating on seeds already present in that pack is
data leakage and must not be reported as policy generalization.

Export one source directory or result ZIP:

```bash
uv run nyssa export-task-robomimic \
  benchmark_results/maniskill_manipulation_v0_planner_state_demos \
  --out-dir datasets/maniskill_robomimic_by_task \
  --config-dir configs/generated/maniskill_robomimic_by_task \
  --feature-dim 512 \
  --epochs 50 \
  --batch-size 64
```

Train each generated config:

```bash
uv run nyssa train-robomimic \
  --config configs/generated/maniskill_robomimic_by_task/maniskill_pick_cube_bc.json

uv run nyssa train-robomimic \
  --config configs/generated/maniskill_robomimic_by_task/maniskill_push_cube_bc.json

uv run nyssa train-robomimic \
  --config configs/generated/maniskill_robomimic_by_task/maniskill_stack_cube_bc.json
```

After training, evaluate directly from the task export directory. The
`task_robomimic` policy discovers the latest `model_epoch_*.pth` checkpoint for
each task under the generated RoboMimic output tree and derives the live
observation feature dimension from RoboMimic checkpoint metadata. Use
`NYSSA_ROBOMIMIC_FEATURE_DIM` only to override missing or incorrect metadata:

```bash
NYSSA_TASK_ROBOMIMIC_DIR=datasets/maniskill_robomimic_by_task \
MUJOCO_GL=egl \
PYOPENGL_PLATFORM=egl \
uv run nyssa ablate \
  --suite maniskill_planner_bc_v0 \
  --engine maniskill \
  --policy task_robomimic \
  --seeds 10000 \
  --episodes 20 \
  --variants base \
  --expert-provider maniskill-scripted \
  --out benchmark_results/maniskill_task_robomimic_smoke \
  --capture-replay
```

Each HDF5 demonstration retains its episode seed. The export manifest records
the episode count and distinct training seeds. The loader rejects malformed
seed lists, counts smaller than the number of distinct starts and tasks
absent from a supplied manifest. Use exact task filenames or a task directory
under the checkpoint root or its `checkpoints` subdirectory. A name that
merely contains the task ID does not qualify.

Evaluation fails on a
recorded training seed by default. Set `NYSSA_ALLOW_TRAINING_SEED_EVAL=1` only
for an intentional pipeline diagnostic; such a run is not held-out evidence.

Direct files still work if you prefer a curated checkpoint folder:

```txt
checkpoints/robomimic_by_task/maniskill_pick_cube.pth
checkpoints/robomimic_by_task/maniskill_stack_cube.pth
checkpoints/robomimic_by_task/maniskill_push_cube.pth
```

RoboMimic policy outputs are always interpreted as normalized `[-1, 1]`
actions. Keep `task_robomimic_manifest.json` beside curated task checkpoints so
the adapter can verify that training and live action bounds agree. Without the
manifest, the adapter still denormalizes against the live bounds but cannot
detect a controller/robot mismatch or training-seed overlap. Treat direct
checkpoint runs without reconstructed provenance as diagnostics, not held-out
evidence.

Use the curated folder by changing only the environment variable:

```bash
NYSSA_TASK_ROBOMIMIC_DIR=checkpoints/robomimic_by_task \
uv run nyssa run \
  --suite maniskill_planner_bc_v0 \
  --engine maniskill \
  --policy task_robomimic \
  --episodes 30 \
  --seed 10000 \
  --out runs/task_robomimic_planner_smoke \
  --capture-replay
```

## Stronger Oracle Baselines

ManiSkill ships motion-planning examples for Panda tasks, but they require
native planning dependencies such as `mplib` and Pinocchio. On Windows/Python
3.13 these dependencies may need a separate Linux or conda environment. Use a
planner-backed oracle for publishable upper-bound numbers when those dependencies
are available; otherwise label the repo-local `scripted_oracle` as a lightweight
heuristic baseline.

After generating ManiSkill motion-planning HDF5 files, convert them into Nyssa
episode artifacts:

```bash
uv run nyssa import-maniskill-demos \
  --input demos/maniskill_motionplanning \
  --out benchmark_results/maniskill_manipulation_v0_planner_demos
```

This writes `episodes.json`, `episodes.jsonl`, `manifest.json`, and per-task
episode files under the output directory.

To check whether imported successful demonstrations execute in the live
environment, use the task-routed replay controller:

```bash
NYSSA_DEMO_REPLAY_DIR=benchmark_results/maniskill_manipulation_v0_planner_demos \
NYSSA_DEMO_REPLAY_FEATURE_DIM=512 \
uv run nyssa run \
  --suite maniskill_planner_bc_v0 \
  --engine maniskill \
  --policy demo_replay_policy \
  --episodes 10 \
  --seed 0 \
  --out runs/maniskill_demo_replay_smoke \
  --capture-replay
```

Demonstration replay can restore a recorded privileged initial state. Treat it
as a reference-controller check; it does not establish learned-policy
generalization or a validated benchmark upper bound.

When evaluating BC trained from official ManiSkill Panda motion-planning demos,
use `maniskill_planner_bc_v0`. The official demo generator records actions in
`pd_joint_pos`; this suite uses the same control mode. Do not compare those
checkpoints against `maniskill_manipulation_v0`, which uses end-effector delta
control for the repo-local heuristic baseline.

For the repo-local linear BC baseline, train one checkpoint per task and use the
task-routed policy:

```bash
mkdir -p checkpoints/bc_by_task

uv run nyssa train-bc \
  benchmark_results/maniskill_manipulation_v0_planner_state_demos/maniskill_pick_cube/episodes.json \
  --out checkpoints/bc_by_task/maniskill_pick_cube.json

uv run nyssa train-bc \
  benchmark_results/maniskill_manipulation_v0_planner_state_demos/maniskill_stack_cube/episodes.json \
  --out checkpoints/bc_by_task/maniskill_stack_cube.json

uv run nyssa train-bc \
  benchmark_results/maniskill_manipulation_v0_planner_state_demos/maniskill_push_cube/episodes.json \
  --out checkpoints/bc_by_task/maniskill_push_cube.json

NYSSA_TASK_BC_DIR=checkpoints/bc_by_task \
uv run nyssa run \
  --suite maniskill_planner_bc_v0 \
  --engine maniskill \
  --policy task_bc_policy \
  --episodes 10 \
  --seed 10000 \
  --out runs/task_bc_planner_smoke \
  --capture-replay
```
