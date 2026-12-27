# Validated policy tracks

NyssaBench policy adapters are integration surfaces. A validated policy track
is a stronger object that binds a model and its training provenance to
conformance and benchmark evidence.

The candidate registry is
[`configs/policy_tracks/nyssa_policy_tracks_v0_1.json`](../configs/policy_tracks/nyssa_policy_tracks_v0_1.json).
It contains an oracle control, random sanity control, RoboMimic BC, diffusion
action-chunking, and OpenVLA track. Every track remains `integration_only` until
its real artifacts pass `nyssa audit-policy-tracks`. Oracle, random, RoboMimic,
and diffusion are required for the first release; OpenVLA is represented but
does not block that release until a compatible RGB/language task contract and
checkpoint are available.

## Required evidence

Every validated track must provide:

- a NEP policy contract with checkpoint and preprocessing hashes;
- an actual checkpoint and preprocessing artifact matching those hashes;
- task, asset, split, demonstration, run-seed, and episode-seed training
  provenance;
- action normalization, representation, prediction horizon, execution horizon,
  reset semantics, and training compute;
- one conformant report for every task in the common subset;
- one clean and one shifted run fingerprint for every evaluation run seed;
- passing RunValidity and BenchmarkValidity in every underlying result pack;
- complete paired episode keys, temporal failure ledgers, uncertainty metrics,
  and content-pinned MP4 replay evidence.

The evaluator reopens each run fingerprint and rehashes its underlying result
pack. A copied status field or adapter import cannot satisfy the track.
Release evaluation also reopens the pinned reference's evidence and requires
its audit to pass. Store fingerprint files at or above their run directories
inside the evaluator workspace. Each task start must be unique across the
track's clean run schedule, with a matching shifted episode.

## Common subset

The initial comparison subset is:

```text
maniskill_pick_cube
maniskill_push_cube
maniskill_stack_cube
```

All tracks use the same task order, held-out split identity, evaluation run
seeds, and shifted condition. Learned training sources must not contain the
evaluation split, evaluation assets, or any evaluated episode seed.

ManiSkill retains the logical episode key used for pairing and records the seed
actually passed to the simulator in `episodes.json`. The
`nyssa-maniskill-uint32-v1` mapping uses the logical seed modulo `2**32`, keeping
existing in-range seeds unchanged. The track audit rejects distinct logical
seeds that map to the same simulator seed across runs or overlap training seeds.
Older ManiSkill evidence without the mapping can only use seeds in the original
backend range. The candidate's run seeds and split commitments are unchanged.

This subset is itself downstream of the reference benchmark. The track registry
cannot become a release while the reference benchmark remains a candidate.

## Track setup

### Planner oracle

Use ManiSkill's Linux motion-planning solutions and record their exact source
commit, planning dependencies, generated action representation, and any
task-specific fallback. The repository-local `scripted_oracle` is not accepted
as the planner upper bound unless it independently meets the oracle threshold.

### RoboMimic BC

Export state-aligned demonstrations with the existing task exporter, train one
checkpoint per task, and retain `task_robomimic_manifest.json`:

```bash
uv run nyssa export-task-robomimic \
  benchmark_results/reference_training_demos \
  --out-dir datasets/reference_robomimic \
  --config-dir configs/generated/reference_robomimic \
  --feature-dim 512 \
  --epochs 50 \
  --batch-size 64
```

The final policy contract must identify a frozen multi-task release or a
content-addressed collection of per-task checkpoints. Direct checkpoint folders
without reconstructed training provenance remain diagnostics.

For the three state-based cube checkpoints packaged by
`scripts.package_cube_bc`, compare the recorded requests with native
RoboMimic inference from a trusted local bundle.

```bash
python -m scripts.verify_cube_bc build/cube-bc build/cube-bc-runs \
  --out build/cube-bc-parity.json
```

Place six pinned run fingerprints in the second directory. Use
`<task_id>-clean.json` and `<task_id>-shifted.json` for each cube task,
with the run directories beneath that directory. For example, the first
pair is `maniskill_pick_cube-clean.json` and `maniskill_pick_cube-shifted.json`.
The check reconstructs the 128 state features for each step, resets the
native policy per episode, and maps its seven outputs into the live action
bounds. Every request must agree within an absolute tolerance of `1e-6`.
The delayed condition also checks the executed two-step queue. Keep
conformance reports, training lineage and replay evidence separately.
This report measures proposal parity only.

### Diffusion action chunking

Provide a real `NYSSA_DIFFUSION_POLICY=module:factory` implementation that
returns 16-action chunks and commits four actions before replanning. The factory
must implement reset semantics compatible with the NEP contract and expose the
same normalized end-effector action representation used during training.

```bash
NYSSA_DIFFUSION_POLICY=my_policy.factory:create \
uv run nyssa conform-policy \
  --policy my_policy/adapter.py \
  --policy-contract checkpoints/diffusion/policy_contract.json \
  --suite nyssa_reference_manipulation_v0_1 \
  --task maniskill_pick_cube \
  --engine maniskill \
  --episodes 1 \
  --out conformance/diffusion/pick_cube
```

Repeat conformance for all three tasks.

### OpenVLA

The VLA track must declare RGB camera calibration, language preprocessing,
action decoding, training datasets, and robot/action-space alignment. The
existing `openvla` registry entry is only a callable hook and is not a validated
track.

### LeRobot ACT interoperability

The `lerobot` adapter can load a LeRobot 0.3.3 ACT directory containing
`config.json` and `model.safetensors` under LeRobot 0.3.3 or 0.7.1. On 0.7.1, the
adapter reads the embedded observation and action statistics and applies the legacy
transforms around the model. It verifies all model tensors and records the
statistics in the preprocessing identity. Set `NYSSA_LEROBOT_POLICY_PATH` to the
checkpoint directory. The adapter expects task-matched native feature names and shapes,
CHW images in `[0, 1]`, and actions in the checkpoint's native units. It checks
the live action shape and bounds if supplied. To use other LeRobot releases or
bridge different observations and controllers, supply `NYSSA_LEROBOT_POLICY`
with a factory that implements those transforms explicitly.

The optional interoperability test compares the adapter with upstream ACT and
checks that a reset clears queued actions. It uses the Apache 2.0
[ALOHA Transfer Cube checkpoint at `ba73b27`](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human/tree/ba73b2766f1371cdc133ca4efb97eb090d744625).
Set `NYSSA_TEST_ACT_CHECKPOINT` to the downloaded checkpoint directory and run
`pytest -q tests/test_lerobot_act_loader.py`. ALOHA actions are incompatible
with the seven-dimensional PickCube controller.

## Evaluation

Use `--track-registry` and `--track` on `nyssa run` to select the adapter and
verify its identity before rollout. The run retains the adapter ID, logical
policy ID, checkpoint digest, preprocessing digest, split commitment and live
controller. `regression-fingerprint` pins the identity files when the adapter
provides them. Task-routed RoboMimic hashes the files it actually loads and
records the effective feature dimension and action transform per task. Use the
canonical identity files emitted by a trusted policy preparation run to set
the contract and artifact hashes for a learned track.

To reproduce a diagnostic PickCube pair, use the `random_sanity` track. Its
identity files hash implementation and preprocessing configuration. It has no
learned weights. Use the same seed in both conditions and keep the run and
fingerprint files together so the fingerprint paths remain portable.

```bash
registry=configs/policy_tracks/nyssa_policy_tracks_v0_1.json
out=build/pickcube-track-diagnostic
nyssa conform-policy --track-registry "$registry" --track random_sanity \
  --suite nyssa_reference_manipulation_v0_1 --task maniskill_pick_cube \
  --engine maniskill --out "$out/conformance"
for condition in clean shifted; do
  nyssa run --track-registry "$registry" --track random_sanity \
    --track-condition "$condition" --track-diagnostic \
    --suite nyssa_reference_manipulation_v0_1 --tasks maniskill_pick_cube \
    --engine maniskill --episodes 1 --seed 10000 --capture-replay --out "$out/$condition"
  nyssa regression-fingerprint "$out/$condition" --out "$out/$condition.json"
done
nyssa audit-policy-track-pair "$registry" --track random_sanity \
  --clean "$out/clean.json" --shifted "$out/shifted.json" \
  --conformance "$out/conformance/policy_conformance.json" --out "$out/audit.json"
```

The diagnostic checks conformance, both fingerprints, policy and split
identities, matched task and seeds, replay hashes and the applied delay. Its
result is always ineligible for release. The release audit still requires the
full declared task and seed matrix, verified training provenance and both
validity gates.

Export the shift from the registry before running the shifted condition. The
reference configuration applies a two-step action delay. Pass the exported
file to `nyssa run --stressor-config`. The audit checks the requested and
applied parameters, then compares recorded executed actions with the earlier
pre-shift actions. A matching condition name alone cannot satisfy the audit.

```bash
uv run nyssa policy-track-stressor configs/policy_tracks/nyssa_policy_tracks_v0_1.json \
  --track robomimic_bc --out build/reference-delay.json
```

Run each policy under the same clean and shifted design, then fingerprint every
result directory:

```bash
uv run nyssa regression-fingerprint \
  benchmark_results/<track>/clean/seed_10000 \
  --out policy_track_evidence/<track>/clean_seed_10000.json

uv run nyssa regression-fingerprint \
  benchmark_results/<track>/shifted/seed_10000 \
  --out policy_track_evidence/<track>/shifted_seed_10000.json
```

After filling the registry with immutable references:

```bash
uv run nyssa audit-policy-tracks \
  configs/policy_tracks/nyssa_policy_tracks_v0_1.json \
  --repo-root . \
  --out build/policy-track-audit
```

Exit code `0` means the registry is declared `release` and every required
artifact passes. Exit code `2` means evidence is missing. Invalid or changed
artifacts fail.

Random remains a sanity control and cannot become a validated headline track.
Policy conformance remains `integration_only` by design; it is necessary but
not sufficient for track validation.

Protected baseline runs require the declared policy to supply every action.
The launcher rejects recovery, verifier and monitor intervention options.
The audit checks the saved configuration and step-level action provenance.
