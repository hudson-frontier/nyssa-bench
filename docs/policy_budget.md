# Estimate the cost of the paired policy tracks

Run this pilot before scheduling protected evaluation. Use public development
starts, one task per run directory and one clean and one shifted directory
per required track and task. Keep the starts identical across the pilot.
Record replays and failure ledgers. Generate a portable fingerprint beside
each result directory with `nyssa regression-fingerprint`.

Create a JSON object keyed by required track ID and then by task ID. Each
entry contains the actual policy family and paths relative to the JSON file.
For example, the PickCube entry under `robomimic_bc` could be

```json
{
  "pilot_family": "robomimic_bc",
  "clean": "bc/pick-clean.json",
  "shifted": "bc/pick-shifted.json"
}
```

Include all tasks for the four required tracks. The oracle slot can use
a development controller as a timing proxy. Declare its actual family.
The script records this choice and never qualifies a model as an oracle.

```bash
python -m scripts.plan_policy_budget \
  configs/policy_tracks/nyssa_policy_tracks_v0_1.json \
  build/pilot/pairs.json --out build/pilot/budget.json
```

The script reopens the recorded packs, checks the paired starts and verifies
the applied delay. It estimates serial hours by scaling the observed runner
wall time per episode for each task and condition. Pinned bytes include
the hashed run artifacts and videos. Budget separately for training, setup,
additional files, retries, branches, and the wider reference suite. Compare
timings only on similar machines under similar load.

The plan uses the larger of the registry and reference episode floors and
increases it if the worst-case Wilson interval would exceed the reference
width target. The current registry requires 7,200 episodes across four
tracks, three tasks, three run seeds and two conditions. For each paired
start the reported difference is shifted success minus clean success.
The sample variance describes those differences. A small pilot with zero
discordant starts cannot establish equivalence or justify reducing the
sample size. The report is a development estimate and contains no protected
schedule or release decision.

## Run the native cube planners

From the source checkout with the pinned ManiSkill environment and SciPy,
use the same controller implementations as the demonstration collector.

```bash
NYSSA_SCRIPTED_ORACLE_POLICY=scripts.cube_planner_policy:create_policy \
  nyssa run --policy scripted_oracle --engine maniskill \
  --suite nyssa_reference_manipulation_v0_1 --tasks maniskill_stack_cube \
  --episodes 3 --seed 659 --capture-replay --out build/planner/stack-clean
```

Repeat with `--stressor-config` and a new output path for the delayed
condition. Use separate directories for `maniskill_pick_cube` and
`maniskill_push_cube`. Record `planner_oracle` as the pilot family.
Reset each task before the first prediction. The controller assumes the
reference seven-axis normalized Cartesian action space and the pinned
translation and rotation scales. Check the live configuration with the
[reference runtime audit](reference_benchmark.md) before use.

The StackCube planner uses the simulator's grasp flag after each executed
step. This privileged feedback belongs only to the planner. It is absent
from the learned policies' observation dictionaries. The adapter ignores
counterfactual branch feedback. Its state supports episode resets only.
These public pilots do not certify a protected oracle.

## Size the shared protected schedule

The `shared_schedule` section estimates the wider reference workload
from the public contracts. It contains only counts. The current design
needs 1,800 task/start pairs across 12 tasks. Each pair has three clean
controls and two learned families in both conditions. That gives 12,600
reference episodes and 1,799,000 control steps if every episode reaches
its horizon. The registry still requires its own 7,200-episode evidence
matrix. Avoid double counting when a run satisfies both audits. The cube
pilot measures only the registry subset, so the tool leaves the cost of
the remaining tasks unestimated.

Before [committing the private inventories](reference_benchmark.md),
pass the candidate registry to `nyssa commit-reference-split` with
`--track-registry`. This catches schedules that meet the reference floor
but cannot be divided into the required policy runs.
