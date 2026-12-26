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
