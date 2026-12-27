# Dataset Export

For failure-driven learning handoff with temporal ledgers, action provenance,
counterfactual branches, stress-boundary context, and mandatory evaluation
exclusions, use [Learning evidence export](learning_evidence_export.md).

v0.1 writes JSON rollouts and a lightweight LeRobot-compatible manifest without requiring LeRobot at runtime.

## Verify a synthetic LeRobotDataset v3 handoff

The local fixture uses the [official LeRobotDataset v3 format](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3).
Use a Python 3.12 environment with the `lerobot` and `dataset` extras.
The fixture supports LeRobot 0.7.1 and the earlier 0.4.3 environment.
Use a fresh output directory so the native writer can create its dataset.

```bash
python -m scripts.lerobot_v3_fixture.verify_roundtrip --out build/lerobot-v3-fixture
python -m scripts.lerobot_v3_fixture.verify_nyssa_formats --out build/lerobot-v3-fixture
```

The first command writes and reopens two synthetic offline episodes at 20 Hz.
It checks five frames for episode boundaries, task instructions, wrist images,
state, executed actions, and timestamp error below `1e-7` seconds. The second
command reopens the complete native dataset and checks frame identity,
timestamps, observations, images and action provenance against the fixture.
It exports the loaded state and actions and reopens the Nyssa Parquet and
RoboMimic files. The held-out episode stays out of the
RoboMimic training export. Sidecars retain proposed and rejected commands and
the failure ledgers. The fixture reports checksum and permission failures
without transferring any data to a remote service.

### Exercise the Hudson Data RLDS reader

With Hudson Data available locally in the same environment, use a second
fresh directory. This optional path creates only the built-in synthetic
episodes. It accepts no external records.

```bash
python -m scripts.lerobot_v3_fixture.verify_roundtrip --hudson-rlds --out build/rlds-v3
python -m scripts.lerobot_v3_fixture.verify_nyssa_formats --out build/rlds-v3
```

The producer interface is `hudson_data.rlds.validated_records`. It reads
selected RLDS mappings, including first, last and terminal flags. The two
fixture episodes end at time limits. Their last steps are nonterminal.
The fixture checks the returned metadata and step values before passing
the decoded frames to the official writer. The report records digests for
the generated RLDS stream, producer reader, generator and conversion code.
Keep the original report with the dataset for the compatibility check.

| Artifact | Checks |
| --- | --- |
| RLDS source | Episode and frame IDs, split, flags, instruction, timestamps, state, wrist RGB and command history |
| LeRobotDataset v3 | Reopened frame order, task, image, state, action and time |
| Parquet | All five offline rows, episode and step order and executed actions |
| RoboMimic HDF5 | Only three eligible training transitions, states and executed commands |
| Sidecars | Camera metadata, units, exclusions, proposed and rejected commands and both failure ledgers |

This fixture exercises the structural reader and an in-memory conversion
of the generated mappings. It does not read a TFDS shard. A real-data
handoff requires a separately approved source and producer evidence.
Neither synthetic episode counts toward closed-loop performance.

Optional HDF5, robomimic HDF5, and Parquet exporters are available through the `dataset` extra:

```bash
uv sync --inexact --extra dataset
```

`--inexact` adds the exporter dependencies without removing simulator or policy
extras already installed in the active environment. A fresh full benchmark
environment can use `uv sync --extra all --extra dev` instead.

Export a run for robomimic BC training:

```bash
uv run nyssa export --run runs/scripted_oracle --format robomimic --out runs/scripted_oracle/robomimic.hdf5
```

The RoboMimic exporter requires a finite Box action contract on every step,
requires consistent action shape and bounds within one HDF5 file, rejects
out-of-bounds demonstrations, and affinely normalizes actions to `[-1, 1]`.
The original bounds are stored in the HDF5 `data` group's
`nyssa_action_transform` attribute. Use `export-task-robomimic` when tasks have
different action contracts.

RoboMimic observation features must be finite. Variance checks use a streaming
stable calculation so small changes around large offsets remain measurable.

The generic HDF5 exporter retains `episode_NNNN` group names for unique episode
indices. Repeated indices receive `_duplicate_NNNN` suffixes; each group records
`task_id`, `episode_index`, and `seed` attributes to preserve episode identity
across tasks and runs. Existing unique-index exports need no migration.

Training and task export commands discover `episodes.json` consistently in
directories and ZIP archives. An aggregate file supersedes per-task copies in
its own subtree; independent sibling runs remain included. Generated
`recovery_dataset` subdirectories and similarly named files are excluded.

JSON and JSONL episode exports preserve the complete
`nyssa-failure-ledger-v1` payload. Legacy failed episodes with only a flat
failure label receive a terminal-only migration event when loaded for export.
Specialized learned-policy exports continue to use the flat label until the
downstream failure-evidence export contract is versioned separately.

## Security And Untrusted Data

Dataset import/export is not a sandbox. Follow [SECURITY.md](../SECURITY.md)
before opening third-party demonstrations, result archives, checkpoints, or
simulator assets.

| Format/path | Main risk | Required handling |
| --- | --- | --- |
| JSON/JSONL/CSV | Resource exhaustion, unsafe paths/metadata, sensitive observations | Validate size/schema/depth, paths, provenance, and redaction before use. |
| ZIP result sources | Compression bombs and oversized members | Inspect member names, uncompressed sizes, ratios, and total size in isolation. |
| HDF5/H5 | Native parser attack surface, external links, huge shapes/dtypes | Open in an isolated resource-limited process; reject unexpected links/objects. |
| Parquet/Arrow | Native parser/codecs and resource exhaustion | Pin patched libraries and enforce schema/row/column/size limits. |
| RoboMimic `.pth` | Pickle-compatible code execution through upstream loader | Treat as executable; load only reviewed checkpoints in isolation. |
| LeRobot/model directories | Model/config/custom Python and mutable remote artifacts | Pin/review all code and revisions; prefer data-only weight formats. |

NyssaBench's ZIP episode loader reads selected `episodes.json` members without
extracting them to disk, which avoids ordinary extraction traversal. It does not
currently enforce compressed/uncompressed size or ratio limits. Do not feed an
untrusted archive to training/export commands outside a resource-limited
throwaway environment.

`import-maniskill-demos` recursively opens `.h5`/`.hdf5` files with h5py and
walks groups containing actions. It does not make adversarial HDF5 safe. Verify
source, checksum, license, expected file/object sizes, environment/task IDs,
observation/action shapes, dtypes, and external-link policy before import.

RoboMimic export performs observation coverage/variance checks and strict finite
Box action validation. These are scientific contract checks, not malware or
parser-safety checks.

## Safe Dataset Workflow

1. Download to quarantine from an authenticated source; record immutable
   revision, checksum, license, and expected size.
2. Inspect archive/container structure without loading model code or extracting
   into the repository.
3. Process in a disposable unprivileged VM/container with no credentials,
   network disabled by default, read-only input, dedicated empty output, and
   CPU/memory/disk/process/time limits.
4. Validate task IDs, episode counts/seeds, observation/action contracts,
   success/failure fields, paths, and provenance.
5. Scan and review produced JSON/manifests/logs before moving them into a trusted
   workspace.
6. Store large data externally; do not commit datasets, checkpoints, videos, or
   result archives to the repository.

For high-risk inputs, a container sharing the host Docker socket, home directory,
SSH agent, cloud credentials, or privileged GPU/devices is not adequate
isolation. Use a dedicated VM/machine.

## Paths And Output Directories

Use a new dedicated output directory. Resolve and verify it before running an
import/export; do not point output at the repository root, a home directory, or
an existing source dataset. Keep input read-only.

Review artifact-internal paths before use. Replay validation confines declared
media paths to a run directory, but not every dataset/checkpoint metadata field
is a safe filesystem path. Never pass untrusted metadata directly to shell
commands, model factories, or output paths.

Generated RoboMimic configs contain resolved absolute data/output paths. Review
before sharing; they can disclose usernames/workspace layout and can direct
training writes to unintended locations on another machine.

## Sensitive Data And Result Packs

Robot episodes may contain camera images, human activity, proprietary scenes,
task instructions, object identities, privileged simulator state, or real-world
telemetry. Confirm consent, data governance, access policy, and redistribution
license before export.

Before sharing a dataset/result pack, inspect:

- episode observations, failure evidence, videos, and HTML;
- run/config/environment/package/Git/policy metadata;
- source paths, commands, stdout/stderr, signed URLs, and external dataset/model
  identifiers;
- archive member names and file permissions;
- model/dataset licenses and customer restrictions.

Remove API tokens, cookies, `.env`, cloud/registry/SSH credentials, internal
URLs, private paths/hostnames, and unauthorized visual/state data. Record
redactions explicitly. If required provenance is removed, lower the result claim
tier rather than presenting the pack as fully reproducible.

Do not open third-party generated HTML in an authenticated browser profile or
serve it from a sensitive application origin. Treat it as active content.
