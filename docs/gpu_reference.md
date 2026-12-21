# Check the twelve GPU task runtimes

Use a native Linux GPU host with the [ManiSkill CI environment](simulator_ci.md), assets and this source checkout. Run `python -m scripts.gpu_reference --out runs/gpu-reference.jsonl`. Use a fresh output path. Each child gets 300 seconds by default, adjustable with --timeout. Worker logs go to the terminal.

The supervisor starts a separate process per task, requests CUDA physics and rendering and checks the live device records. Each completed attempt adds one line. Require exit zero and twelve passing rows. An interrupted or partial file cannot establish coverage. Preserve stderr to diagnose native exits and inspect individual blocked rows before repeating the run.

This checks load, reset, one action and RGB rendering. The separate installed-wheel smoke still needs to exercise restoration and decode replays. Task success predicates and protected evaluation require their own evidence.
