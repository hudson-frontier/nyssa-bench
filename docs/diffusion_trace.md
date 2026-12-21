# Audit four-command execution against ManiSkill diffusion plans

Set NYSSA_TRACE_ROOT to the local pilot folder containing parity.json, checkpoint directories and closed-loop bundles. audit_bundle(root, task_id) reads those files without modifying them. load_audited also loads the original pilot checkpoint with LeRobot 0.3.3 or 0.7.1. Register the returned policy as a lifecycle hook as in scripts/diffusion_checkpoint_pilot.py.

The audit binds each lane to the checkpoint and preprocessing hashes and the seed order in its plan. It checks the two observations, 16 planned actions, four committed commands, and any discarded commands at the episode boundary. It verifies executed commands against clean proposals and the two-step delay, and requires both early-stop controls to execute exactly two commands. Age is measured from plan generation to the recorded simulator step completion. Use the pilot script to verify replay files.



Run `python -m pytest tests/test_diffusion_trace.py` for integration contract tests. These tests do not qualify pretrained model performance.

## Package a verified pilot

From the checkout, pass the checkpoint directory containing `parity.json`, the directory containing the three task-named replay bundles, and the original training manifest alongside its HDF5 files.

```bash
python -m scripts.package_diffusion_pilot \
  --checkpoints build/diffusion-pilot-152 \
  --replays build/act-compatibility/diffusion-071-lavapipe \
  --training build/three-task-151/task_robomimic_manifest.json \
  --lock uv.lock --out build/diffusion-evidence-152/nyssa-diffusion-pilot-v1.zip
```

The ZIP contains the three safetensors checkpoints, native trace audit inputs, timings, development replays, and an SHA-256 manifest. The training manifest and data digests establish lineage. The training HDF5 files stay with their original collection. Each replay plan includes its observed package versions. The included lock records the NyssaBench verifier environment. Publication uses a non-replacing rename on Windows and requires hard links on POSIX. An existing destination is preserved even if it appears during staging.

Extract the ZIP into a fresh directory and point `NYSSA_TRACE_ROOT` there to run the trace integration test. Use the archive digest when handing off a copy. Review the ManiSkill asset terms and the destination permissions before sharing the recorded videos. The pilot is development evidence with local simulator starts.
