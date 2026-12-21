# Regenerate the three pilot checkpoints on CPU

This check reruns inference on recorded states. It does not run a new simulator experiment. The local LeRobot 0.3.3 development checkpoints were trained for 200 optimizer steps. Use the authorized [pilot archive](diffusion_trace.md) in a fresh directory. The repository contains input digests and aggregate numbers only.

With NyssaBench, PyTorch and safetensors installed, run from the repository root.

```bash
python -m scripts.reproduce_diffusion /path/to/extracted-pilot
```

The verifier checks 31 pinned inputs before and after inference. It reuses the native trace audit to validate state histories, control windows and applied delays. A separately implemented PyTorch forward pass reads safetensors, builds two-state conditioning and uses the pilot's 20-step cosine schedule with ten deterministic DDIM updates. It resets the CPU generator per episode, then advances it once per plan in numeric control-step order. No LeRobot installation is required for this comparison.

## Development evidence

Windows, Python 3.13.12, PyTorch 2.11.0 CPU, one inference thread. Each task has three clean starts, three matched two-step delay starts, and two early stops. Counts include the partial final window. All 16 by 7 values in each generated plan were checked.

| Task | Clean plans | Delay plans | Early-stop plans | Maximum absolute error |
| --- | ---: | ---: | ---: | ---: |
| PickCube | 60 | 60 | 2 | 0.00000597 |
| PushCube | 45 | 60 | 2 | 0.00000661 |
| StackCube | 90 | 90 | 2 | 0.00000540 |

The table rounds errors upward. All 411 plans met the absolute tolerance of 0.0001. A larger error returns a nonzero exit code. Missing inputs, changed bytes or invalid evidence abort verification. Exact bytes matter, including line endings. This is a reproducibility check on these specific weights and traces. It does not qualify another model family, a protected split or an independent evaluator.
