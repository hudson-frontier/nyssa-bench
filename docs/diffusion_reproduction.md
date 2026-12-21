# Reproduce recorded Diffusion plans on CPU

This check regenerates plans from recorded states using the three development checkpoints trained for 200 optimizer steps under LeRobot 0.3.3. Extract the authorized [private pilot archive](https://github.com/hudson-frontier/nyssa-bench-evidence/releases/tag/diffusion-pilot-152-v1) into a fresh directory. The archive SHA-256 is `a88236bde858e445de5d0f78e682a81c8c2b274d0de021aed6894fa3603dc4c8`.

With NyssaBench, PyTorch and safetensors installed, run from the repository root.

```bash
python -m scripts.reproduce_diffusion /path/to/extracted-pilot
```

The verifier checks 31 pinned inputs before and after inference. It reuses the native trace audit to validate state histories, control windows and applied delays. A separately implemented PyTorch forward pass reads safetensors, builds two-state conditioning and uses the pilot's 20-step cosine schedule with ten deterministic DDIM updates. It resets the CPU generator per episode, then advances it once per plan in numeric control-step order. No LeRobot installation is required for this comparison.

## Development evidence

Verified on Windows with Python 3.12.12, PyTorch 2.13.0 CPU, and one inference thread. Each task has three clean starts, three matched two-step delay starts, and two early stops. Counts include the partial final window. All 16 by 7 values in each generated plan were checked.

| Task | Clean plans | Delay plans | Early-stop plans | Maximum absolute error |
| --- | ---: | ---: | ---: | ---: |
| PickCube | 60 | 60 | 2 | 0.00000659 |
| PushCube | 45 | 60 | 2 | 0.00000614 |
| StackCube | 90 | 90 | 2 | 0.00000644 |

The table rounds errors upward. All 411 plans met the absolute tolerance of 0.0001. A larger error returns a nonzero exit code. Missing inputs, changed bytes or invalid evidence abort verification. Exact bytes matter, including line endings. This is a reproducibility check on these specific weights and traces. It does not qualify another model family, a protected split or an independent evaluator.
