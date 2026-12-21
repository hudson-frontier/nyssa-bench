# Pair native LIBERO Plus view and instruction shifts

Experimental implementation for #156. Target upstream [source revision](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182) in an isolated environment.

The report is standalone. Native capture additionally requires the LIBERO Spatial bridge from #156. Install the linked Plus fork and its [assets](https://huggingface.co/datasets/Sylvest/LIBERO-plus) in a second environment because both distributions import as libero. Set NYSSA_LIVE_PLUS=1 in that environment for the live smoke test.

```python
from nyssa_bench.engines.libero_plus import capture, paired_report
trial = capture("view", 7, policy, record=writer.append_data)
report = paired_report(native_trials, view_trials, "view")
```

Run native with the clean distribution and view or language with Plus. Use identical policy weights, preprocessing, seed lists and state index zero. Transfer dataclass records with dataclasses.asdict and Trial(**record). Attach paths using dataclasses.replace after closing the writer. The caller owns the writer and policy.

Only the intended modality may change at reset. Unsupported pairs are reported separately. The view condition keeps the original prompt instead of passing filename metadata. The language condition takes the native rewritten instruction. Image hashes are strict and may exclude differences in rendering stacks. Failure step is the unsuccessful terminal step, not inferred error onset. The percentile interval resamples matched seeds within this one task and cannot establish suite-wide uncertainty.

Run `python -m pytest tests/test_libero_plus.py` for fixture checks. Native execution is opt-in. No restoration, benchmark parity or hardware claim follows from fixture results.
