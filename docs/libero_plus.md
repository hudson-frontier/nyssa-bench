# Pair native LIBERO Plus view and instruction shifts

Experimental implementation for #156. Target upstream [source revision](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182) in an isolated environment.

The report is standalone. Native capture additionally requires the LIBERO Spatial bridge from #156. Install the linked Plus fork and its [assets](https://huggingface.co/datasets/Sylvest/LIBERO-plus) in a second environment because both distributions import as libero. Set NYSSA_LIVE_PLUS=1 in that environment for the live smoke test.

```python
from nyssa_bench.engines.libero_plus import capture, paired_report
trial = capture("view", 7, policy, checkpoint_sha256=weights_digest,
                preprocessing_sha256=preprocess_digest, record=writer.append_data)
report = paired_report(native_trials, view_trials, "view")
```

Run native with the clean distribution and view or language with Plus. Bind the same weight and preprocessing digests to both captures. The report checks those digests, the seed lists, and state index zero. Transfer dataclass records with `dataclasses.asdict` and `Trial(**record)`. Attach paths with `dataclasses.replace` after closing the writer. The caller owns the writer and policy.

The report checks both camera hashes. The view condition may change the external camera while preserving the wrist view and original prompt. The language condition uses the native rewritten instruction and requires both image hashes to match. Unsupported pairs are reported separately. Rendering-stack differences can also change image hashes. The failure step records the unsuccessful terminal step. The percentile interval resamples matched seeds within this one task.

Run `python -m pytest tests/test_libero_plus.py` for fixture checks. Native execution is opt-in. No restoration, benchmark parity or hardware claim follows from fixture results.
