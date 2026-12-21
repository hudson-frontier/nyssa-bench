# Map multiple failure boundaries on a tested severity grid

Call failure_intervals([0, 1, 2], trials, threshold=0.5) from nyssa_bench.research.failure_intervals. Rows are severity, independent seed and boolean task success. Preserve ineligible trials as None.

A transition brackets a change between two supported grid levels. Missing and uncertain levels inside a bracket are listed explicitly. End statuses indicate whether either side remains unresolved. These are pointwise Wilson intervals on prespecified levels. They cannot establish an exact threshold, a unique transition or simultaneous coverage after adaptive selection.

Run `python -m pytest tests/test_failure_intervals.py` for focused checks.
