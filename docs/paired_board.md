# Add matched-seed comparisons to strict NyssaBench leaderboards

Run `python -m nyssa_bench.reports.paired_board runs/a runs/b > paired.json` for two or more native run directories. The JSON wraps a strict v3 leaderboard and adds per-task counts for each pair of runs. Names determine left and right, independent of success. Both-success and both-failed counts expose ties. The difference is right minus left success fraction.

Only complete shared-across-task v1 or v2 stride schedules are supported. The command checks episode indices, seeds, coverage and aggregate success against the native files. This is a local analysis of trusted results. Equal seeds alone do not establish identical physical poses, authorize public release, or imply statistical significance. Review paths and claim status before sharing.

Run `python -m pytest tests/test_paired_board.py` for focused checks.
