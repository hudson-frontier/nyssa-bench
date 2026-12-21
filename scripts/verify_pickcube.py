"""Verify the original PickCube development decision and decode each replay cue."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from nyssa_bench.policies.identity import artifact_bytes, file_digest
from scripts.pickcube_checkpoint_pilot import CONDITIONS, EPISODES, ROLES, audit


def _frame(path, index):
    import imageio.v2 as imageio

    with imageio.get_reader(path, format="FFMPEG") as video:
        frame = video.get_data(index)
        if frame.ndim != 3 or not frame.size or frame.shape[-1] != 3:
            raise ValueError("missing RGB cue")


def verify(root, expected):
    root = Path(root).resolve()
    if not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError("expected a lowercase report SHA256")
    path = root / "report.json"
    before = path.read_bytes()
    if hashlib.sha256(before).hexdigest() != expected:
        raise ValueError("report digest mismatch")
    recorded = json.loads(before)
    replay_digests: dict[str, str] = {}
    rebuilt = audit(root, replay_digests=replay_digests)
    if artifact_bytes(recorded) != artifact_bytes(rebuilt):
        raise ValueError("recorded report differs from fresh audit")
    if rebuilt["release_ready"] is not False or rebuilt[
        "matched_pairs"
    ] != EPISODES * len(CONDITIONS):
        raise ValueError("invalid diagnostic scope")
    seen = set()
    for condition in CONDITIONS:
        pairs = rebuilt["conditions"][condition]["pairs"]
        if len(pairs) != EPISODES:
            raise ValueError("incomplete condition")
        for pair in pairs:
            for role in ROLES:
                item = pair[role]
                replay = (root / item["replay"]).resolve(strict=True)
                if (
                    replay.parent != root / f"{role}-{condition}" / "videos"
                    or replay.suffix != ".mp4"
                    or replay in seen
                ):
                    raise ValueError("unexpected or duplicate replay")
                seen.add(replay)
                step = item["observed_step"]
                if type(step) is not int or not 0 <= step < item["steps"]:
                    raise ValueError("invalid replay cue")
                digest = replay_digests[item["replay"]]
                if file_digest(replay) != digest:
                    raise ValueError("replay differs from the audited run")
                _frame(replay, step + 1)
                if file_digest(replay) != digest:
                    raise ValueError("replay changed during cue decoding")
    if before != path.read_bytes():
        raise ValueError("report changed during audit")
    return {
        "report_sha256": expected,
        "plan_sha256": rebuilt["plan_sha256"],
        "matched_pairs": rebuilt["matched_pairs"],
        "decoded_cues": len(seen),
        "decision": rebuilt["decision"],
        "release_ready": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--report-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = verify(args.bundle, args.report_sha256)
        code = {"diagnostic_pass": 0, "fail": 1, "inconclusive": 2}[result["decision"]]
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        RuntimeError,
        ImportError,
        AttributeError,
        EOFError,
    ) as exc:
        parser.exit(3, f"invalid pilot evidence: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
