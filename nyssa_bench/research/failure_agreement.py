"""Compare outcomes only for measured, paired simulator starts."""

from dataclasses import dataclass
from math import isfinite

from nyssa_bench.task_equivalence import compare_tasks


@dataclass(frozen=True)
class Trial:
    start: tuple[float, ...]
    success: bool
    label: str | None = None


def compare(left, right, a, b, *, tolerances, start_atol):
    profile = compare_tasks(left, right, tolerances=tolerances)
    if not profile.compatible:
        raise ValueError(profile.mismatches)
    if (
        type(start_atol) not in (float, int)
        or not isfinite(start_atol)
        or start_atol < 0
    ):
        raise ValueError("invalid start tolerance")
    size = None
    for key, x in (*a.items(), *b.items()):
        if not isinstance(key, str) or not key.strip() or type(x.success) is not bool:
            raise ValueError("invalid pair")
        if x.label is not None and (
            x.success or not isinstance(x.label, str) or not x.label.strip()
        ):
            raise ValueError("invalid failure label")
        if size is None:
            size = len(x.start)
        if (
            not size
            or len(x.start) != size
            or any(type(v) not in (float, int) or not isfinite(v) for v in x.start)
        ):
            raise ValueError("invalid start")
    rows = {}
    matched = agree = known = same = 0
    for key in sorted(a.keys() | b.keys()):
        if key not in a or key not in b:
            rows[key] = "missing_left" if key not in a else "missing_right"
            continue
        x, y = a[key], b[key]
        if max(abs(i - j) for i, j in zip(x.start, y.start, strict=True)) > start_atol:
            rows[key] = "unmatched"
            continue
        matched += 1
        if x.success != y.success:
            rows[key] = "left_only_success" if x.success else "right_only_success"
            continue
        agree += 1
        if x.success:
            rows[key] = "both_success"
        elif None in (x.label, y.label):
            rows[key] = "unknown_label"
        else:
            known += 1
            same += int(x.label == y.label)
            rows[key] = "same_label" if x.label == y.label else "different_label"
    return {
        "pairs": rows,
        "matched": matched,
        "joint_failures_with_labels": known,
        "outcome_agreement": agree / matched if matched else None,
        "label_agreement": same / known if known else None,
        "profile_deltas": profile.deltas,
    }
