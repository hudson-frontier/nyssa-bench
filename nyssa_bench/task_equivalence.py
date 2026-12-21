"""Compare explicit task semantics and measured parameters across engines."""

from dataclasses import dataclass
from math import isfinite
from sys import float_info

from nyssa_bench.core.task import TaskSpec

SEMANTICS = (
    "skill",
    "controller",
    "action_units",
    "action_frame",
    "observation",
    "initial_distribution",
    "success",
    "termination",
)
PARAMETERS = (
    "control_hz",
    "horizon_seconds",
    "object_mass_kg",
    "friction",
    "gravity_m_s2",
)


@dataclass(frozen=True)
class TaskProfile:
    task: TaskSpec
    semantics: dict[str, str]
    measured: dict[str, float]
    evidence: str


@dataclass(frozen=True)
class Comparison:
    mismatches: tuple[str, ...]
    deltas: dict[str, float]

    @property
    def compatible(self):
        return not self.mismatches


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _valid(value):
    return (
        type(value) in (float, int)
        and 0 <= value <= float_info.max
        and isfinite(value)
    )


def compare_tasks(
    left: TaskProfile, right: TaskProfile, *, tolerances: dict[str, float]
) -> Comparison:
    """Use absolute tolerances in the named units. Include extra measured axes."""
    if not isinstance(tolerances, dict):
        raise TypeError("expected tolerance map")
    for profile in (left, right):
        if (
            not isinstance(profile.semantics, dict)
            or not isinstance(profile.measured, dict)
            or not all(_text(k) for k in (*profile.semantics, *profile.measured))
        ):
            raise ValueError("invalid profile keys")
    axes = set(PARAMETERS) | left.measured.keys() | right.measured.keys()
    if set(tolerances) != axes or not all(_valid(v) for v in tolerances.values()):
        raise ValueError("provide one finite nonnegative tolerance for every parameter")
    problems = []
    deltas = {}
    for side, p in (("left", left), ("right", right)):
        for field, value in (
            ("evidence", p.evidence),
            ("task_id", p.task.task_id),
            ("engine", p.task.engine),
        ):
            if not _text(value):
                problems.append(f"{side}.{field}")
    if left.task.engine == right.task.engine:
        problems.append("same engine")
    if not _text(left.task.robot) or left.task.robot != right.task.robot:
        problems.append("robot")
    for key in sorted(set(SEMANTICS) | left.semantics.keys() | right.semantics.keys()):
        a, b = left.semantics.get(key), right.semantics.get(key)
        if not _text(a) or a != b:
            problems.append("semantics." + key)
    for key in sorted(axes):
        a, b = left.measured.get(key), right.measured.get(key)
        if (
            not _valid(a)
            or not _valid(b)
            or (
                key in ("control_hz", "horizon_seconds", "object_mass_kg")
                and min(a, b) == 0
            )
        ):
            problems.append("invalid." + key)
            continue
        deltas[key] = abs(a - b)
        if deltas[key] > tolerances[key]:
            problems.append("delta." + key)
    return Comparison(tuple(problems), deltas)
