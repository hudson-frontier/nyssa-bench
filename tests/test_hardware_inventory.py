from datetime import timedelta, timezone
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from nyssa_bench.hardware_study import evaluator as ev
from nyssa_bench.hardware_study import load_hardware_study

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "case,reason",
    [
        ("boundary", None),
        ("offset", None),
        ("early", "predates"),
        ("naive", "time zone"),
        ("changed", "checkpoint"),
        ("invalid", "recovery arm"),
    ],
)
def test_trial_binding(case, reason, monkeypatch):
    study = load_hardware_study(
        ROOT / "configs/hardware/nyssa_hardware_calibration_v0_1.json"
    )
    cell = next(c for c in study.conditions if c.recovery_design == "disabled")
    policy = next(p for p in study.policies if p.policy_id == cell.policy_id)
    at = study.first_trial_not_before
    if case == "early":
        at -= timedelta(microseconds=1)
    if case == "offset":
        at = at.astimezone(timezone(timedelta(hours=-5)))
    if case == "naive":
        at = at.replace(tzinfo=None)
    identity = NS(
        policy_id=policy.policy_id,
        recorded_at=at,
        trial_id="one",
        checkpoint_sha256="a" * 64 if case == "changed" else policy.checkpoint_sha256,
    )
    package = NS(
        metadata={
            "hardware_condition_id": cell.condition_id,
            "recovery_arm": [] if case == "invalid" else "standard",
        },
        real_episode=NS(identity=identity, outcome=NS(task_id=cell.task_id)),
    )
    # Isolate trial admission after file and native package validation.
    monkeypatch.setattr(ev, "_verify", lambda *_: None)
    monkeypatch.setattr(ev.RealEvidencePackage, "load", staticmethod(lambda _: package))
    monkeypatch.setattr(
        ev.RealEvidenceValidator, "validate", lambda *a, **kw: NS(claim_ready=True)
    )
    evidence = study.evidence.model_copy(
        update={"real_evidence_packages": (study.reference_benchmark,)}
    )
    single = study.model_copy(
        update={
            "conditions": (cell.model_copy(update={"trial_count": 1}),),
            "evidence": evidence,
        }
    )
    packages, check = ev._real_evidence_check(single, ROOT)
    if reason:
        assert not packages
        assert check["status"] == "failed"
        assert reason in check["reason"]
        assert "trial coverage differs" in check["reason"]
    else:
        assert packages == [package]
        assert check["status"] == "passed"
