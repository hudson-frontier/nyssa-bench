from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from hashlib import file_digest
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from pydantic import ValidationError

from nyssa_bench.nep.compatibility import check_nep_compatibility
from nyssa_bench.nep.protocol import NEPManifest


@dataclass(frozen=True)
class NEPValidationIssue:
    code: str
    path: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "path": self.path, "message": self.message}


@dataclass(frozen=True)
class NEPValidationReport:
    valid: bool
    claim_ready: bool
    evaluation_id: str | None
    nep_version: str | None
    content_sha256: str | None
    requested_claim_tier: str | None
    issues: tuple[NEPValidationIssue, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "nyssa-nep-validation-report-v0.1",
            "valid": self.valid,
            "claim_ready": self.claim_ready,
            "evaluation_id": self.evaluation_id,
            "nep_version": self.nep_version,
            "content_sha256": self.content_sha256,
            "requested_claim_tier": self.requested_claim_tier,
            "issues": [issue.to_dict() for issue in self.issues],
        }


def validate_nep_manifest(
    data: Mapping[str, Any],
    *,
    result_pack: Path | None = None,
) -> tuple[NEPValidationReport, NEPManifest | None]:
    version = data.get("nep_version")
    issues = []
    if isinstance(version, str):
        compatibility = check_nep_compatibility(version)
        if not compatibility.compatible:
            issues.append(
                NEPValidationIssue(
                    "incompatible_nep_version",
                    "nep_version",
                    compatibility.reason,
                )
            )
    if issues:
        return _report(data, issues), None
    try:
        manifest = NEPManifest.model_validate(data)
    except ValidationError as exc:
        for error in exc.errors(include_url=False):
            path = ".".join(str(item) for item in error["loc"]) or "$"
            issues.append(
                NEPValidationIssue(
                    "contract_validation_failed",
                    path,
                    str(error["msg"]),
                )
            )
        return _report(data, issues), None
    report = NEPValidationReport(
        valid=True,
        claim_ready=True,
        evaluation_id=manifest.evaluation_id,
        nep_version=manifest.nep_version,
        content_sha256=manifest.content_sha256,
        requested_claim_tier=manifest.claim.requested_tier,
        issues=(),
    )
    if result_pack is not None:
        issues = _check_result_pack(manifest, result_pack)
        if issues:
            return replace(
                report, valid=False, claim_ready=False, issues=tuple(issues)
            ), None
    return report, manifest


def _check_result_pack(manifest: NEPManifest, result_pack: Path) -> list[NEPValidationIssue]:
    root = result_pack.resolve()
    prefix = "nyssa-result-pack://"
    issues = []
    checked = 0
    claim_artifacts = {
        *manifest.claim.evidence_artifact_ids,
        manifest.claim.run_validity_artifact_id,
        manifest.claim.benchmark_validity_artifact_id,
        manifest.claim.real_evidence_artifact_id,
    }
    for artifact in manifest.artifacts:
        location = f"artifacts.{artifact.artifact_id}"
        if not artifact.uri.startswith(prefix):
            if artifact.required or artifact.artifact_id in claim_artifacts:
                issues.append(NEPValidationIssue(
                    "unverified_artifact", location, "required evidence needs a local result-pack URI"
                ))
            continue
        raw_path = artifact.uri.removeprefix(prefix)
        relative = PurePosixPath(raw_path)
        try:
            if (
                not relative.parts
                or relative.is_absolute()
                or relative.as_posix() != raw_path
                or ".." in relative.parts
                or PureWindowsPath(raw_path).drive
                or any(char in raw_path for char in "\\:?#%\0")
            ):
                raise ValueError("expected a canonical relative result-pack URI")
            path = (root / relative).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("artifact is missing or outside the result pack")
            with path.open("rb") as source:
                digest = file_digest(source, "sha256").hexdigest()
            if digest != artifact.sha256:
                raise ValueError("artifact SHA-256 differs from the manifest")
        except (OSError, ValueError, RuntimeError) as exc:
            message = str(exc) if isinstance(exc, ValueError) else "artifact could not be read"
            issues.append(NEPValidationIssue("invalid_pack_artifact", location, message))
        else:
            checked += 1
    if not checked and not issues:
        issues.append(NEPValidationIssue(
            "no_pack_artifacts", "artifacts", "manifest contains no verifiable local evidence"
        ))
    return issues


def _report(
    data: Mapping[str, Any], issues: list[NEPValidationIssue]
) -> NEPValidationReport:
    claim = data.get("claim")
    return NEPValidationReport(
        valid=False,
        claim_ready=False,
        evaluation_id=str(data["evaluation_id"])
        if data.get("evaluation_id") is not None
        else None,
        nep_version=str(data["nep_version"])
        if data.get("nep_version") is not None
        else None,
        content_sha256=str(data["content_sha256"])
        if data.get("content_sha256") is not None
        else None,
        requested_claim_tier=str(claim.get("requested_tier"))
        if isinstance(claim, Mapping) and claim.get("requested_tier") is not None
        else None,
        issues=tuple(issues),
    )
