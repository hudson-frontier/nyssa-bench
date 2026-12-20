from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


ARTIFACT_DIGEST_FIELDS = ("checkpoint_sha256", "preprocessing_sha256")


def artifact_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_digests(documents: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    return {
        field: hashlib.sha256(artifact_bytes(documents[field])).hexdigest()
        for field in ARTIFACT_DIGEST_FIELDS
    }


def checked_identity_artifacts(policy: Any, metadata: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    provider = getattr(policy, "identity_artifacts", None)
    if not callable(provider):
        return {}
    documents = provider()
    if documents and (
        not isinstance(documents, dict)
        or set(documents) != set(ARTIFACT_DIGEST_FIELDS)
        or any(not isinstance(value, Mapping) for value in documents.values())
    ):
        raise ValueError("policy must provide both checkpoint and preprocessing identity artifacts")
    if documents and any(
        metadata.get(field) != digest for field, digest in artifact_digests(documents).items()
    ):
        raise ValueError("policy identity artifacts do not match the reported checkpoint and preprocessing digests")
    return documents


def control_artifacts(sources: Mapping[str, Path], preprocessing: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        "checkpoint_sha256": {
            "format": "nyssa-control-implementation-v1",
            "sources": {name: file_digest(path) for name, path in sources.items()},
        },
        "preprocessing_sha256": {"format": "nyssa-control-preprocessing-v1", **preprocessing},
    }
