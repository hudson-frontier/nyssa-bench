"""Optional peg entrance geometry layered on the frozen contact encoder."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Literal

import numpy as np

from nyssa_bench.baselines.peg_insertion_features import PegFeatureLayout as BaseLayout
from nyssa_bench.baselines.peg_insertion_features import peg_insertion_features
from nyssa_bench.policies.identity import file_digest

PegFeatureLayout = Literal[BaseLayout, "clearance-v3"]


def geometry_digest(layout: PegFeatureLayout) -> str:
    """Keep the original encoder fingerprint for existing contact checkpoints."""
    base = file_digest(Path(peg_insertion_features.__code__.co_filename))
    if layout == "clearance-v3":
        return hashlib.sha256(bytes.fromhex(base + file_digest(Path(__file__)))).hexdigest()
    if layout not in ("relative-v1", "contact-v2"):
        raise ValueError(f"unknown PegInsertionSide feature layout: {layout!r}")
    return base


def encode_peg(raw: dict[str, Any], *, layout: PegFeatureLayout) -> np.ndarray:
    if layout != "clearance-v3":
        return peg_insertion_features(raw, layout=layout)
    features = peg_insertion_features(raw, layout="contact-v2")
    # Preserve the first 81 contact features. The remaining slots were zero padding.
    head = features[24:27] / 16
    if not features[78] or abs(head[..., 0]) >= 0.18:
        return features
    axis = features[33:36]
    # Retain zero-dimensional array indexing for parity with the training export.
    half_length = features[..., 72] / 20
    clearance = np.maximum((features[..., 75] - features[..., 73]) / 20, 0.001)
    entry = head[..., 0] + half_length
    transverse = head[1:]
    # Project the shaft to the entrance plane. Limit the projection at steep angles.
    shaft = transverse - entry[..., None] * axis[1:] / np.maximum(axis[:1], 0.25)
    local = np.concatenate((
        (entry * 24)[..., None], (head[..., 0] * 24 + 3.12)[..., None],
        transverse / (2 * clearance[..., None]), shaft / (2 * clearance[..., None]),
        axis[1:] * 16, features[38:39] * 16,
        np.linalg.norm(transverse, axis=-1, keepdims=True) / (2 * clearance[..., None]),
        (np.linalg.norm(axis[1:], axis=-1) * 16)[..., None], np.ones_like(head[:1]),
    ))
    features[81:93] = np.clip(local, -2, 2)
    return features


def peg_insertion_observation(observation: dict[str, Any], *, layout: PegFeatureLayout) -> dict[str, Any]:
    return {**observation, "raw": encode_peg(observation["raw"], layout=layout)}
