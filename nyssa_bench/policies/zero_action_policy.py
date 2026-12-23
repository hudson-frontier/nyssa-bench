from pathlib import Path
from typing import Any

import numpy as np

from nyssa_bench.policies.base import Policy
from nyssa_bench.policies.identity import artifact_digests, control_artifacts


class ZeroActionPolicy(Policy):
    """Emit a zero command in the simulator's action space."""

    def act(self, observation: dict[str, Any]) -> Any:
        space = observation.get("action_space", {})
        if space.get("type") == "discrete":
            return 0
        if space.get("type") != "box":
            raise ValueError("the zero-action control requires a Box or discrete action space")
        action = np.zeros(tuple(space["shape"]), dtype=space.get("dtype") or float)
        low = np.asarray(space["low"]).reshape(action.shape)
        high = np.asarray(space["high"]).reshape(action.shape)
        if not np.all((low <= action) & (action <= high)):
            raise ValueError("zero lies outside the live action bounds")
        return action

    def identity_artifacts(self) -> dict[str, Any]:
        return control_artifacts(
            {"zero_action_policy": Path(__file__)},
            {"observations": ["action_space"], "command": "zero"},
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "policy_id": "zero_action", "policy_version": "0.1.0", "policy_family": "zero_action",
            "adapter_id": "zero_action", "identity_kind": "implementation",
            "checkpoint_id": "zero-action-implementation-v1",
            **artifact_digests(self.identity_artifacts()),
        }
