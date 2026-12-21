"""Scope one capability registry to one configured engine and task."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Capability:
    supported: bool | None
    evidence: str


def _name(key):
    if not isinstance(key, str) or not key or key.strip() != key:
        raise ValueError("invalid capability name")
    return key


class EngineCapabilities:
    def __init__(self, engine, *, info=None):
        restore = engine.state_restore_capability()
        signals = engine.failure_signal_capabilities(info=info)
        if (
            not isinstance(restore, dict)
            or type(restore.get("supported")) is not bool
            or type(restore.get("captures_rng")) is not bool
        ):
            raise ValueError("invalid restoration contract")
        if not isinstance(signals, (set, frozenset)):
            raise ValueError("expected a signal set")
        self._entries = {}
        self.register(
            {
                "state_restore": restore["supported"],
                "captures_rng": restore["captures_rng"],
            },
            f"state_restore_capability: {restore.get('fidelity', 'unspecified')}",
        )
        self.register(
            {"signal." + _name(k): True for k in signals},
            "failure_signal_capabilities"
            if info is None
            else "failure_signal_capabilities for supplied transition",
        )

    def register(self, features: dict[str, bool], evidence: str):
        if (
            not isinstance(features, dict)
            or not isinstance(evidence, str)
            or not evidence.strip()
        ):
            raise ValueError("expected feature map and evidence")
        pending = {}
        for key, value in features.items():
            if _name(key) in self._entries or type(value) is not bool:
                raise ValueError(f"invalid or duplicate capability {key}")
            pending[key] = Capability(value, evidence)
        self._entries.update(pending)

    def lookup(self, key: str) -> Capability:
        return self._entries.get(_name(key), Capability(None, "no evidence"))

    def missing(self, required):
        if isinstance(required, (str, bytes)):
            raise TypeError("pass a collection of names")
        return {
            key: entry
            for key in required
            if (entry := self.lookup(key)).supported is not True
        }
