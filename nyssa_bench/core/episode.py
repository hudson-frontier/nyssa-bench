from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nyssa_bench.failures.protocol import FailureLedgerRecord
    from nyssa_bench.monitors.protocol import MonitorPredictionRecord
    from nyssa_bench.recovery.protocol import CounterfactualRecoveryRecord


@dataclass
class StepRecord:
    observation: dict[str, Any]
    action: Any
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation": _to_jsonable(self.observation),
            "action": _to_jsonable(self.action),
            "reward": _to_jsonable(self.reward),
            "terminated": self.terminated,
            "truncated": self.truncated,
            "info": _to_jsonable(self.info),
        }


@dataclass
class EpisodeResult:
    task_id: str
    episode_index: int
    seed: int
    success: bool
    failure_label: str | None
    metrics: dict[str, float]
    failure_label_source: str | None = None
    steps: list[StepRecord] = field(default_factory=list)
    replay_path: str | None = None
    failure_clip_path: str | None = None
    stressor_context: dict[str, Any] = field(default_factory=dict)
    failure_detector_context: dict[str, Any] = field(default_factory=dict)
    failure_ledger: FailureLedgerRecord | None = None
    failure_monitor_context: dict[str, Any] = field(default_factory=dict)
    failure_monitor_records: list[MonitorPredictionRecord] = field(
        default_factory=list
    )
    counterfactual_recovery: list[CounterfactualRecoveryRecord] = field(
        default_factory=list
    )
    simulator_seed: int | None = None
    simulator_seed_mapping: str | None = None
    simulator_configuration: dict[str, Any] | None = None
    outcome_history: dict[str, Any] | None = None
    initial_observation_sha256: str | None = None
    initial_task_state_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "episode_index": self.episode_index,
            "seed": self.seed,
            **(
                {
                    "simulator_seed": self.simulator_seed,
                    "simulator_seed_mapping": self.simulator_seed_mapping,
                }
                if self.simulator_seed is not None
                else {}
            ),
            "success": self.success,
            **(
                {"simulator_configuration": _to_jsonable(self.simulator_configuration)}
                if self.simulator_configuration is not None else {}
            ),
            **({"outcome_history": self.outcome_history} if self.outcome_history is not None else {}),
            **(
                {"initial_observation_sha256": self.initial_observation_sha256}
                if self.initial_observation_sha256 is not None else {}
            ),
            **(
                {"initial_task_state_sha256": self.initial_task_state_sha256}
                if self.initial_task_state_sha256 is not None else {}
            ),
            "failure_label": self.failure_label,
            "failure_label_source": self.failure_label_source,
            "metrics": self.metrics,
            "replay_path": self.replay_path,
            "failure_clip_path": self.failure_clip_path,
            "stressor_context": _to_jsonable(self.stressor_context),
            "failure_detector_context": _to_jsonable(self.failure_detector_context),
            "failure_ledger": self.failure_ledger.to_dict()
            if self.failure_ledger is not None
            else None,
            "failure_monitor_context": _to_jsonable(self.failure_monitor_context),
            "failure_monitor_records": [
                record.to_dict() for record in self.failure_monitor_records
            ],
            "counterfactual_recovery": [
                record.to_dict() for record in self.counterfactual_recovery
            ],
            "steps": [step.to_dict() for step in self.steps],
        }


def _to_jsonable(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)
