from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence, cast

import yaml

from nyssa_bench.core.episode import EpisodeResult, StepRecord
from nyssa_bench.policies.identity import artifact_bytes, checked_identity_artifacts
from nyssa_bench.engines.maniskill_seeds import validate_maniskill_seed_schedule
from nyssa_bench.core.registry import make_engine, make_policy
from nyssa_bench.core.suite import Suite
from nyssa_bench.core.task import REPO_ROOT, TaskSpec
from nyssa_bench.recovery.state import state_sha256
from nyssa_bench.datasets.export_json import export_json
from nyssa_bench.datasets.export_jsonl import export_jsonl
from nyssa_bench.datasets.export_metrics_csv import export_metrics_csv
from nyssa_bench.datasets.provenance import write_dataset_manifest
from nyssa_bench.datasets.recovery import write_recovery_dataset
from nyssa_bench.experts import ExpertProvider, make_expert_provider
from nyssa_bench.failures import (
    FailureEventLedger,
    compact_stressor_context,
    derive_failure_label,
    drain_component_failure_events,
    emit_info_failure_events,
    recovery_attempt_draft,
    stressor_condition_drafts,
    summarize_failure_ledgers,
    terminal_failure_draft,
    verifier_rejection_draft,
    write_failure_ledger_manifest,
)
from nyssa_bench.failures.detectors import (
    FailureDetectorManager,
    build_default_failure_detectors,
    summarize_failure_detectors,
    write_failure_detector_manifest,
)
from nyssa_bench.metrics.failure_mapper import FailureMapper
from nyssa_bench.metrics.robustness import robustness_metrics
from nyssa_bench.metrics.safety import safety_metrics
from nyssa_bench.metrics.success import aggregate_episodes
from nyssa_bench.metrics.vector import (
    METRIC_VECTOR_FORMAT,
    RUN_METRICS_FORMAT,
    build_metric_vector,
)
from nyssa_bench.monitors import (
    FailureMonitor,
    FailureMonitorContract,
    FailureMonitorManager,
    MonitorPrediction,
    MonitorPredictionRecord,
    load_failure_monitors,
    summarize_monitor_records,
    write_monitor_manifest,
)
from nyssa_bench.policies.base import Policy, PolicyLike, load_policy_from_path
from nyssa_bench.reference_benchmark.controls import (
    REFERENCE_CONTROL_FORMAT,
    REFERENCE_LEARNED_FORMAT,
    REFERENCE_ORACLE_FORMAT,
)
from nyssa_bench.randomization import (
    aggregate_stressor_support,
    summarize_stressor_support,
)
from nyssa_bench.recovery import (
    CounterfactualBranchRunner,
    summarize_counterfactual_recovery,
    write_counterfactual_recovery_manifest,
)
from nyssa_bench.replay.video import (
    write_episode_video,
    write_failure_clip,
    write_failure_gallery,
    write_replay_manifest,
)
from nyssa_bench.replay.viewer import write_replay_viewer
from nyssa_bench.reports.comparison import EXPLICIT_EPISODE_STARTS_FORMAT
from nyssa_bench.reports.html_report import Report
from nyssa_bench.runners import (
    EpisodeComponents,
    EpisodeRequest,
    EpisodeRunner,
    LifecycleContext,
    LifecycleDispatcher,
    LifecycleExecutionError,
    LifecycleHook,
    MetricRecorder,
    TransitionLifecycle,
    invoke_component,
)
from nyssa_bench.scenarios import SCENARIO_EXECUTION_FORMAT, write_scenario_execution
from nyssa_bench.stressors import (
    StressorConfig,
    StressorContext,
    StressorPipeline,
    StressorSpec,
    summarize_stressor_execution,
    write_stressor_manifest,
)
from nyssa_bench.metrics.run_claims import RunClaimValidator
from nyssa_bench.utils.reproducibility import (
    environment_metadata,
    git_info,
    make_run_id,
    package_versions,
    utc_now,
    write_json,
)
from nyssa_bench.validity import (
    BenchmarkValidityReport,
    load_benchmark_validity_report,
    write_benchmark_validity_report,
)

EPISODE_SEED_STRIDE = 1_000_000
EPISODE_SEED_FORMAT = "nyssa-episode-seed-v2"
DEFAULT_RECOVERY_ATTRIBUTION_HORIZON = 5
DEFAULT_COUNTERFACTUAL_HORIZON = 10
DEFAULT_COUNTERFACTUAL_MAX_BRANCH_POINTS = 1
RECOVERY_OUTCOME_FORMAT = "nyssa-recovery-outcomes-v1"
RECOVERY_ATTRIBUTION_CRITERION = (
    "task_success_within_bounded_window_before_next_attempt"
)


@dataclass
class _RecoveryAttempt:
    attempt_id: int
    start_step: int
    horizon_steps: int
    applied: bool = False
    plan_length: int = 0
    outcome: str = "pending"
    outcome_step: int | None = None
    event_step_indices: list[int] = field(default_factory=list)
    window_step_indices: list[int] = field(default_factory=list)

    @property
    def attribution_steps(self) -> int:
        return max(1, self.horizon_steps, self.plan_length)

    @property
    def deadline_step(self) -> int:
        return self.start_step + self.attribution_steps - 1

    def resolve(self, outcome: str, step_index: int) -> None:
        if self.outcome == "pending":
            self.outcome = outcome
            self.outcome_step = step_index


@dataclass
class _PolicyHistory:
    """Advance policy history from policy-visible observations, including cached steps."""

    hook: LifecycleHook
    oracle: bool

    @property
    def component_id(self) -> str:
        return self.hook.component_id

    def on_lifecycle(self, context: LifecycleContext, payload: Any) -> None:
        if context.branch_kind is not None:
            return
        if context.phase == "before_step":
            self.hook.on_lifecycle(context, {"observation": copy.deepcopy(payload["observation"])})
        elif self.oracle and context.phase == "after_engine_step" and context.task_id == "maniskill_stack_cube":
            grasp = payload["info"]["is_cubeA_grasped"]
            self.hook.on_lifecycle(context, {"info": {"is_cubeA_grasped": copy.deepcopy(grasp)}})


class PolicyRunner:
    """Evaluation harness for NyssaBench suites."""

    def __init__(
        self,
        policy: str | PolicyLike,
        engine: str = "maniskill",
        episodes: int = 10,
        seed: int = 0,
        out: str | Path | None = None,
        max_steps: int | None = None,
        capture_replay: bool = True,
        expert_provider: str | Path | ExpertProvider | None = None,
        enable_recovery: bool = False,
        enable_verifier: bool = False,
        policy_action_horizon: int = 1,
        policy_execution_horizon: int = 1,
        recovery_attribution_horizon: int = DEFAULT_RECOVERY_ATTRIBUTION_HORIZON,
        counterfactual_repeats: int = 0,
        counterfactual_horizon: int = DEFAULT_COUNTERFACTUAL_HORIZON,
        counterfactual_oracle: bool = False,
        counterfactual_max_branch_points: int = DEFAULT_COUNTERFACTUAL_MAX_BRANCH_POINTS,
        stressor_config: StressorConfig | dict[str, Any] | str | Path | None = None,
        scenario_context: dict[str, Any] | None = None,
        lifecycle_hooks: tuple[LifecycleHook, ...] = (),
        metric_recorders: tuple[MetricRecorder, ...] = (),
        benchmark_validity: BenchmarkValidityReport | str | Path | None = None,
        failure_monitors: Sequence[str | Path | FailureMonitor] = (),
        enable_monitor_intervention: bool = False,
        track_context: dict[str, Any] | None = None,
        identity_tasks: Sequence[TaskSpec] | None = None,
        episode_starts: Mapping[str, Sequence[int]] | None = None,
    ) -> None:
        if int(episodes) <= 0:
            raise ValueError("episodes must be a positive integer")
        if int(episodes) > EPISODE_SEED_STRIDE:
            raise ValueError(f"episodes must not exceed {EPISODE_SEED_STRIDE} per task")
        if int(seed) < 0:
            raise ValueError("seed must be a non-negative integer")
        if int(recovery_attribution_horizon) <= 0:
            raise ValueError("recovery_attribution_horizon must be a positive integer")
        if int(counterfactual_repeats) < 0:
            raise ValueError("counterfactual_repeats must be non-negative")
        if int(counterfactual_horizon) <= 0:
            raise ValueError("counterfactual_horizon must be a positive integer")
        if int(counterfactual_max_branch_points) <= 0:
            raise ValueError(
                "counterfactual_max_branch_points must be a positive integer"
            )
        if counterfactual_oracle and int(counterfactual_repeats) == 0:
            raise ValueError(
                "counterfactual_oracle requires counterfactual_repeats to be positive"
            )
        if int(counterfactual_repeats) > 0 and not enable_recovery:
            raise ValueError(
                "counterfactual branch evaluation requires enable_recovery=True"
            )
        if enable_monitor_intervention and not enable_recovery:
            raise ValueError(
                "monitor intervention requires enable_recovery=True"
            )
        if enable_monitor_intervention and not failure_monitors:
            raise ValueError(
                "monitor intervention requires at least one failure monitor"
            )
        if enable_monitor_intervention and len(failure_monitors) != 1:
            raise ValueError(
                "monitor intervention requires exactly one failure monitor; "
                "compare multiple monitors in observational mode"
            )
        self.policy_ref = policy
        self.track_context = track_context
        self.identity_tasks = identity_tasks
        self.engine_name = engine
        self.episodes = episodes
        self.episode_starts = (
            {task_id: tuple(starts) for task_id, starts in episode_starts.items()}
            if episode_starts is not None
            else None
        )
        self.seed = seed
        self.out = Path(out) if out else None
        self.max_steps = max_steps
        self.capture_replay = capture_replay
        self.expert_provider_ref = expert_provider
        self.enable_recovery = enable_recovery
        self.enable_verifier = enable_verifier
        self.policy_action_horizon = max(1, int(policy_action_horizon))
        self.policy_execution_horizon = max(1, int(policy_execution_horizon))
        self.recovery_attribution_horizon = int(recovery_attribution_horizon)
        self.counterfactual_repeats = int(counterfactual_repeats)
        self.counterfactual_horizon = int(counterfactual_horizon)
        self.counterfactual_oracle = bool(counterfactual_oracle)
        self.counterfactual_max_branch_points = int(counterfactual_max_branch_points)
        self.stressor_config = _coerce_stressor_config(stressor_config)
        self.scenario_context = _coerce_scenario_context(
            scenario_context,
            engine_name=self.engine_name,
            run_seed=self.seed,
            stressor_config=self.stressor_config,
        )
        self.episode_results: list[EpisodeResult] = []
        self.run_metadata: dict[str, Any] = {}
        self._failure_mapper = FailureMapper()
        self.lifecycle_hooks = tuple(lifecycle_hooks)
        self.metric_recorders = tuple(metric_recorders)
        self._lifecycle_dispatcher = LifecycleDispatcher(self.lifecycle_hooks)
        self._transition_lifecycle = TransitionLifecycle(self.lifecycle_hooks)
        self.benchmark_validity = _coerce_benchmark_validity(benchmark_validity)
        self.failure_monitor_refs = tuple(failure_monitors)
        self.enable_monitor_intervention = bool(enable_monitor_intervention)
        self._monitor_contracts: dict[str, FailureMonitorContract] = {}
        self._monitor_support: dict[str, Any] = {}
        self._monitor_records: list[MonitorPredictionRecord] = []

    def evaluate(self, suite: Suite) -> Report:
        if self.episode_starts is None:
            default_starts = tuple(_episode_seed(self.seed, index) for index in range(self.episodes))
            episode_starts = {task.task_id: default_starts for task in suite.tasks}
        else:
            episode_starts = self.episode_starts
            if set(episode_starts) != {task.task_id for task in suite.tasks} or any(
                len(starts) != self.episodes
                or any(type(seed) is not int or seed < 0 for seed in starts)
                or len(set(starts)) != len(starts)
                for starts in episode_starts.values()
            ):
                raise ValueError("explicit starts must supply unique nonnegative seeds for every task")
        if self.engine_name == "maniskill":
            validate_maniskill_seed_schedule(
                seed for starts in episode_starts.values() for seed in starts
            )
        protected_task_digests = (
            {task.task_id: task.runtime_sha256 for task in suite.tasks}
            if self.track_context and self.track_context.get("diagnostic") is False else None
        )
        policy = self._load_policy()
        engine = make_engine(self.engine_name)
        expert_provider = make_expert_provider(self.expert_provider_ref)
        monitor_manager = FailureMonitorManager(
            load_failure_monitors(self.failure_monitor_refs)
        )
        results: list[EpisodeResult] = []
        started_at = utc_now()
        started_perf = time.perf_counter()
        primary_error: BaseException | None = None
        active_task_id = suite.suite_id

        try:
            provider = getattr(policy, "control_step_hook", None)
            history = provider() if callable(provider) else None
            # A policy may also have been registered explicitly as a lifecycle hook.
            # Keep it out of evaluator-only reset, branch, scoring and finalization events.
            observers = tuple(
                h for h in self.lifecycle_hooks if h is not history and (history is None or h is not policy)
            )
            self._lifecycle_dispatcher = LifecycleDispatcher(observers)
            self._transition_lifecycle = TransitionLifecycle(observers)

            def execute(request: EpisodeRequest, components: EpisodeComponents) -> EpisodeResult:
                return self._execute_episode(request, components, history=history)

            episode_runner = EpisodeRunner(execute, hooks=observers)
            prepare_identity = getattr(policy, "prepare_identity", None)
            if self.track_context is not None and callable(prepare_identity):
                prepare_identity(self.identity_tasks or suite.tasks)
            if self.track_context is not None:
                _check_track_policy(self.track_context, _policy_metadata(policy))
            for task in suite.tasks:
                active_task_id = task.task_id
                task_context = LifecycleContext(
                    task_id=task.task_id,
                    episode_index=0,
                    episode_seed=self.seed,
                    phase="task_load",
                )
                self._lifecycle_dispatcher.emit(task_context, {"task": task})
                invoke_component(
                    engine.__class__.__name__,
                    task_context,
                    engine.load_task,
                    task,
                )
                for episode_index, episode_seed in enumerate(episode_starts[task.task_id]):
                    reset_context = LifecycleContext(
                        task_id=task.task_id,
                        episode_index=episode_index,
                        episode_seed=episode_seed,
                        phase="component_reset",
                    )
                    self._lifecycle_dispatcher.emit(reset_context, None)
                    if hasattr(policy, "reset"):
                        invoke_component(
                            policy.__class__.__name__,
                            reset_context,
                            policy.reset,
                            task=task,
                            seed=episode_seed,
                        )
                    invoke_component(
                        expert_provider.__class__.__name__,
                        reset_context,
                        expert_provider.reset,
                        task=task,
                        seed=episode_seed,
                        engine=engine,
                    )
                    request = EpisodeRequest(
                        task=task,
                        episode_index=episode_index,
                        episode_seed=episode_seed,
                    )
                    results.append(
                        episode_runner.run(
                            request,
                            EpisodeComponents(
                                engine=engine,
                                policy=policy,
                                expert=expert_provider,
                                stressor_factory=self._make_stressor_pipeline,
                                detector_factory=self._make_detector_manager,
                                branch_factory=self._make_branch_runner,
                                monitor_manager=monitor_manager,
                                metric_recorders=self.metric_recorders,
                            ),
                        )
                    )
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            cleanup_context = LifecycleContext(
                task_id=active_task_id,
                episode_index=0,
                episode_seed=self.seed,
                phase="resource_cleanup",
            )
            cleanup_errors: list[LifecycleExecutionError] = []
            try:
                self._lifecycle_dispatcher.emit(cleanup_context, None)
            except LifecycleExecutionError as cleanup_error:
                cleanup_errors.append(cleanup_error)
            for component_id, close in (
                (engine.__class__.__name__, engine.close),
                (policy.__class__.__name__, getattr(policy, "close", None)),
                (expert_provider.__class__.__name__, expert_provider.close),
                ("failure_monitor_manager", monitor_manager.close),
            ):
                if not callable(close):
                    continue
                try:
                    invoke_component(component_id, cleanup_context, close)
                except LifecycleExecutionError as cleanup_error:
                    cleanup_errors.append(cleanup_error)
            if cleanup_errors:
                if primary_error is None:
                    first, *remaining = cleanup_errors
                    setattr(first, "additional_cleanup_errors", tuple(remaining))
                    raise first
                setattr(primary_error, "lifecycle_cleanup_errors", tuple(cleanup_errors))

        self.episode_results = results
        self._monitor_contracts = dict(monitor_manager.contracts)
        self._monitor_records = [
            record
            for episode in results
            for record in episode.failure_monitor_records
        ]
        self._monitor_support = _summarize_monitor_support(
            results, self._monitor_contracts
        )
        summary = aggregate_episodes(results)
        counterfactual_recovery = summarize_counterfactual_recovery(results)
        counterfactual_recovery["requested"] = self.counterfactual_repeats > 0
        counterfactual_recovery["configuration"] = self._counterfactual_configuration()
        summary["counterfactual_recovery"] = counterfactual_recovery
        benchmark_validity_payload = (
            self.benchmark_validity.to_dict()
            if self.benchmark_validity is not None
            else None
        )
        summary["benchmark_validity"] = benchmark_validity_payload
        summary_metrics = cast(dict[str, Any], summary.setdefault("metrics", {}))
        summary_metric_ci95 = cast(
            dict[str, Any], summary.setdefault("metric_ci95", {})
        )
        if self.counterfactual_repeats > 0:
            summary_metrics.update(counterfactual_recovery["metrics"])
            summary_metric_ci95.update(counterfactual_recovery["metric_ci95"])
        recovery_outcomes = {
            "format": RECOVERY_OUTCOME_FORMAT,
            "attribution_horizon_steps": self.recovery_attribution_horizon,
            "attribution_criterion": RECOVERY_ATTRIBUTION_CRITERION,
            "attempt_success_rate_denominator": "applied_recovery_attempts",
            "episode_success_rate_denominator": "episodes_with_applied_recovery",
        }
        summary["recovery_outcomes"] = recovery_outcomes
        wall_time_seconds = time.perf_counter() - started_perf
        summary["compute"] = {
            "wall_time_seconds": wall_time_seconds,
            "episodes_per_second": len(results) / wall_time_seconds
            if wall_time_seconds > 0
            else 0.0,
            "training_time_seconds": 0.0,
            "inference_only": True,
        }
        summary["format"] = RUN_METRICS_FORMAT
        declared_task_stressors = {
            task.task_id: summarize_stressor_support(
                task.randomization, self.engine_name
            )
            for task in suite.tasks
        }
        stressor_execution = summarize_stressor_execution(results)
        failure_event_summary = summarize_failure_ledgers(results)
        failure_detector_summary = summarize_failure_detectors(results)
        failure_monitor_metrics = summarize_monitor_records(
            self._monitor_records, self._monitor_contracts
        )
        summary["failure_event_summary"] = failure_event_summary
        summary["failure_detector_summary"] = failure_detector_summary
        summary["failure_monitor_metrics"] = failure_monitor_metrics
        summary["failure_monitor_support"] = self._monitor_support
        if len(self._monitor_contracts) == 1:
            monitor_id, only_monitor = next(
                iter(failure_monitor_metrics["monitors"].items())
            )
            calibration = only_monitor["calibration"]
            summary["failure_prediction_calibration"] = {
                "monitor_id": monitor_id,
                "observability_tier": only_monitor["observability_tier"],
                "ece": calibration["ece"],
                "ci95": calibration["ece_ci95"],
                "sample_size": only_monitor["observed_labels"],
            }
        summary["stressor_execution"] = stressor_execution
        summary["stressor_support"] = _stressor_support_summary(
            stressor_execution,
            fallback=aggregate_stressor_support(declared_task_stressors),
        )
        summary["task_stressor_support"] = declared_task_stressors
        if self.scenario_context:
            summary["scenario"] = self.scenario_context
        metric_vector = build_metric_vector(summary, results)
        summary["metric_vector"] = metric_vector
        policy_metadata = _policy_metadata(policy)
        self.run_metadata = {
            "run_id": make_run_id(suite.suite_id, self._policy_name()),
            "suite_id": suite.suite_id,
            "task_ids": [task.task_id for task in suite.tasks],
            **({"task_runtime_sha256": protected_task_digests} if protected_task_digests is not None else {}),
            "policy_name": self._policy_name(),
            "engine_name": self.engine_name,
            "episodes_per_task": self.episodes,
            "seed": self.seed,
            "seed_protocol": {
                "format": EPISODE_SEED_FORMAT,
                "run_seed": self.seed,
                "episode_seed_stride": EPISODE_SEED_STRIDE,
                "formula": "run_seed * episode_seed_stride + episode_index",
                "shared_across_tasks": True,
            } if self.episode_starts is None else {
                "format": EXPLICIT_EPISODE_STARTS_FORMAT,
                "run_seed": self.seed,
                "shared_across_tasks": len(set(episode_starts.values())) <= 1,
            },
            "started_at": started_at,
            "finished_at": utc_now(),
            "wall_time_seconds": wall_time_seconds,
            "expert_provider": expert_provider.metadata(),
            "recovery_enabled": self.enable_recovery,
            "verifier_enabled": self.enable_verifier,
            "recovery_outcomes": recovery_outcomes,
            "counterfactual_recovery": self._counterfactual_configuration(),
            "policy_metadata": policy_metadata,
            "action_sequence": {
                "action_horizon": self.policy_action_horizon,
                "execution_horizon": self.policy_execution_horizon,
                "receding_horizon": self.policy_action_horizon > 1,
            },
            "stressor_config": self.stressor_config.to_dict()
            if self.stressor_config
            else None,
            "stressor_execution": stressor_execution,
            "failure_event_summary": failure_event_summary,
            "failure_detector_summary": failure_detector_summary,
            "failure_monitors": {
                "intervention_enabled": self.enable_monitor_intervention,
                "contracts": [
                    self._monitor_contracts[key].to_dict()
                    for key in sorted(self._monitor_contracts)
                ],
                "support": self._monitor_support,
                "prediction_count": len(self._monitor_records),
            },
            "metric_vector_format": METRIC_VECTOR_FORMAT,
            "scenario_context": self.scenario_context or None,
            "benchmark_validity": benchmark_validity_payload,
        }
        if policy_metadata.get("policy_id") and policy_metadata.get("checkpoint_sha256"):
            self.run_metadata["logical_policy_id"] = policy_metadata["policy_id"]
        if self.track_context is not None:
            _check_track_policy(self.track_context, policy_metadata)
            self.run_metadata["policy_track"] = self.track_context
        artifacts = checked_identity_artifacts(policy, policy_metadata)
        if self.out and artifacts:
            self.out.mkdir(parents=True, exist_ok=True)
            paths = {}
            for digest_field, filename in (
                ("checkpoint_sha256", "policy_checkpoint_identity.json"),
                ("preprocessing_sha256", "policy_preprocessing_identity.json"),
            ):
                (self.out / filename).write_bytes(artifact_bytes(artifacts[digest_field]))
                paths[digest_field] = filename
            self.run_metadata["policy_identity_artifacts"] = paths
        env_metadata = environment_metadata()
        versions = package_versions()
        git = git_info(REPO_ROOT)
        validation = RunClaimValidator().validate(
            suite=suite,
            engine_name=self.engine_name,
            episodes_per_task=self.episodes,
            episodes=results,
            out_dir=self.out,
            package_versions=versions,
            git_info=git,
            stressor_execution=stressor_execution,
            metric_vector=metric_vector,
            scenario_validation=self.scenario_context.get("validation")
            if self.scenario_context
            else None,
            benchmark_validity=self.benchmark_validity,
            episode_starts=self.episode_starts,
            diagnostic=bool(self.track_context and self.track_context.get("diagnostic")),
        )
        summary["benchmark_tier"] = validation.benchmark_tier
        summary["public_claim"] = validation.public_claim
        summary["public_claim_validation"] = validation.to_dict()
        report = Report(
            suite_id=suite.suite_id,
            policy=self._policy_name(),
            engine=self.engine_name,
            summary=summary,
            run_dir=self.out,
        )
        if self.out:
            self._write_run_artifacts(
                suite, report, env_metadata=env_metadata, versions=versions, git=git
            )
        return report

    def _execute_episode(
        self,
        request: EpisodeRequest,
        components: EpisodeComponents,
        *,
        history: LifecycleHook | None = None,
    ) -> EpisodeResult:
        return self._run_episode(
            components.engine,
            components.policy,
            components.expert,
            request.task,
            request.episode_index,
            request.episode_seed,
            history=history,
            stressor_pipeline=components.stressor_factory(request),
            detector_manager=components.detector_factory(request),
            monitor_manager=components.monitor_manager,
            branch_runner=components.branch_factory(request)
            if components.branch_factory is not None
            else None,
            metric_recorders=components.metric_recorders,
        )

    def _run_episode(
        self,
        engine: Any,
        policy: PolicyLike,
        expert_provider: ExpertProvider,
        task: Any,
        episode_index: int,
        seed: int,
        *,
        history: LifecycleHook | None = None,
        stressor_pipeline: StressorPipeline | None = None,
        detector_manager: FailureDetectorManager | None = None,
        monitor_manager: FailureMonitorManager | None = None,
        branch_runner: CounterfactualBranchRunner | None = None,
        metric_recorders: tuple[MetricRecorder, ...] = (),
    ) -> EpisodeResult:
        # Keep the policy's history current on cached steps. Only the main
        # rollout should advance it, never a counterfactual branch.
        transition_lifecycle = self._transition_lifecycle
        if history is not None:
            if self.track_context is None:
                oracle = _policy_metadata(policy).get("policy_family") == "planner_oracle"
            else:
                oracle = self.track_context.get("format") == REFERENCE_ORACLE_FORMAT or (
                    self.track_context.get("format") == "nyssa-policy-track-run-v1"
                    and self.track_context.get("track_id") == "planner_oracle"
                )
            observers = self._lifecycle_dispatcher.hooks
            transition_lifecycle = TransitionLifecycle((_PolicyHistory(history, oracle), *observers))
        stressor_config = self._task_stressor_config(task)
        stressor_pipeline = stressor_pipeline or self._make_stressor_pipeline(
            EpisodeRequest(task=task, episode_index=episode_index, episode_seed=seed)
        )
        before_reset_context = LifecycleContext(
            task_id=task.task_id,
            episode_index=episode_index,
            episode_seed=seed,
            phase="before_reset",
        )
        self._lifecycle_dispatcher.emit(before_reset_context, None)
        invoke_component(
            "stressor_pipeline",
            before_reset_context,
            stressor_pipeline.before_reset,
            engine,
        )
        observation, reset_info = invoke_component(
            engine.__class__.__name__,
            before_reset_context,
            engine.reset,
            seed=seed,
        )
        initial_observation_sha256 = (
            state_sha256(observation) if self.episode_starts is not None else None
        )
        if self.track_context is not None:
            expected = self.track_context["action_contract"]
            actual = reset_info.get("simulator_configuration") or {}
            space = actual.get("action_space") or {}
            if actual.get("controller") != expected["controller"]:
                raise ValueError("live simulator controller differs from the evaluation binding")
            binding_format = self.track_context.get("format")
            if binding_format in {REFERENCE_CONTROL_FORMAT, REFERENCE_LEARNED_FORMAT, REFERENCE_ORACLE_FORMAT}:
                if any(actual.get(key) != self.track_context[key] for key in ("robot_uid", "horizon_steps")):
                    raise ValueError("live simulator robot or horizon differs from the reference binding")
            if binding_format != REFERENCE_CONTROL_FORMAT and any(
                space.get(key) != expected[key] for key in ("shape", "low", "high")
            ):
                raise ValueError("live simulator action space differs from the policy track")
        observation = _restore_policy_initial_state(engine, policy, observation)
        after_reset_context = LifecycleContext(
            task_id=task.task_id,
            episode_index=episode_index,
            episode_seed=seed,
            phase="after_reset",
        )
        invoke_component(
            "stressor_pipeline",
            after_reset_context,
            stressor_pipeline.after_reset,
            engine,
            observation,
        )
        observation = invoke_component(
            "stressor_pipeline",
            after_reset_context,
            stressor_pipeline.transform_observation,
            observation,
            step_index=-1,
        )
        self._lifecycle_dispatcher.emit(
            after_reset_context,
            {"observation": observation, "reset_info": reset_info},
        )
        active_stressors = compact_stressor_context(
            stressor_pipeline.application_context()
        )
        failure_ledger = FailureEventLedger(
            task_id=task.task_id,
            episode_index=episode_index,
            episode_seed=seed,
            engine_name=self.engine_name,
            stressor_context=active_stressors,
        )
        expert_provider_id = expert_provider.metadata().get("provider_id", "unknown")
        engine_event_emitter = failure_ledger.emitter(
            "simulator_state",
            engine.__class__.__name__,
            annotation_source="engine_adapter",
        )
        policy_event_emitter = failure_ledger.emitter(
            "policy_output",
            policy.__class__.__name__,
            annotation_source="policy_adapter",
        )
        verifier_event_emitter = failure_ledger.emitter(
            "verifier_output",
            expert_provider_id,
            annotation_source="expert_provider",
        )
        stressor_event_emitter = failure_ledger.emitter(
            "stressor",
            "stressor_pipeline",
            annotation_source="stressor_pipeline",
        )
        recovery_event_emitter = failure_ledger.emitter(
            "recovery",
            expert_provider_id,
            annotation_source="recovery_runner",
        )
        detector_manager = detector_manager or self._make_detector_manager(
            EpisodeRequest(task=task, episode_index=episode_index, episode_seed=seed)
        )
        detector_manager.reset(
            task=task,
            engine=engine,
            observation=observation,
            stressor_context=active_stressors,
            reset_info=reset_info,
        )
        monitor_manager = monitor_manager or FailureMonitorManager()
        monitor_manager.reset(
            task=task,
            episode_index=episode_index,
            seed=seed,
            policy=policy,
            engine=engine,
        )
        stressor_event_emitter.emit_many(
            stressor_condition_drafts(active_stressors),
            default_step=0,
        )
        drain_component_failure_events(
            stressor_pipeline, stressor_event_emitter, default_step=0
        )
        emit_info_failure_events(reset_info, engine_event_emitter, default_step=0)
        drain_component_failure_events(engine, engine_event_emitter, default_step=0)
        steps: list[StepRecord] = []
        frames: list[Any] = []
        last_info: dict[str, Any] = {}
        last_reward = 0.0
        last_terminated = False
        last_truncated = False
        expert_intervention_count = 0
        recovery_attempts: list[_RecoveryAttempt] = []
        counterfactual_records: list[Any] = []
        monitor_intervention_links: dict[str, str] = {}
        active_recovery_attempt: _RecoveryAttempt | None = None
        verifier_rejection_count = 0
        action_assessment_count = 0
        action_rejection_count = 0
        policy_action_chunk_count = 0
        policy_cached_action_count = 0
        recovery_plan_action_count = 0
        recovery_cached_action_count = 0
        pending_actions: list[Any] = []
        pending_action_source: str | None = None
        pending_policy_action_timestamp: int | None = None
        pending_recovery_attempt_id: int | None = None
        pending_recovery_action_index = 1
        step_limit = int(self.max_steps or getattr(engine, "max_steps", 1000))
        if self.out and self.capture_replay:
            frame = _safe_render(engine)
            if frame is not None:
                frames.append(frame)

        for step_index in range(step_limit):
            recovery_attempt_id: int | None = None
            recovery_plan_action_index: int | None = None
            verifier_failure_event_id: str | None = None
            if pending_actions:
                action = pending_actions.pop(0)
                action_source = pending_action_source or "pending"
                policy_action_timestamp = (
                    pending_policy_action_timestamp
                    if action_source == "policy"
                    and pending_policy_action_timestamp is not None
                    else step_index
                )
                if action_source == "policy":
                    policy_cached_action_count += 1
                elif action_source == "recovery":
                    recovery_cached_action_count += 1
                    recovery_attempt_id = pending_recovery_attempt_id
                    recovery_plan_action_index = pending_recovery_action_index
                    pending_recovery_action_index += 1
                if not pending_actions:
                    pending_action_source = None
                    pending_policy_action_timestamp = None
                    pending_recovery_attempt_id = None
                    pending_recovery_action_index = 1
                chunk_size = 0
            else:
                before_policy_context = LifecycleContext(
                    task_id=task.task_id,
                    episode_index=episode_index,
                    episode_seed=seed,
                    phase="before_policy",
                    step_index=step_index,
                )
                self._lifecycle_dispatcher.emit(
                    before_policy_context, {"observation": observation}
                )
                raw_action = invoke_component(
                    policy.__class__.__name__,
                    before_policy_context,
                    policy.act,
                    observation,
                )
                self._lifecycle_dispatcher.emit(
                    LifecycleContext(
                        task_id=task.task_id,
                        episode_index=episode_index,
                        episode_seed=seed,
                        phase="after_policy",
                        step_index=step_index,
                    ),
                    {"action": raw_action},
                )
                drain_component_failure_events(
                    policy,
                    policy_event_emitter,
                    default_step=step_index,
                )
                action, pending_actions, chunk_size = _split_action_chunk(
                    raw_action,
                    action_horizon=self.policy_action_horizon,
                    execution_horizon=self.policy_execution_horizon,
                )
                action_source = "policy"
                pending_action_source = "policy" if pending_actions else None
                policy_action_timestamp = step_index
                pending_policy_action_timestamp = (
                    step_index if pending_actions else None
                )
                if chunk_size > 1:
                    policy_action_chunk_count += 1
            before_action_events = detector_manager.observe_before_action(
                step_index=step_index,
                observation=observation,
                action=action,
                task=task,
                engine=engine,
                stressor_context=active_stressors,
            )
            proposed_action = copy.deepcopy(action)
            proposed_action_source = action_source
            detector_manager.emit(
                failure_ledger,
                before_action_events,
                default_step=step_index,
            )
            monitor_predictions: tuple[MonitorPrediction, ...] = ()
            if action_source == "policy":
                monitor_predictions = monitor_manager.predict(
                    step_index=step_index,
                    observation=observation,
                    proposed_action=proposed_action,
                    policy=policy,
                    engine=engine,
                    policy_action_timestamp=policy_action_timestamp,
                    failure_event_ids=tuple(
                        event.event_id for event in failure_ledger.events
                    ),
                )
            monitor_recommendations = tuple(
                prediction
                for prediction in monitor_predictions
                if prediction.intervention_recommended
            )
            selected_monitor_recommendation = (
                min(
                    monitor_recommendations,
                    key=lambda prediction: (-prediction.risk, prediction.monitor_id),
                )
                if monitor_recommendations
                else None
            )
            expert_info: dict[str, Any] = {
                "expert_provider": expert_provider_id,
                "expert_intervention": False,
                "recovery_attempted": False,
                "recovery_applied": False,
                "recovery_success": False,
                "recovery_attempt_id": recovery_attempt_id,
                "recovery_attribution_attempt_id": active_recovery_attempt.attempt_id
                if active_recovery_attempt is not None
                else None,
                "recovery_plan_action_index": recovery_plan_action_index,
                "recovery_outcome": None,
                "recovery_outcome_step": None,
                "recovery_plan_outcome": None,
                "recovery_plan_success": False,
                "recovery_attribution_start_step": None,
                "recovery_attribution_end_step": None,
                "recovery_attribution_horizon_steps": None,
                "recovery_attribution_criterion": None,
                "verifier_rejected": False,
                "action_assessed": False,
                "action_rejected": False,
                "policy_action_chunk_size": chunk_size,
                "policy_cached_action": chunk_size == 0 and action_source == "policy",
                "recovery_cached_action": action_source == "recovery",
                "action_source": action_source,
                "proposed_action": proposed_action,
                "proposed_action_source": proposed_action_source,
                "proposed_action_timestamp": policy_action_timestamp,
                "proposed_action_age_steps": (
                    step_index - policy_action_timestamp
                ),
                "rejected_action": None,
                "oracle_action": action if action_source == "expert" else None,
                "recovery_action": action if action_source == "recovery" else None,
                "failure_monitor_prediction_ids": [
                    prediction.prediction_id for prediction in monitor_predictions
                ],
                "failure_monitor_recommendation_ids": [
                    prediction.prediction_id
                    for prediction in monitor_recommendations
                ],
                "failure_monitor_intervention_enabled": (
                    self.enable_monitor_intervention
                ),
                "failure_monitor_intervention_triggered": False,
                "failure_monitor_intervention_prediction_id": None,
            }
            if (
                self.enable_verifier or self.enable_recovery
            ) and action_source != "recovery":
                verifier_context = LifecycleContext(
                    task_id=task.task_id,
                    episode_index=episode_index,
                    episode_seed=seed,
                    phase="before_verifier",
                    step_index=step_index,
                )
                self._lifecycle_dispatcher.emit(
                    verifier_context,
                    {"observation": observation, "action": action},
                )
                score = invoke_component(
                    expert_provider_id,
                    verifier_context,
                    expert_provider.score_action,
                    observation,
                    action,
                    task=task,
                    engine=engine,
                )
                score_payload = score.to_dict()
                action_assessment_count += 1
                expert_info["action_assessed"] = True
                expert_info["action_assessment"] = score_payload
                if self.enable_verifier:
                    expert_info["verifier"] = score_payload
                if not score.accepted:
                    action_rejection_count += 1
                    expert_info["action_rejected"] = True
                    expert_info["rejected_action"] = copy.deepcopy(proposed_action)
                    if self.enable_verifier:
                        verifier_rejection_count += 1
                        expert_info["verifier_rejected"] = True
                    verifier_event = verifier_event_emitter.emit(
                        verifier_rejection_draft(
                            score_payload,
                            step_index=step_index,
                            recovery_enabled=self.enable_recovery,
                        )
                    )
                    verifier_failure_event_id = verifier_event.event_id
                drain_component_failure_events(
                    expert_provider,
                    verifier_event_emitter,
                    default_step=step_index,
                )
                self._lifecycle_dispatcher.emit(
                    LifecycleContext(
                        task_id=task.task_id,
                        episode_index=episode_index,
                        episode_seed=seed,
                        phase="after_verifier",
                        step_index=step_index,
                    ),
                    score_payload,
                )
            monitor_intervention_requested = bool(
                self.enable_monitor_intervention
                and selected_monitor_recommendation is not None
            )
            if (
                self.enable_monitor_intervention
                and selected_monitor_recommendation is not None
            ):
                expert_info["failure_monitor_intervention_triggered"] = True
                expert_info["failure_monitor_intervention_prediction_id"] = (
                    selected_monitor_recommendation.prediction_id
                )
            recovery_requested = bool(
                expert_info["action_rejected"] or monitor_intervention_requested
            )
            if self.enable_recovery and recovery_requested:
                if active_recovery_attempt is not None:
                    active_recovery_attempt.resolve(
                        "superseded",
                        max(active_recovery_attempt.start_step, step_index - 1),
                    )
                    active_recovery_attempt = None
                recovery_attempt = _RecoveryAttempt(
                    attempt_id=len(recovery_attempts) + 1,
                    start_step=step_index,
                    horizon_steps=self.recovery_attribution_horizon,
                    event_step_indices=[step_index],
                )
                recovery_attempts.append(recovery_attempt)
                recovery_attempt_id = recovery_attempt.attempt_id
                expert_info["recovery_attempted"] = True
                expert_info["recovery_attempt_id"] = recovery_attempt_id
                expert_info["recovery_attribution_attempt_id"] = recovery_attempt_id
                continuation_actions = [
                    copy.deepcopy(action),
                    *copy.deepcopy(pending_actions),
                ]
                if expert_info["action_rejected"] and monitor_intervention_requested:
                    recovery_trigger_kind = "verifier_and_failure_monitor"
                elif monitor_intervention_requested:
                    recovery_trigger_kind = "failure_monitor_recommendation"
                else:
                    recovery_trigger_kind = "recovery_decision"
                monitor_reason = (
                    f"{selected_monitor_recommendation.monitor_id}:"
                    f"risk={selected_monitor_recommendation.risk:.6f}"
                    if selected_monitor_recommendation is not None
                    else None
                )
                verifier_reason = (
                    expert_info.get("action_assessment", {}).get("reason")
                    if expert_info["action_rejected"]
                    else None
                )
                recovery_reason = verifier_reason or monitor_reason
                recovery_context = LifecycleContext(
                    task_id=task.task_id,
                    episode_index=episode_index,
                    episode_seed=seed,
                    phase="before_recovery",
                    step_index=step_index,
                )
                self._lifecycle_dispatcher.emit(
                    recovery_context,
                    {"recovery_attempt_id": recovery_attempt_id},
                )
                recovery_plan = invoke_component(
                    expert_provider_id,
                    recovery_context,
                    expert_provider.recover,
                    state=_safe_get_state(engine, observation=observation),
                    failure=recovery_reason,
                    task=task,
                    engine=engine,
                )
                if recovery_plan:
                    recovery_plan = list(recovery_plan)
                    if (
                        branch_runner is not None
                        and len(counterfactual_records)
                        < self.counterfactual_max_branch_points
                    ):
                        branch_record = branch_runner.evaluate_recovery(
                            engine=engine,
                            policy=policy,
                            expert=expert_provider,
                            stressors=stressor_pipeline,
                            task=task,
                            observation=observation,
                            task_id=task.task_id,
                            episode_index=episode_index,
                            episode_seed=seed,
                            step_index=step_index,
                            recovery_attempt_id=recovery_attempt_id,
                            continuation_actions=continuation_actions,
                            recovery_actions=recovery_plan,
                            trigger_reason=recovery_reason,
                            trigger_event_id=verifier_failure_event_id,
                            trigger_kind=recovery_trigger_kind,
                        )
                        counterfactual_records.append(branch_record)
                        for prediction in monitor_recommendations:
                            monitor_intervention_links[prediction.prediction_id] = (
                                branch_record.branch_point.branch_point_id
                            )
                        expert_info["counterfactual_branch_point_id"] = (
                            branch_record.branch_point.branch_point_id
                        )
                        expert_info["counterfactual_restoration_grade"] = (
                            branch_record.branch_point.restoration_grade
                        )
                    recovery_attempt.applied = True
                    recovery_attempt.plan_length = len(recovery_plan)
                    active_recovery_attempt = recovery_attempt
                    action = recovery_plan[0]
                    pending_actions = recovery_plan[1:]
                    pending_action_source = "recovery" if pending_actions else None
                    pending_policy_action_timestamp = None
                    pending_recovery_attempt_id = (
                        recovery_attempt_id if pending_actions else None
                    )
                    pending_recovery_action_index = 1
                    recovery_plan_action_count += len(recovery_plan)
                    if not expert_info["expert_intervention"]:
                        expert_intervention_count += 1
                    expert_info["expert_intervention"] = True
                    expert_info["recovery_applied"] = True
                    expert_info["action_source"] = "recovery"
                    expert_info["recovery_action"] = copy.deepcopy(action)
                    expert_info["recovery_plan_action_index"] = 0
                    expert_info["recovery_plan_length"] = len(recovery_plan)
                    expert_info["recovery_plan_pending_count"] = len(pending_actions)
                    recovery_details = getattr(
                        expert_provider, "last_recovery_details", None
                    )
                    if isinstance(recovery_details, dict):
                        expert_info["recovery_plan"] = recovery_details
                else:
                    recovery_attempt.resolve("not_applied", step_index)
                self._lifecycle_dispatcher.emit(
                    LifecycleContext(
                        task_id=task.task_id,
                        episode_index=episode_index,
                        episode_seed=seed,
                        phase="after_recovery",
                        step_index=step_index,
                    ),
                    {
                        "recovery_attempt_id": recovery_attempt_id,
                        "applied": recovery_attempt.applied,
                        "plan_length": recovery_attempt.plan_length,
                    },
                )
                recovery_event_emitter.emit(
                    recovery_attempt_draft(
                        step_index=step_index,
                        attempt_id=recovery_attempt_id,
                        applied=recovery_attempt.applied,
                        plan_length=recovery_attempt.plan_length,
                        reason=recovery_reason,
                        verifier_event_id=verifier_failure_event_id,
                    )
                )
                drain_component_failure_events(
                    expert_provider,
                    recovery_event_emitter,
                    default_step=step_index,
                )
            if (
                self.enable_verifier
                and expert_info["action_rejected"]
                and not expert_info["recovery_applied"]
            ):
                expert_action = expert_provider.act(
                    observation, task=task, engine=engine
                )
                if expert_action is not None:
                    action = expert_action
                    pending_actions = []
                    pending_action_source = None
                    pending_policy_action_timestamp = None
                    pending_recovery_attempt_id = None
                    pending_recovery_action_index = 1
                    expert_intervention_count += 1
                    expert_info["expert_intervention"] = True
                    expert_info["action_source"] = "expert"
                    expert_info["oracle_action"] = copy.deepcopy(action)
            drain_component_failure_events(
                expert_provider,
                verifier_event_emitter,
                default_step=step_index,
            )
            def after_engine_step(step_info: dict[str, Any]) -> None:
                engine_info_events = emit_info_failure_events(
                    step_info,
                    engine_event_emitter,
                    default_step=step_index,
                )
                if "failure_events" in step_info:
                    step_info["engine_failure_event_ids"] = [
                        event.event_id for event in engine_info_events
                    ]
                    step_info.pop("failure_events", None)
                drain_component_failure_events(
                    engine,
                    engine_event_emitter,
                    default_step=step_index,
                )

            def after_stressors(_: Any) -> None:
                nonlocal active_stressors
                active_stressors = compact_stressor_context(
                    stressor_pipeline.application_context()
                )
                failure_ledger.set_stressor_context(active_stressors)
                drain_component_failure_events(
                    stressor_pipeline,
                    stressor_event_emitter,
                    default_step=step_index,
                )

            transition = transition_lifecycle.execute(
                engine=engine,
                stressors=stressor_pipeline,
                observation=observation,
                action=action,
                task_id=task.task_id,
                episode_index=episode_index,
                episode_seed=seed,
                step_index=step_index,
                after_engine_step=after_engine_step,
                after_stressors=after_stressors,
            )
            action_before_stressors = transition.action_before_stressors
            action = transition.action
            next_observation = transition.observation
            reward = transition.reward
            terminated = transition.terminated
            truncated = transition.truncated
            info = transition.info
            last_reward = reward
            last_terminated = terminated
            last_truncated = truncated
            detector_emissions = detector_manager.observe_after_action(
                step_index=step_index,
                pre_observation=observation,
                post_observation=next_observation,
                action=action,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                info=info,
                task=task,
                engine=engine,
                stressor_context=active_stressors,
            )
            detector_emissions.extend(
                detector_manager.detect(
                    step_index=step_index,
                    observation=next_observation,
                    action=action,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                    info=info,
                    task=task,
                    engine=engine,
                    stressor_context=active_stressors,
                )
            )
            detector_manager.emit(
                failure_ledger,
                detector_emissions,
                default_step=step_index,
            )
            expert_info["action_before_stressors"] = action_before_stressors
            expert_info["executed_action_before_stressors"] = action_before_stressors
            expert_info["stressor_action_modified"] = not _actions_equal(
                action_before_stressors, action
            )
            expert_info["stressor_condition_id"] = stressor_config.condition_id
            expert_info["stressor_applications"] = [
                application.to_dict() for application in stressor_pipeline.applications
            ]
            expert_info["stressor_state"] = stressor_pipeline.get_state()
            expert_info["failure_event_ids"] = [
                event.event_id
                for event in failure_ledger.events
                if event.onset_step == step_index
            ]
            info = {**info, **expert_info}
            if self.out and self.capture_replay:
                frame = _safe_render(engine)
                if frame is not None:
                    frames.append(frame)
            steps.append(
                StepRecord(
                    observation=observation,
                    action=action,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                    info=info,
                )
            )
            transition_context = LifecycleContext(
                task_id=task.task_id,
                episode_index=episode_index,
                episode_seed=seed,
                phase="after_step",
                step_index=step_index,
            )
            for recorder in metric_recorders:
                invoke_component(
                    recorder.recorder_id,
                    transition_context,
                    recorder.record_transition,
                    transition_context,
                    transition,
                )
            if recovery_attempt_id is not None:
                attempt = recovery_attempts[recovery_attempt_id - 1]
                if step_index not in attempt.event_step_indices:
                    attempt.event_step_indices.append(step_index)
            if active_recovery_attempt is not None:
                active_recovery_attempt.window_step_indices.append(step_index)
                if bool(info.get("success", False)):
                    active_recovery_attempt.resolve("success", step_index)
                    active_recovery_attempt = None
                elif terminated:
                    active_recovery_attempt.resolve("episode_terminated", step_index)
                    active_recovery_attempt = None
                elif truncated:
                    active_recovery_attempt.resolve("episode_truncated", step_index)
                    active_recovery_attempt = None
                elif step_index >= active_recovery_attempt.deadline_step:
                    active_recovery_attempt.resolve("window_expired", step_index)
                    active_recovery_attempt = None
            observation = next_observation
            last_info = info
            if terminated or truncated:
                break

        if active_recovery_attempt is not None:
            active_recovery_attempt.resolve("episode_ended", max(0, len(steps) - 1))
        _annotate_recovery_outcomes(steps, recovery_attempts)
        success = bool(last_info.get("success", False))
        first_success_step = next(
            (index for index, step in enumerate(steps) if step.info.get("success")), None
        )
        finalize_events = detector_manager.finalize(
            step_index=max(0, len(steps) - 1),
            final_observation=observation,
            reward=last_reward,
            terminated=last_terminated,
            truncated=last_truncated,
            success=success,
            info=last_info,
            task=task,
            engine=engine,
            stressor_context=active_stressors,
        )
        emitted_final = detector_manager.emit(
            failure_ledger,
            finalize_events,
            default_step=max(0, len(steps) - 1),
        )
        if steps and emitted_final:
            steps[-1].info.setdefault("failure_event_ids", []).extend(
                [event.event_id for event in emitted_final]
            )
        classification = self._failure_mapper.classify(
            last_info,
            task_spec=task,
            step_count=len(steps),
            terminated=bool(steps[-1].terminated) if steps else False,
            truncated=bool(last_info.get("truncated", False))
            or (bool(steps[-1].truncated) if steps else False),
        )
        failure_label = None if success else classification.label
        if failure_label is not None:
            terminal_emitter = failure_ledger.emitter(
                "task_logic" if classification.source == "env" else "legacy_mapper",
                "environment_task"
                if classification.source == "env"
                else "FailureMapper",
                annotation_source="environment"
                if classification.source == "env"
                else "automatic_mapper",
            )
            terminal_event = terminal_emitter.emit(
                terminal_failure_draft(
                    label=failure_label,
                    label_source=classification.source,
                    reason=classification.reason,
                    info=last_info,
                    step_index=max(0, len(steps) - 1),
                )
            )
            if steps:
                steps[-1].info.setdefault("failure_event_ids", []).append(
                    terminal_event.event_id
                )
        failure_ledger_record = failure_ledger.snapshot()
        failure_monitor_records = list(
            monitor_manager.finalize(
                success=success,
                truncated=last_truncated,
                episode_steps=len(steps),
                failure_ledger=failure_ledger_record,
                intervention_links=monitor_intervention_links,
            )
        )
        failure_monitor_context = monitor_manager.manifest()
        failure_detector_context = detector_manager.manifest(
            events=failure_ledger_record.events
        )
        failure_label = derive_failure_label(
            failure_ledger_record,
            fallback=failure_label,
        )
        recovery_attempt_count = len(recovery_attempts)
        recovery_applied_count = sum(
            1 for attempt in recovery_attempts if attempt.applied
        )
        recovery_success_count = sum(
            1 for attempt in recovery_attempts if attempt.outcome == "success"
        )
        recovery_failure_count = recovery_applied_count - recovery_success_count
        recovery_not_applied_count = recovery_attempt_count - recovery_applied_count
        recovery_episode_attempt_count = int(recovery_attempt_count > 0)
        recovery_episode_applied_count = int(recovery_applied_count > 0)
        recovery_episode_success_count = int(recovery_success_count > 0)
        counterfactual_episode_summary = summarize_counterfactual_recovery(
            [
                {
                    "counterfactual_recovery": counterfactual_records,
                    "metrics": {
                        "counterfactual_eligible_branch_point_count": float(
                            recovery_applied_count
                            if self.counterfactual_repeats > 0
                            else 0
                        )
                    },
                }
            ]
        )
        counterfactual_episode_metrics = (
            {
                "counterfactual_skipped_branch_point_count": float(
                    max(0, recovery_applied_count - len(counterfactual_records))
                ),
                **counterfactual_episode_summary["metrics"],
            }
            if self.counterfactual_repeats > 0
            else {}
        )
        metrics = {
            "completion_time": float(last_info.get("completion_time", len(steps))),
            "path_efficiency": float(last_info.get("path_efficiency", 0.0)),
            "grasp_success_rate": 1.0
            if bool(last_info.get("grasp_success", False))
            else 0.0,
            "expert_intervention_count": float(expert_intervention_count),
            "expert_intervention_rate": float(expert_intervention_count / len(steps))
            if steps
            else 0.0,
            "recovery_attempt_count": float(recovery_attempt_count),
            "recovery_applied_count": float(recovery_applied_count),
            "recovery_success_count": float(recovery_success_count),
            "recovery_failure_count": float(recovery_failure_count),
            "recovery_not_applied_count": float(recovery_not_applied_count),
            "recovery_success_rate": float(
                recovery_success_count / recovery_applied_count
            )
            if recovery_applied_count
            else 0.0,
            "recovery_episode_attempt_count": float(recovery_episode_attempt_count),
            "recovery_episode_applied_count": float(recovery_episode_applied_count),
            "recovery_episode_success_count": float(recovery_episode_success_count),
            "recovery_episode_success_rate": float(
                recovery_episode_success_count / recovery_episode_applied_count
            )
            if recovery_episode_applied_count
            else 0.0,
            "verifier_rejection_count": float(verifier_rejection_count),
            "verifier_rejection_rate": float(verifier_rejection_count / len(steps))
            if steps
            else 0.0,
            "action_assessment_count": float(action_assessment_count),
            "action_assessment_rate": float(action_assessment_count / len(steps))
            if steps
            else 0.0,
            "action_rejection_count": float(action_rejection_count),
            "action_rejection_rate": float(
                action_rejection_count / action_assessment_count
            )
            if action_assessment_count
            else 0.0,
            "policy_action_chunk_count": float(policy_action_chunk_count),
            "policy_cached_action_count": float(policy_cached_action_count),
            "policy_cached_action_rate": float(policy_cached_action_count / len(steps))
            if steps
            else 0.0,
            "recovery_plan_action_count": float(recovery_plan_action_count),
            "recovery_cached_action_count": float(recovery_cached_action_count),
            "recovery_cached_action_rate": float(
                recovery_cached_action_count / len(steps)
            )
            if steps
            else 0.0,
            **counterfactual_episode_metrics,
            "drop_rate": 1.0 if failure_label == "object_slip" else 0.0,
            "stressor_applied_count": float(
                sum(
                    application.status == "applied"
                    for application in stressor_pipeline.applications
                )
            ),
            "stressor_unsupported_count": float(
                sum(
                    application.status == "unsupported"
                    for application in stressor_pipeline.applications
                )
            ),
            **safety_metrics({**last_info, "failure_label": failure_label}),
            **robustness_metrics({**last_info, "failure_label": failure_label}),
        }
        episode = EpisodeResult(
            task_id=task.task_id,
            episode_index=episode_index,
            seed=seed,
            simulator_configuration=reset_info.get("simulator_configuration"),
            initial_observation_sha256=initial_observation_sha256,
            initial_task_state_sha256=reset_info.get("initial_task_state_sha256"),
            outcome_history={
                "success_at_any_step": first_success_step is not None,
                "final_success": success,
                "first_success_step": first_success_step,
                "terminated_on_first_success": bool(
                    first_success_step == len(steps) - 1 and last_terminated
                ),
            },
            simulator_seed=reset_info.get("simulator_seed"),
            simulator_seed_mapping=reset_info.get("simulator_seed_mapping"),
            success=success,
            failure_label=failure_label,
            metrics=metrics,
            failure_label_source=None if success else classification.source,
            steps=steps,
            stressor_context=stressor_pipeline.manifest(),
            failure_detector_context=failure_detector_context,
            failure_ledger=failure_ledger_record,
            failure_monitor_context=failure_monitor_context,
            failure_monitor_records=failure_monitor_records,
            counterfactual_recovery=counterfactual_records,
        )
        if self.out and self.capture_replay:
            episode.replay_path = write_episode_video(
                frames, self.out, task.task_id, episode_index
            )
            if episode.replay_path is None:
                raise RuntimeError(
                    "Replay capture was requested, but no video could be written. "
                    "Install and verify the simulator rendering stack, then rerun, "
                    "or pass --no-replay for non-public smoke runs."
                )
        return episode

    def _task_stressor_config(self, task: Any) -> StressorConfig:
        task_stressors = task.randomization.get("stressors", [])
        if not isinstance(task_stressors, list):
            raise ValueError(
                f"Task '{task.task_id}' randomization.stressors must be a list"
            )
        task_specs = tuple(
            StressorSpec.from_dict(dict(item)) for item in task_stressors
        )
        if self.stressor_config is None:
            condition_id = f"task:{task.task_id}" if task_specs else "clean"
            return StressorConfig(condition_id=condition_id, stressors=task_specs)
        return StressorConfig(
            condition_id=self.stressor_config.condition_id,
            stressors=(*task_specs, *self.stressor_config.stressors),
            unsupported_policy=self.stressor_config.unsupported_policy,
        )

    def _make_stressor_pipeline(self, request: EpisodeRequest) -> StressorPipeline:
        task = request.task
        config = self._task_stressor_config(task)
        return StressorPipeline(
            config.stressors,
            context=StressorContext(
                engine_name=self.engine_name,
                task_id=task.task_id,
                observation_mode=_task_mode(task, "obs_mode", "observation"),
                action_mode=_task_mode(task, "control_mode", "action"),
            ),
            episode_seed=request.episode_seed,
            condition_id=config.condition_id,
            unsupported_policy=config.unsupported_policy,
        )

    def _make_detector_manager(
        self, request: EpisodeRequest
    ) -> FailureDetectorManager:
        del request
        return FailureDetectorManager(
            detectors=build_default_failure_detectors(),
            engine_name=self.engine_name,
        )

    def _make_branch_runner(
        self, request: EpisodeRequest
    ) -> CounterfactualBranchRunner | None:
        del request
        if self.counterfactual_repeats <= 0:
            return None
        return CounterfactualBranchRunner(
            repeats=self.counterfactual_repeats,
            horizon_steps=self.counterfactual_horizon,
            include_oracle=self.counterfactual_oracle,
            transition_lifecycle=self._transition_lifecycle,
        )

    def _counterfactual_configuration(self) -> dict[str, Any]:
        return {
            "enabled": self.counterfactual_repeats > 0,
            "repeats": self.counterfactual_repeats,
            "horizon_steps": self.counterfactual_horizon,
            "include_oracle": self.counterfactual_oracle,
            "max_branch_points_per_episode": self.counterfactual_max_branch_points,
            "trigger": "applied_recovery_request",
            "trigger_sources": [
                "verifier_rejection",
                *(
                    ["failure_monitor_recommendation"]
                    if self.enable_monitor_intervention
                    else []
                ),
            ],
            "required_state": [
                "simulator",
                "policy",
                "stressor_pipeline",
                "process_rng",
            ],
            "matched_branches": [
                "continue",
                "recovery",
                *(["oracle"] if self.counterfactual_oracle else []),
            ],
        }

    def _load_policy(self) -> PolicyLike:
        if isinstance(self.policy_ref, Policy):
            return self.policy_ref
        if not isinstance(self.policy_ref, str) and callable(
            getattr(self.policy_ref, "act", None)
        ):
            return self.policy_ref
        path = Path(str(self.policy_ref))
        if path.suffix == ".py" or path.exists():
            return load_policy_from_path(path)
        return make_policy(str(self.policy_ref))

    def _policy_name(self) -> str:
        if isinstance(self.policy_ref, str):
            return self.policy_ref
        return self.policy_ref.__class__.__name__

    def _write_run_artifacts(
        self,
        suite: Suite,
        report: Report,
        *,
        env_metadata: dict[str, Any],
        versions: dict[str, Any],
        git: dict[str, Any],
    ) -> None:
        assert self.out is not None
        self.out.mkdir(parents=True, exist_ok=True)
        config = {
            "run_id": self.run_metadata.get("run_id"),
            "suite": suite.to_dict(),
            "policy": self._policy_name(),
            "engine": self.engine_name,
            "episodes_per_task": self.episodes,
            "seed": self.seed,
            "seed_protocol": self.run_metadata.get("seed_protocol"),
            "expert_provider": self.run_metadata.get(
                "expert_provider", {"provider_id": "none"}
            ),
            "recovery_enabled": self.enable_recovery,
            "verifier_enabled": self.enable_verifier,
            "recovery_outcomes": self.run_metadata.get("recovery_outcomes"),
            "counterfactual_recovery": self.run_metadata.get("counterfactual_recovery"),
            "action_sequence": self.run_metadata.get(
                "action_sequence",
                {
                    "action_horizon": 1,
                    "execution_horizon": 1,
                    "receding_horizon": False,
                },
            ),
            "stressor_config": self.run_metadata.get("stressor_config"),
            "stressor_execution": self.run_metadata.get("stressor_execution"),
            "scenario_context": self.run_metadata.get("scenario_context"),
            "benchmark_validity": self.run_metadata.get("benchmark_validity"),
            "failure_monitors": self.run_metadata.get("failure_monitors"),
        }
        with (self.out / "run.yaml").open("w", encoding="utf-8") as handle:
            yaml.safe_dump(self.run_metadata, handle, sort_keys=False)
        with (self.out / "config.yaml").open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
        write_json(self.out / "environment.json", env_metadata)
        write_json(self.out / "package_versions.json", versions)
        write_json(self.out / "git_info.json", git)
        (self.out / "plots").mkdir(exist_ok=True)
        for episode in self.episode_results:
            write_failure_clip(self.out, episode)
        with (self.out / "metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(report.summary, handle, indent=2)
        export_metrics_csv(report.summary, self.out / "metrics.csv")
        serialized_episodes = [episode.to_dict() for episode in self.episode_results]
        export_json(serialized_episodes, self.out / "episodes.json")
        export_jsonl(serialized_episodes, self.out / "episodes.jsonl")
        write_replay_manifest(self.episode_results, self.out)
        write_stressor_manifest(
            self.episode_results,
            self.out,
            configured=self.stressor_config.to_dict() if self.stressor_config else None,
        )
        write_failure_ledger_manifest(self.episode_results, self.out)
        write_failure_detector_manifest(self.episode_results, self.out)
        if self._monitor_contracts:
            write_monitor_manifest(
                self._monitor_records,
                self._monitor_contracts,
                self._monitor_support,
                self.out / "failure_monitor_predictions.json",
            )
        if self.scenario_context:
            write_scenario_execution(self.scenario_context, self.out)
        write_failure_gallery(self.episode_results, self.out)
        write_recovery_dataset(self.episode_results, self.out)
        write_counterfactual_recovery_manifest(
            self.episode_results,
            self.out,
            configuration=self._counterfactual_configuration(),
        )
        if self.benchmark_validity is not None:
            write_benchmark_validity_report(
                self.benchmark_validity, self.out / "benchmark_validity.json"
            )
        artifact_names = [
            "episodes.json",
            "episodes.jsonl",
            "metrics.json",
            "metrics.csv",
            "replay_manifest.json",
            "replay.html",
            "stressor_manifest.json",
            "failure_ledger.json",
            "failure_detector_manifest.json",
            "failure_gallery.html",
            "counterfactual_recovery.json",
            "recovery_dataset/episodes.jsonl",
        ]
        if self.scenario_context:
            artifact_names.append("scenario_execution.json")
        if self.benchmark_validity is not None:
            artifact_names.append("benchmark_validity.json")
        if self._monitor_contracts:
            artifact_names.append("failure_monitor_predictions.json")
        write_dataset_manifest(
            out_dir=self.out,
            suite=suite,
            run_metadata=self.run_metadata,
            artifact_names=artifact_names,
        )
        write_replay_viewer(self.out)
        report.save(self.out / "report.html")


def _annotate_recovery_outcomes(
    steps: list[StepRecord], attempts: list[_RecoveryAttempt]
) -> None:
    for attempt in attempts:
        relevant_steps = sorted(
            set(attempt.window_step_indices + attempt.event_step_indices)
        )
        for step_index in relevant_steps:
            if step_index < 0 or step_index >= len(steps):
                continue
            info = steps[step_index].info
            info.update(
                {
                    "recovery_attribution_attempt_id": attempt.attempt_id,
                    "recovery_outcome": attempt.outcome,
                    "recovery_outcome_step": attempt.outcome_step,
                    "recovery_attribution_start_step": attempt.start_step,
                    "recovery_attribution_end_step": attempt.deadline_step,
                    "recovery_attribution_horizon_steps": attempt.attribution_steps,
                    "recovery_attribution_criterion": RECOVERY_ATTRIBUTION_CRITERION,
                    "recovery_success": attempt.outcome == "success",
                }
            )
        for step_index in attempt.event_step_indices:
            if step_index < 0 or step_index >= len(steps):
                continue
            info = steps[step_index].info
            info["recovery_attempt_id"] = attempt.attempt_id
            info["recovery_plan_outcome"] = attempt.outcome if attempt.applied else None
            info["recovery_plan_success"] = (
                attempt.applied and attempt.outcome == "success"
            )


def _summarize_monitor_support(
    episodes: Sequence[EpisodeResult],
    contracts: Mapping[str, FailureMonitorContract],
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for monitor_id in sorted(contracts):
        episode_support = []
        for episode in episodes:
            support = episode.failure_monitor_context.get("support", {}).get(
                monitor_id,
                {
                    "status": "unsupported",
                    "missing_inputs": [],
                    "reason": "monitor support record is missing",
                },
            )
            episode_support.append(
                {
                    "task_id": episode.task_id,
                    "episode_index": episode.episode_index,
                    "episode_seed": episode.seed,
                    **support,
                }
            )
        supported = sum(item["status"] == "supported" for item in episode_support)
        unsupported = len(episode_support) - supported
        summary[monitor_id] = {
            "status": "supported" if unsupported == 0 else "partially_supported"
            if supported
            else "unsupported",
            "supported_episodes": supported,
            "unsupported_episodes": unsupported,
            "episodes": episode_support,
        }
    return summary


def _episode_seed(run_seed: int, episode_index: int) -> int:
    if run_seed < 0 or episode_index < 0:
        raise ValueError("run_seed and episode_index must be non-negative")
    if episode_index >= EPISODE_SEED_STRIDE:
        raise ValueError(f"episode_index must be smaller than {EPISODE_SEED_STRIDE}")
    return run_seed * EPISODE_SEED_STRIDE + episode_index


def _coerce_stressor_config(
    value: StressorConfig | dict[str, Any] | str | Path | None,
) -> StressorConfig | None:
    if value is None or isinstance(value, StressorConfig):
        return value
    if isinstance(value, dict):
        return StressorConfig.from_dict(value)
    return StressorConfig.load(value)


def _coerce_benchmark_validity(
    value: BenchmarkValidityReport | str | Path | None,
) -> BenchmarkValidityReport | None:
    if value is None or isinstance(value, BenchmarkValidityReport):
        return value
    return load_benchmark_validity_report(value)


def _coerce_scenario_context(
    value: dict[str, Any] | None,
    *,
    engine_name: str,
    run_seed: int,
    stressor_config: StressorConfig | None,
) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict) or value.get("format") != SCENARIO_EXECUTION_FORMAT:
        raise ValueError(
            f"scenario_context must use format {SCENARIO_EXECUTION_FORMAT}"
        )
    try:
        normalized = json.loads(json.dumps(value, allow_nan=False, sort_keys=True))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "scenario_context must contain finite JSON-compatible data"
        ) from exc
    engine = normalized.get("engine")
    validation = normalized.get("validation")
    initial_state = normalized.get("initial_state")
    if not all(isinstance(item, dict) for item in (engine, validation, initial_state)):
        raise ValueError(
            "scenario_context requires engine, initial_state, and validation mappings"
        )
    if engine.get("engine_name") != engine_name:
        raise ValueError("scenario_context engine does not match the runner engine")
    if int(initial_state.get("run_seed", -1)) != run_seed:
        raise ValueError("scenario_context run seed does not match the runner seed")
    if validation.get("scenario_identity") != normalized.get("scenario_identity"):
        raise ValueError(
            "scenario_context validation identity does not match the package"
        )
    configured = stressor_config.to_dict() if stressor_config is not None else None
    if normalized.get("stressor_config") != configured:
        raise ValueError(
            "scenario_context stressor config does not match the runner configuration"
        )
    return normalized


def _task_mode(task: Any, success_key: str, contract_name: str) -> str | None:
    value = task.success.get(success_key)
    if value is None:
        contract = getattr(task, contract_name, {})
        if isinstance(contract, dict):
            value = contract.get("mode") or contract.get("type")
    return str(value) if value is not None else None


def _actions_equal(left: Any, right: Any) -> bool:
    try:
        import numpy as np

        return bool(np.array_equal(np.asarray(left), np.asarray(right)))
    except (TypeError, ValueError):
        return left == right


def _stressor_support_summary(
    execution: dict[str, Any], *, fallback: dict[str, Any]
) -> dict[str, Any]:
    if not execution.get("requested_stressors"):
        return fallback
    supported_by_task = {
        task_id: list(values.get("applied_stressors", []))
        for task_id, values in execution.get("by_task", {}).items()
        if values.get("applied_stressors")
    }
    unsupported_by_task = {
        task_id: list(values.get("unsupported_stressors", []))
        for task_id, values in execution.get("by_task", {}).items()
        if values.get("unsupported_stressors")
    }
    return {
        "supported_by_task": supported_by_task,
        "unsupported_by_task": unsupported_by_task,
        "unsupported_stressors": list(execution.get("unsupported_stressors", [])),
    }


def _safe_render(engine: Any) -> Any:
    try:
        return engine.render()
    except Exception:
        return None


def _safe_get_state(
    engine: Any, *, observation: dict[str, Any] | None = None
) -> dict[str, Any]:
    try:
        state = engine.get_state()
    except Exception:
        state = {}
    state_dict = state if isinstance(state, dict) else {"state": state}
    if observation is not None:
        state_dict = {**state_dict, "observation": observation}
    return state_dict


def _restore_policy_initial_state(
    engine: Any, policy: PolicyLike, observation: dict[str, Any]
) -> dict[str, Any]:
    initial_state = getattr(policy, "initial_state", None)
    if initial_state is None:
        return observation
    try:
        state = initial_state(observation)
    except TypeError:
        state = initial_state()
    if state is None:
        return observation
    set_state = getattr(engine, "set_state", None)
    if set_state is None:
        raise RuntimeError(
            "Policy requested an initial simulator state, but the selected engine cannot restore state."
        )
    restored_observation = set_state(state)
    return restored_observation if restored_observation is not None else observation


def _policy_metadata(policy: Any) -> dict[str, Any]:
    metadata = getattr(policy, "metadata", None)
    if callable(metadata):
        value = metadata()
        if isinstance(value, dict):
            return value
    return {"policy_class": policy.__class__.__name__}


def _check_track_policy(context: dict[str, Any], metadata: dict[str, Any]) -> None:
    expected = context["policy"]
    mismatches = [key for key, value in expected.items() if metadata.get(key) != value]
    if mismatches:
        raise ValueError("loaded policy identity differs from the track: " + ", ".join(mismatches))


def _split_action_chunk(
    action: Any,
    *,
    action_horizon: int,
    execution_horizon: int,
) -> tuple[Any, list[Any], int]:
    if action_horizon <= 1:
        return action, [], 1

    sequence = _as_action_sequence(action)
    if not sequence:
        return action, [], 1

    limited = sequence[: max(1, min(action_horizon, execution_horizon, len(sequence)))]
    return limited[0], list(limited[1:]), len(limited)


def _as_action_sequence(action: Any) -> list[Any] | None:
    if hasattr(action, "detach"):
        action = action.detach()
    if hasattr(action, "cpu"):
        action = action.cpu()
    if hasattr(action, "numpy"):
        action = action.numpy()
    try:
        import numpy as np

        array = np.asarray(action)
        if array.ndim >= 2:
            return [array[index] for index in range(array.shape[0])]
    except Exception:
        pass
    if isinstance(action, (list, tuple)) and action:
        first = action[0]
        if isinstance(first, (list, tuple, dict)) or hasattr(first, "tolist"):
            return list(action)
    return None
