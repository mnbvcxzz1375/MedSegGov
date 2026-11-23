"""Permission-enforced toolbox mediating all state reads, evaluations, actions, and rollbacks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from medagent.causal_memory import extract_state_signature
from medagent.controller import HistoryStore, StageAndBudgetController
from medagent.metrics import evaluate_dataset_cases
from medagent.organ_graph import build_organ_conflict_warnings
from medagent.schemas import ActionProposal, EvaluationProtocol, ObservationPacket, StageAndBudgetPolicy


class PermissionDeniedError(PermissionError):
    """Raised when an action attempts to access sealed test data or mutate locked protocol rules."""


class StateVersionConflictError(RuntimeError):
    """Raised when a mutating tool call carries a stale expected_state_version."""


@dataclass
class RunRuntimeState:
    run_id: str
    stage: str  # prepare | baseline | adaptive_training | targeted_refinement | finalized | aborted
    episode_id: int = 0
    state_version: int = 0
    gpu_model: str = "CPU"
    current_checkpoint_id: str = "ckpt_init"
    active_policy: dict[str, Any] = field(default_factory=dict)
    checkpoints: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_eval_by_tier: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_ssl_telemetry: dict[str, Any] = field(default_factory=dict)


class MedAgentToolbox:
    """Controlled tool surface separating verifiable measurement from Agent proposals."""

    def __init__(
        self,
        protocol: EvaluationProtocol,
        budget_policy: StageAndBudgetPolicy,
        state: RunRuntimeState,
        history: HistoryStore,
        restore_callback: Callable[[dict[str, Any]], None] | None = None,
        causal_memory: Any | None = None,
        enable_organ_graph: bool = False,
    ) -> None:
        self.protocol = protocol
        self.budget_policy = budget_policy
        self.controller = StageAndBudgetController(budget_policy)
        self.state = state
        self.history = history
        self._restore_callback = restore_callback
        self.causal_memory = causal_memory
        self.enable_organ_graph = bool(enable_organ_graph)

    def get_capabilities(self, ssl_telemetry: dict[str, Any] | None = None) -> dict[str, Any]:
        tel = (
            dict(ssl_telemetry)
            if ssl_telemetry is not None
            else dict(self.state.last_ssl_telemetry)
        )
        return {
            "protocol_id": self.protocol.protocol_id,
            "classes": list(self.protocol.class_names.values()),
            "stage": self.state.stage,
            "allowed_action_types": ["keep_current", "update_policy", "enter_refinement", "stop_training"],
            "focus_ratio_bounds": [0.0, 0.7],
            "class_sampling_weight_bounds": [0.1, 5.0],
            "class_loss_weight_bounds": [0.5, 2.5],
            "unlabeled_consistency_weight_bounds": [0.0, 2.0],
            "bcp_prob_bounds": [0.0, 1.0],
            "pseudo_label_class_threshold_bounds": [0.50, 0.98],
            "uncertainty_weight_bounds": [0.0, 3.0],
            "ema_decay_bounds": [0.90, 0.9999],
            "allowed_trainable_scopes": (
                ["all", "last_encoder_and_decoder", "decoder_and_heads", "adapter_and_heads"]
                if (self.state.stage == "targeted_refinement" or self.budget_policy.continual_mode)
                else ["all"]
            ),
            "ssl_telemetry": tel,
            "sealed_test_accessible": self.state.stage == "finalized",
        }

    def get_run_state(self) -> dict[str, Any]:
        return {
            "run_id": self.state.run_id,
            "stage": self.state.stage,
            "episode_id": self.state.episode_id,
            "state_version": self.state.state_version,
            "current_checkpoint_id": self.state.current_checkpoint_id,
            "used_optimizer_steps": self.history.total_steps_spent,
            "remaining_optimizer_steps": max(
                0, self.budget_policy.max_optimizer_steps - self.history.total_steps_spent
            ),
            "active_policy": self.state.active_policy,
            "best_checkpoint_id": (
                self.history.best_checkpoint.checkpoint_id if self.history.best_checkpoint else None
            ),
        }

    def evaluate_checkpoint(
        self,
        tier: str,
        cases: Iterable[dict[str, Any]],
        include_surface_metrics: bool = True,
    ) -> dict[str, Any]:
        if tier not in self.protocol.eval_tiers:
            raise ValueError(f"Unknown eval tier: {tier}")
        if tier == "sealed_test" and self.state.stage != "finalized":
            raise PermissionDeniedError(
                "Access to 'sealed_test' is strictly denied before stage == 'finalized'"
            )
        result = evaluate_dataset_cases(
            cases, self.protocol, include_surface_metrics=include_surface_metrics
        )
        result["tier"] = tier
        result["checkpoint_id"] = self.state.current_checkpoint_id
        self.state.last_eval_by_tier[tier] = result
        return result

    def analyze_errors(self, tier: str = "control_dev") -> dict[str, Any]:
        if tier == "sealed_test" and self.state.stage != "finalized":
            raise PermissionDeniedError("Cannot analyze errors on 'sealed_test' prior to finalization")
        report = self.state.last_eval_by_tier.get(tier)
        if report is None:
            raise RuntimeError(f"No evaluation report recorded yet for tier '{tier}'")
        return {
            "tier": tier,
            "macro_dice": report["macro_dice"],
            "per_class": report["per_class"],
            "spatial_breakdown": report["spatial_breakdown"],
            "status_counts": report["status_counts"],
        }

    def validate_action(self, action: ActionProposal) -> tuple[bool, str]:
        if action.run_id != self.state.run_id:
            return False, f"run_id mismatch: {action.run_id} != {self.state.run_id}"
        return self.controller.validate_action_against_stage(
            action=action,
            stage=self.state.stage,
            current_state_version=self.state.state_version,
            expected_protocol_id=self.protocol.protocol_id,
        )

    def snapshot_state(
        self,
        checkpoint_id: str,
        training_state: dict[str, Any],
    ) -> str:
        snap: dict[str, Any] = {
            "checkpoint_id": checkpoint_id,
            "state_version": self.state.state_version,
            "stage": self.state.stage,
            "total_steps_spent": self.history.total_steps_spent,
            "active_policy": dict(self.state.active_policy),
            "training_state": training_state,
            "ssl_telemetry": dict(self.state.last_ssl_telemetry),
        }
        if "control_dev" in self.state.last_eval_by_tier:
            snap["control_dev_report"] = dict(self.state.last_eval_by_tier["control_dev"])
        if "train_monitor" in self.state.last_eval_by_tier:
            snap["train_monitor_report"] = dict(self.state.last_eval_by_tier["train_monitor"])
        self.state.checkpoints[checkpoint_id] = snap
        self.state.current_checkpoint_id = checkpoint_id
        return checkpoint_id

    def restore_state(self, checkpoint_id: str) -> dict[str, Any]:
        snap = self.state.checkpoints.get(checkpoint_id)
        if snap is None:
            raise KeyError(f"Checkpoint '{checkpoint_id}' not found in runtime store")
        self.state.current_checkpoint_id = checkpoint_id
        self.state.active_policy = dict(snap["active_policy"])
        if "control_dev_report" in snap and snap["control_dev_report"] is not None:
            self.state.last_eval_by_tier["control_dev"] = dict(snap["control_dev_report"])
        if "train_monitor_report" in snap and snap["train_monitor_report"] is not None:
            self.state.last_eval_by_tier["train_monitor"] = dict(snap["train_monitor_report"])
        if "ssl_telemetry" in snap and snap["ssl_telemetry"] is not None:
            self.state.last_ssl_telemetry = dict(snap["ssl_telemetry"])
        self.state.state_version += 1
        # Notice: self.history.total_steps_spent and failure entries are NEVER rolled back!
        if self._restore_callback is not None:
            self._restore_callback(snap["training_state"])
        return snap

    def apply_action(self, action: ActionProposal) -> dict[str, Any]:
        ok, reason = self.validate_action(action)
        if not ok:
            if "State version mismatch" in reason:
                raise StateVersionConflictError(reason)
            raise PermissionDeniedError(reason)

        if action.action_type == "stop_training":
            self.state.stage = "finalized"
            self.state.state_version += 1
            return {"applied": True, "stage": self.state.stage, "state_version": self.state.state_version}

        if action.action_type == "enter_refinement":
            self.state.stage = "targeted_refinement"
            # Anchor new stage reference checkpoint to best checkpoint from main stage
            if self.history.best_checkpoint is not None:
                self.history.ref_checkpoint = self.history.best_checkpoint

        if action.action_type in ("update_policy", "enter_refinement"):
            self.state.active_policy = action.model_dump()
            self.history.active_action = self.state.active_policy
            self.history.active_action_steps_spent = 0
            self.history.active_renewal_idx = 0
            self.history.local_no_gain_checks = 0
            dev_report = self.state.last_eval_by_tier.get("control_dev", {})
            per_cls = dev_report.get("per_class", {})
            self.history.active_action_start_dice = {
                c: float(stats.get("dice", 0.0)) for c, stats in per_cls.items()
            }

        self.state.state_version += 1
        return {
            "applied": True,
            "stage": self.state.stage,
            "state_version": self.state.state_version,
            "policy_version": self.state.state_version,
        }

    def build_observation_packet(
        self,
        class_trends: dict[str, float] | None = None,
        train_audit_vs_dev_gap: dict[str, float] | None = None,
        exposure_stats: dict[str, Any] | None = None,
        ssl_telemetry: dict[str, Any] | None = None,
    ) -> ObservationPacket:
        dev = self.state.last_eval_by_tier.get("control_dev")
        if dev is None:
            raise RuntimeError("control_dev evaluation must exist before building ObservationPacket")
        if ssl_telemetry is not None:
            self.state.last_ssl_telemetry = dict(ssl_telemetry)
        tel = (
            dict(ssl_telemetry)
            if ssl_telemetry is not None
            else dict(self.state.last_ssl_telemetry)
        )
        resolved_trends = class_trends or {c: 0.0 for c in dev["per_class"]}
        resolved_gaps = train_audit_vs_dev_gap or {c: 0.0 for c in dev["per_class"]}
        resolved_exp = exposure_stats or {}
        remaining_steps = max(
            0, self.budget_policy.max_optimizer_steps - self.history.total_steps_spent
        )

        causal_hits: list[dict[str, Any]] = []
        if self.causal_memory is not None:
            is_post_rb = bool(
                self.history.entries
                and self.history.entries[-1].decision == "rolled_back"
                and int(self.history.entries[-1].episode_id) == int(self.state.episode_id)
            )
            query_sig = extract_state_signature(
                {
                    "stage": self.state.stage,
                    "used_optimizer_steps": self.history.total_steps_spent,
                    "remaining_optimizer_steps": remaining_steps,
                    "macro_dice": float(dev["macro_dice"]),
                    "per_class_metrics": dev["per_class"],
                    "train_audit_vs_dev_gap": resolved_gaps,
                    "exposure_stats": resolved_exp,
                    "ssl_telemetry": tel,
                },
                plateau_streak=self.history.global_no_progress_checks,
                post_rollback=is_post_rb,
            )
            causal_hits = list(self.causal_memory.retrieve_hits(query_sig))

        organ_warnings: list[dict[str, Any]] = []
        if self.enable_organ_graph:
            organ_warnings = build_organ_conflict_warnings(
                per_class_metrics=dev["per_class"],
                spatial_breakdown=dev["spatial_breakdown"],
                protected_classes=self.budget_policy.protected_classes,
            )

        return ObservationPacket(
            run_id=self.state.run_id,
            episode_id=self.state.episode_id,
            state_version=self.state.state_version,
            stage=self.state.stage,  # type: ignore[arg-type]
            used_optimizer_steps=self.history.total_steps_spent,
            remaining_optimizer_steps=remaining_steps,
            gpu_model=self.state.gpu_model,
            current_checkpoint_id=self.state.current_checkpoint_id,
            ref_checkpoint_id=(
                self.history.ref_checkpoint.checkpoint_id
                if self.history.ref_checkpoint
                else self.state.current_checkpoint_id
            ),
            best_checkpoint_id=(
                self.history.best_checkpoint.checkpoint_id
                if self.history.best_checkpoint
                else self.state.current_checkpoint_id
            ),
            macro_dice=float(dev["macro_dice"]),
            per_class_metrics=dev["per_class"],
            class_trends=resolved_trends,
            train_audit_vs_dev_gap=resolved_gaps,
            spatial_error_breakdown=dev["spatial_breakdown"],
            exposure_stats=resolved_exp,
            ssl_telemetry=tel,
            history_summary=[
                {
                    "episode_id": e.episode_id,
                    "action_type": e.action_type,
                    "decision": e.decision,
                    "target_classes": e.target_classes,
                    "delta_macro_dice": e.delta_macro_dice,
                    "steps_charged": e.steps_charged,
                }
                for e in self.history.entries[-8:]
            ],
            causal_memory_hits=causal_hits,
            organ_conflict_warnings=organ_warnings,
        )
