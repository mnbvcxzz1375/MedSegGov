"""Deterministic stage/budget controller, append-only history store, and rule baseline planner."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from medagent.causal_memory import (
    DICT_FIELD_DEFAULTS,
    KNOB_FAMILIES,
    SCALAR_FIELD_DEFAULTS,
    compute_action_delta,
)
from medagent.schemas import (
    ActionProposal,
    DiagnosisBlock,
    ObservationPacket,
    StageAndBudgetPolicy,
)


@dataclass
class CheckpointRecord:
    checkpoint_id: str
    step: int
    macro_dice: float
    per_class_dice: dict[str, float]
    role: str  # ref | best | prev | candidate
    path: str


@dataclass
class HistoryEntry:
    episode_id: int
    step_start: int
    step_end: int
    stage: str
    action_id: str
    action_type: str
    decision: str  # accepted | rejected_grace_period | rolled_back | completed_budget | stopped
    target_classes: list[str]
    delta_macro_dice: float
    delta_target_dice: dict[str, float]
    steps_charged: int
    gpu_model: str
    notes: str = ""


class HistoryStore:
    """Append-only ledger tracking spent compute, failures, rollbacks, and rolling 3 checkpoints."""

    def __init__(self) -> None:
        self.total_steps_spent: int = 0
        self.global_no_progress_checks: int = 0
        self.interventions_without_gain: int = 0
        self.local_no_gain_checks: int = 0
        self.active_action_steps_spent: int = 0
        self.active_renewal_idx: int = 0
        self.active_action: dict[str, Any] | None = None
        self.active_action_start_dice: dict[str, float] = {}
        self.best_checkpoint: CheckpointRecord | None = None
        self.ref_checkpoint: CheckpointRecord | None = None
        self.prev_checkpoint: CheckpointRecord | None = None
        self.dev_macro_history: list[float] = []
        self.entries: list[HistoryEntry] = []

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_steps_spent": self.total_steps_spent,
            "global_no_progress_checks": self.global_no_progress_checks,
            "interventions_without_gain": self.interventions_without_gain,
            "local_no_gain_checks": self.local_no_gain_checks,
            "active_action_steps_spent": self.active_action_steps_spent,
            "active_renewal_idx": self.active_renewal_idx,
            "active_action": self.active_action,
            "active_action_start_dice": self.active_action_start_dice,
            "best_checkpoint": asdict(self.best_checkpoint) if self.best_checkpoint else None,
            "ref_checkpoint": asdict(self.ref_checkpoint) if self.ref_checkpoint else None,
            "prev_checkpoint": asdict(self.prev_checkpoint) if self.prev_checkpoint else None,
            "dev_macro_history": list(self.dev_macro_history),
            "entries": [asdict(e) for e in self.entries],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HistoryStore":
        store = cls()
        store.total_steps_spent = int(data["total_steps_spent"])
        store.global_no_progress_checks = int(data["global_no_progress_checks"])
        store.interventions_without_gain = int(data["interventions_without_gain"])
        store.local_no_gain_checks = int(data["local_no_gain_checks"])
        store.active_action_steps_spent = int(data["active_action_steps_spent"])
        store.active_renewal_idx = int(data["active_renewal_idx"])
        store.active_action = data.get("active_action")
        store.active_action_start_dice = dict(data.get("active_action_start_dice", {}))
        for attr in ("best_checkpoint", "ref_checkpoint", "prev_checkpoint"):
            raw = data.get(attr)
            if raw is not None:
                setattr(store, attr, CheckpointRecord(**raw))
        store.dev_macro_history = [float(x) for x in data.get("dev_macro_history", [])]
        store.entries = [HistoryEntry(**item) for item in data.get("entries", [])]
        return store

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


@dataclass
class StepEvaluationOutcome:
    decision: str  # continue_segment | segment_complete_ready_for_agent | rollback_triggered | enter_refinement | stop_training
    reason: str
    rollback_to_checkpoint: str | None = None
    next_segment_steps: int = 0
    promoted_best: bool = False


class StageAndBudgetController:
    """Enforces action legality, grace periods, ref-anchored protection, and global budgets."""

    def __init__(self, policy: StageAndBudgetPolicy) -> None:
        self.policy = policy

    def validate_action_against_stage(
        self,
        action: ActionProposal,
        stage: str,
        current_state_version: int,
        expected_protocol_id: str,
    ) -> tuple[bool, str]:
        if action.expected_state_version != current_state_version:
            return (
                False,
                f"State version mismatch: expected {action.expected_state_version}, actual {current_state_version}",
            )
        if action.evaluation_protocol_id != expected_protocol_id:
            return (
                False,
                f"Protocol mismatch: {action.evaluation_protocol_id} != {expected_protocol_id}",
            )
        if (
            not self.policy.continual_mode
            and stage != "targeted_refinement"
            and action.trainable_scope in (
                "last_encoder_and_decoder",
                "decoder_and_heads",
                "adapter_and_heads",
            )
        ):
            return (
                False,
                f"trainable_scope='{action.trainable_scope}' is only allowed during 'targeted_refinement'",
            )
        if action.action_type == "enter_refinement" and stage == "targeted_refinement":
            return False, "Already in 'targeted_refinement' stage"
        return True, "ok"

    def current_budget_ceiling(self, store: HistoryStore) -> int:
        mults = self.policy.renewal_multipliers or [1]
        idx = min(store.active_renewal_idx, len(mults) - 1)
        return min(self.policy.k_min_steps * mults[idx], self.policy.k_max_steps)

    def next_check_interval(
        self,
        store: HistoryStore,
        stage: str,
        post_rollback: bool = False,
    ) -> int:
        """Return early_check_interval_steps during healthy adaptive_training when configured; else check_interval_steps."""
        if (
            self.policy.adaptive_check_schedule
            and self.policy.early_check_interval_steps is not None
            and stage == "adaptive_training"
            and (not post_rollback)
            and store.global_no_progress_checks == 0
        ):
            return int(self.policy.early_check_interval_steps)
        return int(self.policy.check_interval_steps)

    @staticmethod
    def _sanitize_class_names(
        proposal: ActionProposal,
        valid_set: set[str] | None,
    ) -> ActionProposal:
        """Retain only class names present in `valid_set` across dicts and diagnosis lists."""
        if not valid_set:
            return proposal
        updates: dict[str, Any] = {}
        clw = {k: v for k, v in (proposal.class_loss_weights or {}).items() if k in valid_set}
        if clw != dict(proposal.class_loss_weights or {}):
            updates["class_loss_weights"] = clw
        csw = {k: v for k, v in (proposal.class_sampling_weights or {}).items() if k in valid_set}
        if csw != dict(proposal.class_sampling_weights or {}):
            updates["class_sampling_weights"] = csw
        plt = {
            k: v
            for k, v in (proposal.pseudo_label_class_thresholds or {}).items()
            if k in valid_set
        }
        if plt != dict(proposal.pseudo_label_class_thresholds or {}):
            updates["pseudo_label_class_thresholds"] = plt
        tgt = [c for c in (proposal.diagnosis.target_classes or []) if c in valid_set]
        prt = [c for c in (proposal.diagnosis.protected_classes or []) if c in valid_set]
        if tgt != list(proposal.diagnosis.target_classes or []) or prt != list(
            proposal.diagnosis.protected_classes or []
        ):
            updates["diagnosis"] = proposal.diagnosis.model_copy(
                update={"target_classes": tgt, "protected_classes": prt}
            )
        return proposal.model_copy(update=updates) if updates else proposal

    def _apply_shifted_dev_guard(
        self,
        proposal: ActionProposal,
        prev: dict[str, Any],
        exposure_stats: dict[str, Any] | None,
    ) -> ActionProposal:
        """
        Prevent augmentation collapse to 'default', cap focus_ratio <= 0.25, and cap
        boundary_emphasis_weight <= 0.20 when the zero-leakage shifted-dev audit detects vulnerability.
        """
        exp = dict(exposure_stats or {})
        fn_empty = exp.get("shifted_dev_fn_empty_rate")
        shift_drop = exp.get("clean_to_shifted_drop")
        entropy_rise = exp.get("shifted_dev_entropy_rise")
        shift_degraded = bool(
            (fn_empty is not None and float(fn_empty) > 0.03)
            or (shift_drop is not None and float(shift_drop) > 0.04)
            or (entropy_rise is not None and float(entropy_rise) > 0.08)
        )
        if not shift_degraded:
            return proposal
        if proposal.action_type not in ("update_policy", "enter_refinement", "keep_current"):
            return proposal

        prev_aug = str(prev.get("augmentation_profile", "default"))
        fallback_spatial = (
            prev_aug if prev_aug in ("light_spatial", "strong_spatial") else "light_spatial"
        )
        if proposal.action_type == "keep_current":
            curr_aug = prev_aug
            curr_focus = float(prev.get("focus_ratio", SCALAR_FIELD_DEFAULTS["focus_ratio"]))
            curr_boundary = float(
                prev.get("boundary_emphasis_weight", SCALAR_FIELD_DEFAULTS["boundary_emphasis_weight"])
            )
        else:
            curr_aug = str(proposal.augmentation_profile)
            curr_focus = float(proposal.focus_ratio)
            curr_boundary = float(proposal.boundary_emphasis_weight)

        guard_updates: dict[str, Any] = {}
        if curr_aug == "default":
            guard_updates["augmentation_profile"] = fallback_spatial
        if curr_focus > 0.25:
            guard_updates["focus_ratio"] = 0.25
        if curr_boundary > 0.20:
            guard_updates["boundary_emphasis_weight"] = 0.20

        if not guard_updates:
            return proposal

        if proposal.action_type == "keep_current":
            for fname in ActionProposal.model_fields:
                if fname in prev and fname not in (
                    "run_id",
                    "episode_id",
                    "expected_state_version",
                    "parent_checkpoint_id",
                    "evaluation_protocol_id",
                    "action_id",
                    "action_type",
                    "diagnosis",
                ):
                    guard_updates.setdefault(fname, prev[fname])
            guard_updates["action_type"] = "update_policy"

        new_facts = list(proposal.diagnosis.facts or [])
        guard_fact = (
            f"Shifted-dev guard active (fn_empty={float(fn_empty or 0.0):.3f}, "
            f"drop={float(shift_drop or 0.0):+.3f}, ent_rise={float(entropy_rise or 0.0):+.3f}): "
            f"aug={guard_updates.get('augmentation_profile', curr_aug)}, "
            f"focus_ratio<={min(0.25, curr_focus):.2f}, "
            f"boundary_emphasis_weight<={min(0.20, curr_boundary):.2f}"
        )
        if guard_fact not in new_facts:
            new_facts = [*new_facts, guard_fact]
        guard_updates["diagnosis"] = proposal.diagnosis.model_copy(update={"facts": new_facts})
        return proposal.model_copy(update=guard_updates)

    def apply_trust_region(
        self,
        proposal: ActionProposal,
        active_policy: dict[str, Any] | None = None,
        exposure_stats: dict[str, Any] | None = None,
        current_dev_dice: float | None = None,
        valid_class_names: Sequence[str] | None = None,
    ) -> ActionProposal:
        """
        Enforce bounded per-step knob-family cardinality, single-step numeric deltas
        when `policy.enable_trust_region` is enabled, saturation & class-name guards,
        and shifted-dev augmentation/focus/boundary guards.
        """
        prev = dict(active_policy or {})
        valid_set = (
            {str(c) for c in valid_class_names if str(c).strip()}
            if valid_class_names
            else None
        )
        base_prop = (
            self._sanitize_class_names(proposal, valid_set)
            if (valid_set and proposal.action_type in ("update_policy", "enter_refinement"))
            else proposal
        )
        if not self.policy.enable_trust_region or base_prop.action_type not in (
            "update_policy",
            "enter_refinement",
        ):
            guarded = self._apply_shifted_dev_guard(base_prop, prev, exposure_stats)
            return self._sanitize_class_names(guarded, valid_set) if valid_set else guarded

        prev_u = float(
            prev.get(
                "unlabeled_consistency_weight",
                SCALAR_FIELD_DEFAULTS["unlabeled_consistency_weight"],
            )
        )
        # Preserve accidental 0.0/0.0 SSL defaults before family counting so unchanged SSL does not consume a knob slot
        preserve_accidental_zero_ssl = (
            bool(prev.get("ssl_enabled"))
            and prev_u >= 0.35
            and float(base_prop.unlabeled_consistency_weight) == 0.0
            and float(base_prop.bcp_prob) == 0.0
        )
        if preserve_accidental_zero_ssl:
            delta_probe = base_prop.model_copy(
                update={
                    "unlabeled_consistency_weight": prev_u,
                    "bcp_prob": float(prev.get("bcp_prob", SCALAR_FIELD_DEFAULTS["bcp_prob"])),
                }
            )
            _, modified_families = compute_action_delta(prev, delta_probe.model_dump())
        else:
            _, modified_families = compute_action_delta(prev, base_prop.model_dump())
        updates: dict[str, Any] = {}

        max_f = int(self.policy.max_knob_families_per_step)
        if len(modified_families) > max_f:
            if base_prop.action_type == "enter_refinement":
                priority = (
                    "lr_and_scope",
                    "loss_weights",
                    "ssl_consistency_bcp",
                    "pseudo_thresholds",
                    "sampling",
                    "paradigm_knobs",
                )
            else:
                priority = (
                    "ssl_consistency_bcp",
                    "pseudo_thresholds",
                    "loss_weights",
                    "sampling",
                    "lr_and_scope",
                    "paradigm_knobs",
                )
            ordered_mod = [f for f in priority if f in modified_families]
            kept = set(ordered_mod[:max_f])
            for fam in modified_families:
                if fam in kept:
                    continue
                for fname in KNOB_FAMILIES[fam]:
                    if fname in SCALAR_FIELD_DEFAULTS:
                        updates[fname] = prev.get(fname, SCALAR_FIELD_DEFAULTS[fname])
                    elif fname in DICT_FIELD_DEFAULTS:
                        if prev.get(fname):
                            prev_map = dict(prev[fname])
                            if valid_set:
                                prev_map = {k: v for k, v in prev_map.items() if k in valid_set}
                            updates[fname] = prev_map
                        else:
                            dflt = DICT_FIELD_DEFAULTS[fname]
                            curr_map = getattr(base_prop, fname) or {}
                            updates[fname] = {k: dflt for k in curr_map}

        cand = base_prop.model_copy(update=updates) if updates else base_prop

        # Clamp single-step scalar & class-weight jumps
        clamp_updates: dict[str, Any] = {}

        prev_lr = float(prev.get("lr_scale", SCALAR_FIELD_DEFAULTS["lr_scale"]))
        new_lr = float(cand.lr_scale)
        clamped_lr = round(max(0.25, min(1.5, max(prev_lr - 0.35, min(prev_lr + 0.35, new_lr)))), 6)
        if abs(clamped_lr - new_lr) > 1e-7:
            clamp_updates["lr_scale"] = clamped_lr

        prev_b = float(
            prev.get(
                "boundary_emphasis_weight",
                SCALAR_FIELD_DEFAULTS["boundary_emphasis_weight"],
            )
        )
        new_b = float(cand.boundary_emphasis_weight)
        max_b = (
            float(self.policy.max_boundary_emphasis_weight)
            if self.policy.max_boundary_emphasis_weight is not None
            else 0.35
        )
        clamped_b = round(max(0.0, min(max_b, max(prev_b - 0.15, min(prev_b + 0.15, new_b)))), 6)
        if abs(clamped_b - new_b) > 1e-7:
            clamp_updates["boundary_emphasis_weight"] = clamped_b

        prev_focus = float(prev.get("focus_ratio", SCALAR_FIELD_DEFAULTS["focus_ratio"]))
        new_focus = float(cand.focus_ratio)
        max_focus = (
            float(self.policy.max_focus_ratio)
            if self.policy.max_focus_ratio is not None
            else 0.35
        )
        clamped_focus = round(
            max(0.0, min(max_focus, max(prev_focus - 0.15, min(prev_focus + 0.15, new_focus)))),
            6,
        )
        if abs(clamped_focus - new_focus) > 1e-7:
            clamp_updates["focus_ratio"] = clamped_focus

        resolved_dev_dice = current_dev_dice
        if resolved_dev_dice is None and exposure_stats is not None:
            raw_dev_dice = exposure_stats.get("current_dev_dice")
            if raw_dev_dice is not None:
                resolved_dev_dice = float(raw_dev_dice)
        if (
            self.policy.saturation_dev_dice_threshold is not None
            and resolved_dev_dice is not None
            and float(resolved_dev_dice) >= float(self.policy.saturation_dev_dice_threshold)
        ):
            eff_b = float(clamp_updates.get("boundary_emphasis_weight", new_b))
            eff_focus = float(clamp_updates.get("focus_ratio", new_focus))
            sat_b = round(min(eff_b, 0.15), 6)
            sat_focus = round(min(eff_focus, 0.15), 6)
            if abs(sat_b - new_b) > 1e-7:
                clamp_updates["boundary_emphasis_weight"] = sat_b
            else:
                clamp_updates.pop("boundary_emphasis_weight", None)
            if abs(sat_focus - new_focus) > 1e-7:
                clamp_updates["focus_ratio"] = sat_focus
            else:
                clamp_updates.pop("focus_ratio", None)
            sat_fact = (
                f"Saturation guard active (dev_dice={float(resolved_dev_dice):.4f} >= "
                f"{float(self.policy.saturation_dev_dice_threshold):.4f}): "
                f"boundary_emphasis_weight<={sat_b:.2f}, focus_ratio<={sat_focus:.2f}"
            )
            cur_facts = list(cand.diagnosis.facts or [])
            if sat_fact not in cur_facts:
                clamp_updates["diagnosis"] = cand.diagnosis.model_copy(
                    update={"facts": [*cur_facts, sat_fact]}
                )

        new_u = float(cand.unlabeled_consistency_weight)
        max_u = (
            float(self.policy.max_unlabeled_consistency_weight)
            if self.policy.max_unlabeled_consistency_weight is not None
            else 2.0
        )
        if (
            bool(prev.get("ssl_enabled"))
            and prev_u >= 0.35
            and new_u == 0.0
            and float(cand.bcp_prob) == 0.0
        ):
            clamp_updates["unlabeled_consistency_weight"] = round(min(max_u, prev_u), 6)
            clamp_updates["bcp_prob"] = round(float(prev.get("bcp_prob", 0.5)), 6)
        else:
            clamped_u = round(max(0.0, min(max_u, max(prev_u - 0.40, min(prev_u + 0.40, new_u)))), 6)
            if abs(clamped_u - new_u) > 1e-7:
                clamp_updates["unlabeled_consistency_weight"] = clamped_u

        max_clw = (
            float(self.policy.max_class_loss_weight)
            if self.policy.max_class_loss_weight is not None
            else 2.5
        )
        prev_clw = dict(prev.get("class_loss_weights") or {})
        curr_clw = dict(cand.class_loss_weights or {})
        clamped_clw = dict(curr_clw)
        clw_changed = False
        for cname in set(curr_clw.keys()) | set(prev_clw.keys()):
            if valid_set is not None and cname not in valid_set:
                continue
            pw = float(prev_clw.get(cname, 1.0))
            nw = float(curr_clw.get(cname, 1.0))
            cw = round(max(0.5, min(max_clw, max(pw - 0.75, min(pw + 0.75, nw)))), 6)
            if abs(cw - nw) > 1e-7:
                clamped_clw[cname] = cw
                clw_changed = True
        if clw_changed:
            clamp_updates["class_loss_weights"] = clamped_clw

        if self.policy.min_pseudo_label_threshold is not None:
            min_thr = float(self.policy.min_pseudo_label_threshold)
            curr_thr = dict(cand.pseudo_label_class_thresholds or {})
            clamped_thr = dict(curr_thr)
            thr_changed = False
            for cname, tv in curr_thr.items():
                fv = float(tv)
                if fv < min_thr - 1e-7:
                    clamped_thr[cname] = round(max(0.50, min(0.98, min_thr)), 6)
                    thr_changed = True
            if thr_changed:
                clamp_updates["pseudo_label_class_thresholds"] = clamped_thr

        if self.policy.max_class_sampling_weight is not None:
            max_csw = float(self.policy.max_class_sampling_weight)
            curr_csw = dict(cand.class_sampling_weights or {})
            clamped_csw = dict(curr_csw)
            csw_changed = False
            for cname, sv in curr_csw.items():
                fv = float(sv)
                if fv > max_csw + 1e-7:
                    clamped_csw[cname] = round(max(0.1, min(5.0, max_csw)), 6)
                    csw_changed = True
            if csw_changed:
                clamp_updates["class_sampling_weights"] = clamped_csw

        cand = cand.model_copy(update=clamp_updates) if clamp_updates else cand
        cand = self._sanitize_class_names(cand, valid_set)
        guarded = self._apply_shifted_dev_guard(cand, prev, exposure_stats)
        return self._sanitize_class_names(guarded, valid_set) if valid_set else guarded

    def apply_teacher_readiness_gate(
        self,
        proposal: ActionProposal,
        macro_dice: float,
        ssl_telemetry: dict[str, Any] | None = None,
    ) -> ActionProposal:
        """
        Suppress aggressive pseudo-labeling / BCP until teacher quality exceeds readiness thresholds.
        """
        if not self.policy.teacher_readiness_gate:
            return proposal
        tel = ssl_telemetry or {}
        mean_entropy = float(tel.get("mean_entropy", 0.0) or 0.0)
        not_ready = (float(macro_dice) < float(self.policy.teacher_min_macro_dice)) or (
            mean_entropy > float(self.policy.teacher_max_mean_entropy)
        )
        if not not_ready:
            return proposal

        new_u = min(float(proposal.unlabeled_consistency_weight), 0.05)
        if abs(new_u - float(proposal.unlabeled_consistency_weight)) > 1e-9 or float(proposal.bcp_prob) != 0.0:
            return proposal.model_copy(
                update={
                    "unlabeled_consistency_weight": new_u,
                    "bcp_prob": 0.0,
                }
            )
        return proposal

    def evaluate_check(
        self,
        store: HistoryStore,
        stage: str,
        episode_id: int,
        step_delta: int,
        macro_dice: float,
        per_class_dice: dict[str, float],
        checkpoint_id: str,
        checkpoint_path: str,
        gpu_model: str,
    ) -> StepEvaluationOutcome:
        """Process one check interval and decide continuation, renewal, rollback, or stop."""
        store.total_steps_spent += step_delta
        store.active_action_steps_spent += step_delta

        # Initialize stage reference checkpoint if missing
        if store.ref_checkpoint is None:
            store.ref_checkpoint = CheckpointRecord(
                checkpoint_id=checkpoint_id,
                step=store.total_steps_spent,
                macro_dice=macro_dice,
                per_class_dice=dict(per_class_dice),
                role="ref",
                path=checkpoint_path,
            )
        if store.best_checkpoint is None:
            store.best_checkpoint = CheckpointRecord(
                checkpoint_id=checkpoint_id,
                step=store.total_steps_spent,
                macro_dice=macro_dice,
                per_class_dice=dict(per_class_dice),
                role="best",
                path=checkpoint_path,
            )

        # 1. Check degradation against fixed stage reference checkpoint (never a degraded anchor!)
        violated: list[str] = []
        for cls_name in self.policy.protected_classes:
            if cls_name in per_class_dice and cls_name in store.ref_checkpoint.per_class_dice:
                eps = self.policy.protection_epsilon_dice.get(cls_name, 0.015)
                floor = store.ref_checkpoint.per_class_dice[cls_name] - eps
                if per_class_dice[cls_name] < floor:
                    violated.append(
                        f"{cls_name}={per_class_dice[cls_name]:.4f}<{floor:.4f}"
                    )

        suppressed_note: str | None = None
        if violated:
            # Record failed intervention WITHOUT refunding spent steps or clearing global no-progress
            store.global_no_progress_checks += 1
            store.interventions_without_gain += 1
            if self.policy.disable_rollback:
                suppressed_note = (
                    "rollback_suppressed_ablation: Protected class degradation ("
                    + ", ".join(violated)
                    + ")"
                )
            else:
                rollback_target = (
                    store.prev_checkpoint.checkpoint_id
                    if store.prev_checkpoint is not None
                    else store.best_checkpoint.checkpoint_id
                )
                action_id = (
                    store.active_action.get("action_id", "baseline")
                    if store.active_action
                    else "baseline"
                )
                action_type = (
                    store.active_action.get("action_type", "keep_current")
                    if store.active_action
                    else "keep_current"
                )
                target_classes = (
                    store.active_action.get("diagnosis", {}).get("target_classes", [])
                    if store.active_action
                    else []
                )
                store.entries.append(
                    HistoryEntry(
                        episode_id=episode_id,
                        step_start=store.total_steps_spent - step_delta,
                        step_end=store.total_steps_spent,
                        stage=stage,
                        action_id=action_id,
                        action_type=action_type,
                        decision="rolled_back",
                        target_classes=target_classes,
                        delta_macro_dice=macro_dice - store.best_checkpoint.macro_dice,
                        delta_target_dice={
                            c: per_class_dice.get(c, 0.0) - store.active_action_start_dice.get(c, 0.0)
                            for c in target_classes
                        },
                        steps_charged=step_delta,
                        gpu_model=gpu_model,
                        notes="Protected class floor violated: " + ", ".join(violated),
                    )
                )
                store.active_action = None
                store.active_action_steps_spent = 0
                store.active_renewal_idx = 0
                store.local_no_gain_checks = 0
                return StepEvaluationOutcome(
                    decision="rollback_triggered",
                    reason="Protected class degradation: " + ", ".join(violated),
                    rollback_to_checkpoint=rollback_target,
                )

        # 2. Check global improvement against best qualified checkpoint
        prev_best_dice = store.best_checkpoint.macro_dice
        promo_delta = (
            self.policy.min_delta_dice
            if self.policy.best_selection_min_delta is None
            else self.policy.best_selection_min_delta
        )
        promoted = (
            macro_dice > prev_best_dice
            if promo_delta == 0.0
            else macro_dice >= prev_best_dice + promo_delta
        )
        if promoted:
            store.best_checkpoint = CheckpointRecord(
                checkpoint_id=checkpoint_id,
                step=store.total_steps_spent,
                macro_dice=macro_dice,
                per_class_dice=dict(per_class_dice),
                role="best",
                path=checkpoint_path,
            )

        significant_gain = macro_dice >= prev_best_dice + self.policy.min_delta_dice
        if significant_gain:
            store.global_no_progress_checks = 0
            store.interventions_without_gain = 0
            store.local_no_gain_checks = 0
        else:
            if not violated:
                store.global_no_progress_checks += 1
            store.local_no_gain_checks += 1

        # Save prev safe checkpoint and record dev_macro_history for plateau gating
        store.prev_checkpoint = CheckpointRecord(
            checkpoint_id=checkpoint_id,
            step=store.total_steps_spent,
            macro_dice=macro_dice,
            per_class_dice=dict(per_class_dice),
            role="prev",
            path=checkpoint_path,
        )
        store.dev_macro_history.append(float(macro_dice))

        def _finalize_suppressed(
            outcome: StepEvaluationOutcome,
            *,
            logged_in_step6: bool = False,
        ) -> StepEvaluationOutcome:
            if suppressed_note is None:
                return outcome
            if not logged_in_step6:
                act = store.active_action or {}
                t_classes = act.get("diagnosis", {}).get("target_classes", [])
                store.entries.append(
                    HistoryEntry(
                        episode_id=episode_id,
                        step_start=store.total_steps_spent - step_delta,
                        step_end=store.total_steps_spent,
                        stage=stage,
                        action_id=act.get("action_id", "baseline"),
                        action_type=act.get("action_type", "keep_current"),
                        decision="rollback_suppressed_ablation",
                        target_classes=t_classes,
                        delta_macro_dice=macro_dice - prev_best_dice,
                        delta_target_dice={
                            c: per_class_dice.get(c, 0.0)
                            - store.active_action_start_dice.get(c, 0.0)
                            for c in t_classes
                        },
                        steps_charged=step_delta,
                        gpu_model=gpu_model,
                        notes=suppressed_note,
                    )
                )
            return StepEvaluationOutcome(
                decision=outcome.decision,
                reason=f"{suppressed_note}; {outcome.reason}",
                rollback_to_checkpoint=outcome.rollback_to_checkpoint,
                next_segment_steps=outcome.next_segment_steps,
                promoted_best=outcome.promoted_best,
            )

        # 3. Hard global budget stop
        remaining = self.policy.max_optimizer_steps - store.total_steps_spent
        if remaining <= 0:
            return _finalize_suppressed(
                StepEvaluationOutcome(
                    decision="stop_training",
                    reason="Reached hard max_optimizer_steps budget",
                    promoted_best=promoted,
                )
            )

        # 3b. Opt-in v4 convergence-gated early stop in targeted_refinement
        if (
            self.policy.convergence_early_stop
            and stage == "targeted_refinement"
            and store.local_no_gain_checks >= self.policy.early_stop_patience_checks
            and (
                self.policy.target_reference_dice is None
                or macro_dice >= self.policy.target_reference_dice
            )
        ):
            return _finalize_suppressed(
                StepEvaluationOutcome(
                    decision="stop_training",
                    reason="Convergence-gated early stop reached",
                    promoted_best=promoted,
                )
            )

        # 4. Global stagnation check (only outside active grace period)
        if (
            store.global_no_progress_checks >= self.policy.global_no_progress_limit
            and store.interventions_without_gain >= self.policy.max_interventions_without_gain
        ):
            if (
                stage == "adaptive_training"
                and remaining >= self.policy.check_interval_steps
                and store.total_steps_spent >= self.policy.warmup_steps
            ):
                if self.policy.convergence_early_stop:
                    store.local_no_gain_checks = 0
                return _finalize_suppressed(
                    StepEvaluationOutcome(
                        decision="enter_refinement",
                        reason="Main stage plateaued after multiple interventions; transition to targeted_refinement",
                        promoted_best=promoted,
                    )
                )
            return _finalize_suppressed(
                StepEvaluationOutcome(
                    decision="stop_training",
                    reason="Global no-progress limit reached",
                    promoted_best=promoted,
                )
            )

        # 5. Stage budget handoff to refinement if reserved budget reached (optionally plateau-gated)
        main_budget_cap = self.policy.max_optimizer_steps - self.policy.refinement_reserved_steps
        if stage == "adaptive_training" and store.total_steps_spent >= main_budget_cap:
            if self.policy.plateau_gated_refinement:
                w = int(self.policy.plateau_window_checks)
                plateau_met = (
                    len(store.dev_macro_history) > w
                    and (macro_dice - store.dev_macro_history[-1 - w])
                    <= self.policy.plateau_slope_threshold
                ) or store.global_no_progress_checks >= 1
                if plateau_met:
                    if self.policy.convergence_early_stop:
                        store.local_no_gain_checks = 0
                    return _finalize_suppressed(
                        StepEvaluationOutcome(
                            decision="enter_refinement",
                            reason=(
                                "Plateau-gated transition to targeted_refinement "
                                f"(window={w}, slope_thr={self.policy.plateau_slope_threshold}, gnp={store.global_no_progress_checks})"
                            ),
                            promoted_best=promoted,
                        )
                    )
            else:
                if self.policy.convergence_early_stop:
                    store.local_no_gain_checks = 0
                return _finalize_suppressed(
                    StepEvaluationOutcome(
                        decision="enter_refinement",
                        reason="Reached main stage budget cap; reserving remaining budget for targeted_refinement",
                        promoted_best=promoted,
                    )
                )

        # 6. Grace period & tiered renewal for active policy
        next_interval = self.next_check_interval(store, stage, post_rollback=False)
        logged_step6 = False
        if store.active_action is not None:
            if store.active_action_steps_spent < self.policy.k_min_steps:
                next_steps = min(
                    next_interval,
                    self.policy.k_min_steps - store.active_action_steps_spent,
                    remaining,
                )
                return _finalize_suppressed(
                    StepEvaluationOutcome(
                        decision="continue_segment",
                        reason=f"Within grace period K_min={self.policy.k_min_steps}",
                        next_segment_steps=max(1, next_steps),
                        promoted_best=promoted,
                    )
                )

            budget_ceiling = self.current_budget_ceiling(store)
            if (
                store.local_no_gain_checks < self.policy.local_patience
                and store.active_action_steps_spent < budget_ceiling
            ):
                # Renew to next tier if we crossed current tier with significant gain
                if significant_gain and store.active_renewal_idx + 1 < len(self.policy.renewal_multipliers):
                    store.active_renewal_idx += 1
                next_steps = min(next_interval, remaining)
                return _finalize_suppressed(
                    StepEvaluationOutcome(
                        decision="continue_segment",
                        reason="Active intervention within renewal budget and local patience",
                        next_segment_steps=max(1, next_steps),
                        promoted_best=promoted,
                    )
                )

            # Active intervention ended cleanly (either plateaued locally or reached K_max)
            if not significant_gain:
                store.interventions_without_gain += 1
            entry_notes = "Segment completed; ready for planner review"
            if suppressed_note is not None:
                entry_notes = f"{suppressed_note} | {entry_notes}"
            store.entries.append(
                HistoryEntry(
                    episode_id=episode_id,
                    step_start=store.total_steps_spent - store.active_action_steps_spent,
                    step_end=store.total_steps_spent,
                    stage=stage,
                    action_id=store.active_action.get("action_id", "unknown"),
                    action_type=store.active_action.get("action_type", "update_policy"),
                    decision="completed_budget" if significant_gain else "accepted",
                    target_classes=store.active_action.get("diagnosis", {}).get("target_classes", []),
                    delta_macro_dice=macro_dice - store.ref_checkpoint.macro_dice,
                    delta_target_dice={
                        c: per_class_dice.get(c, 0.0) - store.active_action_start_dice.get(c, 0.0)
                        for c in store.active_action.get("diagnosis", {}).get("target_classes", [])
                    },
                    steps_charged=store.active_action_steps_spent,
                    gpu_model=gpu_model,
                    notes=entry_notes,
                )
            )
            logged_step6 = True

        return _finalize_suppressed(
            StepEvaluationOutcome(
                decision="segment_complete_ready_for_agent",
                reason="Check complete; ready for outer planner decision",
                promoted_best=promoted,
            ),
            logged_in_step6=logged_step6,
        )


def _write_rule_replay_record(
    replay_log_path: Path | None,
    model_name: str,
    obs: ObservationPacket,
    action: ActionProposal,
) -> None:
    if replay_log_path is None:
        return
    replay_log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "skill_sha256": "rule-based-heuristic",
        "episode_id": obs.episode_id,
        "state_version": obs.state_version,
        "observation": obs.model_dump(),
        "reasoning_content": "; ".join(action.diagnosis.facts)
        + " | "
        + action.diagnosis.hypothesis,
        "raw_content": action.model_dump_json(),
        "action": action.model_dump(),
        "usage": {},
    }
    with replay_log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


class RuleBasedPlanner:
    """Non-LLM heuristic controller serving as an ablation comparator under identical constraints."""

    def __init__(self, replay_log_path: str | Path | None = None) -> None:
        self.replay_log_path = Path(replay_log_path) if replay_log_path else None

    def propose(self, obs: ObservationPacket, protocol_id: str) -> ActionProposal:
        # Identify weakest class by Dice
        sorted_classes = sorted(
            obs.per_class_metrics.items(),
            key=lambda kv: kv[1].get("dice", 0.0),
        )
        weakest_cls, weakest_stats = sorted_classes[0]
        others = [c for c, _ in sorted_classes[1:]]
        spatial = obs.spatial_error_breakdown.get(weakest_cls, {})
        boundary_heavy = (
            spatial.get("boundary_fn_ratio", 0.0) + spatial.get("boundary_fp_ratio", 0.0)
        ) > 1.0

        sampling_w = {c: 1.0 for c in obs.per_class_metrics}
        loss_w = {c: 1.0 for c in obs.per_class_metrics}
        sampling_w[weakest_cls] = 2.0
        loss_w[weakest_cls] = 1.5

        scope = "decoder_and_heads" if obs.stage == "targeted_refinement" else "all"
        retain_w = 0.25 if obs.stage == "targeted_refinement" else 0.05
        exp = dict(obs.exposure_stats or {})
        fn_empty = exp.get("shifted_dev_fn_empty_rate")
        shift_drop = exp.get("clean_to_shifted_drop")
        shift_degraded = bool(
            (fn_empty is not None and float(fn_empty) > 0.03)
            or (shift_drop is not None and float(shift_drop) > 0.04)
        )
        focus_ratio = 0.25 if shift_degraded else 0.45
        aug_profile = "light_spatial" if shift_degraded else "default"
        facts = [
            f"Weakest class is {weakest_cls} with Dice={weakest_stats.get('dice', 0.0):.4f}",
            f"Boundary FN ratio={spatial.get('boundary_fn_ratio', 0.0):.3f}",
        ]
        if shift_degraded:
            facts.append(
                f"Shifted-dev audit degraded (fn_empty={float(fn_empty or 0.0):.3f}, "
                f"drop={float(shift_drop or 0.0):+.3f}) -> keep spatial aug & focus<=0.25"
            )

        action = ActionProposal(
            run_id=obs.run_id,
            episode_id=obs.episode_id,
            expected_state_version=obs.state_version,
            parent_checkpoint_id=obs.current_checkpoint_id,
            evaluation_protocol_id=protocol_id,
            action_id=f"rule-{uuid.uuid4().hex[:8]}",
            action_type="update_policy",
            focus_ratio=focus_ratio,
            class_sampling_weights=sampling_w,
            case_hardness_gamma=0.5,
            min_patient_sampling_floor=0.2,
            augmentation_profile=aug_profile,
            class_loss_weights=loss_w,
            boundary_emphasis_weight=0.35 if boundary_heavy else 0.1,
            retain_kl_weight=retain_w,
            trainable_scope=scope,
            lr_scale=0.8 if obs.stage == "targeted_refinement" else 1.0,
            diagnosis=DiagnosisBlock(
                facts=facts,
                hypothesis=f"Upweighting sampling and loss on {weakest_cls} will reduce target errors.",
                target_classes=[weakest_cls],
                protected_classes=others,
                evidence_refs=[f"episode:{obs.episode_id}"],
            ),
        )
        _write_rule_replay_record(self.replay_log_path, "rule_based_planner", obs, action)
        return action


class SSLRuleBasedPlanner:
    """Calibrated semi-supervised DHC + paradigm-aware controller adapting thresholds, SSL weight, and scope."""

    def __init__(
        self,
        replay_log_path: str | Path | None = None,
        calibrated: bool | None = None,
    ) -> None:
        self.replay_log_path = Path(replay_log_path) if replay_log_path else None
        self.calibrated = calibrated

    def propose(self, obs: ObservationPacket, protocol_id: str) -> ActionProposal:
        legacy_v2 = (self.calibrated is False) or (
            self.calibrated is None and protocol_id == "acdc_ssl_ablation_v2"
        )
        sorted_classes = sorted(
            obs.per_class_metrics.items(),
            key=lambda kv: float(kv[1].get("dice", 0.0)),
        )
        weakest_cls, weakest_stats = sorted_classes[0]
        num_classes = max(1, len(sorted_classes))
        n_targets = 1 if num_classes <= 3 else min(3, num_classes)
        target_classes = [c for c, _ in sorted_classes[:n_targets]]
        others = [c for c, _ in sorted_classes[n_targets:]]

        spatial = obs.spatial_error_breakdown.get(weakest_cls, {})
        boundary_heavy = (
            spatial.get("boundary_fn_ratio", 0.0) + spatial.get("boundary_fp_ratio", 0.0)
        ) > 1.0

        pass_rates = obs.ssl_telemetry.get("pass_rate_by_class", {}) or {}
        voxel_shares = obs.ssl_telemetry.get("pred_voxel_share_by_class", {}) or {}
        mean_entropy = float(obs.ssl_telemetry.get("mean_entropy", 0.35))

        total_budget = max(1, int(obs.used_optimizer_steps) + int(obs.remaining_optimizer_steps))
        progress = min(1.0, max(0.0, float(obs.used_optimizer_steps) / float(total_budget)))

        gap_vals = [float(v) for v in (obs.train_audit_vs_dev_gap or {}).values()]
        mean_gap = float(sum(gap_vals) / len(gap_vals)) if gap_vals else 0.0
        overfit_defense = (not legacy_v2) and (mean_gap > 0.12)

        sampling_w: dict[str, float] = {}
        loss_w: dict[str, float] = {}
        class_thresholds: dict[str, float] = {}

        if legacy_v2:
            sampling_w = {c: 1.0 for c in obs.per_class_metrics}
            loss_w = {c: 1.0 for c in obs.per_class_metrics}
            sampling_w[weakest_cls] = 2.0
            loss_w[weakest_cls] = 1.5
            for cname, stats in obs.per_class_metrics.items():
                c_dice = max(0.0, min(1.0, float(stats.get("dice", 0.0))))
                tau = 0.65 + 0.25 * c_dice
                if cname in pass_rates:
                    pr = float(pass_rates[cname])
                    if pr < 0.15:
                        tau -= 0.05
                    elif pr > 0.85:
                        tau += 0.03
                if cname == weakest_cls and c_dice < 0.75:
                    tau = min(tau, 0.80)
                class_thresholds[cname] = round(max(0.65, min(0.90, tau)), 4)
        else:
            # Multi-organ DHC frequency + difficulty debiasing while protecting high-Dice classes
            total_fg_share = sum(float(voxel_shares.get(c, 0.0)) for c in obs.per_class_metrics)
            has_shares = bool(voxel_shares) and total_fg_share > 1e-6
            for cname, stats in obs.per_class_metrics.items():
                c_dice = max(0.0, min(1.0, float(stats.get("dice", 0.0))))
                difficulty = 1.0 - c_dice
                if has_shares:
                    rel_share = float(voxel_shares.get(cname, 0.0)) / total_fg_share
                    starvation = max(0.0, min(1.0, 1.0 - rel_share * float(num_classes)))
                    dhc_score = 0.65 * difficulty + 0.35 * starvation
                else:
                    starvation = 0.0
                    dhc_score = difficulty

                is_strong = c_dice >= 0.80 and cname not in target_classes
                if is_strong:
                    sampling_w[cname] = 1.0
                    loss_w[cname] = 1.0
                else:
                    s_w = 1.0 + 2.0 * min(1.0, dhc_score)
                    l_w = 1.0 + 1.0 * min(1.0, dhc_score)
                    if cname == weakest_cls:
                        s_w = max(s_w, 1.8)
                        l_w = max(l_w, 1.4)
                    sampling_w[cname] = round(max(0.1, min(5.0, s_w)), 4)
                    loss_w[cname] = round(max(0.5, min(2.5, l_w)), 4)

                tau = 0.62 + 0.28 * c_dice
                if cname in pass_rates:
                    pr = float(pass_rates[cname])
                    if pr < 0.15:
                        tau -= 0.05
                    elif pr > 0.85:
                        tau += 0.03
                if has_shares and starvation > 0.50 and c_dice < 0.75:
                    tau -= 0.04
                if cname in target_classes and c_dice < 0.75:
                    tau = min(tau, 0.78)
                if is_strong:
                    tau = max(tau, 0.85)
                class_thresholds[cname] = round(max(0.60, min(0.90, tau)), 4)

        if overfit_defense:
            focus_ratio = 0.25
            case_hardness_gamma = 0.0
            augmentation_profile = "strong_spatial"
            bcp_prob = 0.6
            consistency_w = 0.60 + 0.40 * progress
            if mean_entropy > 0.60:
                consistency_w = max(0.35, consistency_w * 0.75)
            if obs.stage == "targeted_refinement":
                consistency_w = min(1.0, max(0.50, consistency_w))
        else:
            focus_ratio = 0.45
            case_hardness_gamma = 0.5
            augmentation_profile = "default"
            bcp_prob = 0.5
            if legacy_v2:
                prog_v2 = min(1.0, max(0.0, float(obs.used_optimizer_steps) / 1750.0))
                consistency_w = 0.40 + 0.40 * prog_v2
            else:
                consistency_w = 0.40 + 0.40 * progress
            if mean_entropy > 0.60:
                consistency_w = max(0.25, consistency_w * 0.70)
            if obs.stage == "targeted_refinement":
                consistency_w = min(0.65, max(0.35, consistency_w * 0.75))
        consistency_w = round(max(0.0, min(2.0, consistency_w)), 4)

        is_refine = obs.stage == "targeted_refinement"
        scope = "last_encoder_and_decoder" if is_refine else "all"
        lr_scale = 0.7 if is_refine else 1.0
        if is_refine:
            retain_w = 0.15 if legacy_v2 else 0.12
        else:
            retain_w = 0.0
        uncertainty_w = 1.2 if mean_entropy > 0.50 else 1.0

        # Paradigm-aware controls & shifted-dev aug guard
        backbone = str((obs.exposure_stats or {}).get("backbone", "") or "")
        exp_stats = dict(obs.exposure_stats or {})
        s_fn_empty = exp_stats.get("shifted_dev_fn_empty_rate")
        s_drop = exp_stats.get("clean_to_shifted_drop")
        shift_degraded = bool(
            (s_fn_empty is not None and float(s_fn_empty) > 0.03)
            or (s_drop is not None and float(s_drop) > 0.04)
        )
        if shift_degraded:
            focus_ratio = min(float(focus_ratio), 0.25)
            if augmentation_profile == "default":
                augmentation_profile = "strong_spatial"

        diffusion_mode = "uniform"
        prompt_bbox_jitter = 2
        prompt_trust_weight = 0.5
        bb_low = backbone.lower()
        if "diff" in bb_low:
            if (
                is_refine
                or progress >= 0.60
                or (progress >= 0.45 and boundary_heavy and float(obs.macro_dice) >= 0.65)
            ):
                diffusion_mode = "low_noise_boundary"
            else:
                diffusion_mode = "high_noise_topology"
        elif "prompt" in bb_low or "sam" in bb_low:
            p_norm = min(1.0, max(0.0, (progress - 0.20) / 0.60))
            prompt_bbox_jitter = int(round(6.0 - 4.0 * p_norm))
            prompt_bbox_jitter = max(2, min(6, prompt_bbox_jitter))
            prompt_trust_weight = round(max(0.35, min(0.70, 0.70 - 0.35 * p_norm)), 4)

        ssl_facts = [
            f"Weakest class is {weakest_cls} with Dice={weakest_stats.get('dice', 0.0):.4f}",
            (
                f"mean_gap={mean_gap:.3f}, SSL mean_entropy={mean_entropy:.3f}, "
                f"backbone={backbone or 'default'}"
            ),
        ]
        if shift_degraded:
            ssl_facts.append(
                f"Shifted-dev audit degraded (fn_empty={float(s_fn_empty or 0.0):.3f}, "
                f"drop={float(s_drop or 0.0):+.3f}) -> keep {augmentation_profile} & focus<={focus_ratio:.2f}"
            )

        action = ActionProposal(
            run_id=obs.run_id,
            episode_id=obs.episode_id,
            expected_state_version=obs.state_version,
            parent_checkpoint_id=obs.current_checkpoint_id,
            evaluation_protocol_id=protocol_id,
            action_id=f"ssl-rule-{uuid.uuid4().hex[:8]}",
            action_type="update_policy",
            focus_ratio=focus_ratio,
            class_sampling_weights=sampling_w,
            case_hardness_gamma=case_hardness_gamma,
            min_patient_sampling_floor=0.2,
            augmentation_profile=augmentation_profile,
            class_loss_weights=loss_w,
            boundary_emphasis_weight=0.35 if boundary_heavy else 0.15,
            retain_kl_weight=retain_w,
            trainable_scope=scope,
            lr_scale=lr_scale,
            unlabeled_consistency_weight=consistency_w,
            bcp_prob=bcp_prob,
            pseudo_label_class_thresholds=class_thresholds,
            uncertainty_weight=uncertainty_w,
            ema_decay=0.995,
            diffusion_timestep_mode=diffusion_mode,
            prompt_bbox_jitter=prompt_bbox_jitter,
            prompt_trust_weight=prompt_trust_weight,
            diagnosis=DiagnosisBlock(
                facts=ssl_facts,
                hypothesis=(
                    f"Calibrated DHC SSL control (overfit_defense={overfit_defense}, "
                    f"scope={scope}, retain_kl={retain_w}) stabilizes weak classes {target_classes} "
                    f"while protecting high-Dice organs."
                ),
                target_classes=target_classes,
                protected_classes=others,
                evidence_refs=[f"episode:{obs.episode_id}"],
            ),
        )
        _write_rule_replay_record(self.replay_log_path, "ssl_rule_based_planner", obs, action)
        return action
