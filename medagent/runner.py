"""End-to-end segmented experiment orchestrator with crash-safe Drive checkpoints and sealed audit."""

from __future__ import annotations

import inspect
import itertools
import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np

from medagent.adapters.base import BaseTrainerAdapter
from medagent.causal_memory import compute_action_delta, extract_state_signature
from medagent.controller import (
    HistoryStore,
    RuleBasedPlanner,
    SSLRuleBasedPlanner,
    StageAndBudgetController,
)
from medagent.counterfactual import CounterfactualBranchExecutor
from medagent.metrics import evaluate_dataset_cases, extract_patient_id
from medagent.nnunet_adapter import PolicyRuntimeConfig, RollingCheckpointManager
from medagent.quality_estimator import LabelFreeQualityEstimator, LabelFreeQualityMetrics
from medagent.schemas import (
    ActionProposal,
    DiagnosisBlock,
    EvaluationProtocol,
    ObservationPacket,
    ProvenanceManifest,
    StageAndBudgetPolicy,
)
from medagent.toolbox import MedAgentToolbox, PermissionDeniedError, RunRuntimeState


def load_nifti_eval_cases(
    pred_dir: str | Path,
    gt_dir: str | Path,
    case_ids: list[str],
) -> list[dict[str, Any]]:
    """Load 3D NIfTI predictions and ground truth arrays with voxel spacing (mm)."""
    import nibabel as nib

    p_root = Path(pred_dir)
    g_root = Path(gt_dir)
    cases: list[dict[str, Any]] = []
    for cid in case_ids:
        gt_path = g_root / f"{cid}.nii.gz"
        gt_nii = nib.load(str(gt_path))
        gt_arr = np.asarray(gt_nii.dataobj, dtype=np.int16)
        spacing = tuple(float(z) for z in gt_nii.header.get_zooms()[:3])

        pred_path = p_root / f"{cid}.nii.gz"
        if pred_path.is_file():
            pred_nii = nib.load(str(pred_path))
            pred_arr: np.ndarray | None = np.asarray(pred_nii.dataobj, dtype=np.int16)
        else:
            pred_arr = None

        cases.append(
            {
                "case_id": cid,
                "patient_id": extract_patient_id(cid),
                "pred": pred_arr,
                "gt": gt_arr,
                "spacing_mm": spacing,
            }
        )
    return cases


class NNUNetTrainerBackend(BaseTrainerAdapter):
    """Adapter bridging nnUNetTrainerAgent with the generic MedAgent experiment runner."""

    def __init__(
        self,
        trainer: Any,
        raw_dataset_dir: str | Path,
        split_manifest: dict[str, Any],
        scratch_eval_dir: str | Path,
        ssl_partition: dict[str, Any] | None = None,
    ) -> None:
        self.trainer = trainer
        self.raw_dir = Path(raw_dataset_dir)
        self.split_manifest = split_manifest
        self.scratch_eval_dir = Path(scratch_eval_dir)
        self.ssl_partition = (
            ssl_partition
            if ssl_partition is not None
            else getattr(trainer, "ssl_partition", None)
        )
        if (
            ssl_partition is not None
            and hasattr(trainer, "configure_ssl_partition")
            and getattr(trainer, "ssl_partition", None) is None
        ):
            trainer.configure_ssl_partition(ssl_partition)

    def run_segment(self, num_steps: int) -> dict[str, Any]:
        return self.trainer.run_segment(num_steps)

    def get_eval_cases(self, tier: str) -> list[dict[str, Any]]:
        if tier == "control_dev":
            case_ids = list(self.split_manifest["control_dev_cases"])
            images_dir = self.raw_dir / "imagesTr"
            gt_dir = self.raw_dir / "labelsTr"
        elif tier == "train_monitor":
            if self.ssl_partition is not None and "labeled_cases" in self.ssl_partition:
                case_ids = list(self.ssl_partition["labeled_cases"])
            else:
                case_ids = list(self.split_manifest["train_cases"])[:10]
            images_dir = self.raw_dir / "imagesTr"
            gt_dir = self.raw_dir / "labelsTr"
        elif tier == "sealed_test":
            case_ids = list(self.split_manifest["sealed_test_cases"])
            images_dir = self.raw_dir / "imagesTs"
            gt_dir = self.raw_dir / "labelsTs_sealed"
        else:
            raise ValueError(f"Unsupported tier: {tier}")

        out_dir = self.scratch_eval_dir / tier
        self.trainer.predict_cases_sliding_window(case_ids, images_dir, out_dir)
        return load_nifti_eval_cases(out_dir, gt_dir, case_ids)

    def apply_policy(
        self,
        policy_cfg: PolicyRuntimeConfig,
        case_hardness: dict[str, float] | None = None,
    ) -> None:
        self.trainer.apply_policy_and_rebuild_workers(policy_cfg, case_hardness)

    def set_ref_anchor_checkpoint(self, ckpt_path: str | Path | None) -> None:
        if hasattr(self.trainer, "set_ref_anchor_checkpoint"):
            self.trainer.set_ref_anchor_checkpoint(ckpt_path)

    def snapshot_to_file(self, dst_path: Path) -> Path:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        self.trainer.save_checkpoint(str(dst_path))
        return dst_path

    def restore_from_file(
        self,
        src_path: Path,
        optimizer_steps_executed: int | None = None,
    ) -> None:
        if optimizer_steps_executed is not None:
            try:
                self.trainer.load_checkpoint(
                    str(src_path),
                    optimizer_steps_executed=optimizer_steps_executed,
                )
                return
            except TypeError:
                pass
        self.trainer.load_checkpoint(str(src_path))
        if optimizer_steps_executed is not None and hasattr(self.trainer, "optimizer_steps_executed"):
            self.trainer.optimizer_steps_executed = int(optimizer_steps_executed)

    def configure_total_steps(self, max_steps: int) -> Any:
        if hasattr(self.trainer, "configure_total_steps"):
            return self.trainer.configure_total_steps(max_steps)
        return None

    def shutdown_dataloaders(self) -> None:
        if hasattr(self.trainer, "shutdown_dataloaders"):
            self.trainer.shutdown_dataloaders()


ArmName = (
    Literal[
        "A_fixed_baseline",
        "R_rule_controller",
        "B_agent_in_training",
        "C_fixed_then_agent_refinement",
        "D_agent_two_stage",
        "D_no_history",
        "shared_warmup",
        "trunk_fixed_main",
        "trunk_agent_main",
        "shared_ssl_warmup",
        "trunk_ssl_agent_main",
        "L_sup_only",
        "M_fixed_ssl_bcp",
        "R_ssl_rule_controller",
        "B_ssl_agent_in_training",
        "D_ssl_agent_two_stage",
        "D_ssl_no_history",
        "R_v21_calibrated_rule",
        "D_v21_plateau_two_stage",
        "M_fixed_ssl_tinydev4",
        "D_v21_agent_tinydev4",
        "segresnet_warmup",
        "segresnet_sup_only",
        "segresnet_fixed_ssl_bcp",
        "segresnet_rule_v21",
        "segresnet_agent_v21",
        "promptseg_warmup",
        "promptseg_fixed_ssl",
        "promptseg_agent_v21",
        "swinunetr_warmup",
        "swinunetr_fixed_ssl_bcp",
        "swinunetr_agent_v21",
        "diffunet_warmup",
        "diffunet_fixed_ssl",
        "diffunet_agent_v21",
    ]
    | str
)

_SSL_ACTIVE_ARMS = frozenset(
    {
        "M_fixed_ssl_bcp",
        "R_ssl_rule_controller",
        "B_ssl_agent_in_training",
        "D_ssl_agent_two_stage",
        "D_ssl_no_history",
        "trunk_ssl_agent_main",
        "R_v21_calibrated_rule",
        "D_v21_plateau_two_stage",
        "M_fixed_ssl_tinydev4",
        "D_v21_agent_tinydev4",
        "segresnet_fixed_ssl_bcp",
        "segresnet_rule_v21",
        "segresnet_agent_v21",
        "segresnet_agent_v4",
        "promptseg_fixed_ssl",
        "promptseg_agent_v21",
        "promptseg_agent_v4",
        "swinunetr_fixed_ssl_bcp",
        "swinunetr_agent_v21",
        "swinunetr_agent_v4",
        "diffunet_fixed_ssl",
        "diffunet_agent_v21",
        "diffunet_agent_v4",
        "nnunet_resenc_3d_fixed_sota_ssl",
        "nnunet_resenc_3d_fixed_ssl",
        "nnunet_resenc_3d_sota_agent_v4",
        "nnunet_resenc_3d_agent_v4",
        "nnunet_resenc_3d_sota_distilled_v4",
        "primus_3d_fixed_sota_ssl",
        "primus_3d_fixed_ssl",
        "primus_3d_sota_agent_v4",
        "primus_3d_agent_v4",
        "primus_3d_sota_distilled_v4",
        "segmamba_3d_fixed_sota_ssl",
        "segmamba_3d_fixed_ssl",
        "segmamba_3d_sota_agent_v4",
        "segmamba_3d_agent_v4",
        "segmamba_3d_sota_distilled_v4",
        "medsam2_3d_fixed_sota_ssl",
        "medsam2_3d_fixed_ssl",
        "medsam2_3d_sota_agent_v4",
        "medsam2_3d_agent_v4",
        "medsam2_3d_sota_distilled_v4",
        "polyp_pvt_fixed_sota_ssl",
        "polyp_pvt_sota_agent_v4",
        "polyp_pvt_sota_distilled_v4",
        "sam2_unet_counterfactual_v6",
        "sam2_unet_labelfree_v6",
    }
)

_FIXED_SSL_BCP_ARMS = frozenset(
    {
        "M_fixed_ssl_bcp",
        "M_fixed_ssl_tinydev4",
        "segresnet_fixed_ssl_bcp",
        "promptseg_fixed_ssl",
        "swinunetr_fixed_ssl_bcp",
        "diffunet_fixed_ssl",
        "nnunet_resenc_3d_fixed_sota_ssl",
        "nnunet_resenc_3d_fixed_ssl",
        "primus_3d_fixed_sota_ssl",
        "primus_3d_fixed_ssl",
        "segmamba_3d_fixed_sota_ssl",
        "segmamba_3d_fixed_ssl",
        "medsam2_3d_fixed_sota_ssl",
        "medsam2_3d_fixed_ssl",
        "polyp_pvt_fixed_sota_ssl",
    }
)

_WARMUP_OR_SUP_ARMS = frozenset(
    {
        "A_fixed_baseline",
        "shared_warmup",
        "trunk_fixed_main",
        "L_sup_only",
        "shared_ssl_warmup",
        "segresnet_warmup",
        "segresnet_sup_only",
        "promptseg_warmup",
        "swinunetr_warmup",
        "diffunet_warmup",
        "nnunet_resenc_3d_warmup",
        "nnunet_resenc_3d_sup_only",
        "primus_3d_warmup",
        "primus_3d_sup_only",
        "segmamba_3d_warmup",
        "segmamba_3d_sup_only",
        "medsam2_3d_warmup",
        "medsam2_3d_sup_only",
        "polyp_pvt_warmup",
        "polyp_pvt_sup_only",
    }
)

_SOTA_3D_2025_ARM_PREFIXES: tuple[str, ...] = (
    "nnunet_resenc_3d_",
    "primus_3d_",
    "segmamba_3d_",
    "medsam2_3d_",
)


def _is_fullsup_arm(arm: str) -> bool:
    low = str(arm or "").strip().lower()
    return ("fullsup" in low) or ("full_sup" in low)


def _is_fixed_sup_arm(arm: str) -> bool:
    low = str(arm or "").strip().lower()
    return _is_fullsup_arm(low) and (
        ("fullsup_fixed" in low)
        or ("full_sup_fixed" in low)
        or low.endswith("_fixed")
        or ("_fixed_" in low)
    )


def _is_sup_or_warmup_arm(arm: str) -> bool:
    if arm in _WARMUP_OR_SUP_ARMS:
        return True
    low = str(arm or "").strip().lower()
    return (
        ("sup_only" in low)
        or _is_fixed_sup_arm(low)
        or low.endswith("_warmup")
        or low == "warmup"
    )


def _is_ssl_active_arm(arm: str) -> bool:
    if _is_sup_or_warmup_arm(arm):
        return False
    low = str(arm or "").strip().lower()
    if _is_fullsup_arm(low):
        return False
    if arm in _SSL_ACTIVE_ARMS:
        return True
    return (
        ("ssl" in low)
        or ("fixed_sota_ssl" in low)
        or ("_sota_agent" in low)
        or ("_sota_distilled" in low)
        or ("_counterfactual_v6" in low)
        or ("_labelfree_v6" in low)
        or ("random_rollback" in low)
        or ("rule_rollback" in low)
        or low.startswith(_SOTA_3D_2025_ARM_PREFIXES)
    )


def _is_fixed_ssl_arm(arm: str) -> bool:
    if _is_sup_or_warmup_arm(arm):
        return False
    low = str(arm or "").strip().lower()
    if _is_fullsup_arm(low):
        return False
    if arm in _FIXED_SSL_BCP_ARMS:
        return True
    return ("fixed_ssl" in low) or ("fixed_sota_ssl" in low)


def _is_pure_supervised_mode(arm: str, trainer: Any | None = None) -> bool:
    return (
        _is_fullsup_arm(arm)
        or _is_fixed_sup_arm(arm)
        or (getattr(trainer, "ssl_engine", None) == "none")
    )


def _fixed_ssl_bcp_policy_dict(protocol: EvaluationProtocol | None = None) -> dict[str, Any]:
    classes = list(protocol.class_names.values()) if protocol is not None else ["RV", "MLV", "LVC"]
    return {
        "action_id": "fixed-ssl-bcp-v1",
        "action_type": "update_policy",
        "focus_ratio": 0.0,
        "class_sampling_weights": {c: 1.0 for c in classes},
        "case_hardness_gamma": 0.0,
        "min_patient_sampling_floor": 0.2,
        "augmentation_profile": "default",
        "class_loss_weights": {c: 1.0 for c in classes},
        "boundary_emphasis_weight": 0.0,
        "retain_kl_weight": 0.0,
        "trainable_scope": "all",
        "lr_scale": 1.0,
        "ssl_enabled": True,
        "unlabeled_consistency_weight": 0.5,
        "bcp_prob": 0.5,
        "pseudo_label_class_thresholds": {c: 0.85 for c in classes},
        "uncertainty_weight": 1.0,
        "ema_decay": 0.995,
        "diffusion_timestep_mode": "uniform",
        "prompt_bbox_jitter": 2,
        "prompt_trust_weight": 0.5,
    }


def _planner_active_for_arm(
    arm: str,
    stage: str,
    planner: Any | None,
) -> bool:
    if planner is None or _is_sup_or_warmup_arm(arm) or _is_fixed_ssl_arm(arm) or _is_fixed_sup_arm(arm):
        return False
    if arm in (
        "B_agent_in_training",
        "trunk_agent_main",
        "B_ssl_agent_in_training",
        "trunk_ssl_agent_main",
    ):
        return stage == "adaptive_training"
    if arm == "C_fixed_then_agent_refinement":
        return stage == "targeted_refinement"
    return stage in ("adaptive_training", "targeted_refinement")


def _resolve_ablation_role_planner(
    arm: str,
    *,
    run_dir: Path,
    trainer: Any | None = None,
    seed: int = 1234,
) -> Any | None:
    """Resolve explicit role-routed ablation planners (random_rollback, rule_rollback) when omitted."""
    if _is_sup_or_warmup_arm(arm) or _is_fixed_ssl_arm(arm) or _is_fixed_sup_arm(arm):
        return None
    low = str(arm or "").strip().lower()
    replay_path = Path(run_dir) / "decision_replay.jsonl"
    if "random_rollback" in low:
        from medagent.automl_baselines import RandomSearchPolicyPlanner

        return RandomSearchPolicyPlanner(replay_log_path=replay_path, seed=int(seed))
    if "rule_rollback" in low:
        is_ssl_rule = _is_ssl_active_arm(arm) and not _is_pure_supervised_mode(arm, trainer)
        if is_ssl_rule:
            return SSLRuleBasedPlanner(replay_log_path=replay_path, calibrated=True)
        return RuleBasedPlanner(replay_log_path=replay_path)
    return None


def _enforce_disable_debate(planner: Any | None) -> None:
    """Force single-turn debate off on a planner or its wrapped client(s) when supported."""
    if planner is None:
        return
    visited: set[int] = set()
    queue: list[Any] = [planner]
    while queue:
        obj = queue.pop(0)
        if obj is None or id(obj) in visited:
            continue
        visited.add(id(obj))
        if hasattr(obj, "enable_single_turn_debate"):
            try:
                setattr(obj, "enable_single_turn_debate", False)
            except AttributeError:
                pass
        for attr in ("llm_client", "client", "live_fallback_planner", "fallback_planner", "planner"):
            child = getattr(obj, attr, None)
            if child is not None and id(child) not in visited:
                queue.append(child)


def _apply_extra_method_cards_dir(
    planner: Any | None,
    extra_method_cards_dir: str | Path | None,
    max_evolved_cards: int | None = None,
) -> None:
    """Propagate optional `extra_method_cards_dir` and `max_evolved_cards` into wrapped LLM client(s)."""
    if planner is None or (extra_method_cards_dir is None and max_evolved_cards is None):
        return
    extra_str = str(extra_method_cards_dir).strip() if extra_method_cards_dir is not None else ""
    extra_path = Path(extra_str) if extra_str else None
    if extra_path is None and max_evolved_cards is None:
        return
    visited: set[int] = set()
    queue: list[Any] = [planner]
    while queue:
        obj = queue.pop(0)
        if obj is None or id(obj) in visited:
            continue
        visited.add(id(obj))
        if (
            extra_path is not None
            and hasattr(obj, "extra_method_cards_dir")
            and getattr(obj, "extra_method_cards_dir", None) is None
        ):
            try:
                setattr(obj, "extra_method_cards_dir", extra_path)
            except AttributeError:
                pass
        if (
            max_evolved_cards is not None
            and hasattr(obj, "max_evolved_cards")
            and getattr(obj, "max_evolved_cards", None) is None
        ):
            try:
                setattr(obj, "max_evolved_cards", max(0, int(max_evolved_cards)))
            except AttributeError:
                pass
        for attr in (
            "llm_client",
            "client",
            "live_fallback_planner",
            "fallback_planner",
            "planner",
            "_delegate",
        ):
            child = getattr(obj, attr, None)
            if child is not None and id(child) not in visited:
                queue.append(child)


def _maybe_compute_shifted_dev_audit(
    trainer: Any,
    protocol: EvaluationProtocol,
    budget: StageAndBudgetPolicy,
    *,
    clean_dev_dice: float | None = None,
) -> dict[str, float]:
    """Compute zero-leakage photometric shifted-dev proxy metrics strictly on source control_dev."""
    if not getattr(budget, "enable_shifted_dev_audit", False):
        return {}
    from medagent.adapters.vision_2d_sota_2025 import evaluate_shifted_dev_proxy_2d

    return evaluate_shifted_dev_proxy_2d(
        trainer,
        protocol,
        clean_dev_dice=clean_dev_dice,
    )


def _sync_ref_anchor(
    trainer: Any,
    history: HistoryStore,
    runtime_cfg: PolicyRuntimeConfig,
    *,
    budget: StageAndBudgetPolicy | None = None,
) -> None:
    if not hasattr(trainer, "set_ref_anchor_checkpoint"):
        return
    is_continual = bool(
        (budget is not None and budget.continual_mode)
        or runtime_cfg.continual_mode
        or getattr(trainer, "continual_mode", False)
    )
    if is_continual:
        base_p = getattr(trainer, "base_checkpoint_path", None)
        if base_p and Path(str(base_p)).is_file():
            if runtime_cfg.retain_kl_weight > 0.0 or getattr(trainer, "ref_anchor_network", None) is not None:
                trainer.set_ref_anchor_checkpoint(base_p)
            return
        if getattr(trainer, "ref_anchor_network", None) is not None:
            return
    if (
        runtime_cfg.retain_kl_weight > 0.0
        and history.ref_checkpoint is not None
        and history.ref_checkpoint.path
    ):
        trainer.set_ref_anchor_checkpoint(history.ref_checkpoint.path)
    else:
        trainer.set_ref_anchor_checkpoint(None)


def _apply_runtime_policy(
    trainer: Any,
    history: HistoryStore,
    state: RunRuntimeState,
    arm: str,
    protocol: EvaluationProtocol | None = None,
    budget: StageAndBudgetPolicy | None = None,
) -> PolicyRuntimeConfig:
    is_pure_sup = _is_pure_supervised_mode(arm, trainer)
    is_ssl_stage = (_is_ssl_active_arm(arm) and not is_pure_sup) and state.stage != "baseline"
    if is_ssl_stage and not state.active_policy:
        state.active_policy = _fixed_ssl_bcp_policy_dict(protocol)
        state.state_version = max(1, state.state_version)
    if is_pure_sup and state.active_policy:
        state.active_policy["ssl_enabled"] = False
        state.active_policy["unlabeled_consistency_weight"] = 0.0
        state.active_policy["bcp_prob"] = 0.0
    if state.active_policy:
        policy_ver = max(1, state.state_version)
    elif is_ssl_stage:
        policy_ver = 1
    else:
        policy_ver = 0
    runtime_cfg = PolicyRuntimeConfig.from_action_dict(
        state.active_policy,
        policy_ver,
        ssl_enabled=(False if is_pure_sup else (True if is_ssl_stage else None)),
        stage=state.stage,
        budget=budget,
    )
    trainer.apply_policy(runtime_cfg)
    _sync_ref_anchor(trainer, history, runtime_cfg, budget=budget)
    return runtime_cfg


def _handle_inactive_refinement_policy(
    arm: str,
    state: RunRuntimeState,
    history: HistoryStore,
    trainer: Any,
    protocol: EvaluationProtocol | None = None,
    budget: StageAndBudgetPolicy | None = None,
) -> None:
    """
    When entering or resuming targeted_refinement without an active planner:
    - B_ssl_agent_in_training preserves its step-1750 active SSL policy with trainable_scope='all'.
    - Fixed SSL BCP arms preserve their fixed SSL BCP policy.
    - Continual-mode fixed arms preserve their fixed continual anti-forgetting policy with joint scope.
    - Round 1 B_agent_in_training and fixed/sup arms clear active_policy to policy_version=0.
    """
    if arm == "B_ssl_agent_in_training":
        if not state.active_policy:
            state.active_policy = _fixed_ssl_bcp_policy_dict(protocol)
        state.active_policy["trainable_scope"] = "all"
        state.active_policy["ssl_enabled"] = True
        history.active_action = dict(state.active_policy)
        _apply_runtime_policy(trainer, history, state, arm, protocol=protocol, budget=budget)
    elif _is_fixed_ssl_arm(arm):
        state.active_policy = _fixed_ssl_bcp_policy_dict(protocol)
        state.state_version = max(1, state.state_version)
        history.active_action = dict(state.active_policy)
        _apply_runtime_policy(trainer, history, state, arm, protocol=protocol, budget=budget)
    elif budget is not None and budget.continual_mode and state.active_policy:
        state.active_policy["trainable_scope"] = "all"
        history.active_action = dict(state.active_policy)
        _apply_runtime_policy(trainer, history, state, arm, protocol=protocol, budget=budget)
    else:
        state.active_policy = {}
        history.active_action = None
        history.active_action_steps_spent = 0
        history.active_renewal_idx = 0
        history.local_no_gain_checks = 0
        _apply_runtime_policy(trainer, history, state, arm, protocol=protocol, budget=budget)


def _restore_trainer_checkpoint(
    trainer: Any,
    ckpt_path: Path,
    optimizer_steps_executed: int | None = None,
) -> None:
    """Restore trainer checkpoint cleanly while preserving explicit optimizer step count when supported."""
    try:
        sig = inspect.signature(trainer.restore_from_file)
        accepts_steps = "optimizer_steps_executed" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts_steps = False

    if optimizer_steps_executed is not None and accepts_steps:
        trainer.restore_from_file(ckpt_path, optimizer_steps_executed=optimizer_steps_executed)
    else:
        trainer.restore_from_file(ckpt_path)
        if optimizer_steps_executed is not None and hasattr(trainer, "optimizer_steps_executed"):
            trainer.optimizer_steps_executed = int(optimizer_steps_executed)


def _rebase_checkpoint_paths(
    history: HistoryStore,
    state: RunRuntimeState,
    dst_ckpt_dir: Path,
) -> None:
    """Point copied history and runtime checkpoint records at the child run's local checkpoint files."""
    for rec in (history.best_checkpoint, history.ref_checkpoint, history.prev_checkpoint):
        if rec is not None and rec.path:
            candidate = dst_ckpt_dir / Path(rec.path).name
            if candidate.exists():
                rec.path = str(candidate)
    for snap in state.checkpoints.values():
        ts = snap.get("training_state", {})
        if ts.get("ckpt_path"):
            candidate = dst_ckpt_dir / Path(ts["ckpt_path"]).name
            if candidate.exists():
                ts["ckpt_path"] = str(candidate)


def _copy_parent_artifacts(
    parent_dir: Path,
    run_dir: Path,
    ckpt_mgr: RollingCheckpointManager,
) -> None:
    """Copy rolling checkpoints and replay log from a parent trunk directory into a child run."""
    parent_ckpt_dir = parent_dir / "checkpoints"
    if parent_ckpt_dir.is_dir():
        for src in sorted(parent_ckpt_dir.iterdir()):
            if src.is_file():
                dst = ckpt_mgr.checkpoint_dir / src.name
                shutil.copy2(src, dst)
                for role in RollingCheckpointManager.ROLES:
                    if src.stem == f"checkpoint_{role}":
                        ckpt_mgr.role_paths[role] = dst
    parent_replay = parent_dir / "decision_replay.jsonl"
    child_replay = run_dir / "decision_replay.jsonl"
    if parent_replay.is_file() and not child_replay.exists():
        shutil.copy2(parent_replay, child_replay)


def _make_timing_stats(
    train_wall_sec: float,
    eval_wall_sec: float,
    agent_api_wall_sec: float,
    total_wall_sec: float,
    *,
    cf_extra_steps: int = 0,
    cf_extra_wall_sec: float = 0.0,
    include_cf_fields: bool = False,
) -> dict[str, float]:
    tr = max(0.0, float(train_wall_sec))
    ev = max(0.0, float(eval_wall_sec))
    api = max(0.0, float(agent_api_wall_sec))
    tot = max(1e-6, float(total_wall_sec), tr + ev + api)
    gov_pct = (ev + api) / tot * 100.0
    api_pct = api / tot * 100.0
    stats: dict[str, float] = {
        "train_wall_sec": round(tr, 6),
        "eval_wall_sec": round(ev, 6),
        "agent_api_wall_sec": round(api, 6),
        "total_wall_sec": round(tot, 6),
        "governance_overhead_pct": round(gov_pct, 4),
        "agent_api_overhead_pct": round(api_pct, 4),
    }
    if include_cf_fields or int(cf_extra_steps) > 0 or float(cf_extra_wall_sec) > 0.0:
        stats["cf_extra_steps"] = int(cf_extra_steps)
        stats["cf_extra_wall_sec"] = round(max(0.0, float(cf_extra_wall_sec)), 6)
    return stats


def _serialize_cf_context(ctx: dict[str, Any] | None) -> dict[str, Any] | None:
    if not ctx:
        return None
    obs_obj = ctx["obs"]
    prop_obj = ctx["proposal"]
    return {
        "episode_id": int(ctx["episode_id"]),
        "obs": obs_obj.model_dump() if hasattr(obs_obj, "model_dump") else dict(obs_obj),
        "prev_policy": dict(ctx["prev_policy"]),
        "proposal": prop_obj.model_dump() if hasattr(prop_obj, "model_dump") else dict(prop_obj),
        "state_version": int(ctx["state_version"]),
        "stage": str(ctx["stage"]),
        "overfit_guardrail": ctx.get("overfit_guardrail"),
    }


def _deserialize_cf_context(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    if not raw:
        return None
    return {
        "episode_id": int(raw["episode_id"]),
        "obs": ObservationPacket.model_validate(raw["obs"]),
        "prev_policy": dict(raw.get("prev_policy") or {}),
        "proposal": ActionProposal.model_validate(raw["proposal"]),
        "state_version": int(raw["state_version"]),
        "stage": str(raw["stage"]),
        "overfit_guardrail": raw.get("overfit_guardrail"),
    }


def _persist_run_state(
    run_dir: Path,
    state: RunRuntimeState,
    history: HistoryStore,
    manifest: ProvenanceManifest,
    segment_logs: list[dict[str, Any]],
    pending_planner_decision: bool = False,
    timing_stats: dict[str, float] | None = None,
    pending_cf_context: dict[str, Any] | None = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    history.save(run_dir / "history_store.json")
    (run_dir / "provenance_manifest.json").write_text(
        manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    resolved_timing = timing_stats or _make_timing_stats(0.0, 0.0, 0.0, 0.0)
    payload: dict[str, Any] = {
        "run_id": state.run_id,
        "stage": state.stage,
        "episode_id": state.episode_id,
        "state_version": state.state_version,
        "gpu_model": state.gpu_model,
        "current_checkpoint_id": state.current_checkpoint_id,
        "active_policy": state.active_policy,
        "checkpoints": state.checkpoints,
        "last_eval_by_tier": state.last_eval_by_tier,
        "last_ssl_telemetry": state.last_ssl_telemetry,
        "pending_planner_decision": pending_planner_decision,
        "timing_stats": resolved_timing,
        "segment_logs": segment_logs,
    }
    if pending_cf_context is not None:
        payload["pending_cf_context"] = _serialize_cf_context(pending_cf_context)
    (run_dir / "run_state.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _resolve_role_checkpoint(ckpt_dir: Path, role: str) -> Path | None:
    """Resolve rolling checkpoint for `role`, preferring `.pth` over legacy `.safetensors`."""
    for ext in (".pth", ".safetensors"):
        candidate = ckpt_dir / f"checkpoint_{role}{ext}"
        if candidate.is_file():
            return candidate
    return None


def _has_non_default_policy_params(proposal: ActionProposal) -> bool:
    return (
        proposal.focus_ratio != 0.0
        or any(abs(v - 1.0) > 1e-6 for v in proposal.class_sampling_weights.values())
        or any(abs(v - 1.0) > 1e-6 for v in proposal.class_loss_weights.values())
        or proposal.case_hardness_gamma != 0.0
        or proposal.augmentation_profile != "default"
        or proposal.boundary_emphasis_weight != 0.0
        or proposal.retain_kl_weight != 0.0
        or abs(proposal.lr_scale - 1.0) > 1e-6
        or proposal.unlabeled_consistency_weight != 0.0
        or proposal.bcp_prob != 0.0
        or proposal.diffusion_timestep_mode != "uniform"
        or proposal.prompt_bbox_jitter != 2
        or abs(proposal.prompt_trust_weight - 0.5) > 1e-6
    )


def _compute_train_dev_gap_from_state(state: RunRuntimeState) -> dict[str, float] | None:
    dev = state.last_eval_by_tier.get("control_dev")
    tr = state.last_eval_by_tier.get("train_monitor")
    if not dev or not tr:
        return None
    dev_per = dev.get("per_class", {})
    tr_per = tr.get("per_class", {})
    if not dev_per or not tr_per:
        return None
    return {
        c: float(tr_per[c]["dice"]) - float(dev_per[c]["dice"])
        for c in dev_per
        if c in tr_per
    }


def _trainer_freeze_encoder(trainer: Any) -> bool:
    return bool(getattr(trainer, "freeze_encoder", False)) or bool(
        getattr(getattr(trainer, "trainer", None), "freeze_encoder", False)
    )


def _apply_toolbox_action(
    toolbox: MedAgentToolbox,
    proposal: ActionProposal,
    *,
    allow_adaptive_freeze: bool,
) -> dict[str, Any]:
    if (
        allow_adaptive_freeze
        and toolbox.state.stage == "adaptive_training"
        and proposal.trainable_scope != "all"
    ):
        preserved_scope = proposal.trainable_scope
        probe = proposal.model_copy(update={"trainable_scope": "all"})
        applied = toolbox.apply_action(probe)
        if toolbox.state.active_policy:
            toolbox.state.active_policy["trainable_scope"] = preserved_scope
        if toolbox.history.active_action is not None:
            toolbox.history.active_action["trainable_scope"] = preserved_scope
        return applied
    return toolbox.apply_action(proposal)


def _extract_tensor_logits_any(output: Any) -> Any:
    if isinstance(output, (tuple, list)) and output:
        return _extract_tensor_logits_any(output[0])
    if isinstance(output, dict):
        for key in ("logits", "out", "pred", "main_logits"):
            if key in output:
                return output[key]
        for val in output.values():
            return val
    return output


def _aggregate_lfqe_metrics(metrics_list: list[LabelFreeQualityMetrics]) -> LabelFreeQualityMetrics:
    if not metrics_list:
        return LabelFreeQualityMetrics(
            agreement_score=0.0,
            neg_entropy_score=0.0,
            confidence_margin=0.0,
            topology_compactness=0.0,
            quality_score=0.0,
            fg_ratio=0.0,
            num_components=0,
            mean_entropy=1.0,
            has_aux_view=False,
            n_cases=0,
            case_scores=[],
        )
    if len(metrics_list) == 1:
        return metrics_list[0]
    case_scores: list[float] = []
    for m in metrics_list:
        case_scores.extend(m.case_scores if m.case_scores else [float(m.quality_score)])
    return LabelFreeQualityMetrics(
        agreement_score=float(np.mean([m.agreement_score for m in metrics_list])),
        neg_entropy_score=float(np.mean([m.neg_entropy_score for m in metrics_list])),
        confidence_margin=float(np.mean([m.confidence_margin for m in metrics_list])),
        topology_compactness=float(np.mean([m.topology_compactness for m in metrics_list])),
        quality_score=float(np.mean([m.quality_score for m in metrics_list])),
        fg_ratio=float(np.mean([m.fg_ratio for m in metrics_list])),
        num_components=int(round(float(np.mean([m.num_components for m in metrics_list])))),
        mean_entropy=float(np.mean([m.mean_entropy for m in metrics_list])),
        has_aux_view=all(m.has_aux_view for m in metrics_list),
        n_cases=sum(int(m.n_cases) for m in metrics_list),
        case_scores=case_scores,
    )


def _crop_or_pad_3d_for_lfqe(
    vol: np.ndarray,
    target_dhw: tuple[int, int, int],
    norm_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Extract a soft-tissue/center 3D crop of shape `target_dhw` (or `(C, *target_dhw)`) without reading labels."""
    arr = np.asarray(vol)
    if arr.ndim == 4 and arr.shape[0] == 1 and arr.shape[-1] != 1:
        spatial = arr[0]
        has_ch = True
    elif arr.ndim == 4:
        spatial = arr[0]
        has_ch = True
    elif arr.ndim == 3:
        spatial = arr
        has_ch = False
    else:
        raise ValueError(f"Expected 3D or 4D volume for 3D LFQE, got shape {arr.shape}")

    d, h, w = (int(spatial.shape[0]), int(spatial.shape[1]), int(spatial.shape[2]))
    pd, ph, pw = (int(target_dhw[0]), int(target_dhw[1]), int(target_dhw[2]))

    sd = max(1, d // 32)
    sh = max(1, h // 32)
    sw = max(1, w // 32)
    sub = np.asarray(spatial[::sd, ::sh, ::sw], dtype=np.float32)
    sub_n = norm_fn(sub) if norm_fn is not None else sub

    vmin = float(np.min(sub_n)) if sub_n.size > 0 else 0.0
    vmax = float(np.max(sub_n)) if sub_n.size > 0 else 0.0
    if vmin < -1.5:
        fg_pts = np.argwhere(sub_n > -1.0)
    elif vmax > vmin + 1e-6:
        thr = float(np.percentile(sub_n, 60.0))
        fg_pts = np.argwhere(sub_n > thr)
    else:
        fg_pts = np.empty((0, 3), dtype=np.int64)

    if len(fg_pts) > 0:
        cz = max(0, min(d - 1, int(round(float(np.median(fg_pts[:, 0])) * sd))))
        cy = max(0, min(h - 1, int(round(float(np.median(fg_pts[:, 1])) * sh))))
        cx = max(0, min(w - 1, int(round(float(np.median(fg_pts[:, 2])) * sw))))
        center = (cz, cy, cx)
    else:
        center = (d // 2, h // 2, w // 2)

    starts: list[int] = []
    stops: list[int] = []
    pads: list[tuple[int, int]] = []
    for dim_sz, p_sz, ctr in zip((d, h, w), (pd, ph, pw), center):
        if dim_sz <= p_sz:
            starts.append(0)
            stops.append(dim_sz)
            pad_tot = p_sz - dim_sz
            pads.append((pad_tot // 2, pad_tot - pad_tot // 2))
        else:
            s0 = max(0, min(dim_sz - p_sz, int(ctr) - p_sz // 2))
            starts.append(s0)
            stops.append(s0 + p_sz)
            pads.append((0, 0))

    sl = (
        slice(starts[0], stops[0]),
        slice(starts[1], stops[1]),
        slice(starts[2], stops[2]),
    )
    crop = np.array(
        arr[(slice(None),) + sl] if has_ch else arr[sl],
        dtype=np.float32,
        copy=True,
    )
    if norm_fn is not None:
        crop = np.asarray(norm_fn(crop), dtype=np.float32)
    if any(p != (0, 0) for p in pads):
        pad_spec = [(0, 0), *pads] if has_ch else pads
        crop = np.pad(crop, pad_spec, mode="constant", constant_values=0.0)
    return crop


def _load_3d_image_patch_no_gt(
    ds: Any,
    idx: int,
    cid: str,
    target_dhw: tuple[int, int, int],
) -> np.ndarray:
    """Load and crop a 3D image patch for LFQE strictly without resolving or reading GT labels."""
    if hasattr(ds, "_img_ram") and cid in ds._img_ram:
        return _crop_or_pad_3d_for_lfqe(ds._img_ram[cid], target_dhw, norm_fn=None)

    if hasattr(ds, "_get_img_mmap"):
        img_mmap = ds._get_img_mmap(cid)
        norm_fn = (
            (lambda a: ds._normalize_array(cid, a))
            if hasattr(ds, "_normalize_array")
            else None
        )
        return _crop_or_pad_3d_for_lfqe(img_mmap, target_dhw, norm_fn=norm_fn)

    if hasattr(ds, "_load_raw_image_for_case") and hasattr(ds, "_normalize_image"):
        raw_img, _, s_dims = ds._load_raw_image_for_case(
            cid,
            spatial_dims_hint=getattr(ds, "_spatial_dims_hint", 3),
            expected_in_channels=getattr(ds, "_in_channels_hint", None),
            mmap_npy=True,
        )
        norm_img = ds._normalize_image(cid, raw_img, s_dims)
        return _crop_or_pad_3d_for_lfqe(norm_img, target_dhw, norm_fn=None)

    if hasattr(ds, "image_paths") and cid in ds.image_paths:
        raw_path = ds.image_paths[cid]
        img_path = raw_path[0] if isinstance(raw_path, (list, tuple)) else raw_path
        arr = np.load(str(img_path), mmap_mode="r")
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
        elif arr.ndim == 4 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        norm_fn = (
            (lambda a: ds._normalize_array(cid, a))
            if hasattr(ds, "_normalize_array")
            else None
        )
        return _crop_or_pad_3d_for_lfqe(arr, target_dhw, norm_fn=norm_fn)

    if hasattr(ds, "_imgs"):
        return _crop_or_pad_3d_for_lfqe(ds._imgs[idx], target_dhw, norm_fn=None)

    if bool(getattr(ds, "is_unlabeled", False)) and hasattr(ds, "sample_patch"):
        try:
            sample = ds.sample_patch(
                cid, patch_size=target_dhw, rng=np.random.RandomState(0), force_fg=False
            )
        except TypeError:
            sample = ds.sample_patch(cid)
        img_arr = sample[0] if isinstance(sample, (tuple, list)) else sample
        return _crop_or_pad_3d_for_lfqe(img_arr, target_dhw, norm_fn=None)

    if bool(getattr(ds, "is_unlabeled", False)) and hasattr(ds, "load_full_case"):
        sample = ds.load_full_case(idx)
        img_arr = sample[0] if len(sample) == 2 else sample[2]
        return _crop_or_pad_3d_for_lfqe(img_arr, target_dhw, norm_fn=None)

    if hasattr(ds, "sample_patch"):
        try:
            sample = ds.sample_patch(
                cid, patch_size=target_dhw, rng=np.random.RandomState(0), force_fg=False
            )
        except TypeError:
            sample = ds.sample_patch(cid)
        img_arr = sample[0] if isinstance(sample, (tuple, list)) else sample
        return _crop_or_pad_3d_for_lfqe(img_arr, target_dhw, norm_fn=None)

    sample = ds.load_full_case(idx)
    img_arr = sample[0] if len(sample) == 2 else sample[2]
    return _crop_or_pad_3d_for_lfqe(img_arr, target_dhw, norm_fn=None)


def _evaluate_label_free_proxy(
    trainer: Any,
    protocol: EvaluationProtocol,
    *,
    tier: str = "control_dev",
    max_cases: int | None = None,
) -> tuple[dict[str, Any], LabelFreeQualityMetrics]:
    """
    Compute label-free quality proxy report using `LabelFreeQualityEstimator` without
    reading or using any ground-truth labels (`gt`) to steer governance.
    """
    import torch
    import torch.nn.functional as F

    estimator = LabelFreeQualityEstimator()
    ds_attr = "labeled_dataset" if tier == "train_monitor" else "control_dev_dataset"
    ds = getattr(trainer, ds_attr, None)
    if tier == "control_dev":
        u_ds = getattr(trainer, "unlabeled_dataset", None)
        if (
            bool(getattr(trainer, "control_dev_zero_label", False))
            and u_ds is not None
            and bool(getattr(u_ds, "case_ids", None))
        ):
            ds = u_ds
        elif ds is None and u_ds is not None and bool(getattr(u_ds, "case_ids", None)):
            ds = u_ds
        elif ds is None:
            ds = getattr(trainer, "labeled_dataset", None)
    pol = getattr(trainer, "policy_config", None)
    teacher_net = getattr(trainer, "teacher_network", None)
    net = getattr(trainer, "network", None)
    eval_net = (
        teacher_net
        if (pol is not None and bool(getattr(pol, "ssl_enabled", False)) and teacher_net is not None)
        else net
    )

    metrics: LabelFreeQualityMetrics | None = None
    can_direct_2d = (
        ds is not None
        and eval_net is not None
        and isinstance(eval_net, torch.nn.Module)
        and hasattr(trainer, "_to_2d_chw_tensor")
        and hasattr(trainer, "patch_size")
        and hasattr(ds, "case_ids")
        and not hasattr(eval_net, "ddim_sample_two_views")
    )
    can_direct_3d = (
        not can_direct_2d
        and ds is not None
        and eval_net is not None
        and isinstance(eval_net, torch.nn.Module)
        and hasattr(trainer, "_predict_single_volume")
        and hasattr(trainer, "patch_size")
        and len(tuple(trainer.patch_size)) == 3
        and hasattr(ds, "case_ids")
    )
    if can_direct_2d:
        cids = list(ds.case_ids)[: int(max_cases)] if max_cases is not None else list(ds.case_ids)
        if cids:
            logits_1_list: list[torch.Tensor] = []
            logits_2_list: list[torch.Tensor] = []
            was_training = bool(eval_net.training)
            amp_ctx_fn = getattr(trainer, "_amp_context", None)
            try:
                eval_net.eval()
                for idx, cid in enumerate(cids):
                    if hasattr(ds, "_img_ram_u8") and cid in ds._img_ram_u8 and hasattr(ds, "_normalize_chw_u8"):
                        img_chw = ds._normalize_chw_u8(ds._img_ram_u8[cid])
                    elif hasattr(ds, "image_paths") and cid in ds.image_paths:
                        from medagent.datasets_2d import _read_rgb_uint8, _resize_rgb_uint8

                        rgb_orig = _read_rgb_uint8(ds.image_paths[cid])
                        rgb_res = (
                            _resize_rgb_uint8(rgb_orig, tuple(ds.img_size))
                            if hasattr(ds, "img_size")
                            else rgb_orig
                        )
                        chw_u8 = np.ascontiguousarray(np.transpose(rgb_res, (2, 0, 1)))
                        img_chw = (
                            ds._normalize_chw_u8(chw_u8)
                            if hasattr(ds, "_normalize_chw_u8")
                            else (chw_u8.astype(np.float32) / 255.0)
                        )
                    else:
                        sample = ds.sample_patch(cid) if hasattr(ds, "sample_patch") else ds.load_full_case(idx)
                        img_chw = sample[0] if len(sample) == 2 else sample[2]

                    inp = trainer._to_2d_chw_tensor(img_chw, trainer.in_channels).unsqueeze(0).to(trainer.device)
                    target_hw = (int(trainer.patch_size[-2]), int(trainer.patch_size[-1]))
                    if tuple(inp.shape[-2:]) != target_hw:
                        inp = F.interpolate(inp, size=target_hw, mode="bilinear", align_corners=False)

                    ctx = amp_ctx_fn() if callable(amp_ctx_fn) else torch.no_grad()
                    with torch.no_grad(), ctx:
                        out_1 = _extract_tensor_logits_any(eval_net(inp)).float().cpu()
                        inp_flip = torch.flip(inp, dims=(-1,))
                        out_2 = torch.flip(
                            _extract_tensor_logits_any(eval_net(inp_flip)).float(), dims=(-1,)
                        ).cpu()
                    logits_1_list.append(out_1)
                    logits_2_list.append(out_2)
            finally:
                eval_net.train(was_training)

            if logits_1_list:
                b1 = torch.cat(logits_1_list, dim=0)
                b2 = torch.cat(logits_2_list, dim=0)
                metrics = estimator.score_logits_or_probs(b1, b2)
    elif can_direct_3d:
        limit = max(1, int(max_cases)) if max_cases is not None else 6
        cids = list(ds.case_ids)[:limit]
        if cids:
            target_dhw = tuple(int(v) for v in trainer.patch_size)
            in_ch = int(getattr(trainer, "in_channels", 1) or 1)
            eval_dev = getattr(trainer, "device", None)
            if eval_dev is None:
                try:
                    eval_dev = next(eval_net.parameters()).device
                except StopIteration:
                    eval_dev = torch.device("cpu")
            flip_guard = str(getattr(trainer, "anatomical_flip_guard", "off")).strip().lower()
            resolved_axes = getattr(trainer, "_resolved_flip_axes", None)
            disable_flip = (flip_guard == "disable_all") or (
                resolved_axes is not None and len(tuple(resolved_axes)) == 0
            )
            flip_ax = int(tuple(resolved_axes)[-1]) if resolved_axes else -1

            was_training = bool(eval_net.training)
            had_bbox_jitter = hasattr(eval_net, "default_bbox_jitter")
            prev_bbox_jitter = getattr(eval_net, "default_bbox_jitter", None)
            amp_ctx_fn = getattr(trainer, "_amp_context", None)
            per_case_3d: list[LabelFreeQualityMetrics] = []
            try:
                eval_net.eval()
                if had_bbox_jitter:
                    eval_net.default_bbox_jitter = 0
                for idx, cid in enumerate(cids):
                    img_patch = _load_3d_image_patch_no_gt(ds, idx, cid, target_dhw)
                    if hasattr(trainer, "_to_channel_first_tensor"):
                        inp_cf = trainer._to_channel_first_tensor(img_patch, in_ch)
                    else:
                        arr_f = np.ascontiguousarray(img_patch, dtype=np.float32)
                        inp_cf = (
                            torch.from_numpy(arr_f).unsqueeze(0)
                            if arr_f.ndim == 3
                            else torch.from_numpy(arr_f)
                        )
                    inp = inp_cf.unsqueeze(0).to(eval_dev)

                    ctx = amp_ctx_fn() if callable(amp_ctx_fn) else torch.no_grad()
                    with torch.no_grad(), ctx:
                        out_1 = _extract_tensor_logits_any(eval_net(inp)).float().cpu()
                        if disable_flip:
                            gen = torch.Generator(device="cpu")
                            gen.manual_seed(1234 + idx)
                            noise = torch.randn(inp.shape, generator=gen, dtype=torch.float32) * 0.03
                            inp_v2 = inp + noise.to(device=inp.device, dtype=inp.dtype)
                            out_2 = _extract_tensor_logits_any(eval_net(inp_v2)).float().cpu()
                        else:
                            inp_flip = torch.flip(inp, dims=(flip_ax,))
                            out_2 = torch.flip(
                                _extract_tensor_logits_any(eval_net(inp_flip)).float(),
                                dims=(flip_ax,),
                            ).cpu()
                    per_case_3d.append(
                        estimator.score_logits_or_probs(
                            out_1, out_2, spatial_dims=3, is_batched=True
                        )
                    )
            finally:
                if had_bbox_jitter:
                    eval_net.default_bbox_jitter = prev_bbox_jitter
                eval_net.train(was_training)

            metrics = _aggregate_lfqe_metrics(per_case_3d)
        else:
            metrics = _aggregate_lfqe_metrics([])

    if metrics is None:
        raw_cases = iter(trainer.get_eval_cases(tier))
        cases = (
            list(itertools.islice(raw_cases, int(max_cases)))
            if max_cases is not None
            else list(raw_cases)
        )
        num_classes = max(2, 1 + len(protocol.class_names))
        per_case_metrics: list[LabelFreeQualityMetrics] = []
        for c in cases:
            # Strictly NEVER read c.get("gt")
            primary = c.get("logits") if c.get("logits") is not None else c.get("probs")
            aux = c.get("aux_logits") if c.get("aux_logits") is not None else c.get("aux_probs")
            if primary is not None:
                per_case_metrics.append(estimator.score_logits_or_probs(primary, aux))
                continue
            pred_arr = np.asarray(c["pred"])
            spatial_dims = int(pred_arr.ndim)
            onehot = np.zeros((num_classes, *pred_arr.shape), dtype=np.float64)
            for cid in range(num_classes):
                onehot[cid] = (pred_arr == cid).astype(np.float64)
            per_case_metrics.append(
                estimator.score_logits_or_probs(onehot, spatial_dims=spatial_dims, is_batched=False)
            )
        metrics = _aggregate_lfqe_metrics(per_case_metrics)

    q_score = float(metrics.quality_score)
    cls_names = list(protocol.class_names.values())
    per_class = {
        cname: {
            "dice": q_score,
            "hd95_mm": 0.0,
            "nsd_mm": float(metrics.topology_compactness),
            "precision": float(metrics.confidence_margin),
            "recall": float(metrics.neg_entropy_score),
            "n_scored": int(metrics.n_cases),
        }
        for cname in cls_names
    }
    spatial_breakdown = {
        cname: {
            "boundary_fp_ratio": round(1.0 - float(metrics.topology_compactness), 6),
            "boundary_fn_ratio": round(float(metrics.mean_entropy), 6),
        }
        for cname in cls_names
    }
    report: dict[str, Any] = {
        "protocol_id": protocol.protocol_id,
        "tier": tier,
        "macro_dice": q_score,
        "per_class": per_class,
        "spatial_breakdown": spatial_breakdown,
        "per_patient": {},
        "status_counts": {"label_free_proxy": int(metrics.n_cases)},
        "n_cases": int(metrics.n_cases),
        "n_patients": int(metrics.n_cases),
        "label_free_proxy": True,
        "lfqe_metrics": metrics.to_dict(),
    }
    return report, metrics


def _build_counterfactual_candidates(
    *,
    obs: ObservationPacket,
    primary_proposal: ActionProposal,
    pre_action_policy: dict[str, Any],
    protocol: EvaluationProtocol,
    controller: StageAndBudgetController,
    num_candidates: int,
    is_ssl: bool,
    allow_adaptive_freeze: bool,
) -> list[ActionProposal]:
    """Build `[keep_current_ctrl, primary_proposal, ...]` counterfactual branch proposals."""
    ctrl_prop = ActionProposal(
        run_id=obs.run_id,
        episode_id=obs.episode_id,
        expected_state_version=int(obs.state_version),
        parent_checkpoint_id=obs.current_checkpoint_id,
        evaluation_protocol_id=protocol.protocol_id,
        action_id=f"cf-ctrl-ep{obs.episode_id}-{uuid.uuid4().hex[:6]}",
        action_type="keep_current",
        diagnosis=DiagnosisBlock(
            facts=[
                f"Counterfactual control baseline at ep={obs.episode_id}, macro_dice={obs.macro_dice:.4f}"
            ],
            hypothesis="Maintain pre-intervention policy as counterfactual control branch.",
        ),
    )

    valid_classes = list(protocol.class_names.values()) if protocol.class_names else None
    current_dev_dice = float(obs.macro_dice)

    if primary_proposal.action_type == "keep_current":
        if not is_ssl:
            return []
        u_base = float(pre_action_policy.get("unlabeled_consistency_weight", 0.5) or 0.5)
        alt_u = round(min(1.0, max(0.45, u_base + 0.15)), 4)
        alt_bcp = round(max(0.5, float(pre_action_policy.get("bcp_prob", 0.5) or 0.5)), 4)
        alt_scope = (
            primary_proposal.trainable_scope
            if (allow_adaptive_freeze or obs.stage == "targeted_refinement")
            else "all"
        )
        alt_ssl = primary_proposal.model_copy(
            update={
                "action_id": f"cf-ssl-alt-{uuid.uuid4().hex[:6]}",
                "action_type": "update_policy",
                "focus_ratio": 0.25,
                "lr_scale": 0.85,
                "unlabeled_consistency_weight": alt_u,
                "bcp_prob": alt_bcp,
                "trainable_scope": alt_scope,
                "retain_kl_weight": (
                    0.0 if obs.stage != "targeted_refinement" else float(primary_proposal.retain_kl_weight)
                ),
            }
        )
        alt_ssl = controller.apply_trust_region(
            alt_ssl,
            pre_action_policy,
            exposure_stats=obs.exposure_stats,
            current_dev_dice=current_dev_dice,
            valid_class_names=valid_classes,
        )
        alt_ssl = controller.apply_teacher_readiness_gate(
            alt_ssl, float(obs.macro_dice), obs.ssl_telemetry
        )
        return [ctrl_prop, alt_ssl]

    non_ctrls: list[ActionProposal] = [primary_proposal]
    max_nc = max(1, min(4, int(num_candidates)))

    if max_nc >= 2:
        cons_lr = round(max(0.25, min(1.5, 0.5 * (1.0 + float(primary_proposal.lr_scale)))), 4)
        if abs(cons_lr - float(primary_proposal.lr_scale)) < 1e-4:
            cons_lr = round(max(0.25, float(primary_proposal.lr_scale) * 0.85), 4)
        cons_focus = round(min(float(primary_proposal.focus_ratio), 0.25), 4)
        cons_u = round(
            max(0.45 if is_ssl else 0.0, min(float(primary_proposal.unlabeled_consistency_weight), 0.65)),
            4,
        )
        cons_b = round(min(float(primary_proposal.boundary_emphasis_weight), 0.15), 4)
        cons_aug = (
            "light_spatial"
            if primary_proposal.augmentation_profile == "strong_spatial"
            else primary_proposal.augmentation_profile
        )
        cons_prop = primary_proposal.model_copy(
            update={
                "action_id": f"cf-cons-{uuid.uuid4().hex[:6]}",
                "action_type": (
                    "update_policy"
                    if obs.stage == "adaptive_training"
                    else primary_proposal.action_type
                ),
                "focus_ratio": cons_focus,
                "lr_scale": cons_lr,
                "unlabeled_consistency_weight": cons_u,
                "boundary_emphasis_weight": cons_b,
                "augmentation_profile": cons_aug,
            }
        )
        cons_prop = controller.apply_trust_region(
            cons_prop,
            pre_action_policy,
            exposure_stats=obs.exposure_stats,
            current_dev_dice=current_dev_dice,
            valid_class_names=valid_classes,
        )
        cons_prop = controller.apply_teacher_readiness_gate(
            cons_prop, float(obs.macro_dice), obs.ssl_telemetry
        )
        non_ctrls.append(cons_prop)

    if max_nc >= 3:
        exp_u = (
            round(min(1.2, max(0.5, float(primary_proposal.unlabeled_consistency_weight) + 0.15)), 4)
            if is_ssl
            else float(primary_proposal.unlabeled_consistency_weight)
        )
        exp_prop = primary_proposal.model_copy(
            update={
                "action_id": f"cf-exp-{uuid.uuid4().hex[:6]}",
                "action_type": (
                    "update_policy"
                    if obs.stage == "adaptive_training"
                    else primary_proposal.action_type
                ),
                "augmentation_profile": "strong_spatial",
                "bcp_prob": round(max(0.5, float(primary_proposal.bcp_prob)), 4) if is_ssl else 0.0,
                "unlabeled_consistency_weight": exp_u,
                "focus_ratio": (
                    float(primary_proposal.focus_ratio)
                    if is_ssl
                    else round(min(0.6, float(primary_proposal.focus_ratio) + 0.15), 4)
                ),
            }
        )
        exp_prop = controller.apply_trust_region(
            exp_prop,
            pre_action_policy,
            exposure_stats=obs.exposure_stats,
            current_dev_dice=current_dev_dice,
            valid_class_names=valid_classes,
        )
        exp_prop = controller.apply_teacher_readiness_gate(
            exp_prop, float(obs.macro_dice), obs.ssl_telemetry
        )
        non_ctrls.append(exp_prop)

    if max_nc >= 4:
        prot_scope = (
            "decoder_and_heads"
            if (allow_adaptive_freeze or obs.stage == "targeted_refinement")
            else "all"
        )
        prot_prop = primary_proposal.model_copy(
            update={
                "action_id": f"cf-prot-{uuid.uuid4().hex[:6]}",
                "action_type": (
                    "update_policy"
                    if obs.stage == "adaptive_training"
                    else primary_proposal.action_type
                ),
                "lr_scale": round(min(float(primary_proposal.lr_scale), 0.7), 4),
                "trainable_scope": prot_scope,
            }
        )
        prot_prop = controller.apply_trust_region(
            prot_prop,
            pre_action_policy,
            exposure_stats=obs.exposure_stats,
            current_dev_dice=current_dev_dice,
            valid_class_names=valid_classes,
        )
        prot_prop = controller.apply_teacher_readiness_gate(
            prot_prop, float(obs.macro_dice), obs.ssl_telemetry
        )
        non_ctrls.append(prot_prop)

    return [ctrl_prop, *non_ctrls[:max_nc]]


def _query_and_apply_planner(
    arm: str,
    protocol: EvaluationProtocol,
    budget: StageAndBudgetPolicy,
    history: HistoryStore,
    state: RunRuntimeState,
    toolbox: MedAgentToolbox,
    trainer: Any,
    planner: Any,
    class_trends: dict[str, float],
    exposure_stats: dict[str, Any],
    segment_logs: list[dict[str, Any]],
    causal_context_sink: list[dict[str, Any]] | None = None,
    cf_context_sink: list[dict[str, Any]] | None = None,
) -> float:
    """Build observation packet (honoring no_history masking), guard step alignment, and apply action."""
    train_dev_gap = (
        _compute_train_dev_gap_from_state(state)
        if budget.enable_train_monitor_gap
        else None
    )
    ssl_tel = dict(state.last_ssl_telemetry)
    if (
        segment_logs
        and segment_logs[-1].get("controller_decision") != "rollback_triggered"
        and segment_logs[-1].get("ssl_telemetry")
    ):
        ssl_tel = dict(segment_logs[-1]["ssl_telemetry"])

    is_pure_sup = _is_pure_supervised_mode(arm, trainer)
    resolved_exposure = dict(exposure_stats or {})
    if _is_ssl_active_arm(arm) and (not is_pure_sup) and state.stage != "baseline":
        resolved_exposure.setdefault("is_ssl", True)
    elif is_pure_sup:
        resolved_exposure["is_ssl"] = False
        resolved_exposure["ssl_enabled"] = False
    if budget.continual_mode:
        resolved_exposure["continual_mode"] = True
        if budget.continual_old_num_classes is not None:
            resolved_exposure["continual_old_num_classes"] = int(budget.continual_old_num_classes)
        if history.ref_checkpoint is not None:
            resolved_exposure["step0_old_per_class_dice"] = dict(history.ref_checkpoint.per_class_dice)

    if budget.enable_shifted_dev_audit:
        if "shifted_dev_dice" not in resolved_exposure:
            cached_dev = state.last_eval_by_tier.get("control_dev") or {}
            shifted_audit = dict(cached_dev.get("shifted_dev_audit") or {})
            if not shifted_audit:
                clean_val = cached_dev.get("macro_dice")
                shifted_audit = _maybe_compute_shifted_dev_audit(
                    trainer,
                    protocol,
                    budget,
                    clean_dev_dice=(float(clean_val) if clean_val is not None else None),
                )
            for k in (
                "clean_dev_dice",
                "shifted_dev_dice",
                "shifted_dev_fn_empty_rate",
                "clean_to_shifted_drop",
                "shifted_dev_entropy_rise",
            ):
                if k in shifted_audit:
                    resolved_exposure[k] = float(shifted_audit[k])
        s_fn = resolved_exposure.get("shifted_dev_fn_empty_rate")
        s_drop = resolved_exposure.get("clean_to_shifted_drop")
        s_ent = resolved_exposure.get("shifted_dev_entropy_rise")
        if (
            (s_fn is not None and float(s_fn) > 0.03)
            or (s_drop is not None and float(s_drop) > 0.04)
            or (s_ent is not None and float(s_ent) > 0.08)
        ):
            resolved_exposure.setdefault(
                "shifted_dev_guard_instruction",
                "SHIFTED_DEV_DEGRADATION: keep augmentation_profile at least light_spatial/strong_spatial (never default), cap focus_ratio <= 0.25, and cap boundary_emphasis_weight <= 0.20.",
            )

    obs = toolbox.build_observation_packet(
        class_trends=class_trends,
        train_audit_vs_dev_gap=train_dev_gap,
        exposure_stats=resolved_exposure,
        ssl_telemetry=ssl_tel,
    )
    if budget.disable_causal_memory and obs.causal_memory_hits:
        obs = obs.model_copy(update={"causal_memory_hits": []})
    if arm in ("D_no_history", "D_ssl_no_history") and state.stage == "targeted_refinement":
        obs = obs.model_copy(update={"history_summary": []})
    pre_action_policy = dict(state.active_policy)
    pre_plateau_streak = int(history.global_no_progress_checks)
    pre_post_rollback = bool(
        segment_logs and segment_logs[-1].get("controller_decision") == "rollback_triggered"
    )
    allow_adaptive_freeze = bool(budget.allow_adaptive_encoder_freeze) or _trainer_freeze_encoder(trainer)
    if budget.disable_debate:
        _enforce_disable_debate(planner)
    if (
        getattr(budget, "extra_method_cards_dir", None)
        or getattr(budget, "max_evolved_cards", None) is not None
    ):
        _apply_extra_method_cards_dir(
            planner,
            getattr(budget, "extra_method_cards_dir", None),
            max_evolved_cards=getattr(budget, "max_evolved_cards", None),
        )
    t_api0 = time.perf_counter()
    try:
        proposal: ActionProposal = planner.propose(obs, protocol.protocol_id)
        api_sec = time.perf_counter() - t_api0
        if is_pure_sup and (
            proposal.unlabeled_consistency_weight != 0.0 or proposal.bcp_prob != 0.0
        ):
            proposal = proposal.model_copy(
                update={"unlabeled_consistency_weight": 0.0, "bcp_prob": 0.0}
            )
        allow_early_stop = (
            budget.convergence_early_stop
            and state.stage == "targeted_refinement"
            and (
                budget.target_reference_dice is None
                or float(obs.macro_dice) >= float(budget.target_reference_dice)
            )
        )
        if (
            history.total_steps_spent < budget.max_optimizer_steps
            and proposal.action_type == "stop_training"
            and not allow_early_stop
        ):
            proposal = proposal.model_copy(update={"action_type": "keep_current"})
        main_cap = budget.max_optimizer_steps - budget.refinement_reserved_steps
        if (
            state.stage == "adaptive_training"
            and (history.total_steps_spent < main_cap or budget.plateau_gated_refinement)
            and proposal.action_type == "enter_refinement"
        ):
            coerced_type = "update_policy" if _has_non_default_policy_params(proposal) else "keep_current"
            upd: dict[str, Any] = {
                "action_type": coerced_type,
            }
            if not budget.continual_mode:
                upd["retain_kl_weight"] = 0.0
            if not (allow_adaptive_freeze or budget.continual_mode):
                upd["trainable_scope"] = "all"
            proposal = proposal.model_copy(update=upd)
        if (
            state.stage == "adaptive_training"
            and (not budget.continual_mode)
            and (budget.plateau_gated_refinement or allow_adaptive_freeze)
        ):
            upd_pg: dict[str, Any] = {}
            if proposal.retain_kl_weight != 0.0:
                upd_pg["retain_kl_weight"] = 0.0
            if (not allow_adaptive_freeze) and budget.plateau_gated_refinement and proposal.trainable_scope != "all":
                upd_pg["trainable_scope"] = "all"
            if upd_pg:
                proposal = proposal.model_copy(update=upd_pg)
        if (
            (not is_pure_sup)
            and proposal.action_type == "keep_current"
            and budget.teacher_readiness_gate
            and state.active_policy
        ):
            gated_keep = toolbox.controller.apply_teacher_readiness_gate(
                proposal, float(obs.macro_dice), obs.ssl_telemetry
            )
            if gated_keep is not proposal:
                state.active_policy["unlabeled_consistency_weight"] = min(
                    float(state.active_policy.get("unlabeled_consistency_weight", 0.0)), 0.05
                )
                state.active_policy["bcp_prob"] = 0.0
        latest_dev = state.last_eval_by_tier.get("control_dev") or {}
        latest_dev_dice = (
            float(latest_dev["macro_dice"])
            if latest_dev.get("macro_dice") is not None
            else float(obs.macro_dice)
        )
        valid_classes = list(protocol.class_names.values()) if protocol.class_names else None
        proposal = toolbox.controller.apply_trust_region(
            proposal,
            pre_action_policy,
            exposure_stats=obs.exposure_stats,
            current_dev_dice=latest_dev_dice,
            valid_class_names=valid_classes,
        )
        if not is_pure_sup:
            proposal = toolbox.controller.apply_teacher_readiness_gate(
                proposal, float(obs.macro_dice), obs.ssl_telemetry
            )

        # v6 Overfit Encoder-Freeze Guardrail (honors allow_adaptive_encoder_freeze / freeze_encoder)
        overfit_guardrail_info: dict[str, Any] | None = None
        if (
            (allow_adaptive_freeze or state.stage == "targeted_refinement" or budget.overfit_gap_freeze_threshold is not None)
            and budget.overfit_gap_freeze_threshold is not None
            and obs.train_audit_vs_dev_gap
        ):
            gap_vals = [float(v) for v in obs.train_audit_vs_dev_gap.values()]
            if gap_vals:
                mean_gap = float(sum(gap_vals) / len(gap_vals))
                thr = float(budget.overfit_gap_freeze_threshold)
                if mean_gap >= thr and proposal.trainable_scope == "all":
                    reason_str = (
                        f"Encoder-freeze guardrail activated: mean train_audit_vs_dev_gap={mean_gap:.4f} "
                        f">= threshold={thr:.4f}; enforced trainable_scope='decoder_and_heads'."
                    )
                    new_facts = list(proposal.diagnosis.facts)
                    if len(new_facts) < 4:
                        new_facts.append(
                            f"Overfit guardrail: mean_gap={mean_gap:.4f} >= {thr:.4f} -> decoder_and_heads"
                        )
                    new_hyp = (proposal.diagnosis.hypothesis or "").rstrip()
                    if "decoder_and_heads" not in new_hyp:
                        new_hyp = f"{new_hyp} [{reason_str}]".strip()
                    new_diag = proposal.diagnosis.model_copy(
                        update={"facts": new_facts, "hypothesis": new_hyp}
                    )
                    new_action_type = (
                        "update_policy"
                        if proposal.action_type == "keep_current"
                        else proposal.action_type
                    )
                    proposal = proposal.model_copy(
                        update={
                            "action_type": new_action_type,
                            "trainable_scope": "decoder_and_heads",
                            "diagnosis": new_diag,
                        }
                    )
                    overfit_guardrail_info = {
                        "activated": True,
                        "mean_train_dev_gap": round(mean_gap, 6),
                        "threshold": round(thr, 6),
                        "enforced_scope": "decoder_and_heads",
                        "reason": reason_str,
                    }
                    if segment_logs:
                        segment_logs[-1]["encoder_freeze_guardrail"] = overfit_guardrail_info

        applied = _apply_toolbox_action(
            toolbox,
            proposal,
            allow_adaptive_freeze=(
                allow_adaptive_freeze
                or bool(budget.continual_mode)
                or (overfit_guardrail_info is not None)
            ),
        )
        if applied.get("stage") == "finalized":
            state.stage = "finalized"
        else:
            if causal_context_sink is not None:
                causal_context_sink.append(
                    {
                        "episode_id": int(obs.episode_id),
                        "obs": obs,
                        "prev_policy": pre_action_policy,
                        "proposal": proposal.model_dump(),
                        "plateau_streak": pre_plateau_streak,
                        "post_rollback": pre_post_rollback,
                    }
                )
            if cf_context_sink is not None:
                cf_context_sink.append(
                    {
                        "episode_id": int(obs.episode_id),
                        "obs": obs,
                        "prev_policy": pre_action_policy,
                        "proposal": proposal,
                        "state_version": int(obs.state_version),
                        "stage": str(state.stage),
                        "overfit_guardrail": overfit_guardrail_info,
                    }
                )
            is_ssl = _is_ssl_active_arm(arm) and not is_pure_sup
            if state.active_policy:
                if is_ssl:
                    state.active_policy["ssl_enabled"] = True
                elif is_pure_sup:
                    state.active_policy["ssl_enabled"] = False
                    state.active_policy["unlabeled_consistency_weight"] = 0.0
                    state.active_policy["bcp_prob"] = 0.0
            policy_ver = int(applied.get("policy_version", state.state_version))
            runtime_cfg = PolicyRuntimeConfig.from_action_dict(
                state.active_policy,
                policy_ver,
                ssl_enabled=(False if is_pure_sup else (True if is_ssl else None)),
                stage=state.stage,
                budget=budget,
            )
            trainer.apply_policy(runtime_cfg)
            _sync_ref_anchor(trainer, history, runtime_cfg, budget=budget)
        return api_sec
    except Exception as exc:
        api_sec = time.perf_counter() - t_api0
        if segment_logs:
            segment_logs[-1]["planner_fallback_error"] = str(exc)
        return api_sec


def _compute_trends_from_logs(
    segment_logs: list[dict[str, Any]],
) -> tuple[dict[str, float], dict[str, Any]]:
    if not segment_logs:
        return {}, {}
    last = segment_logs[-1]
    curr_dice = dict(last.get("per_class_dice", {}))
    prev_dice = (
        dict(segment_logs[-2].get("per_class_dice", {}))
        if len(segment_logs) >= 2
        else curr_dice
    )
    trends = {c: float(curr_dice[c]) - float(prev_dice.get(c, curr_dice[c])) for c in curr_dice}
    exp = dict(last.get("exposure", {}))
    exposure_stats: dict[str, Any] = {
        "unique_patients_covered": exp.get("unique_patients_covered", 0),
        "total_steps_in_segment": last.get("steps_executed", 0),
    }
    if "backbone" in exp:
        exposure_stats["backbone"] = exp["backbone"]
    shifted_audit = last.get("shifted_dev_audit")
    if isinstance(shifted_audit, dict) and shifted_audit:
        for k in (
            "clean_dev_dice",
            "shifted_dev_dice",
            "shifted_dev_fn_empty_rate",
            "clean_to_shifted_drop",
            "shifted_dev_entropy_rise",
        ):
            if k in shifted_audit:
                exposure_stats[k] = float(shifted_audit[k])
    return trends, exposure_stats


def run_medagent_experiment(
    run_id: str,
    arm: ArmName,
    protocol: EvaluationProtocol,
    budget: StageAndBudgetPolicy,
    manifest: ProvenanceManifest,
    work_dir: str | Path,
    trainer: Any,
    planner: Any | None = None,
    gpu_model: str = "CPU",
    max_segments_per_call: int | None = None,
    scratch_ckpt_dir: str | Path | None = None,
    parent_run_dir: str | Path | None = None,
    stop_at_step: int | None = None,
    parent_checkpoint_path: str | Path | None = None,
    parent_step: int | None = None,
    on_segment_complete: Callable[[str, Path], None] | None = None,
    reanchor_dev_on_branch: bool = False,
    causal_memory: Any | None = None,
    enable_organ_graph: bool = False,
    initial_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Execute segmented training with crash-safe Drive persistence, shared-trunk branching,
    and strict arm/budget control.
    Supports resuming cleanly from history_store.json + run_state.json + rolling checkpoints,
    or branching from an explicit parent trunk/checkpoint without re-running shared steps.
    """
    run_dir = Path(work_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir = Path(scratch_ckpt_dir) if scratch_ckpt_dir else run_dir / "scratch_ckpts"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    if planner is None:
        planner = _resolve_ablation_role_planner(arm, run_dir=run_dir, trainer=trainer)
    if budget.disable_debate and planner is not None:
        _enforce_disable_debate(planner)
    if (
        getattr(budget, "extra_method_cards_dir", None)
        or getattr(budget, "max_evolved_cards", None) is not None
    ) and planner is not None:
        _apply_extra_method_cards_dir(
            planner,
            getattr(budget, "extra_method_cards_dir", None),
            max_evolved_cards=getattr(budget, "max_evolved_cards", None),
        )
    effective_causal_memory = None if budget.disable_causal_memory else causal_memory

    ckpt_mgr = RollingCheckpointManager(run_dir / "checkpoints")
    history_file = run_dir / "history_store.json"
    state_file = run_dir / "run_state.json"

    segment_logs: list[dict[str, Any]] = []
    pending_planner_decision = False
    pending_cf_context: dict[str, Any] | None = None
    run_train_sec = 0.0
    run_eval_sec = 0.0
    run_api_sec = 0.0
    run_total_sec = 0.0
    run_cf_extra_steps = 0
    run_cf_extra_wall_sec = 0.0

    if history_file.exists() and state_file.exists():
        history = HistoryStore.from_dict(json.loads(history_file.read_text(encoding="utf-8")))
        saved_state = json.loads(state_file.read_text(encoding="utf-8"))
        t_saved = saved_state.get("timing_stats") or {}
        run_train_sec = float(t_saved.get("train_wall_sec", 0.0))
        run_eval_sec = float(t_saved.get("eval_wall_sec", 0.0))
        run_api_sec = float(t_saved.get("agent_api_wall_sec", 0.0))
        run_total_sec = float(t_saved.get("total_wall_sec", 0.0))
        run_cf_extra_steps = int(t_saved.get("cf_extra_steps", 0))
        run_cf_extra_wall_sec = float(t_saved.get("cf_extra_wall_sec", 0.0))
        state = RunRuntimeState(
            run_id=run_id,
            stage=saved_state["stage"],
            episode_id=int(saved_state["episode_id"]),
            state_version=int(saved_state["state_version"]),
            gpu_model=gpu_model,
            current_checkpoint_id=saved_state["current_checkpoint_id"],
            active_policy=dict(saved_state.get("active_policy", {})),
            checkpoints=dict(saved_state.get("checkpoints", {})),
            last_eval_by_tier=dict(saved_state.get("last_eval_by_tier", {})),
            last_ssl_telemetry=dict(saved_state.get("last_ssl_telemetry", {})),
        )
        segment_logs = list(saved_state.get("segment_logs", []))
        pending_planner_decision = bool(saved_state.get("pending_planner_decision", False))
        pending_cf_context = _deserialize_cf_context(saved_state.get("pending_cf_context"))
        _rebase_checkpoint_paths(history, state, ckpt_mgr.checkpoint_dir)
        resume_ckpt = _resolve_role_checkpoint(ckpt_mgr.checkpoint_dir, "prev")
        if resume_ckpt is None:
            resume_ckpt = next(iter(ckpt_mgr.list_retained_files()), None)
        if resume_ckpt is not None and Path(resume_ckpt).exists():
            _restore_trainer_checkpoint(
                trainer, Path(resume_ckpt), optimizer_steps_executed=history.total_steps_spent
            )
            existing_snap = dict(state.checkpoints.get(state.current_checkpoint_id, {}))
            existing_snap.update(
                {
                    "checkpoint_id": state.current_checkpoint_id,
                    "active_policy": dict(state.active_policy),
                    "total_steps_spent": history.total_steps_spent,
                    "training_state": {"ckpt_path": str(resume_ckpt)},
                }
            )
            if "control_dev_report" not in existing_snap and "control_dev" in state.last_eval_by_tier:
                existing_snap["control_dev_report"] = dict(state.last_eval_by_tier["control_dev"])
            if "train_monitor_report" not in existing_snap and "train_monitor" in state.last_eval_by_tier:
                existing_snap["train_monitor_report"] = dict(state.last_eval_by_tier["train_monitor"])
            if "ssl_telemetry" not in existing_snap:
                existing_snap["ssl_telemetry"] = dict(state.last_ssl_telemetry)
            state.checkpoints[state.current_checkpoint_id] = existing_snap
        if state.stage == "targeted_refinement" and not _planner_active_for_arm(
            arm, state.stage, planner
        ):
            _handle_inactive_refinement_policy(
                arm, state, history, trainer, protocol=protocol, budget=budget
            )
            pending_planner_decision = False
        else:
            _apply_runtime_policy(trainer, history, state, arm, protocol=protocol, budget=budget)
    elif parent_run_dir is not None:
        parent_dir = Path(parent_run_dir)
        _copy_parent_artifacts(parent_dir, run_dir, ckpt_mgr)
        history = HistoryStore.from_dict(
            json.loads((parent_dir / "history_store.json").read_text(encoding="utf-8"))
        )
        saved_state = json.loads((parent_dir / "run_state.json").read_text(encoding="utf-8"))
        t_saved = saved_state.get("timing_stats") or {}
        run_train_sec = float(t_saved.get("train_wall_sec", 0.0))
        run_eval_sec = float(t_saved.get("eval_wall_sec", 0.0))
        run_api_sec = float(t_saved.get("agent_api_wall_sec", 0.0))
        run_total_sec = float(t_saved.get("total_wall_sec", 0.0))
        run_cf_extra_steps = int(t_saved.get("cf_extra_steps", 0))
        run_cf_extra_wall_sec = float(t_saved.get("cf_extra_wall_sec", 0.0))
        parent_manifest_path = parent_dir / "provenance_manifest.json"
        if parent_manifest_path.is_file() and not manifest.gpu_models_by_episode:
            parent_manifest = json.loads(parent_manifest_path.read_text(encoding="utf-8"))
            manifest.gpu_models_by_episode = list(parent_manifest.get("gpu_models_by_episode", []))
        state = RunRuntimeState(
            run_id=run_id,
            stage=saved_state["stage"],
            episode_id=int(saved_state["episode_id"]),
            state_version=int(saved_state["state_version"]),
            gpu_model=gpu_model,
            current_checkpoint_id=saved_state["current_checkpoint_id"],
            active_policy=dict(saved_state.get("active_policy", {})),
            checkpoints=dict(saved_state.get("checkpoints", {})),
            last_eval_by_tier=dict(saved_state.get("last_eval_by_tier", {})),
            last_ssl_telemetry=dict(saved_state.get("last_ssl_telemetry", {})),
        )
        segment_logs = list(saved_state.get("segment_logs", []))
        pending_planner_decision = bool(saved_state.get("pending_planner_decision", False))
        pending_cf_context = _deserialize_cf_context(saved_state.get("pending_cf_context"))
        _rebase_checkpoint_paths(history, state, ckpt_mgr.checkpoint_dir)
        restore_path: Path | None = (
            Path(parent_checkpoint_path)
            if parent_checkpoint_path is not None
            else _resolve_role_checkpoint(ckpt_mgr.checkpoint_dir, "prev")
        )
        if restore_path is None or not restore_path.exists():
            restore_path = next(iter(ckpt_mgr.list_retained_files()), None)
        effective_step = int(parent_step) if parent_step is not None else history.total_steps_spent
        history.total_steps_spent = effective_step
        if restore_path is not None and restore_path.exists():
            _restore_trainer_checkpoint(
                trainer, restore_path, optimizer_steps_executed=effective_step
            )
            existing_snap = dict(state.checkpoints.get(state.current_checkpoint_id, {}))
            existing_snap.update(
                {
                    "checkpoint_id": state.current_checkpoint_id,
                    "active_policy": dict(state.active_policy),
                    "total_steps_spent": effective_step,
                    "training_state": {"ckpt_path": str(ckpt_mgr.checkpoint_dir / restore_path.name)},
                }
            )
            if "control_dev_report" not in existing_snap and "control_dev" in state.last_eval_by_tier:
                existing_snap["control_dev_report"] = dict(state.last_eval_by_tier["control_dev"])
            if "train_monitor_report" not in existing_snap and "train_monitor" in state.last_eval_by_tier:
                existing_snap["train_monitor_report"] = dict(state.last_eval_by_tier["train_monitor"])
            if "ssl_telemetry" not in existing_snap:
                existing_snap["ssl_telemetry"] = dict(state.last_ssl_telemetry)
            state.checkpoints[state.current_checkpoint_id] = existing_snap
        if state.stage == "targeted_refinement" and not _planner_active_for_arm(
            arm, state.stage, planner
        ):
            _handle_inactive_refinement_policy(
                arm, state, history, trainer, protocol=protocol, budget=budget
            )
            pending_planner_decision = False
        else:
            if _is_fixed_ssl_arm(arm) and state.stage != "baseline":
                pending_planner_decision = False
            _apply_runtime_policy(trainer, history, state, arm, protocol=protocol, budget=budget)
    elif parent_checkpoint_path is not None:
        src_ckpt = Path(parent_checkpoint_path)
        effective_step = int(parent_step or 0)
        _restore_trainer_checkpoint(trainer, src_ckpt, optimizer_steps_executed=effective_step)
        history = HistoryStore()
        history.total_steps_spent = effective_step
        main_cap = budget.max_optimizer_steps - budget.refinement_reserved_steps
        if effective_step >= main_cap and budget.refinement_reserved_steps > 0:
            init_stage = "targeted_refinement"
        elif effective_step >= budget.warmup_steps:
            init_stage = "adaptive_training"
        else:
            init_stage = "baseline"
        init_ckpt_id = f"ckpt_branch_s{effective_step}"
        state = RunRuntimeState(
            run_id=run_id,
            stage=init_stage,
            episode_id=0,
            state_version=0,
            gpu_model=gpu_model,
            current_checkpoint_id=init_ckpt_id,
        )
        for role in RollingCheckpointManager.ROLES:
            ckpt_mgr.save_role(role, src_ckpt)
        prev_role_path = ckpt_mgr.role_paths["prev"]
        state.checkpoints[init_ckpt_id] = {
            "checkpoint_id": init_ckpt_id,
            "active_policy": {},
            "total_steps_spent": effective_step,
            "training_state": {
                "ckpt_path": str(prev_role_path),
                "total_steps_spent": effective_step,
            },
        }
        _apply_runtime_policy(trainer, history, state, arm, protocol=protocol, budget=budget)
    else:
        history = HistoryStore()
        init_stage = "adaptive_training" if (budget.continual_mode and budget.warmup_steps <= 0) else "baseline"
        init_ckpt_id = "ckpt_continual_step0" if budget.continual_mode else "ckpt_init"
        state = RunRuntimeState(
            run_id=run_id,
            stage=init_stage,
            episode_id=0,
            state_version=(1 if initial_policy else 0),
            gpu_model=gpu_model,
            current_checkpoint_id=init_ckpt_id,
            active_policy=(dict(initial_policy) if initial_policy else {}),
        )
        if initial_policy:
            history.active_action = dict(initial_policy)

    def _restore_cb(training_state: dict[str, Any]) -> None:
        ckpt_path = training_state.get("ckpt_path")
        ckpt_steps = training_state.get("total_steps_spent")
        if ckpt_path and Path(ckpt_path).exists():
            _restore_trainer_checkpoint(
                trainer,
                Path(ckpt_path),
                optimizer_steps_executed=int(ckpt_steps) if ckpt_steps is not None else None,
            )
        _apply_runtime_policy(trainer, history, state, arm, protocol=protocol, budget=budget)

    toolbox = MedAgentToolbox(
        protocol,
        budget,
        state,
        history,
        restore_callback=_restore_cb,
        causal_memory=(
            effective_causal_memory
            if hasattr(effective_causal_memory, "retrieve_hits")
            else None
        ),
        enable_organ_graph=enable_organ_graph,
    )
    controller = StageAndBudgetController(budget)

    # Re-anchor control_dev on child branch when dev cohort size changes (e.g. Tiny-Dev-4) or LFQE proxy active
    if (
        parent_run_dir is not None
        and not history_file.exists()
        and (reanchor_dev_on_branch or budget.use_label_free_dev_proxy)
    ):
        t_ev0 = time.perf_counter()
        if budget.use_label_free_dev_proxy:
            dev_report, _ = _evaluate_label_free_proxy(trainer, protocol, tier="control_dev")
            state.last_eval_by_tier["control_dev"] = dev_report
        else:
            dev_cases = trainer.get_eval_cases("control_dev")
            dev_report = toolbox.evaluate_checkpoint("control_dev", dev_cases)
        per_cls = {c: float(v["dice"]) for c, v in dev_report["per_class"].items()}
        macro_d = float(dev_report["macro_dice"])
        if budget.enable_train_monitor_gap and planner is not None:
            if budget.use_label_free_dev_proxy:
                tm_report, _ = _evaluate_label_free_proxy(trainer, protocol, tier="train_monitor")
                state.last_eval_by_tier["train_monitor"] = tm_report
            else:
                train_cases = trainer.get_eval_cases("train_monitor")
                toolbox.evaluate_checkpoint("train_monitor", train_cases, include_surface_metrics=False)
        elif budget.use_label_free_dev_proxy:
            state.last_eval_by_tier.pop("train_monitor", None)
        ev_elapsed = time.perf_counter() - t_ev0
        run_eval_sec += ev_elapsed
        run_total_sec += ev_elapsed
        from medagent.controller import CheckpointRecord

        ref_role_p = _resolve_role_checkpoint(ckpt_mgr.checkpoint_dir, "ref") or ckpt_mgr.role_paths["ref"]
        best_role_p = _resolve_role_checkpoint(ckpt_mgr.checkpoint_dir, "best") or ckpt_mgr.role_paths["best"]
        prev_role_p = _resolve_role_checkpoint(ckpt_mgr.checkpoint_dir, "prev") or ckpt_mgr.role_paths["prev"]

        history.dev_macro_history = [macro_d]
        history.ref_checkpoint = CheckpointRecord(
            checkpoint_id=state.current_checkpoint_id,
            step=history.total_steps_spent,
            macro_dice=macro_d,
            per_class_dice=dict(per_cls),
            role="ref",
            path=str(ref_role_p),
        )
        history.best_checkpoint = CheckpointRecord(
            checkpoint_id=state.current_checkpoint_id,
            step=history.total_steps_spent,
            macro_dice=macro_d,
            per_class_dice=dict(per_cls),
            role="best",
            path=str(best_role_p),
        )
        history.prev_checkpoint = CheckpointRecord(
            checkpoint_id=state.current_checkpoint_id,
            step=history.total_steps_spent,
            macro_dice=macro_d,
            per_class_dice=dict(per_cls),
            role="prev",
            path=str(prev_role_p),
        )
        if segment_logs:
            updated_last = {
                **segment_logs[-1],
                "macro_dice": macro_d,
                "per_class_dice": per_cls,
            }
            if budget.use_label_free_dev_proxy:
                updated_last["label_free_proxy"] = True
                if "lfqe_metrics" in dev_report:
                    updated_last["lfqe_metrics"] = dev_report["lfqe_metrics"]
                if not (budget.enable_train_monitor_gap and planner is not None):
                    updated_last.pop("train_audit_vs_dev_gap", None)
            segment_logs[-1] = updated_last
        if state.current_checkpoint_id in state.checkpoints:
            state.checkpoints[state.current_checkpoint_id]["control_dev_report"] = dict(
                state.last_eval_by_tier["control_dev"]
            )
            if "train_monitor" in state.last_eval_by_tier:
                state.checkpoints[state.current_checkpoint_id]["train_monitor_report"] = dict(
                    state.last_eval_by_tier["train_monitor"]
                )
            elif budget.use_label_free_dev_proxy:
                state.checkpoints[state.current_checkpoint_id].pop("train_monitor_report", None)

    # Seed initial dev evaluation if branched directly from a raw checkpoint file or starting continual mode fresh
    if (
        (
            parent_checkpoint_path is not None
            or (budget.continual_mode and not (history_file.exists() and state_file.exists()))
        )
        and parent_run_dir is None
        and "control_dev" not in state.last_eval_by_tier
    ):
        if parent_checkpoint_path is None:
            _apply_runtime_policy(trainer, history, state, arm, protocol=protocol, budget=budget)
            if hasattr(trainer, "snapshot_to_file"):
                step0_tmp = scratch_dir / f"{state.current_checkpoint_id}_init.pth"
                trainer.snapshot_to_file(step0_tmp)
                for role in RollingCheckpointManager.ROLES:
                    ckpt_mgr.save_role(role, step0_tmp)
                if step0_tmp.exists():
                    step0_tmp.unlink()
                state.checkpoints[state.current_checkpoint_id] = {
                    "checkpoint_id": state.current_checkpoint_id,
                    "active_policy": dict(state.active_policy),
                    "total_steps_spent": int(history.total_steps_spent),
                    "training_state": {
                        "ckpt_path": str(ckpt_mgr.role_paths["best"]),
                        "total_steps_spent": int(history.total_steps_spent),
                    },
                }
        t_ev0 = time.perf_counter()
        if budget.use_label_free_dev_proxy:
            dev_report, _ = _evaluate_label_free_proxy(trainer, protocol, tier="control_dev")
            state.last_eval_by_tier["control_dev"] = dev_report
        else:
            dev_cases = trainer.get_eval_cases("control_dev")
            dev_report = toolbox.evaluate_checkpoint("control_dev", dev_cases)
        per_cls = {c: float(v["dice"]) for c, v in dev_report["per_class"].items()}
        macro_d = float(dev_report["macro_dice"])
        if (
            budget.enable_train_monitor_gap
            and planner is not None
            and "train_monitor" not in state.last_eval_by_tier
        ):
            if budget.use_label_free_dev_proxy:
                tm_report, _ = _evaluate_label_free_proxy(trainer, protocol, tier="train_monitor")
                state.last_eval_by_tier["train_monitor"] = tm_report
            else:
                train_cases = trainer.get_eval_cases("train_monitor")
                toolbox.evaluate_checkpoint("train_monitor", train_cases, include_surface_metrics=False)
        ev_elapsed = time.perf_counter() - t_ev0
        run_eval_sec += ev_elapsed
        run_total_sec += ev_elapsed
        from medagent.controller import CheckpointRecord

        history.ref_checkpoint = CheckpointRecord(
            checkpoint_id=state.current_checkpoint_id,
            step=history.total_steps_spent,
            macro_dice=macro_d,
            per_class_dice=dict(per_cls),
            role="ref",
            path=str(ckpt_mgr.role_paths["ref"]),
        )
        history.best_checkpoint = CheckpointRecord(
            checkpoint_id=state.current_checkpoint_id,
            step=history.total_steps_spent,
            macro_dice=macro_d,
            per_class_dice=dict(per_cls),
            role="best",
            path=str(ckpt_mgr.role_paths["best"]),
        )
        history.prev_checkpoint = CheckpointRecord(
            checkpoint_id=state.current_checkpoint_id,
            step=history.total_steps_spent,
            macro_dice=macro_d,
            per_class_dice=dict(per_cls),
            role="prev",
            path=str(ckpt_mgr.role_paths["prev"]),
        )
        if state.current_checkpoint_id in state.checkpoints:
            state.checkpoints[state.current_checkpoint_id]["control_dev_report"] = dict(
                state.last_eval_by_tier["control_dev"]
            )
            if "train_monitor" in state.last_eval_by_tier:
                state.checkpoints[state.current_checkpoint_id]["train_monitor_report"] = dict(
                    state.last_eval_by_tier["train_monitor"]
                )
            state.checkpoints[state.current_checkpoint_id]["ssl_telemetry"] = dict(
                state.last_ssl_telemetry
            )
        pending_planner_decision = _planner_active_for_arm(arm, state.stage, planner)

    elif initial_policy and not (history_file.exists() and state_file.exists()):
        _apply_runtime_policy(trainer, history, state, arm, protocol=protocol, budget=budget)

    effective_max_steps = (
        min(budget.max_optimizer_steps, int(stop_at_step))
        if stop_at_step is not None
        else budget.max_optimizer_steps
    )

    pending_causal_sink: list[dict[str, Any]] = []
    pending_cf_sink: list[dict[str, Any]] = (
        [pending_cf_context] if pending_cf_context is not None else []
    )
    if (
        pending_planner_decision
        and state.stage in ("adaptive_training", "targeted_refinement")
        and history.total_steps_spent >= budget.warmup_steps
        and history.total_steps_spent < effective_max_steps
    ):
        if _planner_active_for_arm(arm, state.stage, planner):
            t_pre_api0 = time.perf_counter()
            trends, exp_stats = _compute_trends_from_logs(segment_logs)
            api_sec = _query_and_apply_planner(
                arm=arm,
                protocol=protocol,
                budget=budget,
                history=history,
                state=state,
                toolbox=toolbox,
                trainer=trainer,
                planner=planner,
                class_trends=trends,
                exposure_stats=exp_stats,
                segment_logs=segment_logs,
                causal_context_sink=(
                    pending_causal_sink if effective_causal_memory is not None else None
                ),
                cf_context_sink=pending_cf_sink if budget.enable_counterfactual_branching else None,
            )
            pre_elapsed = time.perf_counter() - t_pre_api0
            run_api_sec += api_sec
            run_total_sec += max(pre_elapsed, api_sec)
        pending_planner_decision = False
        _persist_run_state(
            run_dir,
            state,
            history,
            manifest,
            segment_logs,
            pending_planner_decision=False,
            timing_stats=_make_timing_stats(
                run_train_sec,
                run_eval_sec,
                run_api_sec,
                run_total_sec,
                cf_extra_steps=run_cf_extra_steps,
                cf_extra_wall_sec=run_cf_extra_wall_sec,
                include_cf_fields=budget.enable_counterfactual_branching,
            ),
            pending_cf_context=(pending_cf_sink[-1] if pending_cf_sink else None),
        )

    segments_done_this_call = 0
    next_segment_steps: int | None = None
    last_was_rollback = bool(
        segment_logs and segment_logs[-1].get("controller_decision") == "rollback_triggered"
    )
    prev_per_class_dice: dict[str, float] = (
        dict(segment_logs[-1].get("per_class_dice", {})) if segment_logs else {}
    )

    while state.stage not in ("finalized", "aborted"):
        if max_segments_per_call is not None and segments_done_this_call >= max_segments_per_call:
            break
        remaining_global = budget.max_optimizer_steps - history.total_steps_spent
        if remaining_global <= 0:
            state.stage = "finalized"
            break
        remaining_to_cap = effective_max_steps - history.total_steps_spent
        if remaining_to_cap <= 0:
            break

        if history.total_steps_spent < budget.warmup_steps:
            state.stage = "baseline"
            steps_to_run = min(budget.warmup_steps - history.total_steps_spent, remaining_to_cap)
        else:
            if state.stage == "baseline":
                state.stage = "adaptive_training"
            default_interval = controller.next_check_interval(
                history,
                state.stage,
                post_rollback=last_was_rollback,
            )
            steps_to_run = min(next_segment_steps or default_interval, remaining_to_cap)
            main_cap_sched = budget.max_optimizer_steps - budget.refinement_reserved_steps
            if (
                budget.adaptive_check_schedule
                and state.stage == "adaptive_training"
                and budget.refinement_reserved_steps > 0
                and history.total_steps_spent < main_cap_sched
            ):
                steps_to_run = min(steps_to_run, main_cap_sched - history.total_steps_spent)

        seg_t0 = time.perf_counter()

        # 1. Execute segment (with optional Innovation A counterfactual micro-branching)
        seg_cf_summary: dict[str, Any] | None = None
        seg_cf_extra_steps = 0
        seg_cf_extra_wall_sec = 0.0
        cf_micro_steps = min(int(budget.counterfactual_branch_steps), int(steps_to_run))
        cf_eligible = (
            budget.enable_counterfactual_branching
            and bool(pending_cf_sink)
            and state.stage in ("adaptive_training", "targeted_refinement")
            and _planner_active_for_arm(arm, state.stage, planner)
            and cf_micro_steps > 0
            and remaining_global > cf_micro_steps
            and remaining_to_cap > cf_micro_steps
        )
        t_tr0 = time.perf_counter()
        if cf_eligible:
            cf_ctx = pending_cf_sink.pop()
            cf_allow_freeze = bool(budget.allow_adaptive_encoder_freeze) or _trainer_freeze_encoder(
                trainer
            )
            cf_pure_sup = _is_pure_supervised_mode(arm, trainer)
            cf_is_ssl = _is_ssl_active_arm(arm) and not cf_pure_sup
            cf_candidates = _build_counterfactual_candidates(
                obs=cf_ctx["obs"],
                primary_proposal=cf_ctx["proposal"],
                pre_action_policy=cf_ctx["prev_policy"],
                protocol=protocol,
                controller=controller,
                num_candidates=int(budget.counterfactual_num_candidates),
                is_ssl=cf_is_ssl,
                allow_adaptive_freeze=cf_allow_freeze,
            )
            if cf_candidates:
                base_cf_ckpt = (
                    scratch_dir
                    / f"cf_base_ep{state.episode_id + 1:03d}_s{history.total_steps_spent}.pth"
                )
                trainer.snapshot_to_file(base_cf_ckpt)

                def _cf_apply_policy(
                    tr: Any,
                    prop: ActionProposal,
                    br_obs: ObservationPacket,
                    state_version: int = 1,
                ) -> None:
                    del br_obs
                    if prop.action_type == "keep_current":
                        p_dict = dict(cf_ctx.get("prev_policy") or {})
                        p_ver = max(0, int(state_version) - 1) if p_dict else 0
                    else:
                        p_dict = prop.model_dump()
                        if (
                            cf_ctx.get("overfit_guardrail") is not None
                            and p_dict.get("trainable_scope") == "all"
                        ):
                            p_dict["trainable_scope"] = "decoder_and_heads"
                        p_ver = max(1, int(state_version))
                    if cf_pure_sup and p_dict:
                        p_dict["ssl_enabled"] = False
                        p_dict["unlabeled_consistency_weight"] = 0.0
                        p_dict["bcp_prob"] = 0.0
                    rcfg = PolicyRuntimeConfig.from_action_dict(
                        p_dict,
                        p_ver,
                        ssl_enabled=(False if cf_pure_sup else (True if cf_is_ssl else None)),
                        stage=str(cf_ctx.get("stage", state.stage)),
                        budget=budget,
                    )
                    tr.apply_policy(rcfg)
                    _sync_ref_anchor(tr, history, rcfg, budget=budget)

                def _cf_score_branch(tr: Any, br_obs: ObservationPacket) -> float:
                    if budget.use_label_free_dev_proxy:
                        rep, _ = _evaluate_label_free_proxy(
                            tr,
                            protocol,
                            tier="control_dev",
                            max_cases=int(budget.counterfactual_probe_cases),
                        )
                        return float(rep["macro_dice"])
                    probe_cases = list(
                        itertools.islice(
                            iter(tr.get_eval_cases("control_dev")),
                            int(budget.counterfactual_probe_cases),
                        )
                    )
                    rep = evaluate_dataset_cases(probe_cases, protocol, include_surface_metrics=False)
                    return float(rep["macro_dice"])

                try:
                    cf_executor = CounterfactualBranchExecutor()
                    cf_record = cf_executor.evaluate_candidates(
                        trainer=trainer,
                        base_checkpoint_path=base_cf_ckpt,
                        base_steps_executed=history.total_steps_spent,
                        state_version=int(cf_ctx.get("state_version", state.state_version)),
                        proposals=cf_candidates,
                        obs=cf_ctx["obs"],
                        apply_policy_fn=_cf_apply_policy,
                        score_fn=_cf_score_branch,
                        micro_steps=cf_micro_steps,
                        scratch_dir=scratch_dir,
                        keep_winner_weights=True,
                    )
                finally:
                    if base_cf_ckpt.exists():
                        base_cf_ckpt.unlink()

                with (run_dir / "counterfactual_log.jsonl").open("a", encoding="utf-8") as cf_fh:
                    cf_fh.write(json.dumps(cf_record.to_dict(), ensure_ascii=False) + "\n")

                if causal_memory is not None and hasattr(causal_memory, "record_counterfactual_outcome"):
                    non_ctrl_branches = [b for b in cf_record.branches if not b.is_control]
                    non_ctrl_branches.sort(
                        key=lambda b: (b.action_id != cf_record.winner_action_id, -float(b.score))
                    )
                    for br in non_ctrl_branches:
                        causal_memory.record_counterfactual_outcome(
                            obs=cf_ctx["obs"],
                            action_proposal=br.proposal,
                            ate=float(br.ate),
                            control_score=float(cf_record.control_score),
                            candidate_score=float(br.score),
                            source_run_id=run_id,
                            episode_id=int(cf_ctx.get("episode_id", state.episode_id)),
                        )

                if cf_record.winner_is_control:
                    prev_p = dict(cf_ctx.get("prev_policy") or {})
                    if cf_pure_sup and prev_p:
                        prev_p["ssl_enabled"] = False
                        prev_p["unlabeled_consistency_weight"] = 0.0
                        prev_p["bcp_prob"] = 0.0
                    state.active_policy = prev_p
                    history.active_action = dict(prev_p) if prev_p else None
                    rcfg_win = PolicyRuntimeConfig.from_action_dict(
                        prev_p,
                        max(0, int(state.state_version) - 1) if prev_p else 0,
                        ssl_enabled=(False if cf_pure_sup else (True if cf_is_ssl else None)),
                        stage=state.stage,
                        budget=budget,
                    )
                    trainer.apply_policy(rcfg_win)
                    _sync_ref_anchor(trainer, history, rcfg_win, budget=budget)
                else:
                    win_p = dict(cf_record.winner_proposal)
                    if (
                        cf_ctx.get("overfit_guardrail") is not None
                        and win_p.get("trainable_scope") == "all"
                    ):
                        win_p["trainable_scope"] = "decoder_and_heads"
                    if cf_is_ssl:
                        win_p["ssl_enabled"] = True
                    elif cf_pure_sup:
                        win_p["ssl_enabled"] = False
                        win_p["unlabeled_consistency_weight"] = 0.0
                        win_p["bcp_prob"] = 0.0
                    state.active_policy = win_p
                    history.active_action = dict(win_p)
                    rcfg_win = PolicyRuntimeConfig.from_action_dict(
                        win_p,
                        max(1, int(state.state_version)),
                        ssl_enabled=(False if cf_pure_sup else (True if cf_is_ssl else None)),
                        stage=state.stage,
                        budget=budget,
                    )
                    trainer.apply_policy(rcfg_win)
                    _sync_ref_anchor(trainer, history, rcfg_win, budget=budget)

                if pending_causal_sink:
                    pending_causal_sink[-1]["proposal"] = dict(cf_record.winner_proposal)

                seg_cf_extra_steps = int(cf_record.extra_branch_steps)
                seg_cf_extra_wall_sec = float(cf_record.extra_wall_sec)
                run_cf_extra_steps += seg_cf_extra_steps
                run_cf_extra_wall_sec += seg_cf_extra_wall_sec
                seg_cf_summary = {
                    "micro_steps": int(cf_record.micro_steps),
                    "n_branches": int(cf_record.n_branches),
                    "extra_branch_steps": seg_cf_extra_steps,
                    "extra_wall_sec": round(seg_cf_extra_wall_sec, 6),
                    "control_action_id": str(cf_record.control_action_id),
                    "control_score": float(cf_record.control_score),
                    "winner_action_id": str(cf_record.winner_action_id),
                    "winner_action_type": str(cf_record.winner_action_type),
                    "winner_is_control": bool(cf_record.winner_is_control),
                    "winner_score": float(cf_record.winner_score),
                    "winner_ate": float(cf_record.winner_ate),
                }

                remaining_main_steps = max(0, int(steps_to_run) - cf_micro_steps)
                if remaining_main_steps > 0:
                    seg_stats = trainer.run_segment(remaining_main_steps)
                else:
                    win_br = next(
                        (b for b in cf_record.branches if b.action_id == cf_record.winner_action_id),
                        cf_record.branches[0],
                    )
                    seg_stats = dict(win_br.segment_stats or {})
                    seg_stats["steps_executed"] = int(steps_to_run)
            else:
                seg_stats = trainer.run_segment(steps_to_run)
        else:
            if pending_cf_sink:
                pending_cf_sink.clear()
            seg_stats = trainer.run_segment(steps_to_run)
        seg_train_sec = time.perf_counter() - t_tr0

        state.episode_id += 1
        ckpt_id = f"ckpt_ep{state.episode_id:03d}_s{history.total_steps_spent + steps_to_run}"
        cand_file = scratch_dir / f"{ckpt_id}.pth"
        trainer.snapshot_to_file(cand_file)

        # 2. Evaluate fixed control_dev (optionally fast-probe first during adaptive_training before main_cap)
        main_budget_cap = budget.max_optimizer_steps - budget.refinement_reserved_steps
        projected_steps = history.total_steps_spent + steps_to_run
        use_fast_probe = (
            budget.enable_two_tier_eval
            and state.stage == "adaptive_training"
            and projected_steps < main_budget_cap
        )
        t_ev0 = time.perf_counter()
        eval_mode = "full"
        if use_fast_probe:
            if budget.use_label_free_dev_proxy:
                dev_report, _ = _evaluate_label_free_proxy(
                    trainer,
                    protocol,
                    tier="control_dev",
                    max_cases=int(budget.fast_probe_max_cases),
                )
                dev_report["checkpoint_id"] = ckpt_id
                state.last_eval_by_tier["control_dev"] = dev_report
            else:
                probe_cases = list(
                    itertools.islice(
                        iter(trainer.get_eval_cases("control_dev")),
                        int(budget.fast_probe_max_cases),
                    )
                )
                dev_report = toolbox.evaluate_checkpoint(
                    "control_dev", probe_cases, include_surface_metrics=False
                )
            eval_mode = "fast_probe"
            probe_per_cls = {c: float(v["dice"]) for c, v in dev_report["per_class"].items()}
            probe_macro = float(dev_report["macro_dice"])
            probe_store = HistoryStore.from_dict(history.to_dict())
            probe_outcome = controller.evaluate_check(
                store=probe_store,
                stage=state.stage,
                episode_id=state.episode_id,
                step_delta=steps_to_run,
                macro_dice=probe_macro,
                per_class_dice=probe_per_cls,
                checkpoint_id=ckpt_id,
                checkpoint_path=str(cand_file),
                gpu_model=gpu_model,
            )
            should_escalate_full = (
                probe_outcome.decision in ("rollback_triggered", "enter_refinement", "stop_training")
                or probe_outcome.promoted_best
                or projected_steps >= main_budget_cap
            )
            if should_escalate_full:
                if budget.use_label_free_dev_proxy:
                    dev_report, _ = _evaluate_label_free_proxy(trainer, protocol, tier="control_dev")
                    dev_report["checkpoint_id"] = ckpt_id
                    state.last_eval_by_tier["control_dev"] = dev_report
                else:
                    full_cases = trainer.get_eval_cases("control_dev")
                    dev_report = toolbox.evaluate_checkpoint(
                        "control_dev", full_cases, include_surface_metrics=True
                    )
                eval_mode = "full"
        else:
            if budget.use_label_free_dev_proxy:
                dev_report, _ = _evaluate_label_free_proxy(trainer, protocol, tier="control_dev")
                dev_report["checkpoint_id"] = ckpt_id
                state.last_eval_by_tier["control_dev"] = dev_report
            else:
                dev_cases = trainer.get_eval_cases("control_dev")
                dev_report = toolbox.evaluate_checkpoint("control_dev", dev_cases)
        seg_eval_sec = time.perf_counter() - t_ev0
        per_class_dice = {c: float(v["dice"]) for c, v in dev_report["per_class"].items()}
        macro_dice = float(dev_report["macro_dice"])

        shifted_dev_audit: dict[str, float] = {}
        if budget.enable_shifted_dev_audit:
            t_sa0 = time.perf_counter()
            shifted_dev_audit = _maybe_compute_shifted_dev_audit(
                trainer, protocol, budget, clean_dev_dice=macro_dice
            )
            seg_eval_sec += time.perf_counter() - t_sa0
            if shifted_dev_audit and isinstance(state.last_eval_by_tier.get("control_dev"), dict):
                state.last_eval_by_tier["control_dev"]["shifted_dev_audit"] = dict(shifted_dev_audit)

        ssl_tel = dict(seg_stats.get("ssl_telemetry") or {})
        if ssl_tel:
            state.last_ssl_telemetry = ssl_tel

        was_ref_none = history.ref_checkpoint is None
        outcome = controller.evaluate_check(
            store=history,
            stage=state.stage,
            episode_id=state.episode_id,
            step_delta=steps_to_run,
            macro_dice=macro_dice,
            per_class_dice=per_class_dice,
            checkpoint_id=ckpt_id,
            checkpoint_path=str(cand_file),
            gpu_model=gpu_model,
        )

        if (
            effective_causal_memory is not None
            and hasattr(effective_causal_memory, "add_edge")
            and pending_causal_sink
        ):
            pending = pending_causal_sink.pop()
            p_obs = pending["obs"]
            p_act = pending["proposal"]
            p_delta_macro = float(macro_dice) - float(p_obs.macro_dice)
            p_cls_deltas = {
                c: float(per_class_dice[c]) - float(p_obs.per_class_metrics[c]["dice"])
                for c in per_class_dice
                if c in p_obs.per_class_metrics
            }
            sig = extract_state_signature(
                p_obs,
                plateau_streak=int(pending["plateau_streak"]),
                post_rollback=bool(pending["post_rollback"]),
            )
            a_delta, mod_fams = compute_action_delta(pending["prev_policy"], p_act)
            diag = p_act.get("diagnosis") or {}
            effective_causal_memory.add_edge(
                deduplicate=True,
                source_run_id=run_id,
                episode_id=int(pending["episode_id"]),
                state_signature=sig,
                action_delta=a_delta,
                modified_families=mod_fams,
                action_type=str(p_act.get("action_type", "update_policy")),
                target_classes=[str(c) for c in diag.get("target_classes", [])],
                protected_classes=[str(c) for c in diag.get("protected_classes", [])],
                delta_macro_dice=round(p_delta_macro, 6),
                per_class_deltas={c: round(v, 6) for c, v in p_cls_deltas.items()},
                rollback_triggered=(outcome.decision == "rollback_triggered"),
                rollback_reason=outcome.reason if outcome.decision == "rollback_triggered" else "",
                steps_charged=steps_to_run,
                notes=outcome.reason,
            )

        train_dev_gap: dict[str, float] | None = None
        if (
            budget.enable_train_monitor_gap
            and planner is not None
            and outcome.decision != "rollback_triggered"
            and history.total_steps_spent >= budget.warmup_steps
        ):
            t_tm0 = time.perf_counter()
            if budget.use_label_free_dev_proxy:
                tm_report, _ = _evaluate_label_free_proxy(trainer, protocol, tier="train_monitor")
                tm_report["checkpoint_id"] = ckpt_id
                state.last_eval_by_tier["train_monitor"] = tm_report
            else:
                train_cases = trainer.get_eval_cases("train_monitor")
                toolbox.evaluate_checkpoint("train_monitor", train_cases, include_surface_metrics=False)
            seg_eval_sec += time.perf_counter() - t_tm0
            train_dev_gap = _compute_train_dev_gap_from_state(state)

        if outcome.decision != "rollback_triggered":
            prev_role_file = ckpt_mgr.save_role("prev", cand_file)
            if history.prev_checkpoint is not None:
                history.prev_checkpoint.path = str(prev_role_file)
            toolbox.snapshot_state(
                ckpt_id,
                {
                    "ckpt_path": str(prev_role_file),
                    "total_steps_spent": history.total_steps_spent,
                },
            )
            if was_ref_none and history.ref_checkpoint is not None:
                ref_path = ckpt_mgr.save_role("ref", cand_file)
                history.ref_checkpoint.path = str(ref_path)
            if (was_ref_none or outcome.promoted_best) and history.best_checkpoint is not None:
                best_path = ckpt_mgr.save_role("best", cand_file)
                history.best_checkpoint.path = str(best_path)
            # Ensure state.checkpoints entries for best/ref point to non-overwritten role files
            if (
                history.best_checkpoint is not None
                and history.best_checkpoint.checkpoint_id in state.checkpoints
            ):
                state.checkpoints[history.best_checkpoint.checkpoint_id]["training_state"][
                    "ckpt_path"
                ] = history.best_checkpoint.path
            if (
                history.ref_checkpoint is not None
                and history.ref_checkpoint.checkpoint_id in state.checkpoints
            ):
                state.checkpoints[history.ref_checkpoint.checkpoint_id]["training_state"][
                    "ckpt_path"
                ] = history.ref_checkpoint.path

        manifest.gpu_models_by_episode.append(
            {"episode_id": state.episode_id, "gpu_model": gpu_model, "steps": steps_to_run}
        )
        seg_entry: dict[str, Any] = {
            "episode_id": state.episode_id,
            "stage": state.stage,
            "steps_executed": steps_to_run,
            "total_steps_spent": history.total_steps_spent,
            "macro_dice": macro_dice,
            "per_class_dice": per_class_dice,
            "controller_decision": outcome.decision,
            "reason": outcome.reason,
            "exposure": seg_stats,
        }
        if ssl_tel:
            seg_entry["ssl_telemetry"] = ssl_tel
        if shifted_dev_audit:
            seg_entry["shifted_dev_audit"] = dict(shifted_dev_audit)
        if "rollback_suppressed_ablation" in str(outcome.reason):
            seg_entry["rollback_suppressed_ablation"] = True
        if train_dev_gap is not None:
            seg_entry["train_audit_vs_dev_gap"] = train_dev_gap
        if budget.enable_two_tier_eval:
            seg_entry["eval_mode"] = eval_mode
        if budget.use_label_free_dev_proxy:
            seg_entry["label_free_proxy"] = True
            if "lfqe_metrics" in dev_report:
                seg_entry["lfqe_metrics"] = dev_report["lfqe_metrics"]
        if seg_cf_summary is not None:
            seg_entry["counterfactual"] = seg_cf_summary
        segment_logs.append(seg_entry)

        # Remove temporary candidate file once rolling roles are safely copied (or rejected)
        if cand_file.exists():
            cand_file.unlink()

        if outcome.decision == "rollback_triggered" and outcome.rollback_to_checkpoint:
            if outcome.rollback_to_checkpoint in state.checkpoints:
                toolbox.restore_state(outcome.rollback_to_checkpoint)
            else:
                best_ckpt = _resolve_role_checkpoint(ckpt_mgr.checkpoint_dir, "best")
                if best_ckpt is not None and best_ckpt.exists():
                    _restore_trainer_checkpoint(
                        trainer,
                        best_ckpt,
                        optimizer_steps_executed=(
                            history.best_checkpoint.step
                            if history.best_checkpoint is not None
                            else None
                        ),
                    )
                    if history.best_checkpoint is not None:
                        state.current_checkpoint_id = history.best_checkpoint.checkpoint_id
            main_cap = budget.max_optimizer_steps - budget.refinement_reserved_steps
            if (
                state.stage == "adaptive_training"
                and budget.refinement_reserved_steps > 0
                and history.total_steps_spent >= main_cap
                and not budget.plateau_gated_refinement
            ):
                state.stage = "targeted_refinement"
                if (not budget.continual_mode) and history.best_checkpoint is not None:
                    history.ref_checkpoint = history.best_checkpoint
                    best_src = Path(history.best_checkpoint.path)
                    if best_src.exists():
                        ref_path = ckpt_mgr.save_role("ref", best_src)
                        history.ref_checkpoint.path = str(ref_path)
                        if history.ref_checkpoint.checkpoint_id in state.checkpoints:
                            state.checkpoints[history.ref_checkpoint.checkpoint_id][
                                "training_state"
                            ]["ckpt_path"] = str(ref_path)
                if not _planner_active_for_arm(arm, state.stage, planner):
                    _handle_inactive_refinement_policy(
                        arm, state, history, trainer, protocol=protocol, budget=budget
                    )
            next_segment_steps = controller.next_check_interval(
                history, state.stage, post_rollback=True
            )
        elif outcome.decision == "stop_training":
            state.stage = "finalized"
        elif outcome.decision == "enter_refinement":
            state.stage = "targeted_refinement"
            if (not budget.continual_mode) and history.best_checkpoint is not None:
                history.ref_checkpoint = history.best_checkpoint
                best_src = Path(history.best_checkpoint.path)
                if best_src.exists():
                    ref_path = ckpt_mgr.save_role("ref", best_src)
                    history.ref_checkpoint.path = str(ref_path)
                    if history.ref_checkpoint.checkpoint_id in state.checkpoints:
                        state.checkpoints[history.ref_checkpoint.checkpoint_id]["training_state"][
                            "ckpt_path"
                        ] = str(ref_path)
            at_trunk_stop = (
                stop_at_step is not None and history.total_steps_spent >= int(stop_at_step)
            )
            if at_trunk_stop:
                if arm == "trunk_ssl_agent_main":
                    # Preserve step-1750 SSL active_policy so B_ssl_agent_in_training inherits it
                    if state.active_policy:
                        state.active_policy["trainable_scope"] = "all"
                        state.active_policy["ssl_enabled"] = True
                    _apply_runtime_policy(trainer, history, state, arm, protocol=protocol, budget=budget)
                else:
                    state.active_policy = {}
                    history.active_action = None
                    history.active_action_steps_spent = 0
                    history.active_renewal_idx = 0
                    history.local_no_gain_checks = 0
                    _apply_runtime_policy(trainer, history, state, arm, protocol=protocol, budget=budget)
            elif not _planner_active_for_arm(arm, state.stage, planner):
                _handle_inactive_refinement_policy(
                    arm, state, history, trainer, protocol=protocol, budget=budget
                )
            next_segment_steps = controller.next_check_interval(
                history, state.stage, post_rollback=False
            )
        elif outcome.decision == "continue_segment":
            next_segment_steps = outcome.next_segment_steps

        # Promote from baseline to adaptive_training immediately once warmup finishes
        if (
            state.stage == "baseline"
            and history.total_steps_spent >= budget.warmup_steps
            and outcome.decision != "stop_training"
        ):
            state.stage = "adaptive_training"
            if budget.adaptive_check_schedule:
                history.global_no_progress_checks = 0
                history.local_no_gain_checks = 0
                history.interventions_without_gain = 0
            if _is_fixed_ssl_arm(arm) and (
                stop_at_step is None or history.total_steps_spent < int(stop_at_step)
            ):
                _apply_runtime_policy(trainer, history, state, arm, protocol=protocol, budget=budget)

        # If ready for planner decision (or warmup/main boundary reached), query outer planner or defer to child branch
        pending_planner_decision = False
        seg_api_sec = 0.0
        if (
            outcome.decision in ("segment_complete_ready_for_agent", "enter_refinement", "rollback_triggered")
            and history.total_steps_spent >= budget.warmup_steps
            and state.stage in ("adaptive_training", "targeted_refinement")
            and history.total_steps_spent < budget.max_optimizer_steps
        ):
            if stop_at_step is not None and history.total_steps_spent >= int(stop_at_step):
                pending_planner_decision = True
            elif _planner_active_for_arm(arm, state.stage, planner):
                class_trends = {
                    c: per_class_dice[c] - prev_per_class_dice.get(c, per_class_dice[c])
                    for c in per_class_dice
                }
                seg_exp_stats: dict[str, Any] = {
                    "unique_patients_covered": seg_stats.get("unique_patients_covered", 0),
                    "total_steps_in_segment": steps_to_run,
                }
                if "backbone" in seg_stats:
                    seg_exp_stats["backbone"] = seg_stats["backbone"]
                if shifted_dev_audit:
                    for k in (
                        "clean_dev_dice",
                        "shifted_dev_dice",
                        "shifted_dev_fn_empty_rate",
                        "clean_to_shifted_drop",
                        "shifted_dev_entropy_rise",
                    ):
                        if k in shifted_dev_audit:
                            seg_exp_stats[k] = float(shifted_dev_audit[k])
                seg_api_sec = _query_and_apply_planner(
                    arm=arm,
                    protocol=protocol,
                    budget=budget,
                    history=history,
                    state=state,
                    toolbox=toolbox,
                    trainer=trainer,
                    planner=planner,
                    class_trends=class_trends,
                    exposure_stats=seg_exp_stats,
                    segment_logs=segment_logs,
                    causal_context_sink=(
                        pending_causal_sink if effective_causal_memory is not None else None
                    ),
                    cf_context_sink=(
                        pending_cf_sink if budget.enable_counterfactual_branching else None
                    ),
                )
            next_segment_steps = controller.next_check_interval(
                history,
                state.stage,
                post_rollback=(outcome.decision == "rollback_triggered"),
            )

        last_was_rollback = outcome.decision == "rollback_triggered"

        seg_total_sec = time.perf_counter() - seg_t0
        seg_timing = _make_timing_stats(
            seg_train_sec,
            seg_eval_sec,
            seg_api_sec,
            seg_total_sec,
            cf_extra_steps=seg_cf_extra_steps,
            cf_extra_wall_sec=seg_cf_extra_wall_sec,
            include_cf_fields=budget.enable_counterfactual_branching,
        )
        seg_entry.update(seg_timing)

        run_train_sec += seg_train_sec
        run_eval_sec += seg_eval_sec
        run_api_sec += seg_api_sec
        run_total_sec += max(seg_total_sec, seg_train_sec + seg_eval_sec + seg_api_sec)
        run_timing = _make_timing_stats(
            run_train_sec,
            run_eval_sec,
            run_api_sec,
            run_total_sec,
            cf_extra_steps=run_cf_extra_steps,
            cf_extra_wall_sec=run_cf_extra_wall_sec,
            include_cf_fields=budget.enable_counterfactual_branching,
        )

        if outcome.decision == "rollback_triggered":
            restored_dev = state.last_eval_by_tier.get("control_dev") or {}
            restored_per = restored_dev.get("per_class") or {}
            if restored_per:
                prev_per_class_dice = {c: float(v["dice"]) for c, v in restored_per.items()}
        else:
            prev_per_class_dice = per_class_dice
        segments_done_this_call += 1
        _persist_run_state(
            run_dir,
            state,
            history,
            manifest,
            segment_logs,
            pending_planner_decision=pending_planner_decision,
            timing_stats=run_timing,
            pending_cf_context=(pending_cf_sink[-1] if pending_cf_sink else None),
        )
        if on_segment_complete is not None:
            on_segment_complete(run_id, run_dir)

    final_timing = _make_timing_stats(
        run_train_sec,
        run_eval_sec,
        run_api_sec,
        run_total_sec,
        cf_extra_steps=run_cf_extra_steps,
        cf_extra_wall_sec=run_cf_extra_wall_sec,
        include_cf_fields=budget.enable_counterfactual_branching,
    )
    _persist_run_state(
        run_dir,
        state,
        history,
        manifest,
        segment_logs,
        pending_planner_decision=pending_planner_decision,
        timing_stats=final_timing,
        pending_cf_context=(pending_cf_sink[-1] if pending_cf_sink else None),
    )
    return {
        "run_id": run_id,
        "arm": arm,
        "stage": state.stage,
        "total_steps_spent": history.total_steps_spent,
        "best_macro_dice": history.best_checkpoint.macro_dice if history.best_checkpoint else 0.0,
        "best_checkpoint_id": (
            history.best_checkpoint.checkpoint_id if history.best_checkpoint else None
        ),
        "segments_executed": len(segment_logs),
        "timing_stats": final_timing,
    }


def run_final_sealed_audit(
    run_dir: str | Path,
    protocol: EvaluationProtocol,
    budget: StageAndBudgetPolicy,
    trainer: Any,
    *,
    enable_dev_postprocess: bool = False,
    postprocess_policy: Any | None = None,
) -> dict[str, Any]:
    """Load best qualified checkpoint and run one-shot sealed_test evaluation after finalization."""
    root = Path(run_dir)
    history = HistoryStore.from_dict(json.loads((root / "history_store.json").read_text(encoding="utf-8")))
    saved_state = json.loads((root / "run_state.json").read_text(encoding="utf-8"))
    active_policy = dict(saved_state.get("active_policy", {}))
    timing_stats = dict(
        saved_state.get("timing_stats") or _make_timing_stats(0.0, 0.0, 0.0, 0.0)
    )
    state = RunRuntimeState(
        run_id=saved_state["run_id"],
        stage=saved_state["stage"],
        episode_id=int(saved_state["episode_id"]),
        state_version=int(saved_state["state_version"]),
        gpu_model=saved_state.get("gpu_model", "CPU"),
        current_checkpoint_id=saved_state["current_checkpoint_id"],
        active_policy=active_policy,
    )
    toolbox = MedAgentToolbox(protocol, budget, state, history)
    if state.stage != "finalized":
        raise PermissionDeniedError(
            f"Sealed test audit requires stage=='finalized', current stage='{state.stage}'"
        )

    if active_policy and hasattr(trainer, "apply_policy"):
        is_pure_sup = _is_pure_supervised_mode(state.run_id, trainer)
        if is_pure_sup:
            active_policy["ssl_enabled"] = False
            active_policy["unlabeled_consistency_weight"] = 0.0
            active_policy["bcp_prob"] = 0.0
        trainer.apply_policy(
            PolicyRuntimeConfig.from_action_dict(
                active_policy,
                max(1, state.state_version),
                ssl_enabled=(False if is_pure_sup else (bool(active_policy.get("ssl_enabled", False)) or None)),
                stage=state.stage,
                budget=budget,
            )
        )

    best_ckpt = _resolve_role_checkpoint(root / "checkpoints", "best")
    if best_ckpt is not None and best_ckpt.exists():
        _restore_trainer_checkpoint(
            trainer,
            best_ckpt,
            optimizer_steps_executed=(
                history.best_checkpoint.step if history.best_checkpoint is not None else None
            ),
        )
        if history.best_checkpoint is not None:
            state.current_checkpoint_id = history.best_checkpoint.checkpoint_id

    resolved_pp_policy: Any | None = postprocess_policy
    pp_apply_fn = None
    if enable_dev_postprocess:
        from medagent.postprocess import (
            apply_postprocessing_to_cases,
            fit_postprocessing_on_control_dev,
        )

        pp_apply_fn = apply_postprocessing_to_cases
        if resolved_pp_policy is None:
            dev_cases = trainer.get_eval_cases("control_dev")
            cls_ids = [int(k) for k in protocol.class_names.keys()]
            resolved_pp_policy = fit_postprocessing_on_control_dev(
                dev_cases, class_ids=cls_ids
            )

    t_seal0 = time.perf_counter()
    sealed_cases = trainer.get_eval_cases("sealed_test")
    if enable_dev_postprocess and resolved_pp_policy is not None and pp_apply_fn is not None:
        sealed_cases = pp_apply_fn(sealed_cases, resolved_pp_policy)
    report = toolbox.evaluate_checkpoint("sealed_test", sealed_cases)
    sealed_eval_sec = time.perf_counter() - t_seal0

    report["total_steps_spent"] = history.total_steps_spent
    report["best_checkpoint_id"] = state.current_checkpoint_id
    report["n_patients"] = len(report.get("per_patient", {}))
    report["timing_stats"] = timing_stats
    report["sealed_eval_wall_sec"] = round(float(sealed_eval_sec), 6)
    if enable_dev_postprocess and resolved_pp_policy is not None:
        report["postprocess_policy"] = (
            resolved_pp_policy.to_dict()
            if hasattr(resolved_pp_policy, "to_dict")
            else dict(resolved_pp_policy)
        )
    (root / "final_sealed_test_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    use_voxel_hdr = any("voxels" in str(m).lower() for m in (protocol.metrics or []))
    dist_hdr = "| Class | Dice | HD95 (voxels) | NSD (voxels) | Precision | Recall |" if use_voxel_hdr else "| Class | Dice | HD95 (mm) | NSD (mm) | Precision | Recall |"
    lines = [
        f"# MedAgent Final Sealed Audit: {state.run_id}",
        "",
        f"- **Best Checkpoint**: `{state.current_checkpoint_id}`",
        f"- **Total Optimizer Steps Spent**: `{history.total_steps_spent}`",
        f"- **Sealed Patients / Cases**: `{report['n_patients']} / {report['n_cases']}`",
        f"- **Sealed Test Macro Dice**: `{report['macro_dice']:.4f}`",
        f"- **Wall Clock**: `total={timing_stats['total_wall_sec']:.1f}s` "
        f"(`train={timing_stats['train_wall_sec']:.1f}s`, `eval={timing_stats['eval_wall_sec']:.1f}s`, "
        f"`api={timing_stats['agent_api_wall_sec']:.1f}s`, "
        f"`gov_overhead={timing_stats['governance_overhead_pct']:.2f}%`, "
        f"`api_overhead={timing_stats['agent_api_overhead_pct']:.2f}%`)",
        "",
        dist_hdr,
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cname, stats in report["per_class"].items():
        hd_v = float(stats.get("hd95_voxels", stats.get("hd95_mm", 0.0)))
        nsd_v = float(stats.get("nsd_voxels", stats.get("nsd_mm", 0.0)))
        lines.append(
            f"| {cname} | {stats['dice']:.4f} | {hd_v:.2f} | "
            f"{nsd_v:.4f} | {stats['precision']:.4f} | {stats['recall']:.4f} |"
        )
    (root / "final_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report
