"""Five core Pydantic v2 contracts for MedAgent MVP v1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class EmptyGTRules(BaseModel):
    """Explicit scoring rules for empty ground truth, empty predictions, and missing files."""

    both_empty: Literal["perfect_score_1.0", "ignore_in_macro_with_record"] = "ignore_in_macro_with_record"
    fp_on_empty_gt: Literal["zero_dice_record_fp"] = "zero_dice_record_fp"
    fn_empty_pred: Literal["zero_dice_max_distance_penalty"] = "zero_dice_max_distance_penalty"
    unannotated_ignore: Literal["mask_out_exclude_from_stats"] = "mask_out_exclude_from_stats"
    missing_or_corrupt: Literal["raise_eval_error_never_skip"] = "raise_eval_error_never_skip"


class EvaluationProtocol(BaseModel):
    """Immutable evaluation protocol locked before experiments start."""

    protocol_id: str = "acdc_mvp_v1"
    dataset_name: str = "Dataset027_ACDC"
    class_names: dict[str, str] = Field(
        default_factory=lambda: {"1": "RV", "2": "MLV", "3": "LVC"}
    )
    statistical_unit: Literal["patient"] = "patient"
    aggregation_order: Literal["per_case_per_class_then_macro"] = "per_case_per_class_then_macro"
    empty_gt_rules: EmptyGTRules = Field(default_factory=EmptyGTRules)
    nsd_tolerance_mm: float = Field(2.0, gt=0.0)
    boundary_band_voxels: int = Field(2, ge=1, le=5)
    metrics: list[str] = Field(
        default_factory=lambda: [
            "dice",
            "hd95_mm",
            "nsd_mm",
            "fp",
            "fn",
            "precision",
            "recall",
        ]
    )
    eval_tiers: list[str] = Field(
        default_factory=lambda: ["train_monitor", "control_dev", "sealed_test"]
    )
    ignore_label: int | None = None


class DiagnosisBlock(BaseModel):
    """Structured reasoning separating verifiable facts from hypotheses."""

    facts: list[str] = Field(default_factory=list, min_length=1)
    hypothesis: str = Field(..., min_length=1)
    target_classes: list[str] = Field(default_factory=list)
    protected_classes: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)


class ActionProposal(BaseModel):
    """Bounded, version-locked training intervention proposed by an Agent or rule planner."""

    run_id: str
    episode_id: int = Field(..., ge=0)
    expected_state_version: int = Field(..., ge=0)
    parent_checkpoint_id: str
    evaluation_protocol_id: str
    action_id: str
    action_type: Literal[
        "keep_current",
        "update_policy",
        "enter_refinement",
        "stop_training",
    ]
    focus_ratio: float = Field(0.0, ge=0.0, le=0.7)
    class_sampling_weights: dict[str, float] = Field(
        default_factory=lambda: {"RV": 1.0, "MLV": 1.0, "LVC": 1.0}
    )
    case_hardness_gamma: float = Field(0.0, ge=0.0, le=2.0)
    min_patient_sampling_floor: float = Field(0.2, ge=0.05, le=1.0)
    augmentation_profile: Literal[
        "default",
        "light_spatial",
        "strong_contrast",
        "strong_spatial",
    ] = "default"
    class_loss_weights: dict[str, float] = Field(
        default_factory=lambda: {"RV": 1.0, "MLV": 1.0, "LVC": 1.0}
    )
    boundary_emphasis_weight: float = Field(0.0, ge=0.0, le=1.0)
    retain_kl_weight: float = Field(0.0, ge=0.0, le=1.0)
    trainable_scope: Literal[
        "all",
        "last_encoder_and_decoder",
        "decoder_and_heads",
        "adapter_and_heads",
    ] = "all"
    lr_scale: float = Field(1.0, ge=0.25, le=1.5)
    unlabeled_consistency_weight: float = Field(0.0, ge=0.0, le=2.0)
    bcp_prob: float = Field(0.0, ge=0.0, le=1.0)
    pseudo_label_class_thresholds: dict[str, float] = Field(
        default_factory=lambda: {"RV": 0.85, "MLV": 0.85, "LVC": 0.85}
    )
    uncertainty_weight: float = Field(1.0, ge=0.0, le=3.0)
    ema_decay: float = Field(0.995, ge=0.90, le=0.9999)
    diffusion_timestep_mode: Literal["uniform", "high_noise_topology", "low_noise_boundary"] = (
        "uniform"
    )
    prompt_bbox_jitter: int = Field(2, ge=0, le=12)
    prompt_trust_weight: float = Field(0.5, ge=0.0, le=1.0)
    diagnosis: DiagnosisBlock

    @field_validator("class_sampling_weights")
    @classmethod
    def _validate_sampling_weights(cls, value: dict[str, float]) -> dict[str, float]:
        for k, v in value.items():
            if not (0.1 <= v <= 5.0):
                raise ValueError(f"class_sampling_weights[{k}]={v} out of bounds [0.1, 5.0]")
        return value

    @field_validator("class_loss_weights")
    @classmethod
    def _validate_loss_weights(cls, value: dict[str, float]) -> dict[str, float]:
        for k, v in value.items():
            if not (0.5 <= v <= 2.5):
                raise ValueError(f"class_loss_weights[{k}]={v} out of bounds [0.5, 2.5]")
        return value

    @field_validator("pseudo_label_class_thresholds")
    @classmethod
    def _validate_pseudo_label_thresholds(cls, value: dict[str, float]) -> dict[str, float]:
        for k, v in value.items():
            if not (0.50 <= v <= 0.98):
                raise ValueError(
                    f"pseudo_label_class_thresholds[{k}]={v} out of bounds [0.50, 0.98]"
                )
        return value


class ObservationPacket(BaseModel):
    """Structured state evidence presented to the outer planner at check boundaries."""

    run_id: str
    episode_id: int
    state_version: int
    stage: Literal[
        "prepare",
        "baseline",
        "adaptive_training",
        "targeted_refinement",
        "finalized",
        "aborted",
    ]
    used_optimizer_steps: int
    remaining_optimizer_steps: int
    gpu_model: str
    current_checkpoint_id: str
    ref_checkpoint_id: str
    best_checkpoint_id: str
    macro_dice: float
    per_class_metrics: dict[str, dict[str, float]]
    class_trends: dict[str, float]
    train_audit_vs_dev_gap: dict[str, float]
    spatial_error_breakdown: dict[str, dict[str, float]]
    exposure_stats: dict[str, Any]
    ssl_telemetry: dict[str, Any] = Field(default_factory=dict)
    history_summary: list[dict[str, Any]] = Field(default_factory=list)
    causal_memory_hits: list[dict[str, Any]] = Field(default_factory=list)
    organ_conflict_warnings: list[dict[str, Any]] = Field(default_factory=list)


class StageAndBudgetPolicy(BaseModel):
    """Deterministic budget, grace-period, degradation-protection, and stopping rules."""

    check_interval_steps: int = Field(250, gt=0)
    warmup_steps: int = Field(500, ge=0)
    max_optimizer_steps: int = Field(6000, gt=0)
    refinement_reserved_steps: int = Field(1000, ge=0)
    k_min_coverage_steps: int = Field(250, gt=0)
    k_min_response_steps: int = Field(500, gt=0)
    renewal_multipliers: list[int] = Field(default_factory=lambda: [1, 2, 4])
    k_max_steps: int = Field(2000, gt=0)
    protected_classes: list[str] = Field(default_factory=lambda: ["RV", "MLV", "LVC"])
    protection_epsilon_dice: dict[str, float] = Field(
        default_factory=lambda: {"RV": 0.015, "MLV": 0.015, "LVC": 0.015}
    )
    local_patience: int = Field(2, ge=1)
    min_delta_dice: float = Field(0.003, ge=0.0)
    best_selection_min_delta: float | None = Field(None, ge=0.0)
    enable_train_monitor_gap: bool = False
    plateau_gated_refinement: bool = False
    plateau_window_checks: int = Field(2, ge=1)
    plateau_slope_threshold: float = Field(0.005, ge=0.0)
    global_no_progress_limit: int = Field(6, ge=1)
    max_interventions_without_gain: int = Field(3, ge=1)
    adaptive_check_schedule: bool = False
    early_check_interval_steps: int | None = Field(None, gt=0)
    enable_two_tier_eval: bool = False
    fast_probe_max_cases: int = Field(6, ge=1)
    teacher_readiness_gate: bool = False
    teacher_min_macro_dice: float = Field(0.25, ge=0.0, le=1.0)
    teacher_max_mean_entropy: float = Field(0.65, ge=0.0, le=2.0)
    convergence_early_stop: bool = False
    target_reference_dice: float | None = Field(None, ge=0.0, le=1.0)
    early_stop_patience_checks: int = Field(2, ge=1)
    enable_trust_region: bool = False
    max_knob_families_per_step: int = Field(3, ge=1, le=8)
    max_unlabeled_consistency_weight: float | None = Field(None, ge=0.0, le=2.0)
    min_pseudo_label_threshold: float | None = Field(None, ge=0.50, le=0.98)
    max_class_loss_weight: float | None = Field(None, ge=1.0, le=2.5)
    max_class_sampling_weight: float | None = Field(None, ge=1.0, le=5.0)
    max_boundary_emphasis_weight: float | None = Field(None, ge=0.0, le=1.0)
    max_focus_ratio: float | None = Field(None, ge=0.0, le=0.5)
    saturation_dev_dice_threshold: float | None = Field(None, ge=0.0, le=1.0)
    allow_adaptive_encoder_freeze: bool = False
    overfit_gap_freeze_threshold: float | None = Field(None, ge=0.0, le=1.0)
    enable_counterfactual_branching: bool = False
    counterfactual_branch_steps: int = Field(80, ge=1)
    counterfactual_num_candidates: int = Field(2, ge=1, le=4)
    counterfactual_probe_cases: int = Field(8, ge=1)
    use_label_free_dev_proxy: bool = False
    # P0 #1 component ablation switches & zero-leakage shifted-dev audit
    disable_rollback: bool = False
    disable_causal_memory: bool = False
    disable_debate: bool = False
    enable_shifted_dev_audit: bool = False
    # Stage 8D: incremental / continual new-organ anti-forgetting governance
    continual_mode: bool = False
    continual_old_num_classes: int | None = Field(None, ge=1)
    continual_pseudo_threshold: float = Field(0.75, ge=0.0, le=1.0)
    continual_unbiased_ce: bool = True
    extra_method_cards_dir: str | None = None
    max_evolved_cards: int | None = Field(None, ge=0)

    @field_validator("extra_method_cards_dir", mode="before")
    @classmethod
    def _coerce_extra_method_cards_dir(cls, value: Any) -> str | None:
        if value is None:
            return None
        s = str(value).strip()
        return s if s else None

    @property
    def k_min_steps(self) -> int:
        return max(self.k_min_coverage_steps, self.k_min_response_steps)


class ProvenanceManifest(BaseModel):
    """Immutable run provenance connecting code, skills, splits, hardware, and checkpoints."""

    run_id: str
    protocol_id: str
    code_git_hash: str
    skill_version: str
    split_sha256: str
    agent_model: str
    agent_base_url: str
    gpu_models_by_episode: list[dict[str, Any]] = Field(default_factory=list)
    seed: int = 1234
    created_utc: str


def export_all_schemas(output_dir: str | Path) -> dict[str, Path]:
    """Write JSON Schema files for all five core MedAgent contracts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    models: dict[str, type[BaseModel]] = {
        "evaluation_protocol": EvaluationProtocol,
        "observation_packet": ObservationPacket,
        "action_proposal": ActionProposal,
        "stage_and_budget_policy": StageAndBudgetPolicy,
        "provenance_manifest": ProvenanceManifest,
    }
    written: dict[str, Path] = {}
    for name, model in models.items():
        path = out / f"{name}.schema.json"
        path.write_text(
            json.dumps(model.model_json_schema(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        written[name] = path
    return written
