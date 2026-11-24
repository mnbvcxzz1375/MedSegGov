"""Mathematical fast-medium-slow self-evolution engine for MedAgent v4.1."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Literal, Sequence
import uuid

import numpy as np

from medagent.causal_memory import (
    DICT_FIELD_DEFAULTS,
    KNOB_FAMILIES,
    SCALAR_FIELD_DEFAULTS,
    compute_action_delta,
)
from medagent.controller import RuleBasedPlanner, SSLRuleBasedPlanner
from medagent.fingerprint import classify_backbone_paradigm
from medagent.schemas import ActionProposal, ObservationPacket
from medagent.self_improve import REQUIRED_METHOD_CARD_SECTIONS, _discover_run_dirs

PARADIGM_ORDER: tuple[str, ...] = ("cnn", "vit_ssm", "prompt_sam", "diffusion")
ROLE_SLOT_NAMES: tuple[str, ...] = (
    "weakest_classes",
    "stagnant_classes",
    "borderline_classes",
    "strong_classes",
)

_ACTION_SCALAR_BOUNDS: dict[str, tuple[float, float]] = {
    "focus_ratio": (0.0, 0.7),
    "case_hardness_gamma": (0.0, 2.0),
    "min_patient_sampling_floor": (0.05, 1.0),
    "boundary_emphasis_weight": (0.0, 1.0),
    "retain_kl_weight": (0.0, 1.0),
    "lr_scale": (0.25, 1.5),
    "unlabeled_consistency_weight": (0.0, 2.0),
    "bcp_prob": (0.0, 1.0),
    "uncertainty_weight": (0.0, 3.0),
    "ema_decay": (0.90, 0.9999),
    "prompt_bbox_jitter": (0.0, 12.0),
    "prompt_trust_weight": (0.0, 1.0),
}

_ACTION_DICT_BOUNDS: dict[str, tuple[float, float]] = {
    "class_sampling_weights": (0.1, 5.0),
    "class_loss_weights": (0.5, 2.5),
    "pseudo_label_class_thresholds": (0.50, 0.98),
}

_VALID_AUG_PROFILES = ("default", "light_spatial", "strong_contrast", "strong_spatial")
_VALID_SCOPES = ("all", "last_encoder_and_decoder", "decoder_and_heads", "adapter_and_heads")
_VALID_DIFF_MODES = ("uniform", "high_noise_topology", "low_noise_boundary")

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
)


def _obs_to_dict(obs: ObservationPacket | dict[str, Any]) -> dict[str, Any]:
    if isinstance(obs, dict):
        return obs
    if hasattr(obs, "model_dump"):
        return obs.model_dump()
    if hasattr(obs, "to_dict"):
        return obs.to_dict()
    raise TypeError(f"Expected ObservationPacket or dict, got {type(obs).__name__}")


def _clamp(val: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, float(val))))


# ---------------------------------------------------------------------------
# 1. Detrended Net Utility (strictly computed on control_dev)
# ---------------------------------------------------------------------------


def estimate_baseline_gain(
    dev_history: Sequence[float],
    *,
    baseline_ema_decay: float = 0.7,
) -> float:
    """
    Estimate expected baseline per-step Dice climb via EMA of past `control_dev` deltas,
    clamped at >= 0.0 so early free climb is discounted without rewarding stagnation after dips.
    """
    if len(dev_history) < 2:
        return 0.0
    decay = _clamp(float(baseline_ema_decay), 0.0, 1.0)
    deltas = [float(dev_history[i]) - float(dev_history[i - 1]) for i in range(1, len(dev_history))]
    ema = deltas[0]
    for delta in deltas[1:]:
        ema = decay * ema + (1.0 - decay) * delta
    return max(0.0, float(ema))


def explain_detrended_utility(
    dev_history: Sequence[float],
    prev_dice: float,
    next_dice: float,
    *,
    baseline_ema_decay: float = 0.7,
    step_cost_penalty: float = 0.0,
    rollback_penalty: float = 0.01,
    was_rolled_back: bool = False,
) -> dict[str, float]:
    """Return itemized components of detrended net utility computed strictly on `control_dev`."""
    raw_gain = float(next_dice) - float(prev_dice)
    baseline_gain = estimate_baseline_gain(dev_history, baseline_ema_decay=baseline_ema_decay)
    step_pen = max(0.0, float(step_cost_penalty))
    rb_pen = max(0.0, float(rollback_penalty)) if was_rolled_back else 0.0
    net_utility = raw_gain - baseline_gain - step_pen - rb_pen
    return {
        "raw_gain": float(raw_gain),
        "baseline_gain": float(baseline_gain),
        "step_cost_penalty": float(step_pen),
        "rollback_penalty_applied": float(rb_pen),
        "net_utility": float(net_utility),
    }


def compute_detrended_utility(
    dev_history: Sequence[float],
    prev_dice: float,
    next_dice: float,
    *,
    baseline_ema_decay: float = 0.7,
    step_cost_penalty: float = 0.0,
    rollback_penalty: float = 0.01,
    was_rolled_back: bool = False,
) -> float:
    """Compute scalar detrended net utility on `control_dev`."""
    return float(
        explain_detrended_utility(
            dev_history=dev_history,
            prev_dice=prev_dice,
            next_dice=next_dice,
            baseline_ema_decay=baseline_ema_decay,
            step_cost_penalty=step_cost_penalty,
            rollback_penalty=rollback_penalty,
            was_rolled_back=was_rolled_back,
        )["net_utility"]
    )


# ---------------------------------------------------------------------------
# 2. Task-Agnostic State Vectorization & Role-Slot Action Templates
# ---------------------------------------------------------------------------


def _gini_coefficient(values: Sequence[float]) -> float:
    arr = np.asarray([max(0.0, float(v)) for v in values], dtype=np.float64)
    n = arr.size
    if n < 2:
        return 0.0
    total = float(arr.sum())
    if total <= 1e-12:
        return 0.0
    arr_sorted = np.sort(arr)
    idx = np.arange(1, n + 1, dtype=np.float64)
    gini = (2.0 * float(np.sum(idx * arr_sorted))) / (float(n) * total) - float(n + 1) / float(n)
    return _clamp(gini, 0.0, 1.0)


def compute_role_slots(obs: ObservationPacket | dict[str, Any]) -> dict[str, Any]:
    """
    Partition current classes purely by performance rank & recent trend into
    `weakest_classes`, `stagnant_classes`, `borderline_classes`, and `strong_classes`.
    Contains zero hardcoded dataset/organ class names.
    """
    d = _obs_to_dict(obs)
    per_cls = d.get("per_class_metrics") or {}
    trends = d.get("class_trends") or {}

    sorted_cls = sorted(
        per_cls.items(),
        key=lambda kv: (float((kv[1] or {}).get("dice", 0.0)), str(kv[0])),
    )
    ranked = [str(c) for c, _ in sorted_cls]
    n = len(ranked)
    if n == 0:
        return {
            "ranked_classes": [],
            "weakest_classes": [],
            "stagnant_classes": [],
            "borderline_classes": [],
            "strong_classes": [],
            "class_to_primary_role": {},
        }

    if n == 1:
        weakest = list(ranked)
        strong: list[str] = []
        borderline: list[str] = []
    elif n == 2:
        weakest = [ranked[0]]
        d_top = float((per_cls[ranked[1]] or {}).get("dice", 0.0))
        if d_top >= 0.70 or d_top > float((per_cls[ranked[0]] or {}).get("dice", 0.0)) + 0.05:
            strong = [ranked[1]]
            borderline = []
        else:
            strong = []
            borderline = [ranked[1]]
    else:
        k_weak = max(1, n // 3)
        weakest = ranked[:k_weak]
        rem = ranked[k_weak:]
        strong_cand = [
            c
            for idx, c in enumerate(rem)
            if float((per_cls[c] or {}).get("dice", 0.0)) >= 0.78
            or idx >= max(0, len(rem) - max(1, n // 3))
        ]
        strong_set = set(strong_cand)
        strong = [c for c in rem if c in strong_set]
        borderline = [c for c in rem if c not in strong_set]

    stagnant = [
        c
        for c in ranked
        if float(trends.get(c, 0.0) or 0.0) <= 0.005
        and float((per_cls[c] or {}).get("dice", 0.0)) < 0.85
    ]
    if not stagnant:
        stagnant = list(weakest)

    class_to_primary_role: dict[str, str] = {}
    for c in strong:
        class_to_primary_role[c] = "strong_classes"
    for c in borderline:
        class_to_primary_role[c] = "borderline_classes"
    for c in weakest:
        class_to_primary_role[c] = "weakest_classes"

    return {
        "ranked_classes": ranked,
        "weakest_classes": weakest,
        "stagnant_classes": stagnant,
        "borderline_classes": borderline,
        "strong_classes": strong,
        "class_to_primary_role": class_to_primary_role,
    }


def _infer_plateau_streak_from_obs(obs_dict: dict[str, Any]) -> int:
    if "plateau_streak" in obs_dict and obs_dict["plateau_streak"] is not None:
        return max(0, int(obs_dict["plateau_streak"]))
    hist = obs_dict.get("history_summary") or []
    streak = 0
    for item in reversed(hist):
        dec = str(item.get("decision", ""))
        dm = float(item.get("delta_macro_dice", 0.0) or 0.0)
        if dec == "rolled_back" or dm < 0.002:
            streak += 1
        else:
            break
    return streak


class StateVectorizer:
    """
    Task-agnostic fixed-dimension state encoder mapping any `ObservationPacket | dict`
    into a normalized 12-D `np.ndarray` vector and rank-based slot metadata.
    """

    FEATURE_NAMES: tuple[str, ...] = (
        "progress_frac",
        "plateau_streak_norm",
        "macro_dice",
        "weakest_group_gap",
        "train_dev_gap",
        "teacher_readiness",
        "fg_imbalance_gini",
        "paradigm_cnn",
        "paradigm_vit_ssm",
        "paradigm_prompt_sam",
        "paradigm_diffusion",
        "is_ssl",
    )
    DIM: int = len(FEATURE_NAMES)

    def encode(
        self,
        obs: ObservationPacket | dict[str, Any],
        *,
        plateau_streak: int | None = None,
        is_ssl: bool | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        d = _obs_to_dict(obs)
        used = float(d.get("used_optimizer_steps", 0) or 0)
        rem = float(d.get("remaining_optimizer_steps", 0) or 0)
        total = used + rem
        progress_frac = _clamp(used / total, 0.0, 1.0) if total > 0.0 else 0.0

        streak_val = _infer_plateau_streak_from_obs(d) if plateau_streak is None else max(0, int(plateau_streak))
        plateau_streak_norm = _clamp(float(streak_val) / 6.0, 0.0, 1.0)

        macro_dice = _clamp(float(d.get("macro_dice", 0.0) or 0.0), 0.0, 1.0)

        per_cls = d.get("per_class_metrics") or {}
        dices = sorted(float((v or {}).get("dice", 0.0) or 0.0) for v in per_cls.values())
        if len(dices) >= 2:
            k = max(1, len(dices) // 3)
            weakest_group_gap = _clamp(
                (sum(dices[-k:]) / float(k)) - (sum(dices[:k]) / float(k)),
                0.0,
                1.0,
            )
        else:
            weakest_group_gap = 0.0

        gap_vals = [float(v) for v in (d.get("train_audit_vs_dev_gap") or {}).values()]
        train_dev_gap = _clamp(sum(gap_vals) / float(len(gap_vals)), -1.0, 1.0) if gap_vals else 0.0

        ssl_tel = d.get("ssl_telemetry") or {}
        exp = d.get("exposure_stats") or {}
        if is_ssl is not None:
            resolved_ssl = bool(is_ssl)
        elif ssl_tel:
            resolved_ssl = ssl_tel.get("ssl_enabled", True) is not False
        elif "is_ssl" in exp and exp["is_ssl"] is not None:
            resolved_ssl = bool(exp["is_ssl"])
        else:
            resolved_ssl = False

        if resolved_ssl:
            mean_ent = float(ssl_tel.get("mean_entropy", 0.5) or 0.5)
            teacher_readiness = _clamp(
                0.5 * _clamp(macro_dice / 0.6, 0.0, 1.0) + 0.5 * _clamp(1.0 - mean_ent, 0.0, 1.0),
                0.0,
                1.0,
            )
        else:
            teacher_readiness = macro_dice

        shares_map = ssl_tel.get("pred_voxel_share_by_class") or exp.get("per_class_voxel_fractions") or {}
        if shares_map and sum(max(0.0, float(v)) for v in shares_map.values()) > 1e-9:
            fg_imbalance_gini = _gini_coefficient(list(shares_map.values()))
        else:
            fg_imbalance_gini = 0.0

        backbone = str(exp.get("backbone") or d.get("backbone") or "segresnet")
        paradigm = classify_backbone_paradigm(backbone)
        paradigm_onehot = [1.0 if paradigm == p_name else 0.0 for p_name in PARADIGM_ORDER]

        vec = np.asarray(
            [
                progress_frac,
                plateau_streak_norm,
                macro_dice,
                weakest_group_gap,
                train_dev_gap,
                teacher_readiness,
                fg_imbalance_gini,
                *paradigm_onehot,
                1.0 if resolved_ssl else 0.0,
            ],
            dtype=np.float32,
        )

        role_slots = compute_role_slots(d)
        metadata: dict[str, Any] = {
            "feature_names": self.FEATURE_NAMES,
            "feature_dict": {
                fname: round(float(vec[idx]), 6) for idx, fname in enumerate(self.FEATURE_NAMES)
            },
            "paradigm": paradigm,
            "backbone": backbone,
            "stage": str(d.get("stage", "adaptive_training")),
            "is_ssl": resolved_ssl,
            "num_classes": len(per_cls),
            "plateau_streak": int(streak_val),
            "ranked_classes": role_slots["ranked_classes"],
            "role_slots": {
                slot: role_slots[slot] for slot in ROLE_SLOT_NAMES
            },
        }
        return vec, metadata

    def vectorize(
        self,
        obs: ObservationPacket | dict[str, Any],
        *,
        plateau_streak: int | None = None,
        is_ssl: bool | None = None,
    ) -> np.ndarray:
        vec, _ = self.encode(obs, plateau_streak=plateau_streak, is_ssl=is_ssl)
        return vec

    @staticmethod
    def cosine_similarity(vec_a: Sequence[float] | np.ndarray, vec_b: Sequence[float] | np.ndarray) -> float:
        a = np.asarray(vec_a, dtype=np.float64)
        b = np.asarray(vec_b, dtype=np.float64)
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na <= 1e-12 or nb <= 1e-12:
            return 0.0
        return _clamp(float(np.dot(a, b) / (na * nb)), -1.0, 1.0)


def abstract_action_to_template(
    action_delta: dict[str, Any] | ActionProposal,
    obs: ObservationPacket | dict[str, Any],
) -> dict[str, Any]:
    """
    Abstract class-specific action knobs into rank/role-slot templates
    (`weakest_classes`, `stagnant_classes`, `borderline_classes`, `strong_classes`)
    with zero dataset/organ class names.
    """
    act_dict = (
        action_delta.model_dump()
        if hasattr(action_delta, "model_dump")
        else dict(action_delta)
    )
    obs_dict = _obs_to_dict(obs)
    slots = compute_role_slots(obs_dict)
    cls_to_role = slots["class_to_primary_role"]
    stagnant_set = set(slots["stagnant_classes"])

    scalar_knobs: dict[str, Any] = {}
    for fname, default_val in SCALAR_FIELD_DEFAULTS.items():
        if fname in act_dict:
            val = act_dict[fname]
            if isinstance(default_val, str):
                scalar_knobs[fname] = str(val)
            elif isinstance(default_val, int) and not isinstance(default_val, bool):
                scalar_knobs[fname] = int(val)
            else:
                scalar_knobs[fname] = round(float(val), 6)

    slot_knobs: dict[str, dict[str, float]] = {}
    for fname, default_val in DICT_FIELD_DEFAULTS.items():
        raw_map = act_dict.get(fname)
        if not isinstance(raw_map, dict) or not raw_map:
            continue
        buckets: dict[str, list[float]] = {slot: [] for slot in ROLE_SLOT_NAMES}
        for cname, raw_val in raw_map.items():
            f_val = float(raw_val)
            primary_role = cls_to_role.get(str(cname), "weakest_classes")
            buckets[primary_role].append(f_val)
            if str(cname) in stagnant_set and primary_role != "strong_classes":
                if abs(f_val - default_val) > 1e-6:
                    buckets["stagnant_classes"].append(f_val)

        slot_summary: dict[str, float] = {}
        for slot in ROLE_SLOT_NAMES:
            vals = buckets[slot]
            if vals:
                mean_v = float(sum(vals) / len(vals))
                if abs(mean_v - default_val) > 1e-6 or slot in ("weakest_classes", "strong_classes"):
                    slot_summary[slot] = round(mean_v, 6)
        if slot_summary:
            slot_knobs[fname] = slot_summary

    modified_families = sorted(
        {
            fam
            for fam, fields in KNOB_FAMILIES.items()
            if any((k in scalar_knobs or k in slot_knobs) for k in fields)
        }
    )

    return {
        "action_type": str(act_dict.get("action_type", "update_policy")),
        "scalar_knobs": scalar_knobs,
        "slot_knobs": slot_knobs,
        "modified_families": modified_families,
        "source_num_classes": len(obs_dict.get("per_class_metrics") or {}),
    }


def instantiate_template_for_obs(
    template: dict[str, Any],
    obs: ObservationPacket | dict[str, Any],
    *,
    protocol: Any | None = None,
    focus_target_classes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """
    Bind a task-agnostic role-slot template to the target dataset's `per_class_metrics`
    keys (and optional `focus_target_classes`), strictly clamped inside `ActionProposal` bounds.
    """
    obs_dict = _obs_to_dict(obs)
    per_cls = dict(obs_dict.get("per_class_metrics") or {})
    if protocol is not None and getattr(protocol, "class_names", None):
        for cname in protocol.class_names.values():
            if str(cname) not in per_cls:
                per_cls[str(cname)] = {"dice": float(obs_dict.get("macro_dice", 0.0) or 0.0)}
    if not per_cls:
        per_cls = {"Foreground": {"dice": float(obs_dict.get("macro_dice", 0.0) or 0.0)}}

    obs_enriched = dict(obs_dict)
    obs_enriched["per_class_metrics"] = per_cls
    slots = compute_role_slots(obs_enriched)
    all_classes = slots["ranked_classes"]

    req_focus = list(focus_target_classes) if focus_target_classes is not None else list(template.get("focus_target_classes") or [])
    valid_focus = [str(c) for c in req_focus if str(c) in per_cls]

    scalar_knobs = dict(template.get("scalar_knobs") or {})
    slot_knobs = dict(template.get("slot_knobs") or {})

    stage = str(obs_dict.get("stage", "adaptive_training"))
    action_type = str(template.get("action_type", "update_policy"))
    if action_type == "stop_training" and int(obs_dict.get("remaining_optimizer_steps", 0) or 0) > 0:
        action_type = "update_policy"
    if action_type == "enter_refinement" and stage == "targeted_refinement":
        action_type = "update_policy"
    if action_type not in ("keep_current", "update_policy", "enter_refinement", "stop_training"):
        action_type = "update_policy"

    # Build bounded scalar parameters
    params: dict[str, Any] = dict(SCALAR_FIELD_DEFAULTS)
    for fname, raw_v in scalar_knobs.items():
        if fname not in params:
            continue
        if fname == "augmentation_profile":
            params[fname] = str(raw_v) if str(raw_v) in _VALID_AUG_PROFILES else "default"
        elif fname == "trainable_scope":
            params[fname] = str(raw_v) if str(raw_v) in _VALID_SCOPES else "all"
        elif fname == "diffusion_timestep_mode":
            params[fname] = str(raw_v) if str(raw_v) in _VALID_DIFF_MODES else "uniform"
        elif fname == "prompt_bbox_jitter":
            lo, hi = _ACTION_SCALAR_BOUNDS[fname]
            params[fname] = int(round(_clamp(float(raw_v), lo, hi)))
        elif fname in _ACTION_SCALAR_BOUNDS:
            lo, hi = _ACTION_SCALAR_BOUNDS[fname]
            params[fname] = round(_clamp(float(raw_v), lo, hi), 6)

    if stage != "targeted_refinement":
        params["trainable_scope"] = "all"
        params["retain_kl_weight"] = 0.0

    # Bind dict knobs via role slots in ascending priority order
    slot_priority = ("strong_classes", "borderline_classes", "stagnant_classes", "weakest_classes")
    for fname, default_val in DICT_FIELD_DEFAULTS.items():
        lo, hi = _ACTION_DICT_BOUNDS[fname]
        cls_map = {cname: float(default_val) for cname in all_classes}
        slot_spec = slot_knobs.get(fname) or {}
        for slot_name in slot_priority:
            if slot_name not in slot_spec:
                continue
            val = round(_clamp(float(slot_spec[slot_name]), lo, hi), 6)
            for cname in slots.get(slot_name, []):
                if cname in cls_map:
                    cls_map[cname] = val
        if valid_focus:
            focus_val = slot_spec.get("weakest_classes", slot_spec.get("stagnant_classes"))
            if focus_val is not None:
                clamped_fv = round(_clamp(float(focus_val), lo, hi), 6)
                for cname in valid_focus:
                    cls_map[cname] = clamped_fv
        params[fname] = cls_map

    target_classes = valid_focus if valid_focus else list(slots["weakest_classes"])
    protected_classes = [c for c in slots["strong_classes"] if c not in target_classes]
    if not protected_classes:
        protected_classes = [c for c in all_classes if c not in target_classes]

    protocol_id = (
        str(protocol.protocol_id)
        if protocol is not None and getattr(protocol, "protocol_id", None)
        else str(obs_dict.get("evaluation_protocol_id", "default_protocol"))
    )

    proposal_dict: dict[str, Any] = {
        "run_id": str(obs_dict.get("run_id", "run")),
        "episode_id": max(0, int(obs_dict.get("episode_id", 0) or 0)),
        "expected_state_version": max(0, int(obs_dict.get("state_version", 0) or 0)),
        "parent_checkpoint_id": str(obs_dict.get("current_checkpoint_id", "ckpt_0")),
        "evaluation_protocol_id": protocol_id,
        "action_id": f"evol-{uuid.uuid4().hex[:8]}",
        "action_type": action_type,
        **params,
        "diagnosis": {
            "facts": [
                f"Macro Dice={float(obs_dict.get('macro_dice', 0.0) or 0.0):.4f}; weakest slot={target_classes[:3]}",
                f"Role-slot template bound for stage={stage} across {len(all_classes)} classes",
            ],
            "hypothesis": (
                f"Applying task-agnostic role-slot prior to weakest classes {target_classes[:3]} "
                f"while preserving protected classes {protected_classes[:3]} improves control_dev Dice."
            ),
            "target_classes": target_classes,
            "protected_classes": protected_classes,
            "evidence_refs": [f"episode:{int(obs_dict.get('episode_id', 0) or 0)}"],
        },
    }
    validated = ActionProposal.model_validate(proposal_dict)
    return validated.model_dump()


# ---------------------------------------------------------------------------
# 3. Fast-Medium-Slow CausalExperienceStore
# ---------------------------------------------------------------------------


_CATEGORICAL_SCALAR_KEYS: tuple[str, ...] = (
    "augmentation_profile",
    "trainable_scope",
    "diffusion_timestep_mode",
)


def _progress_phase_bucket(progress_frac: float | None) -> str:
    """Discretize normalized training progress into quartiles (`q1`..`q4`)."""
    if progress_frac is None:
        p = 0.0
    else:
        try:
            p = float(progress_frac)
        except (TypeError, ValueError):
            p = 0.0
    if not math.isfinite(p):
        p = 0.0
    p = _clamp(p, 0.0, 1.0)
    if p < 0.25:
        return "q1"
    if p < 0.50:
        return "q2"
    if p < 0.75:
        return "q3"
    return "q4"


def _canonical_template_signature(
    paradigm: str,
    is_ssl: bool,
    stage: str,
    role_slot_template: dict[str, Any],
    progress_frac: float | None = None,
) -> str:
    payload = {
        "paradigm": str(paradigm),
        "is_ssl": bool(is_ssl),
        "stage": str(stage),
        "progress_phase": _progress_phase_bucket(progress_frac),
        "action_type": str(role_slot_template.get("action_type", "update_policy")),
        "modified_families": sorted(role_slot_template.get("modified_families") or []),
    }
    raw = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _merge_role_slot_templates(
    old_tpl: dict[str, Any],
    new_tpl: dict[str, Any],
    w_old: float,
    *,
    prefer_new_categorical: bool = False,
) -> dict[str, Any]:
    """
    Merge two role-slot templates into a bounded centroid without mutating either input.
    Numeric knobs are weighted-averaged with `w_old` against `1.0` using schema defaults
    when a knob or slot is absent on one side.
    """
    old_copy = copy.deepcopy(old_tpl)
    new_copy = copy.deepcopy(new_tpl)
    w = max(0.0, float(w_old))
    if not math.isfinite(w):
        w = 0.0

    merged: dict[str, Any] = copy.deepcopy(old_copy)
    merged["action_type"] = str(
        old_copy.get("action_type") or new_copy.get("action_type") or "update_policy"
    )
    old_fams = [str(f) for f in (old_copy.get("modified_families") or [])]
    new_fams = [str(f) for f in (new_copy.get("modified_families") or [])]
    merged["modified_families"] = sorted(set(old_fams) | set(new_fams))

    old_focus = [str(c) for c in (old_copy.get("focus_target_classes") or [])]
    new_focus = [str(c) for c in (new_copy.get("focus_target_classes") or [])]
    if old_focus:
        merged["focus_target_classes"] = old_focus
    elif new_focus:
        merged["focus_target_classes"] = new_focus

    old_scalar = dict(old_copy.get("scalar_knobs") or {})
    new_scalar = dict(new_copy.get("scalar_knobs") or {})
    merged_scalar: dict[str, Any] = {}
    for k in sorted(old_scalar.keys() | new_scalar.keys()):
        if k in _CATEGORICAL_SCALAR_KEYS:
            if k in new_scalar and (prefer_new_categorical or k not in old_scalar):
                merged_scalar[k] = str(new_scalar[k])
            elif k in old_scalar:
                merged_scalar[k] = str(old_scalar[k])
            continue

        default_val = SCALAR_FIELD_DEFAULTS.get(k, 0.0)
        if isinstance(default_val, str):
            if k in new_scalar and (prefer_new_categorical or k not in old_scalar):
                merged_scalar[k] = str(new_scalar[k])
            elif k in old_scalar:
                merged_scalar[k] = str(old_scalar[k])
            continue

        v_old = float(old_scalar[k]) if k in old_scalar else float(default_val)
        v_new = float(new_scalar[k]) if k in new_scalar else float(default_val)
        blended = (v_old * w + v_new) / (w + 1.0)
        if k in _ACTION_SCALAR_BOUNDS:
            lo, hi = _ACTION_SCALAR_BOUNDS[k]
            blended = _clamp(blended, lo, hi)
        if k == "prompt_bbox_jitter":
            merged_scalar[k] = int(round(blended))
        else:
            merged_scalar[k] = round(blended, 6)
    merged["scalar_knobs"] = merged_scalar

    old_slots = dict(old_copy.get("slot_knobs") or {})
    new_slots = dict(new_copy.get("slot_knobs") or {})
    merged_slots: dict[str, dict[str, float]] = {}
    for fname in sorted(old_slots.keys() | new_slots.keys()):
        old_map = old_slots.get(fname)
        new_map = new_slots.get(fname)
        old_map_d = dict(old_map) if isinstance(old_map, dict) else {}
        new_map_d = dict(new_map) if isinstance(new_map, dict) else {}
        default_slot = float(DICT_FIELD_DEFAULTS.get(fname, 1.0))
        merged_map: dict[str, float] = {}
        for slot_name in sorted(old_map_d.keys() | new_map_d.keys()):
            v_old = float(old_map_d[slot_name]) if slot_name in old_map_d else default_slot
            v_new = float(new_map_d[slot_name]) if slot_name in new_map_d else default_slot
            blended = (v_old * w + v_new) / (w + 1.0)
            if fname in _ACTION_DICT_BOUNDS:
                lo, hi = _ACTION_DICT_BOUNDS[fname]
                blended = _clamp(blended, lo, hi)
            merged_map[str(slot_name)] = round(blended, 6)
        if merged_map:
            merged_slots[str(fname)] = merged_map
    merged["slot_knobs"] = merged_slots
    return merged


@dataclass
class EvolvingSkillTemplate:
    """Fast-medium-slow experience node tracking detrended utility, rollbacks, and lifecycle status."""

    template_id: str
    state_vector: list[float]
    paradigm: str
    is_ssl: bool
    stage: str
    role_slot_template: dict[str, Any]
    status: Literal["CANDIDATE", "PROVEN", "BLOCKED"] = "CANDIDATE"
    evidence_count: int = 0
    win_count: int = 0
    rollback_count: int = 0
    consecutive_rollbacks: int = 0
    mean_detrended_utility: float = 0.0
    m2_utility: float = 0.0
    source_run_ids: list[str] = field(default_factory=list)
    modified_families: list[str] = field(default_factory=list)
    last_rollback_reason: str = ""
    seen_run_episodes: list[str] = field(default_factory=list)
    causal_evidence_type: str = "observational_detrended"
    counterfactual_evidence_count: int = 0
    counterfactual_win_count: int = 0
    mean_counterfactual_ate: float = 0.0
    last_seen_seq: int = 0

    @property
    def variance(self) -> float:
        if self.evidence_count < 2:
            return 0.0
        return max(0.0, float(self.m2_utility) / float(self.evidence_count - 1))

    @property
    def std(self) -> float:
        return math.sqrt(self.variance)

    def lcb(self, z: float = 1.0) -> float:
        if self.evidence_count <= 0:
            return 0.0
        se = math.sqrt(self.variance / float(self.evidence_count))
        return float(self.mean_detrended_utility - float(z) * se)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvolvingSkillTemplate":
        status_raw = str(data.get("status", "CANDIDATE"))
        if status_raw not in ("CANDIDATE", "PROVEN", "BLOCKED"):
            status_raw = "CANDIDATE"
        return cls(
            template_id=str(data["template_id"]),
            state_vector=[float(v) for v in (data.get("state_vector") or [])],
            paradigm=str(data.get("paradigm", "cnn")),
            is_ssl=bool(data.get("is_ssl", False)),
            stage=str(data.get("stage", "adaptive_training")),
            role_slot_template=dict(data.get("role_slot_template") or {}),
            status=status_raw,  # type: ignore[arg-type]
            evidence_count=int(data.get("evidence_count", 0)),
            win_count=int(data.get("win_count", 0)),
            rollback_count=int(data.get("rollback_count", 0)),
            consecutive_rollbacks=int(data.get("consecutive_rollbacks", 0)),
            mean_detrended_utility=float(data.get("mean_detrended_utility", 0.0)),
            m2_utility=float(data.get("m2_utility", 0.0)),
            source_run_ids=[str(x) for x in (data.get("source_run_ids") or [])],
            modified_families=[str(x) for x in (data.get("modified_families") or [])],
            last_rollback_reason=str(data.get("last_rollback_reason", "")),
            seen_run_episodes=[str(x) for x in (data.get("seen_run_episodes") or [])],
            causal_evidence_type=str(
                data.get("causal_evidence_type", "observational_detrended")
            ),
            counterfactual_evidence_count=int(data.get("counterfactual_evidence_count", 0)),
            counterfactual_win_count=int(data.get("counterfactual_win_count", 0)),
            mean_counterfactual_ate=float(data.get("mean_counterfactual_ate", 0.0)),
            last_seen_seq=int(data.get("last_seen_seq", 0)),
        )


ExperienceNode = EvolvingSkillTemplate


class CausalExperienceStore:
    """
    Stores task-agnostic `EvolvingSkillTemplate` nodes with detrended utility scoring,
    Welford variance tracking, consecutive-rollback blocking, and UCB prior retrieval.
    """

    def __init__(
        self,
        nodes: Sequence[EvolvingSkillTemplate] | None = None,
        *,
        promote_min_evidence: int = 2,
        promote_min_utility: float = 0.0,
        lcb_z: float = 1.0,
        merge_sim_threshold: float = 0.85,
        baseline_ema_decay: float = 0.7,
        rollback_penalty: float = 0.01,
        min_signal_delta: float = 0.0,
        max_nodes_per_branch: int | None = None,
        staleness_decay_lambda: float = 0.0,
        max_seq: int | None = None,
    ) -> None:
        self.nodes: list[EvolvingSkillTemplate] = list(nodes or [])
        self.promote_min_evidence = max(1, int(promote_min_evidence))
        self.promote_min_utility = float(promote_min_utility)
        self.lcb_z = float(lcb_z)
        self.merge_sim_threshold = float(merge_sim_threshold)
        self.baseline_ema_decay = float(baseline_ema_decay)
        self.rollback_penalty = float(rollback_penalty)
        self.min_signal_delta = max(0.0, float(min_signal_delta))
        self.max_nodes_per_branch = (
            max(0, int(max_nodes_per_branch)) if max_nodes_per_branch is not None else None
        )
        self.staleness_decay_lambda = max(0.0, float(staleness_decay_lambda))
        node_max_seq = max((int(n.last_seen_seq) for n in self.nodes), default=0)
        self.max_seq = max(int(max_seq or 0), node_max_seq)
        self.vectorizer = StateVectorizer()

    def _find_node(
        self,
        *,
        template_id: str | None,
        state_vec: np.ndarray,
        paradigm: str,
        is_ssl: bool,
        stage: str,
        role_slot_template: dict[str, Any],
    ) -> EvolvingSkillTemplate | None:
        if template_id:
            for node in self.nodes:
                if node.template_id == template_id:
                    return node
        p_new = float(state_vec[0]) if len(state_vec) > 0 else 0.0
        sig_new = _canonical_template_signature(
            paradigm, is_ssl, stage, role_slot_template, progress_frac=p_new
        )
        best_node: EvolvingSkillTemplate | None = None
        best_sim = -1.0
        for node in self.nodes:
            if node.paradigm != paradigm or node.is_ssl != is_ssl or node.stage != stage:
                continue
            p_old = float(node.state_vector[0]) if node.state_vector else 0.0
            sig_old = _canonical_template_signature(
                node.paradigm,
                node.is_ssl,
                node.stage,
                node.role_slot_template,
                progress_frac=p_old,
            )
            if sig_old != sig_new:
                continue
            sim = self.vectorizer.cosine_similarity(state_vec, node.state_vector)
            if sim >= self.merge_sim_threshold and sim > best_sim:
                best_sim = sim
                best_node = node
        return best_node

    def record_outcome(
        self,
        obs: ObservationPacket | dict[str, Any],
        action_delta_or_template: dict[str, Any] | ActionProposal,
        prev_dice: float,
        next_dice: float,
        dev_history: Sequence[float],
        *,
        was_rolled_back: bool = False,
        rollback_reason: str = "",
        source_run_id: str = "",
        episode_id: int | None = None,
        plateau_streak: int | None = None,
        template_id: str | None = None,
        step_cost_penalty: float = 0.0,
    ) -> EvolvingSkillTemplate:
        """
        Compute detrended net utility on `control_dev`, update/merge an `EvolvingSkillTemplate`,
        and enforce CANDIDATE -> PROVEN / BLOCKED lifecycle transitions.
        """
        obs_dict = _obs_to_dict(obs)
        state_vec, meta = self.vectorizer.encode(obs_dict, plateau_streak=plateau_streak)

        if (
            isinstance(action_delta_or_template, dict)
            and "slot_knobs" in action_delta_or_template
            and "scalar_knobs" in action_delta_or_template
        ):
            tpl = copy.deepcopy(action_delta_or_template)
        else:
            tpl = abstract_action_to_template(action_delta_or_template, obs_dict)

        utility = compute_detrended_utility(
            dev_history=dev_history,
            prev_dice=prev_dice,
            next_dice=next_dice,
            baseline_ema_decay=self.baseline_ema_decay,
            step_cost_penalty=step_cost_penalty,
            rollback_penalty=self.rollback_penalty,
            was_rolled_back=was_rolled_back,
        )

        run_ep_key = f"{source_run_id}:{int(episode_id)}" if (source_run_id and episode_id is not None) else ""
        node = self._find_node(
            template_id=template_id,
            state_vec=state_vec,
            paradigm=meta["paradigm"],
            is_ssl=meta["is_ssl"],
            stage=meta["stage"],
            role_slot_template=tpl,
        )

        if node is None:
            sig = _canonical_template_signature(
                meta["paradigm"],
                meta["is_ssl"],
                meta["stage"],
                tpl,
                progress_frac=(float(state_vec[0]) if len(state_vec) > 0 else 0.0),
            )
            tid = template_id or f"tpl_{meta['paradigm']}_{sig[:8]}_{len(self.nodes) + 1:03d}"
            stored_tpl = copy.deepcopy(tpl)
            node = EvolvingSkillTemplate(
                template_id=tid,
                state_vector=[round(float(v), 6) for v in state_vec.tolist()],
                paradigm=meta["paradigm"],
                is_ssl=bool(meta["is_ssl"]),
                stage=meta["stage"],
                role_slot_template=stored_tpl,
                modified_families=list(stored_tpl.get("modified_families") or []),
            )
            self.nodes.append(node)
        elif run_ep_key and run_ep_key in node.seen_run_episodes:
            return node
        else:
            # Update running centroid of state_vector and role_slot_template
            w_old = float(node.evidence_count)
            old_v = np.asarray(node.state_vector, dtype=np.float64)
            if old_v.shape == state_vec.shape and w_old > 0.0:
                merged_v = (old_v * w_old + state_vec.astype(np.float64)) / (w_old + 1.0)
                node.state_vector = [round(float(v), 6) for v in merged_v.tolist()]
            if w_old > 0.0:
                node.role_slot_template = _merge_role_slot_templates(
                    node.role_slot_template,
                    tpl,
                    w_old,
                    prefer_new_categorical=(utility > node.mean_detrended_utility),
                )
                node.modified_families = list(
                    node.role_slot_template.get("modified_families") or node.modified_families
                )

        if run_ep_key and run_ep_key not in node.seen_run_episodes:
            node.seen_run_episodes.append(run_ep_key)
        if source_run_id and source_run_id not in node.source_run_ids:
            node.source_run_ids.append(source_run_id)
        self.max_seq += 1
        node.last_seen_seq = int(self.max_seq)

        # Welford online mean & M2 variance update
        n = node.evidence_count + 1
        delta = utility - node.mean_detrended_utility
        node.mean_detrended_utility += delta / float(n)
        delta2 = utility - node.mean_detrended_utility
        node.m2_utility += delta * delta2
        node.evidence_count = n

        if was_rolled_back:
            node.rollback_count += 1
            node.consecutive_rollbacks += 1
            if rollback_reason:
                node.last_rollback_reason = str(rollback_reason)
            if node.consecutive_rollbacks >= 2:
                node.status = "BLOCKED"
        else:
            node.consecutive_rollbacks = 0
            if utility > 0.0:
                node.win_count += 1

        if node.status != "BLOCKED":
            if (
                node.evidence_count >= self.promote_min_evidence
                and node.mean_detrended_utility > self.promote_min_utility
                and node.lcb(self.lcb_z) > 0.0
            ):
                node.status = "PROVEN"
            elif node.status == "PROVEN" and node.mean_detrended_utility <= self.promote_min_utility:
                node.status = "CANDIDATE"

        return node

    def record_counterfactual_outcome(
        self,
        obs: ObservationPacket | dict[str, Any],
        action_proposal: ActionProposal | dict[str, Any],
        ate: float,
        *,
        control_score: float,
        candidate_score: float,
        source_run_id: str,
        episode_id: int,
        min_promote_ate: float = 0.002,
    ) -> EvolvingSkillTemplate:
        """
        Record a same-state paired counterfactual micro-branch outcome (`ate = candidate - control`),
        deduplicated by `run_id:ep`, and promote CANDIDATE -> PROVEN once counterfactual win
        evidence and mean ATE clear `min_promote_ate` with zero rollbacks.
        """
        ate_val = float(ate)
        ctrl_val = float(control_score)
        cand_val = float(candidate_score)
        if not (math.isfinite(ate_val) and math.isfinite(ctrl_val) and math.isfinite(cand_val)):
            raise ValueError("Counterfactual scores and ATE must be finite numbers")

        obs_dict = _obs_to_dict(obs)
        state_vec, meta = self.vectorizer.encode(obs_dict)

        if (
            isinstance(action_proposal, dict)
            and "slot_knobs" in action_proposal
            and "scalar_knobs" in action_proposal
        ):
            tpl = copy.deepcopy(action_proposal)
        else:
            act_type = (
                str(action_proposal.action_type)
                if hasattr(action_proposal, "action_type")
                else str(action_proposal.get("action_type", "update_policy"))
            )
            delta_map, _ = compute_action_delta({}, action_proposal)
            action_payload = dict(delta_map)
            action_payload["action_type"] = act_type
            tpl = abstract_action_to_template(action_payload, obs_dict)

        run_ep_key = (
            f"{source_run_id}:{int(episode_id)}"
            if (source_run_id and episode_id is not None)
            else ""
        )
        node = self._find_node(
            template_id=None,
            state_vec=state_vec,
            paradigm=meta["paradigm"],
            is_ssl=meta["is_ssl"],
            stage=meta["stage"],
            role_slot_template=tpl,
        )

        if node is None:
            sig = _canonical_template_signature(
                meta["paradigm"],
                meta["is_ssl"],
                meta["stage"],
                tpl,
                progress_frac=(float(state_vec[0]) if len(state_vec) > 0 else 0.0),
            )
            tid = f"tpl_{meta['paradigm']}_{sig[:8]}_{len(self.nodes) + 1:03d}"
            stored_tpl = copy.deepcopy(tpl)
            node = EvolvingSkillTemplate(
                template_id=tid,
                state_vector=[round(float(v), 6) for v in state_vec.tolist()],
                paradigm=meta["paradigm"],
                is_ssl=bool(meta["is_ssl"]),
                stage=meta["stage"],
                role_slot_template=stored_tpl,
                modified_families=list(stored_tpl.get("modified_families") or []),
            )
            self.nodes.append(node)
        elif run_ep_key and run_ep_key in node.seen_run_episodes:
            return node
        else:
            w_old = float(max(node.evidence_count, node.counterfactual_evidence_count))
            old_v = np.asarray(node.state_vector, dtype=np.float64)
            if old_v.shape == state_vec.shape and w_old > 0.0:
                merged_v = (old_v * w_old + state_vec.astype(np.float64)) / (w_old + 1.0)
                node.state_vector = [round(float(v), 6) for v in merged_v.tolist()]
            if w_old > 0.0:
                node.role_slot_template = _merge_role_slot_templates(
                    node.role_slot_template,
                    tpl,
                    w_old,
                    prefer_new_categorical=(ate_val > node.mean_counterfactual_ate),
                )
                node.modified_families = list(
                    node.role_slot_template.get("modified_families") or node.modified_families
                )

        if run_ep_key and run_ep_key not in node.seen_run_episodes:
            node.seen_run_episodes.append(run_ep_key)
        if source_run_id and source_run_id not in node.source_run_ids:
            node.source_run_ids.append(source_run_id)
        self.max_seq += 1
        node.last_seen_seq = int(self.max_seq)

        # Incremental running mean for counterfactual paired ATE
        cf_n = node.counterfactual_evidence_count + 1
        cf_delta = ate_val - node.mean_counterfactual_ate
        node.mean_counterfactual_ate += cf_delta / float(cf_n)
        node.counterfactual_evidence_count = cf_n
        if ate_val > 0.0:
            node.counterfactual_win_count += 1
        node.causal_evidence_type = "counterfactual_paired"

        # Synchronize Welford utility statistics so UCB retrieval and Reflector remain consistent
        n = node.evidence_count + 1
        u_delta = ate_val - node.mean_detrended_utility
        node.mean_detrended_utility += u_delta / float(n)
        u_delta2 = ate_val - node.mean_detrended_utility
        node.m2_utility += u_delta * u_delta2
        node.evidence_count = n
        if ate_val > 0.0:
            node.win_count += 1
        node.consecutive_rollbacks = 0

        if node.status != "BLOCKED":
            if (
                node.counterfactual_win_count >= 1
                and node.mean_counterfactual_ate >= float(min_promote_ate)
                and node.rollback_count == 0
            ):
                node.status = "PROVEN"
            elif (
                node.status == "PROVEN"
                and node.mean_counterfactual_ate < float(min_promote_ate)
            ):
                node.status = "CANDIDATE"

        return node

    def _should_skip_trivial_perturbation(
        self,
        *,
        eff_delta: float,
        was_rolled_back: bool,
        prev_dice: float,
        next_dice: float,
        dev_history: Sequence[float],
    ) -> bool:
        """Gate trivial non-rollback perturbations whose raw and detrended signal fall below `eff_delta`."""
        if eff_delta <= 0.0 or was_rolled_back:
            return False
        if abs(float(next_dice) - float(prev_dice)) >= eff_delta:
            return False
        utility = compute_detrended_utility(
            dev_history=dev_history,
            prev_dice=prev_dice,
            next_dice=next_dice,
            baseline_ema_decay=self.baseline_ema_decay,
            rollback_penalty=self.rollback_penalty,
            was_rolled_back=False,
        )
        return abs(float(utility)) < eff_delta

    def consolidate_from_run(
        self,
        run_dir: str | Path,
        *,
        min_signal_delta: float | None = None,
    ) -> int:
        """
        Safely consolidate completed MedAgent run artifacts (`run_state.json`,
        `history_store.json`, optional `decision_replay.jsonl`) strictly using `control_dev`
        history (never `sealed_test`). Returns number of newly recorded outcomes.
        """
        eff_delta = (
            self.min_signal_delta
            if min_signal_delta is None
            else max(0.0, float(min_signal_delta))
        )
        rdir = Path(run_dir)
        rs_path = rdir / "run_state.json"
        if not rs_path.is_file():
            return 0
        run_state = json.loads(rs_path.read_text(encoding="utf-8"))
        hist_path = rdir / "history_store.json"
        history_store = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.is_file() else {}

        source_run_id = str(run_state.get("run_id") or rdir.name)
        segment_logs = list(run_state.get("segment_logs") or [])
        if not segment_logs:
            return 0
        seg_by_ep = {int(s["episode_id"]): s for s in segment_logs if "episode_id" in s}

        # Build strictly non-rollback control_dev Dice timeline indexed by episode_id
        dev_history_by_ep: dict[int, list[float]] = {}
        running_dev: list[float] = []
        for s in sorted(segment_logs, key=lambda x: int(x.get("episode_id", 0))):
            ep_s = int(s.get("episode_id", 0))
            if s.get("controller_decision") != "rollback_triggered":
                running_dev.append(float(s.get("macro_dice", 0.0)))
            dev_history_by_ep[ep_s] = list(running_dev)

        replay_path = rdir / "decision_replay.jsonl"
        hist_entries = list(history_store.get("entries") or [])
        hist_by_ep = {int(h["episode_id"]): h for h in hist_entries if "episode_id" in h}

        recorded_count = 0
        if replay_path.is_file():
            last_safe_policy: dict[str, Any] = {}
            replay_records: list[dict[str, Any]] = []
            for ln in replay_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    replay_records.append(json.loads(ln))
            replay_records.sort(key=lambda rec: int(rec.get("episode_id", 0)))

            for rec in replay_records:
                ep = int(rec.get("episode_id", 0))
                obs = dict(rec.get("observation") or {})
                act = dict(rec.get("action") or {})
                next_seg = seg_by_ep.get(ep + 1)
                if next_seg is None:
                    continue

                act_type = str(act.get("action_type", "update_policy"))
                delta, _ = compute_action_delta(last_safe_policy, act)
                if act_type in ("keep_current", "stop_training") and not delta:
                    continue
                action_payload = dict(delta) if delta else dict(act)
                action_payload["action_type"] = act_type

                prev_dice = float(obs.get("macro_dice", 0.0))
                next_dice = float(next_seg.get("macro_dice", 0.0))
                dev_hist = dev_history_by_ep.get(ep, [prev_dice])
                was_rb = next_seg.get("controller_decision") == "rollback_triggered"
                if self._should_skip_trivial_perturbation(
                    eff_delta=eff_delta,
                    was_rolled_back=was_rb,
                    prev_dice=prev_dice,
                    next_dice=next_dice,
                    dev_history=dev_hist,
                ):
                    if (not was_rb) and act_type in ("update_policy", "enter_refinement"):
                        last_safe_policy = dict(act)
                    continue

                rb_reason = ""
                if was_rb:
                    hm = hist_by_ep.get(ep + 1) or {}
                    rb_reason = str(hm.get("notes") or next_seg.get("reason") or "")

                already = any(
                    f"{source_run_id}:{ep}" in n.seen_run_episodes for n in self.nodes
                )
                self.record_outcome(
                    obs=obs,
                    action_delta_or_template=action_payload,
                    prev_dice=prev_dice,
                    next_dice=next_dice,
                    dev_history=dev_hist,
                    was_rolled_back=was_rb,
                    rollback_reason=rb_reason,
                    source_run_id=source_run_id,
                    episode_id=ep,
                )
                if not already:
                    recorded_count += 1
                if (not was_rb) and act_type in ("update_policy", "enter_refinement"):
                    last_safe_policy = dict(act)
        elif hist_entries:
            total_budget = int(
                history_store.get("total_steps_spent")
                or max((int(s.get("total_steps_spent", 0)) for s in segment_logs), default=0)
            )
            checkpoints = run_state.get("checkpoints") or {}
            policy_by_step: dict[int, dict[str, Any]] = {}
            for snap in checkpoints.values():
                if isinstance(snap, dict) and snap.get("active_policy"):
                    policy_by_step[int(snap.get("total_steps_spent", 0))] = dict(snap["active_policy"])

            inferred_bb = ""
            for s in segment_logs:
                bb = (s.get("exposure") or {}).get("backbone")
                if bb:
                    inferred_bb = str(bb)
                    break

            last_safe_policy = {}
            for entry in hist_entries:
                act_type = str(entry.get("action_type", ""))
                act_id = str(entry.get("action_id", ""))
                if act_type not in ("update_policy", "enter_refinement") and act_id == "baseline":
                    continue
                ep_end = int(entry.get("episode_id", 0))
                ep_prop = ep_end - 1
                obs_seg = seg_by_ep.get(ep_prop)
                next_seg = seg_by_ep.get(ep_end)
                if obs_seg is None or next_seg is None:
                    continue

                used_steps = int(obs_seg.get("total_steps_spent", 0))
                exp = dict(obs_seg.get("exposure") or {})
                if inferred_bb and "backbone" not in exp:
                    exp["backbone"] = inferred_bb
                obs_dict = {
                    "run_id": source_run_id,
                    "episode_id": ep_prop,
                    "stage": str(next_seg.get("stage") or obs_seg.get("stage") or "adaptive_training"),
                    "used_optimizer_steps": used_steps,
                    "remaining_optimizer_steps": max(0, total_budget - used_steps),
                    "macro_dice": float(obs_seg.get("macro_dice", 0.0)),
                    "per_class_metrics": {
                        str(c): {"dice": float(v)}
                        for c, v in (obs_seg.get("per_class_dice") or {}).items()
                    },
                    "train_audit_vs_dev_gap": dict(obs_seg.get("train_audit_vs_dev_gap") or {}),
                    "exposure_stats": exp,
                    "ssl_telemetry": dict(obs_seg.get("ssl_telemetry") or {}),
                }
                act_dict = dict(
                    policy_by_step.get(int(entry.get("step_end", 0)))
                    or run_state.get("active_policy")
                    or {"action_type": act_type, "action_id": act_id}
                )
                delta, _ = compute_action_delta(last_safe_policy, act_dict)
                action_payload = dict(delta) if delta else dict(act_dict)
                action_payload["action_type"] = act_type or "update_policy"

                prev_dice = float(obs_seg.get("macro_dice", 0.0))
                next_dice = float(next_seg.get("macro_dice", 0.0))
                dev_hist = dev_history_by_ep.get(ep_prop, [prev_dice])
                was_rb = (
                    entry.get("decision") == "rolled_back"
                    or next_seg.get("controller_decision") == "rollback_triggered"
                )
                if self._should_skip_trivial_perturbation(
                    eff_delta=eff_delta,
                    was_rolled_back=was_rb,
                    prev_dice=prev_dice,
                    next_dice=next_dice,
                    dev_history=dev_hist,
                ):
                    if not was_rb:
                        last_safe_policy = dict(act_dict)
                    continue

                already = any(
                    f"{source_run_id}:{ep_prop}" in n.seen_run_episodes for n in self.nodes
                )
                self.record_outcome(
                    obs=obs_dict,
                    action_delta_or_template=action_payload,
                    prev_dice=prev_dice,
                    next_dice=next_dice,
                    dev_history=dev_hist,
                    was_rolled_back=was_rb,
                    rollback_reason=str(entry.get("notes", "")) if was_rb else "",
                    source_run_id=source_run_id,
                    episode_id=ep_prop,
                )
                if not already:
                    recorded_count += 1
                if not was_rb:
                    last_safe_policy = dict(act_dict)

        return recorded_count

    def consolidate_many(
        self,
        run_dirs: Sequence[str | Path] | str | Path,
        *,
        min_signal_delta: float | None = None,
    ) -> int:
        """Consolidate one or more run directories (or parent directories) into this store."""
        total_added = 0
        for rdir in _discover_run_dirs(run_dirs):
            total_added += self.consolidate_from_run(rdir, min_signal_delta=min_signal_delta)
        return total_added

    def govern_repository(
        self,
        max_nodes_per_branch: int | None = None,
    ) -> dict[str, Any]:
        """
        Enforce per-branch capacity control grouped by `(paradigm, is_ssl, stage, phase)`.
        Retains `BLOCKED` safety guards whenever non-`BLOCKED` candidates exist, pruning
        lowest `(status_rank [CANDIDATE=0, PROVEN=1, BLOCKED=2], lcb, evidence_count, last_seen_seq)` first.
        """
        cap = (
            self.max_nodes_per_branch
            if max_nodes_per_branch is None
            else max(0, int(max_nodes_per_branch))
        )
        before_count = len(self.nodes)
        if cap is None:
            return {
                "cap": None,
                "before_count": before_count,
                "after_count": before_count,
                "pruned_count": 0,
                "pruned_template_ids": [],
                "branches_pruned": {},
                "retained_blocked_count": sum(1 for n in self.nodes if n.status == "BLOCKED"),
                "retained_proven_count": sum(1 for n in self.nodes if n.status == "PROVEN"),
                "retained_candidate_count": sum(1 for n in self.nodes if n.status == "CANDIDATE"),
            }

        branches: dict[tuple[str, bool, str, str], list[EvolvingSkillTemplate]] = {}
        for node in self.nodes:
            p_frac = float(node.state_vector[0]) if node.state_vector else 0.0
            key = (
                str(node.paradigm),
                bool(node.is_ssl),
                str(node.stage),
                _progress_phase_bucket(p_frac),
            )
            branches.setdefault(key, []).append(node)

        pruned_obj_ids: set[int] = set()
        pruned_template_ids: list[str] = []
        branches_pruned: dict[str, int] = {}

        def _prune_sort_key(n: EvolvingSkillTemplate) -> tuple[int, float, int, int, str]:
            if n.status == "CANDIDATE":
                rank = 0
            elif n.status == "PROVEN":
                rank = 1
            else:
                rank = 2
            return (
                rank,
                float(n.lcb(self.lcb_z)),
                int(n.evidence_count),
                int(n.last_seen_seq),
                str(n.template_id),
            )

        for key, group in sorted(branches.items()):
            if len(group) <= cap:
                continue
            excess = len(group) - cap
            ranked = sorted(group, key=_prune_sort_key)
            chosen = ranked[:excess]
            for node in chosen:
                pruned_obj_ids.add(id(node))
                pruned_template_ids.append(node.template_id)
            b_label = f"{key[0]}:{'ssl' if key[1] else 'sup'}:{key[2]}:{key[3]}"
            branches_pruned[b_label] = len(chosen)

        if pruned_obj_ids:
            self.nodes = [n for n in self.nodes if id(n) not in pruned_obj_ids]

        return {
            "cap": int(cap),
            "before_count": before_count,
            "after_count": len(self.nodes),
            "pruned_count": len(pruned_template_ids),
            "pruned_template_ids": pruned_template_ids,
            "branches_pruned": branches_pruned,
            "retained_blocked_count": sum(1 for n in self.nodes if n.status == "BLOCKED"),
            "retained_proven_count": sum(1 for n in self.nodes if n.status == "PROVEN"),
            "retained_candidate_count": sum(1 for n in self.nodes if n.status == "CANDIDATE"),
        }

    def retrieve_prior(
        self,
        obs: ObservationPacket | dict[str, Any],
        *,
        plateau_streak: int = 0,
        top_k: int = 3,
        min_similarity: float = 0.0,
        require_paradigm: str | None = None,
        require_is_ssl: bool | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve top-k non-BLOCKED templates ranked by cosine similarity on `StateVectorizer`
        blended with detrended utility, PROVEN status bonus, and plateau-scaled UCB bonus.
        Optionally filters by backbone `paradigm` and/or `is_ssl` regime.
        """
        q_vec, q_meta = self.vectorizer.encode(obs, plateau_streak=plateau_streak)
        eligible = [
            n
            for n in self.nodes
            if n.status != "BLOCKED"
            and (require_paradigm is None or n.paradigm == str(require_paradigm))
            and (require_is_ssl is None or bool(n.is_ssl) == bool(require_is_ssl))
        ]
        if not eligible or top_k <= 0:
            return []

        total_visits = max(2, sum(max(1, n.evidence_count) for n in eligible) + 1)
        p_streak = max(0, int(plateau_streak))
        c_ucb = 0.05 * (1.0 + 0.5 * float(min(6, p_streak))) if p_streak > 0 else 0.01

        scored: list[tuple[float, dict[str, Any]]] = []
        for node in eligible:
            sim = self.vectorizer.cosine_similarity(q_vec, node.state_vector)
            if sim < float(min_similarity):
                continue
            # Modest context bonus for matching stage / paradigm / SSL regime
            stage_bonus = 0.05 if node.stage == q_meta["stage"] else 0.0
            ucb_bonus = c_ucb * math.sqrt(math.log(float(total_visits)) / float(max(1, node.evidence_count)))
            status_bonus = 0.12 if node.status == "PROVEN" else 0.0
            util_term = 0.5 * float(node.mean_detrended_utility)
            if self.staleness_decay_lambda > 0.0:
                age = max(0, int(self.max_seq) - int(node.last_seen_seq))
                recency_mult = math.exp(-float(self.staleness_decay_lambda) * float(age))
                pos_part = max(0.0, sim) + stage_bonus + status_bonus + max(0.0, util_term) + ucb_bonus
                neg_part = min(0.0, sim) + min(0.0, util_term)
                score = float(pos_part * recency_mult + neg_part)
            else:
                recency_mult = 1.0
                score = float(sim + stage_bonus + status_bonus + util_term + ucb_bonus)

            scored.append(
                (
                    score,
                    {
                        "template_id": node.template_id,
                        "status": node.status,
                        "similarity": round(float(sim), 6),
                        "ucb_bonus": round(float(ucb_bonus), 6),
                        "score": round(score, 6),
                        "mean_detrended_utility": round(float(node.mean_detrended_utility), 6),
                        "evidence_count": int(node.evidence_count),
                        "win_count": int(node.win_count),
                        "rollback_count": int(node.rollback_count),
                        "last_seen_seq": int(node.last_seen_seq),
                        "recency_multiplier": round(float(recency_mult), 6),
                        "causal_evidence_type": node.causal_evidence_type,
                        "counterfactual_evidence_count": int(node.counterfactual_evidence_count),
                        "counterfactual_win_count": int(node.counterfactual_win_count),
                        "mean_counterfactual_ate": round(float(node.mean_counterfactual_ate), 6),
                        "paradigm": node.paradigm,
                        "is_ssl": bool(node.is_ssl),
                        "stage": node.stage,
                        "modified_families": list(node.modified_families),
                        "role_slot_template": dict(node.role_slot_template),
                    },
                )
            )

        scored.sort(key=lambda item: (item[0], item[1]["similarity"]), reverse=True)
        return [item[1] for item in scored[: int(top_k)]]

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "medagent_causal_experience_v41",
            "promote_min_evidence": self.promote_min_evidence,
            "promote_min_utility": self.promote_min_utility,
            "lcb_z": self.lcb_z,
            "merge_sim_threshold": self.merge_sim_threshold,
            "baseline_ema_decay": self.baseline_ema_decay,
            "rollback_penalty": self.rollback_penalty,
            "min_signal_delta": self.min_signal_delta,
            "max_nodes_per_branch": self.max_nodes_per_branch,
            "staleness_decay_lambda": self.staleness_decay_lambda,
            "max_seq": self.max_seq,
            "template_count": len(self.nodes),
            "templates": [n.to_dict() for n in self.nodes],
        }
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "CausalExperienceStore":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        nodes = [EvolvingSkillTemplate.from_dict(item) for item in (data.get("templates") or [])]
        raw_cap = data.get("max_nodes_per_branch", None)
        raw_seq = data.get("max_seq", None)
        return cls(
            nodes=nodes,
            promote_min_evidence=int(data.get("promote_min_evidence", 2)),
            promote_min_utility=float(data.get("promote_min_utility", 0.0)),
            lcb_z=float(data.get("lcb_z", 1.0)),
            merge_sim_threshold=float(data.get("merge_sim_threshold", 0.85)),
            baseline_ema_decay=float(data.get("baseline_ema_decay", 0.7)),
            rollback_penalty=float(data.get("rollback_penalty", 0.01)),
            min_signal_delta=float(data.get("min_signal_delta", 0.0)),
            max_nodes_per_branch=(int(raw_cap) if raw_cap is not None else None),
            staleness_decay_lambda=float(data.get("staleness_decay_lambda", 0.0)),
            max_seq=(int(raw_seq) if raw_seq is not None else None),
        )


# ---------------------------------------------------------------------------
# 4. Slow Loop SkillReflector & SkillGatekeeper
# ---------------------------------------------------------------------------


def _paradigm_backbones_list(paradigm: str) -> list[str]:
    if paradigm == "vit_ssm":
        return [
            "swin_unetr",
            "polyp_pvt",
            "primus_3d",
            "segmamba_3d",
            "unimatch_v2_dinov2",
            "vm_unet_2d",
        ]
    if paradigm == "prompt_sam":
        return ["prompt_seg3d", "sam_med3d", "medsam2_3d", "sam2_unet"]
    if paradigm == "diffusion":
        return ["diff_unet", "medsegdiff_3d"]
    return ["segresnet", "nnunet_resenc", "nnunet_resenc_3d", "umamba_3d", "att_unet_r34"]


def _parse_yaml_frontmatter(text: str) -> tuple[dict[str, Any] | None, str, list[str]]:
    """Parse optional YAML frontmatter (`--- ... ---`), returning (meta_dict, body, errors)."""
    stripped = text.lstrip("\ufeff")
    if not stripped.startswith("---"):
        return None, text, []
    lines = stripped.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, text, []

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return None, text, ["unclosed_yaml_frontmatter"]

    fm_lines = lines[1:end_idx]
    body = "\n".join(lines[end_idx + 1 :])
    meta: dict[str, Any] = {}
    errors: list[str] = []
    cur_list_key: str | None = None

    for raw_ln in fm_lines:
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        if ln.startswith("- "):
            if cur_list_key is None:
                errors.append(f"invalid_yaml_list_item:{ln}")
                continue
            item = ln[2:].strip().strip("\"'")
            meta.setdefault(cur_list_key, []).append(item)
            continue
        if ":" not in ln:
            errors.append(f"invalid_yaml_line:{ln}")
            continue
        key, val = ln.split(":", 1)
        key = key.strip()
        val = val.strip()
        cur_list_key = None
        if not val:
            meta[key] = []
            cur_list_key = key
        elif val.startswith("[") and val.endswith("]"):
            inner = val[1:-1].strip()
            meta[key] = [x.strip().strip("\"'") for x in inner.split(",") if x.strip()] if inner else []
        elif val.startswith("[") or val.endswith("]"):
            errors.append(f"malformed_yaml_inline_list:{ln}")
        else:
            meta[key] = val.strip("\"'")

    return meta, body, errors


_SAFETY_SENSITIVE_SCALAR_KNOBS: frozenset[str] = frozenset(
    {
        "boundary_emphasis_weight",
        "focus_ratio",
        "trainable_scope",
        "retain_kl_weight",
        "lr_scale",
    }
)


def _compact_role_slot_json_for_budget(
    template: dict[str, Any],
    max_json_len: int,
) -> str:
    """Serialize `template` into minimal valid JSON within `max_json_len`, preserving safety knobs."""

    def _build(
        ndigits: int,
        drop_slots: set[str],
        drop_tol: float,
        *,
        allow_drop_secondary_scalars: bool = False,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {"action_type": str(template.get("action_type", "update_policy"))}
        sk: dict[str, Any] = {}
        for k, v in (template.get("scalar_knobs") or {}).items():
            d = SCALAR_FIELD_DEFAULTS.get(k)
            is_safety = k in _SAFETY_SENSITIVE_SCALAR_KNOBS
            if isinstance(v, float):
                rv = round(float(v), ndigits)
                tol = 1e-4 if is_safety else drop_tol
                if d is not None and isinstance(d, (int, float)) and abs(rv - float(d)) <= tol:
                    continue
                if allow_drop_secondary_scalars and not is_safety and k in (
                    "min_patient_sampling_floor",
                    "case_hardness_gamma",
                    "uncertainty_weight",
                    "ema_decay",
                ):
                    continue
                sk[k] = rv
            else:
                if d is not None and str(v) == str(d):
                    continue
                sk[k] = v
        if sk:
            out["scalar_knobs"] = sk
        slk: dict[str, dict[str, float]] = {}
        for fname, smap in (template.get("slot_knobs") or {}).items():
            if not isinstance(smap, dict):
                continue
            dval = float(DICT_FIELD_DEFAULTS.get(fname, 1.0))
            cm: dict[str, float] = {}
            for slot, val in smap.items():
                if slot in drop_slots:
                    continue
                rv = round(float(val), ndigits)
                if abs(rv - dval) > drop_tol:
                    cm[str(slot)] = rv
            if cm:
                slk[str(fname)] = cm
        if slk:
            out["slot_knobs"] = slk
        return out

    attempts = [
        (3, set(), 1e-4, False),
        (2, {"strong_classes"}, 0.02, False),
        (2, {"strong_classes", "borderline_classes"}, 0.05, False),
        (2, {"strong_classes", "borderline_classes", "stagnant_classes"}, 0.05, True),
        (2, {"strong_classes", "borderline_classes", "stagnant_classes"}, 0.12, True),
    ]
    for nd, ds, tol, drop_sec in attempts:
        cand = _build(nd, ds, tol, allow_drop_secondary_scalars=drop_sec)
        txt = json.dumps(cand, ensure_ascii=False, separators=(",", ":"))
        if len(txt) <= max_json_len:
            return txt

    cand = _build(2, {"strong_classes", "borderline_classes", "stagnant_classes"}, 0.12, allow_drop_secondary_scalars=True)
    while len(json.dumps(cand, ensure_ascii=False, separators=(",", ":"))) > max_json_len and cand.get("slot_knobs"):
        slk = cand["slot_knobs"]
        slk.pop(sorted(slk.keys())[-1])
        if not slk:
            cand.pop("slot_knobs", None)
    sk = dict(cand.get("scalar_knobs") or {})
    non_safety = [k for k in sorted(sk.keys(), reverse=True) if k not in _SAFETY_SENSITIVE_SCALAR_KNOBS]
    while len(json.dumps(cand, ensure_ascii=False, separators=(",", ":"))) > max_json_len and non_safety:
        sk.pop(non_safety.pop(0), None)
        if sk:
            cand["scalar_knobs"] = sk
        else:
            cand.pop("scalar_knobs", None)
    while len(json.dumps(cand, ensure_ascii=False, separators=(",", ":"))) > max_json_len and sk:
        sk.pop(sorted(sk.keys())[-1])
        if sk:
            cand["scalar_knobs"] = sk
        else:
            cand.pop("scalar_knobs", None)
    return json.dumps(cand, ensure_ascii=False, separators=(",", ":"))


class SkillReflector:
    """Slow-loop synthesizer producing task-agnostic Method Card updates from PROVEN & BLOCKED nodes."""

    _PATCH_MAX_CHARS: int = 950

    def _build_compact_patch_markdown(
        self,
        *,
        paradigm: str,
        mode_label: str,
        stage: str,
        backbones: list[str],
        top_proven: EvolvingSkillTemplate | None,
        proven_count: int,
        blocked_nodes: list[EvolvingSkillTemplate],
        rep_template: dict[str, Any],
        utility_lcb: float,
        evidence_count: int,
        last_seen_seq: int,
        modified_families: list[str],
    ) -> str:
        header = "\n".join(
            [
                "---",
                "intent: patch",
                f"backbones: [{', '.join(backbones)}]",
                f"modes: [{mode_label}]",
                f"stages: [{stage}]",
                f"utility_lcb: {utility_lcb:.6f}",
                f"evidence_count: {int(evidence_count)}",
                f"proven_count: {int(proven_count)}",
                f"blocked_count: {len(blocked_nodes)}",
                f"last_seen_seq: {int(last_seen_seq)}",
                "max_early_boundary_weight: 0.25",
                "max_early_focus_ratio: 0.25",
                f"modified_families: [{', '.join(modified_families)}]",
                "---",
            ]
        )
        if top_proven is not None:
            proven_line = (
                f"top1=`{top_proven.template_id}`(n={top_proven.evidence_count},"
                f"u={top_proven.mean_detrended_utility:+.3f},lcb={utility_lcb:+.3f});q1<=0.25。"
            )
        else:
            proven_line = "无正LCB正向模板，仅保留基线并启用阻断守卫。"

        if blocked_nodes:
            bn = blocked_nodes[0]
            reason = (bn.last_rollback_reason or "rb>=2").replace("\n", " ")[:48]
            blocked_line = f"禁`{bn.template_id}`(rb={bn.rollback_count},{reason})。"
        else:
            blocked_line = "禁adaptive阶段非all scope及保护类回滚。"

        prose_variants = [
            (
                f"# Patch({paradigm}/{mode_label}/{stage})\n"
                "- **目标问题**：平台期与类别不平衡下的受控角色槽位迁移。\n"
                "- **文献与理论依据**：去趋势净效用与LCB演化门控。\n"
                f"- **适用前提与调节准则**：{proven_line}\n"
                f"- **不适用与风险**：{blocked_line}\n"
                "- **执行接口**：instantiate_template_for_obs\n"
                "```json"
            ),
            (
                f"# {paradigm}/{mode_label}/{stage}\n"
                "- **目标问题**：受控槽位迁移。\n"
                "- **文献与理论依据**：净效用LCB门控。\n"
                f"- **适用前提与调节准则**：{proven_line[:48]}\n"
                f"- **不适用与风险**：{blocked_line[:36]}\n"
                "- **执行接口**：instantiate\n"
                "```json"
            ),
        ]

        body_suffix = "\n```"
        chosen_md = ""
        for prefix in prose_variants:
            budget = self._PATCH_MAX_CHARS - len(header) - 1 - len(prefix) - 1 - len(body_suffix) - 1
            if budget < 40:
                continue
            compact_json = _compact_role_slot_json_for_budget(rep_template, budget)
            candidate_md = f"{header}\n{prefix}\n{compact_json}{body_suffix}\n"
            if len(candidate_md) <= self._PATCH_MAX_CHARS:
                chosen_md = candidate_md
                if len(compact_json) <= budget:
                    break
        if not chosen_md:
            prefix = prose_variants[-1]
            budget = max(30, self._PATCH_MAX_CHARS - len(header) - 1 - len(prefix) - 1 - len(body_suffix) - 1)
            compact_json = _compact_role_slot_json_for_budget(rep_template, budget)
            chosen_md = f"{header}\n{prefix}\n{compact_json}{body_suffix}\n"

        if len(chosen_md) > self._PATCH_MAX_CHARS:
            raise AssertionError(
                f"Compact patch card exceeded {self._PATCH_MAX_CHARS} chars ({len(chosen_md)})"
            )
        return chosen_md

    def propose_updates(
        self,
        store: CausalExperienceStore,
        *,
        min_evidence: int = 2,
        mode: Literal["create", "patch"] = "create",
        existing_cards_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        if mode not in ("create", "patch"):
            raise ValueError(f"Unsupported SkillReflector mode: {mode!r}")

        is_patch = mode == "patch"
        proven_all = [
            n
            for n in store.nodes
            if n.status == "PROVEN"
            and n.evidence_count >= int(min_evidence)
            and (not is_patch or n.lcb(store.lcb_z) > 0.0)
        ]
        blocked_all = [
            n
            for n in store.nodes
            if n.status == "BLOCKED" and n.evidence_count >= int(min_evidence)
        ]
        candidate_ignored = [n for n in store.nodes if n.status == "CANDIDATE"]

        groups: dict[tuple[str, str, bool], dict[str, list[EvolvingSkillTemplate]]] = {}
        for node in proven_all:
            key = (node.paradigm, node.stage, bool(node.is_ssl))
            groups.setdefault(key, {"proven": [], "blocked": []})["proven"].append(node)
        for node in blocked_all:
            key = (node.paradigm, node.stage, bool(node.is_ssl))
            groups.setdefault(key, {"proven": [], "blocked": []})["blocked"].append(node)

        existing_dir = Path(existing_cards_dir) if existing_cards_dir is not None else None
        proposals: list[dict[str, Any]] = []
        skipped_none_count = 0

        for (paradigm, stage, is_ssl), bucket in sorted(groups.items()):
            p_nodes = sorted(
                bucket["proven"],
                key=(
                    (lambda x: (x.lcb(store.lcb_z), x.mean_detrended_utility, x.evidence_count, x.last_seen_seq, x.template_id))
                    if is_patch
                    else (lambda x: (x.mean_detrended_utility, x.evidence_count))
                ),
                reverse=True,
            )
            b_nodes = sorted(
                bucket["blocked"],
                key=(
                    (lambda x: (x.rollback_count, x.evidence_count, x.last_seen_seq, x.template_id))
                    if is_patch
                    else (lambda x: (x.rollback_count, x.evidence_count))
                ),
                reverse=True,
            )
            mode_label = "ssl" if is_ssl else "supervised"
            backbones = _paradigm_backbones_list(paradigm)
            card_name = f"evolved_{paradigm}_{mode_label}_{stage}.md"

            rep_template = (
                copy.deepcopy(p_nodes[0].role_slot_template)
                if p_nodes
                else {"action_type": "keep_current", "scalar_knobs": {}, "slot_knobs": {}, "modified_families": []}
            )

            if is_patch:
                if not p_nodes and not b_nodes:
                    skipped_none_count += 1
                    continue
                top_p = p_nodes[0] if p_nodes else None
                ref_node = top_p if top_p is not None else b_nodes[0]
                utility_lcb = round(float(ref_node.lcb(store.lcb_z)), 6)
                ev_count = int(ref_node.evidence_count)
                group_last_seq = max((int(n.last_seen_seq) for n in (p_nodes + b_nodes)), default=0)
                mod_fams = sorted(
                    {
                        str(f)
                        for f in (
                            rep_template.get("modified_families")
                            or ref_node.modified_families
                            or []
                        )
                        if str(f)
                    }
                )
                if existing_dir is not None and (existing_dir / card_name).is_file():
                    old_text = (existing_dir / card_name).read_text(encoding="utf-8")
                    old_meta, _, old_errs = _parse_yaml_frontmatter(old_text)
                    if not old_errs and isinstance(old_meta, dict) and old_meta.get("intent") == "patch":
                        try:
                            same_snapshot = (
                                int(old_meta.get("last_seen_seq", -1)) == group_last_seq
                                and int(old_meta.get("evidence_count", -1)) == ev_count
                                and int(old_meta.get("proven_count", -1)) == len(p_nodes)
                                and int(old_meta.get("blocked_count", -1)) == len(b_nodes)
                                and abs(float(old_meta.get("utility_lcb", -999.0)) - utility_lcb) < 1e-6
                            )
                        except (TypeError, ValueError):
                            same_snapshot = False
                        if same_snapshot:
                            skipped_none_count += 1
                            continue

                md_text = self._build_compact_patch_markdown(
                    paradigm=paradigm,
                    mode_label=mode_label,
                    stage=stage,
                    backbones=backbones,
                    top_proven=top_p,
                    proven_count=len(p_nodes),
                    blocked_nodes=b_nodes,
                    rep_template=rep_template,
                    utility_lcb=utility_lcb,
                    evidence_count=ev_count,
                    last_seen_seq=group_last_seq,
                    modified_families=mod_fams,
                )
                proposals.append(
                    {
                        "proposal_id": f"prop_{paradigm}_{mode_label}_{stage}",
                        "intent": "patch",
                        "paradigm": paradigm,
                        "stage": stage,
                        "is_ssl": is_ssl,
                        "proven_template_ids": [n.template_id for n in p_nodes],
                        "blocked_template_ids": [n.template_id for n in b_nodes],
                        "card_filename": card_name,
                        "role_slot_template": rep_template,
                        "utility_lcb": utility_lcb,
                        "evidence_count": ev_count,
                        "proven_count": len(p_nodes),
                        "blocked_count": len(b_nodes),
                        "last_seen_seq": group_last_seq,
                        "modified_families": mod_fams,
                        "markdown": md_text,
                        "markdown_len": len(md_text),
                    }
                )
                continue

            proven_lines = []
            for pn in p_nodes:
                fams = "+".join(pn.modified_families or pn.role_slot_template.get("modified_families") or ["policy"])
                proven_lines.append(
                    f"  - 模板 `{pn.template_id}`（证据={pn.evidence_count}，胜率={pn.win_count}/{pn.evidence_count}，"
                    f"去趋势净效用均值={pn.mean_detrended_utility:+.4f}，调控族=`{fams}`）："
                    f"面向 `weakest_classes` 与 `stagnant_classes` 槽位执行受控调节，同时锁定 `strong_classes` 保护基线。"
                )
            if not proven_lines:
                proven_lines.append(
                    "  - 当前组尚无满足证据门槛的已验证正向模板，仅保留阶段默认基线并启用下方阻断规避约束。"
                )

            blocked_lines = []
            for bn in b_nodes:
                fams = "+".join(bn.modified_families or bn.role_slot_template.get("modified_families") or ["policy"])
                reason = bn.last_rollback_reason or "consecutive_rollbacks>=2"
                blocked_lines.append(
                    f"  - 禁用反模式 `{bn.template_id}`（连续回滚={bn.consecutive_rollbacks}，累计回滚={bn.rollback_count}，"
                    f"调控族=`{fams}`，原因=`{reason}`）：禁止在相同状态向量邻域重复触发。"
                )
            if not blocked_lines:
                blocked_lines.append(
                    "  - 严禁在 `adaptive_training` 阶段修改非 `'all'` 的 `trainable_scope` 或绕过保护类回滚地板。"
                )

            tpl_json = json.dumps(rep_template, ensure_ascii=False, separators=(",", ":"))
            md_lines = [
                "---",
                f"backbones: [{', '.join(backbones)}]",
                f"modes: [{mode_label}]",
                f"stages: [{stage}]",
                "---",
                "",
                f"# 方法卡：任务无关自演化策略（{paradigm} / {mode_label} / {stage}）",
                "",
                "- **目标问题**：在平台期停滞或类别长尾失衡下，通过任务无关的角色槽位（`weakest_classes`、`stagnant_classes`、`borderline_classes`、`strong_classes`）迁移已验证干预策略并屏蔽高风险回滚组合。",
                "- **文献与理论依据**：基于 `control_dev` 趋势剔除净效用（Detrended Net Utility）与 UCB-LCB 因果经验演化准则，仅晋升统计下界为正的 `PROVEN` 模板并永久隔离连续回滚 `BLOCKED` 反模式。",
                "- **适用前提与调节准则**：",
                f"  - 适用范式 `{paradigm}`、模式 `{mode_label}` 与阶段 `{stage}`。",
                *proven_lines,
                "- **不适用与风险**：",
                *blocked_lines,
                "- **执行接口**：通过 `instantiate_template_for_obs` 绑定当前观测的动态角色槽位并严格裁剪至 `ActionProposal` 边界；参考模板：",
                "```json",
                tpl_json,
                "```",
            ]
            proposals.append(
                {
                    "proposal_id": f"prop_{paradigm}_{mode_label}_{stage}",
                    "paradigm": paradigm,
                    "stage": stage,
                    "is_ssl": is_ssl,
                    "proven_template_ids": [n.template_id for n in p_nodes],
                    "blocked_template_ids": [n.template_id for n in b_nodes],
                    "card_filename": card_name,
                    "role_slot_template": rep_template,
                    "markdown": "\n".join(md_lines) + "\n",
                }
            )

        out: dict[str, Any] = {
            "min_evidence": int(min_evidence),
            "proven_count": len(proven_all),
            "blocked_count": len(blocked_all),
            "ignored_candidate_count": len(candidate_ignored),
            "proposals": proposals,
        }
        if is_patch:
            out["mode"] = "patch"
            out["skipped_none_count"] = skipped_none_count
        return out


class SkillGatekeeper:
    """Static + synthetic canary verifier gating slow-loop Method Card updates."""

    @staticmethod
    def static_check(markdown_or_text: str | Path) -> tuple[bool, list[str]]:
        if isinstance(markdown_or_text, Path):
            if not markdown_or_text.is_file():
                return False, ["file_not_found"]
            text = markdown_or_text.read_text(encoding="utf-8")
        else:
            raw_str = str(markdown_or_text)
            if "\n" not in raw_str and raw_str.strip().endswith(".md") and Path(raw_str).is_file():
                text = Path(raw_str).read_text(encoding="utf-8")
            else:
                text = raw_str

        errors: list[str] = []
        meta, body, fm_errors = _parse_yaml_frontmatter(text)
        errors.extend(fm_errors)
        if meta is not None:
            for list_key in ("backbones", "modes", "stages"):
                if list_key in meta and not isinstance(meta[list_key], list):
                    errors.append(f"frontmatter_{list_key}_must_be_list")

        for sec in REQUIRED_METHOD_CARD_SECTIONS:
            pattern = re.compile(
                rf"(?:^|\n)\s*(?:#+\s*|[-*]\s*\*\*)?{re.escape(sec)}(?:\*\*)?\s*[：:]?\s*(.+)",
            )
            hdr_pat = re.compile(rf"(?:^|\n)\s*#+\s*{re.escape(sec)}\s*\n+\s*(\S+)")
            if pattern.search(body) is None and hdr_pat.search(body) is None:
                errors.append(f"missing_section:{sec}")

        for pat in _SECRET_PATTERNS:
            if pat.search(text):
                errors.append("secret_or_email_detected")
                break

        # Numeric bounds check for explicit knob assignments `knob = val` or `knob: val`
        all_bounds = {**_ACTION_SCALAR_BOUNDS, **_ACTION_DICT_BOUNDS}
        for kname, (lo, hi) in all_bounds.items():
            assign_pat = re.compile(
                rf"(?<![A-Za-z0-9_]){re.escape(kname)}(?![A-Za-z0-9_])\s*[:=]\s*([-+]?\d+(?:\.\d+)?)"
            )
            for m in assign_pat.finditer(text):
                val = float(m.group(1))
                if not (lo <= val <= hi):
                    errors.append(f"out_of_bounds:{kname}={val}_not_in_[{lo},{hi}]")

        # Validate embedded JSON template block if present
        json_blocks = re.findall(r"```json\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
        for jb in json_blocks:
            try:
                parsed = json.loads(jb)
            except json.JSONDecodeError as exc:
                errors.append(f"invalid_embedded_json:{exc}")
                continue
            if isinstance(parsed, dict):
                for kname, val in (parsed.get("scalar_knobs") or {}).items():
                    if kname in _ACTION_SCALAR_BOUNDS:
                        lo, hi = _ACTION_SCALAR_BOUNDS[kname]
                        if not (lo <= float(val) <= hi):
                            errors.append(f"out_of_bounds_json:{kname}={val}")
                for dname, smap in (parsed.get("slot_knobs") or {}).items():
                    if dname in _ACTION_DICT_BOUNDS and isinstance(smap, dict):
                        lo, hi = _ACTION_DICT_BOUNDS[dname]
                        for slot_k, val in smap.items():
                            if not (lo <= float(val) <= hi):
                                errors.append(f"out_of_bounds_json:{dname}.{slot_k}={val}")

        return len(errors) == 0, errors

    @staticmethod
    def _extract_template_and_meta(
        template_or_card: dict[str, Any] | EvolvingSkillTemplate | str | Path,
        *,
        run_static_on_markdown: bool = True,
    ) -> tuple[bool, dict[str, Any], dict[str, Any], list[str]]:
        """Extract `(ok, template_dict, frontmatter_meta, errors)` from any card/template input."""
        meta: dict[str, Any] = {}
        if isinstance(template_or_card, EvolvingSkillTemplate):
            return True, dict(template_or_card.role_slot_template), meta, []

        if isinstance(template_or_card, dict):
            if "markdown" in template_or_card and template_or_card["markdown"]:
                md_raw = str(template_or_card["markdown"])
                if run_static_on_markdown:
                    ok_s, s_errs = SkillGatekeeper.static_check(md_raw)
                    if not ok_s:
                        return False, {}, meta, s_errs
                parsed_meta, _, _ = _parse_yaml_frontmatter(md_raw)
                if isinstance(parsed_meta, dict):
                    meta = parsed_meta
            if "role_slot_template" in template_or_card:
                return True, dict(template_or_card["role_slot_template"]), meta, []
            if "markdown" in template_or_card and template_or_card["markdown"]:
                jb_match = re.search(
                    r"```json\s*(.*?)\s*```",
                    str(template_or_card["markdown"]),
                    flags=re.DOTALL | re.IGNORECASE,
                )
                if jb_match:
                    return True, json.loads(jb_match.group(1)), meta, []
                return True, {"action_type": "update_policy", "scalar_knobs": {}, "slot_knobs": {}}, meta, []
            return True, dict(template_or_card), meta, []

        if run_static_on_markdown:
            ok_s, s_errs = SkillGatekeeper.static_check(template_or_card)
            if not ok_s:
                return False, {}, meta, s_errs
        raw_txt = (
            template_or_card.read_text(encoding="utf-8")
            if isinstance(template_or_card, Path)
            else str(template_or_card)
        )
        parsed_meta, _, _ = _parse_yaml_frontmatter(raw_txt)
        if isinstance(parsed_meta, dict):
            meta = parsed_meta
        jb_match = re.search(r"```json\s*(.*?)\s*```", raw_txt, flags=re.DOTALL | re.IGNORECASE)
        if jb_match:
            template = json.loads(jb_match.group(1))
        else:
            template = {"action_type": "update_policy", "scalar_knobs": {}, "slot_knobs": {}}
        return True, template, meta, []

    @staticmethod
    def ood_canary_check(
        template_or_card: dict[str, Any] | EvolvingSkillTemplate | str | Path,
        *,
        max_q1_boundary: float = 0.30,
        max_q1_focus: float = 0.30,
    ) -> tuple[bool, list[str]]:
        """
        Gate overly aggressive early ID-overfitting templates against a synthetic shifted-dev
        OOD canary observation (`progress_frac=0.20`, `train_audit_vs_dev_gap=0.16`,
        `boundary_fn+boundary_fp=1.10`) plus early `q1` scope/KL conservatism checks.
        """
        ok_ext, template, meta, ext_errs = SkillGatekeeper._extract_template_and_meta(
            template_or_card, run_static_on_markdown=True
        )
        if not ok_ext:
            return False, ext_errs

        errors: list[str] = []
        fm_stages = [str(s).lower() for s in (meta.get("stages") or [])] if isinstance(meta.get("stages"), list) else []
        fm_modes = [str(m).lower() for m in (meta.get("modes") or [])] if isinstance(meta.get("modes"), list) else []
        targeted_only = bool(
            fm_stages
            and "targeted_refinement" in fm_stages
            and "adaptive_training" not in fm_stages
            and "all" not in fm_stages
        )
        continual_only = bool(
            fm_modes
            and "continual" in fm_modes
            and "ssl" not in fm_modes
            and "supervised" not in fm_modes
            and "sup" not in fm_modes
        )

        ood_obs: dict[str, Any] = {
            "run_id": "ood-canary-q1",
            "episode_id": 1,
            "state_version": 1,
            "stage": "adaptive_training",
            "used_optimizer_steps": 240,
            "remaining_optimizer_steps": 960,
            "macro_dice": 0.72,
            "per_class_metrics": {"Polyp": {"dice": 0.72}},
            "class_trends": {"Polyp": 0.0},
            "train_audit_vs_dev_gap": {"Polyp": 0.16},
            "spatial_error_breakdown": {
                "Polyp": {"boundary_fn_ratio": 0.65, "boundary_fp_ratio": 0.45}
            },
            "ssl_telemetry": {"unlabeled_ratio": 0.90, "mean_entropy": 0.28},
            "exposure_stats": {"backbone": "sam2_unet", "is_ssl": True},
        }
        try:
            inst = instantiate_template_for_obs(template, ood_obs)
            act = ActionProposal.model_validate(inst)
        except Exception as exc:
            return False, [f"ood_canary_validation_error:{exc}"]

        if float(act.boundary_emphasis_weight) > float(max_q1_boundary):
            errors.append(
                f"ood_canary_q1_boundary_emphasis_too_high:{act.boundary_emphasis_weight:.4f}>{float(max_q1_boundary):.4f}"
            )
        if float(act.focus_ratio) > float(max_q1_focus):
            errors.append(
                f"ood_canary_q1_focus_ratio_too_high:{act.focus_ratio:.4f}>{float(max_q1_focus):.4f}"
            )

        if (not targeted_only) and (not continual_only):
            raw_scalar = dict(template.get("scalar_knobs") or {})
            raw_scope = str(raw_scalar.get("trainable_scope", "all"))
            raw_kl = float(raw_scalar.get("retain_kl_weight", 0.0) or 0.0)
            if raw_scope == "adapter_and_heads":
                errors.append("ood_canary_q1_adapter_scope_without_continual")
            if raw_kl > 0.25 or (raw_scope != "all" and raw_kl > 0.10):
                errors.append(
                    f"ood_canary_q1_unwarranted_retain_kl:{raw_scope}:kl={raw_kl:.4f}"
                )

        return len(errors) == 0, errors

    @staticmethod
    def canary_check(
        template_or_card: dict[str, Any] | EvolvingSkillTemplate | str | Path,
        synthetic_obs_list: Sequence[ObservationPacket | dict[str, Any]],
        *,
        check_ood_conservatism: bool = False,
    ) -> tuple[bool, list[str]]:
        ok_ext, template, meta, ext_errs = SkillGatekeeper._extract_template_and_meta(
            template_or_card, run_static_on_markdown=True
        )
        if not ok_ext:
            return False, ext_errs

        if not synthetic_obs_list:
            return False, ["empty_synthetic_obs_list"]

        errors: list[str] = []
        raw_scalar = dict(template.get("scalar_knobs") or {})
        raw_scope = str(raw_scalar.get("trainable_scope", "all"))
        raw_kl = float(raw_scalar.get("retain_kl_weight", 0.0) or 0.0)
        fm_modes = [str(m).lower() for m in (meta.get("modes") or [])] if isinstance(meta.get("modes"), list) else []
        continual_only = bool(
            fm_modes
            and "continual" in fm_modes
            and "ssl" not in fm_modes
            and "supervised" not in fm_modes
        )

        for idx, obs in enumerate(synthetic_obs_list):
            obs_d = _obs_to_dict(obs)
            try:
                inst = instantiate_template_for_obs(template, obs_d)
                act = ActionProposal.model_validate(inst)
            except Exception as exc:
                errors.append(f"canary_{idx}_validation_error:{exc}")
                continue

            stage = str(obs_d.get("stage", "adaptive_training"))
            if stage != "targeted_refinement" and act.trainable_scope != "all":
                errors.append(f"canary_{idx}_illegal_scope:{act.trainable_scope}_in_{stage}")
            if stage != "targeted_refinement" and act.retain_kl_weight != 0.0:
                errors.append(f"canary_{idx}_illegal_kl_in_{stage}")

            # Ensure no NaN/Inf in weights and valid class coverage
            for cname in (obs_d.get("per_class_metrics") or {}).keys():
                if cname not in act.class_loss_weights or not math.isfinite(act.class_loss_weights[cname]):
                    errors.append(f"canary_{idx}_missing_or_nan_loss_weight:{cname}")
                if cname not in act.class_sampling_weights or not math.isfinite(act.class_sampling_weights[cname]):
                    errors.append(f"canary_{idx}_missing_or_nan_sampling_weight:{cname}")

            if check_ood_conservatism and stage == "adaptive_training":
                used = float(obs_d.get("used_optimizer_steps", 0) or 0)
                rem = float(obs_d.get("remaining_optimizer_steps", 0) or 0)
                p_frac = (used / (used + rem)) if (used + rem) > 0.0 else 0.0
                if _progress_phase_bucket(p_frac) == "q1":
                    if float(act.boundary_emphasis_weight) > 0.30:
                        errors.append(
                            f"canary_{idx}_ood_q1_boundary:{act.boundary_emphasis_weight:.4f}>0.30"
                        )
                    if float(act.focus_ratio) > 0.30:
                        errors.append(
                            f"canary_{idx}_ood_q1_focus:{act.focus_ratio:.4f}>0.30"
                        )
                    gap_vals = [float(v) for v in (obs_d.get("train_audit_vs_dev_gap") or {}).values()]
                    mean_gap = (sum(gap_vals) / len(gap_vals)) if gap_vals else 0.0
                    if (not continual_only) and mean_gap < 0.15 and raw_scope != "all" and raw_kl > 0.10:
                        errors.append(
                            f"canary_{idx}_ood_q1_non_overfit_scope_kl:{raw_scope}:{raw_kl:.4f}"
                        )

        if check_ood_conservatism:
            ok_ood, ood_errs = SkillGatekeeper.ood_canary_check(template_or_card)
            if not ok_ood:
                errors.extend(ood_errs)

        return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# 4b. Adoption-Aware Card Utility Registry (SkeMex-style Asymmetric Updates)
# ---------------------------------------------------------------------------


@dataclass
class CardUtilityEntry:
    """Tracked adoption and SkeMex asymmetric utility state for one evolved Method Card."""

    card_id: str
    card_filename: str
    utility: float = 0.5
    adoptions: int = 0
    positive_adoptions: int = 0
    negative_adoptions: int = 0
    harm_adoptions: int = 0
    status: Literal["ACTIVE", "DEPRECATED"] = "ACTIVE"
    last_updated_utc: str = ""
    seen_run_episodes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CardUtilityEntry":
        st_raw = str(data.get("status", "ACTIVE")).upper()
        status_val: Literal["ACTIVE", "DEPRECATED"] = (
            "DEPRECATED" if st_raw == "DEPRECATED" else "ACTIVE"
        )
        return cls(
            card_id=str(data["card_id"]),
            card_filename=str(data.get("card_filename") or f"{data['card_id']}.md"),
            utility=_clamp(float(data.get("utility", 0.5)), 0.0, 1.0),
            adoptions=int(data.get("adoptions", 0)),
            positive_adoptions=int(data.get("positive_adoptions", 0)),
            negative_adoptions=int(data.get("negative_adoptions", 0)),
            harm_adoptions=int(data.get("harm_adoptions", 0)),
            status=status_val,
            last_updated_utc=str(data.get("last_updated_utc", "")),
            seen_run_episodes=[str(x) for x in (data.get("seen_run_episodes") or [])],
        )


def _card_frontmatter_compatible_with_obs(
    meta: dict[str, Any],
    obs: dict[str, Any],
) -> bool:
    """Check optional frontmatter routing compatibility before attributing via family overlap."""
    if not meta:
        return True
    exp = dict(obs.get("exposure_stats") or {})
    bb = str(exp.get("backbone") or obs.get("backbone") or "").strip().lower()
    if bb and isinstance(meta.get("backbones"), list) and meta["backbones"]:
        allowed_bbs = [str(b).lower() for b in meta["backbones"]]
        if "all" not in allowed_bbs and "*" not in allowed_bbs:
            obs_paradigm = classify_backbone_paradigm(bb)
            if bb not in allowed_bbs and obs_paradigm not in allowed_bbs:
                if not any(classify_backbone_paradigm(ab) == obs_paradigm for ab in allowed_bbs):
                    return False

    stage = str(obs.get("stage") or "").strip().lower()
    if stage and isinstance(meta.get("stages"), list) and meta["stages"]:
        allowed_stages = [str(s).lower() for s in meta["stages"]]
        if "all" not in allowed_stages and "*" not in allowed_stages and stage not in allowed_stages:
            return False

    ssl_tel = obs.get("ssl_telemetry") or {}
    if isinstance(meta.get("modes"), list) and meta["modes"]:
        has_ssl_flag = bool(ssl_tel) or ("is_ssl" in exp) or ("ssl_enabled" in exp)
        if has_ssl_flag:
            is_ssl = bool(ssl_tel) or bool(exp.get("is_ssl") or exp.get("ssl_enabled"))
            allowed_modes = [str(m).lower() for m in meta["modes"]]
            if "all" not in allowed_modes and "*" not in allowed_modes:
                if is_ssl and "ssl" not in allowed_modes:
                    return False
                if (not is_ssl) and not any(m in allowed_modes for m in ("supervised", "sup")):
                    return False
    return True


@dataclass
class CardUtilityRegistry:
    """
    Zero-API SkeMex-style adoption-aware utility registry updating ONLY adopted cards
    with asymmetric positive / non-harm negative / heavy harm penalties.
    """

    entries: dict[str, CardUtilityEntry] = field(default_factory=dict)
    alpha: float = 0.2
    lambda_pos: float = 1.0
    lambda_neg: float = 0.10
    lambda_harm: float = 0.50
    deprecation_threshold: float = 0.30
    min_adoptions_for_deprecation: int = 2
    initial_utility: float = 0.5

    def register_card(
        self,
        card_id: str,
        card_filename: str | None = None,
        *,
        initial_utility: float | None = None,
    ) -> CardUtilityEntry:
        cid = Path(card_id).stem if str(card_id).endswith(".md") else str(card_id)
        fname = str(card_filename) if card_filename else f"{cid}.md"
        if cid not in self.entries:
            init_u = self.initial_utility if initial_utility is None else float(initial_utility)
            self.entries[cid] = CardUtilityEntry(
                card_id=cid,
                card_filename=fname,
                utility=_clamp(init_u, 0.0, 1.0),
            )
        elif card_filename:
            self.entries[cid].card_filename = fname
        return self.entries[cid]

    def is_deprecated(self, card_stem_or_filename: str) -> bool:
        key = Path(card_stem_or_filename).stem if str(card_stem_or_filename).endswith(".md") else str(card_stem_or_filename)
        entry = self.entries.get(key)
        return bool(entry is not None and entry.status == "DEPRECATED")

    def get_utility(self, card_stem_or_filename: str, default: float = 0.5) -> float:
        key = Path(card_stem_or_filename).stem if str(card_stem_or_filename).endswith(".md") else str(card_stem_or_filename)
        entry = self.entries.get(key)
        return float(entry.utility) if entry is not None else float(default)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": "medagent_card_utility_v1",
            "alpha": float(self.alpha),
            "lambda_pos": float(self.lambda_pos),
            "lambda_neg": float(self.lambda_neg),
            "lambda_harm": float(self.lambda_harm),
            "deprecation_threshold": float(self.deprecation_threshold),
            "min_adoptions_for_deprecation": int(self.min_adoptions_for_deprecation),
            "initial_utility": float(self.initial_utility),
            "card_count": len(self.entries),
            "deprecated_count": sum(1 for e in self.entries.values() if e.status == "DEPRECATED"),
            "entries": {k: self.entries[k].to_dict() for k in sorted(self.entries.keys())},
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "CardUtilityRegistry":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        entries_raw = dict(data.get("entries") or {})
        entries: dict[str, CardUtilityEntry] = {}
        for k, val in entries_raw.items():
            if isinstance(val, dict):
                item = dict(val)
                item.setdefault("card_id", str(k))
                ent = CardUtilityEntry.from_dict(item)
                entries[ent.card_id] = ent
        return cls(
            entries=entries,
            alpha=float(data.get("alpha", 0.2)),
            lambda_pos=float(data.get("lambda_pos", 1.0)),
            lambda_neg=float(data.get("lambda_neg", 0.10)),
            lambda_harm=float(data.get("lambda_harm", 0.50)),
            deprecation_threshold=float(data.get("deprecation_threshold", 0.30)),
            min_adoptions_for_deprecation=int(data.get("min_adoptions_for_deprecation", 2)),
            initial_utility=float(data.get("initial_utility", 0.5)),
        )

    @staticmethod
    def _normalize_candidate_cards(
        candidate_cards: Sequence[str | Path | dict[str, Any]] | str | Path,
    ) -> list[dict[str, Any]]:
        if isinstance(candidate_cards, (str, Path)):
            p = Path(candidate_cards)
            items: list[Any] = sorted(p.glob("*.md")) if p.is_dir() else [p]
        else:
            items = list(candidate_cards)

        parsed: list[dict[str, Any]] = []
        for item in items:
            if isinstance(item, dict):
                fname = str(item.get("card_filename") or f"{item.get('card_id', item.get('proposal_id', 'card'))}.md")
                cid = Path(fname).stem
                md_text = str(item.get("markdown") or "")
                meta, _, _ = _parse_yaml_frontmatter(md_text) if md_text else ({}, "", [])
                meta_d = meta if isinstance(meta, dict) else {}
                tpl = dict(item.get("role_slot_template") or {})
                fams = set(str(f) for f in (item.get("modified_families") or tpl.get("modified_families") or []))
                if isinstance(meta_d.get("modified_families"), list):
                    fams.update(str(f) for f in meta_d["modified_families"])
                tids = set(str(t) for t in (item.get("proven_template_ids") or []))
                if md_text:
                    tids.update(re.findall(r"\btpl_[A-Za-z0-9_]+\b", md_text))
                pids = set(str(p) for p in ([item["proposal_id"]] if item.get("proposal_id") else []))
                parsed.append(
                    {
                        "card_id": cid,
                        "card_filename": fname,
                        "template_ids": tids,
                        "proposal_ids": pids,
                        "modified_families": fams,
                        "meta": meta_d,
                    }
                )
            else:
                p = Path(item)
                if not p.is_file():
                    continue
                md_text = p.read_text(encoding="utf-8")
                meta, _, _ = _parse_yaml_frontmatter(md_text)
                meta_d = meta if isinstance(meta, dict) else {}
                fams: set[str] = set()
                if isinstance(meta_d.get("modified_families"), list):
                    fams.update(str(f) for f in meta_d["modified_families"] if str(f))
                jb_match = re.search(r"```json\s*(.*?)\s*```", md_text, flags=re.DOTALL | re.IGNORECASE)
                if jb_match:
                    try:
                        jb = json.loads(jb_match.group(1))
                        if isinstance(jb, dict):
                            fams.update(str(f) for f in (jb.get("modified_families") or []) if str(f))
                            if not fams:
                                _, inferred = compute_action_delta({}, jb.get("scalar_knobs") or {})
                                fams.update(inferred)
                                for s_field in (jb.get("slot_knobs") or {}).keys():
                                    if s_field == "class_sampling_weights":
                                        fams.add("sampling")
                                    elif s_field == "class_loss_weights":
                                        fams.add("loss_weights")
                                    elif s_field == "pseudo_label_class_thresholds":
                                        fams.add("pseudo_thresholds")
                    except Exception:
                        pass
                tids = set(re.findall(r"\btpl_[A-Za-z0-9_]+\b", md_text))
                pids = set(re.findall(r"\bprop_[A-Za-z0-9_]+\b", md_text))
                parsed.append(
                    {
                        "card_id": p.stem,
                        "card_filename": p.name,
                        "template_ids": tids,
                        "proposal_ids": pids,
                        "modified_families": fams,
                        "meta": meta_d,
                    }
                )
        return parsed

    def update_from_run(
        self,
        run_dir: str | Path,
        candidate_cards: Sequence[str | Path | dict[str, Any]] | str | Path,
    ) -> dict[str, Any]:
        """
        Parse `decision_replay.jsonl` + `run_state.json` (zero extra API calls) to detect
        adoption signals per card and apply asymmetric SkeMex utility updates ONLY to
        adopted cards.
        """
        rdir = Path(run_dir)
        rs_path = rdir / "run_state.json"
        replay_path = rdir / "decision_replay.jsonl"
        cards = self._normalize_candidate_cards(candidate_cards)
        for c in cards:
            self.register_card(c["card_id"], c["card_filename"])

        if not (rs_path.is_file() and replay_path.is_file() and cards):
            return {
                "source_run_id": rdir.name,
                "episodes_scanned": 0,
                "adoptions_recorded": 0,
                "updated_card_ids": [],
                "deprecated_card_ids": sorted(
                    k for k, e in self.entries.items() if e.status == "DEPRECATED"
                ),
            }

        run_state = json.loads(rs_path.read_text(encoding="utf-8"))
        source_run_id = str(run_state.get("run_id") or rdir.name)
        segment_logs = list(run_state.get("segment_logs") or [])
        seg_by_ep = {int(s["episode_id"]): s for s in segment_logs if "episode_id" in s}

        replay_records: list[dict[str, Any]] = []
        for ln in replay_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                replay_records.append(json.loads(ln))
        replay_records.sort(key=lambda rec: int(rec.get("episode_id", 0)))

        last_safe_policy: dict[str, Any] = {}
        episodes_scanned = 0
        adoptions_recorded = 0
        updated_ids: set[str] = set()
        now_utc = datetime.now(timezone.utc).isoformat()

        for rec in replay_records:
            ep = int(rec.get("episode_id", 0))
            next_seg = seg_by_ep.get(ep + 1)
            if next_seg is None:
                continue
            episodes_scanned += 1
            obs = dict(rec.get("observation") or {})
            act = dict(rec.get("action") or {})
            act_type = str(act.get("action_type", "update_policy"))
            _, action_mod_fams = compute_action_delta(last_safe_policy, act)
            act_fams_set = {str(f) for f in action_mod_fams}

            diag = dict(act.get("diagnosis") or {})
            search_chunks = [
                str(rec.get("reasoning_content") or ""),
                *[str(x) for x in (diag.get("facts") or [])],
                *[str(x) for x in (diag.get("evidence_refs") or [])],
            ]
            search_blob = "\n".join(search_chunks).lower()

            prev_dice = float(obs.get("macro_dice", 0.0))
            next_dice = float(next_seg.get("macro_dice", 0.0))
            delta_dev = next_dice - prev_dice
            was_rb = next_seg.get("controller_decision") == "rollback_triggered"

            if was_rb or delta_dev < -0.005:
                outcome_kind = "harm"
                reward = -float(self.lambda_harm)
            elif delta_dev > 0.0:
                outcome_kind = "positive"
                reward = float(self.lambda_pos)
            else:
                outcome_kind = "negative"
                reward = -float(self.lambda_neg)

            run_ep_key = f"{source_run_id}:{ep}"
            for card in cards:
                cid = card["card_id"]
                explicit_tokens = {
                    cid.lower(),
                    card["card_filename"].lower(),
                    *(t.lower() for t in card["template_ids"]),
                    *(p.lower() for p in card["proposal_ids"]),
                }
                explicit_hit = any(tok and tok in search_blob for tok in explicit_tokens)
                family_hit = bool(
                    card["modified_families"]
                    and act_fams_set
                    and (card["modified_families"] & act_fams_set)
                    and _card_frontmatter_compatible_with_obs(card["meta"], obs)
                )
                if not (explicit_hit or family_hit):
                    continue

                entry = self.entries[cid]
                if run_ep_key in entry.seen_run_episodes:
                    continue
                entry.seen_run_episodes.append(run_ep_key)
                entry.adoptions += 1
                if outcome_kind == "harm":
                    entry.harm_adoptions += 1
                elif outcome_kind == "positive":
                    entry.positive_adoptions += 1
                else:
                    entry.negative_adoptions += 1

                entry.utility = round(
                    _clamp(entry.utility + float(self.alpha) * reward, 0.0, 1.0), 6
                )
                if (
                    entry.utility < float(self.deprecation_threshold)
                    and entry.adoptions >= int(self.min_adoptions_for_deprecation)
                ):
                    entry.status = "DEPRECATED"
                elif entry.utility >= float(self.deprecation_threshold):
                    entry.status = "ACTIVE"
                entry.last_updated_utc = now_utc
                adoptions_recorded += 1
                updated_ids.add(cid)

            if (not was_rb) and act_type in ("update_policy", "enter_refinement"):
                last_safe_policy = dict(act)

        return {
            "source_run_id": source_run_id,
            "episodes_scanned": episodes_scanned,
            "adoptions_recorded": adoptions_recorded,
            "updated_card_ids": sorted(updated_ids),
            "deprecated_card_ids": sorted(
                k for k, e in self.entries.items() if e.status == "DEPRECATED"
            ),
        }


# ---------------------------------------------------------------------------
# 5. Zero-API Offline DistilledGraphPlanner
# ---------------------------------------------------------------------------


class DistilledGraphPlanner:
    """
    Zero-API deterministic planner combining `CausalExperienceStore` prior retrieval
    with `SSLRuleBasedPlanner` / `RuleBasedPlanner` fallback and replay logging.
    """

    def __init__(
        self,
        experience_store: CausalExperienceStore | str | Path | None = None,
        replay_log_path: str | Path | None = None,
        *,
        min_similarity: float = 0.55,
        fallback_planner: Any | None = None,
        model_name: str = "distilled_graph_planner",
        require_proven_paradigm: bool = False,
        strict_ssl_match: bool = False,
        max_consecutive_template_repeats: int = 1,
        live_fallback_planner: Any | None = None,
    ) -> None:
        if experience_store is None:
            self.store = CausalExperienceStore()
        elif isinstance(experience_store, (str, Path)):
            p = Path(experience_store)
            self.store = CausalExperienceStore.load(p) if p.is_file() else CausalExperienceStore()
        else:
            self.store = experience_store

        self.replay_log_path = Path(replay_log_path) if replay_log_path else None
        self.min_similarity = float(min_similarity)
        self.fallback_planner = fallback_planner
        self.model_name = str(model_name)
        self.require_proven_paradigm = bool(require_proven_paradigm)
        self.strict_ssl_match = bool(strict_ssl_match)
        self.max_consecutive_template_repeats = int(max_consecutive_template_repeats)
        self.live_fallback_planner = live_fallback_planner
        self._last_template_id: str | None = None
        self._last_macro_dice: float | None = None
        self._consecutive_template_repeats: int = 0

    def _get_fallback(self, is_ssl: bool) -> Any:
        if self.fallback_planner is not None:
            return self.fallback_planner
        if is_ssl:
            return SSLRuleBasedPlanner(replay_log_path=None, calibrated=True)
        return RuleBasedPlanner(replay_log_path=None)

    def _write_replay_record(
        self,
        obs: ObservationPacket,
        action: ActionProposal,
        *,
        routing_decision: str | None = None,
        proven_count: int | None = None,
        obs_paradigm: str | None = None,
    ) -> None:
        if self.replay_log_path is None:
            return
        self.replay_log_path.parent.mkdir(parents=True, exist_ok=True)
        record: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": self.model_name,
            "skill_sha256": f"distilled-store-{len(self.store.nodes)}",
            "episode_id": obs.episode_id,
            "state_version": obs.state_version,
            "observation": obs.model_dump(),
            "reasoning_content": "; ".join(action.diagnosis.facts) + " | " + action.diagnosis.hypothesis,
            "raw_content": action.model_dump_json(),
            "action": action.model_dump(),
            "usage": {},
        }
        if routing_decision is not None:
            record["routing_decision"] = routing_decision
        if proven_count is not None:
            record["proven_count"] = int(proven_count)
        if obs_paradigm is not None:
            record["obs_paradigm"] = obs_paradigm
        with self.replay_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _invoke_fallback(
        self,
        obs: ObservationPacket,
        protocol_id: str,
        *,
        is_ssl: bool,
        routing_decision: str,
        proven_count: int,
        obs_paradigm: str,
    ) -> ActionProposal:
        fb = (
            self.live_fallback_planner
            if self.live_fallback_planner is not None
            else self._get_fallback(is_ssl)
        )
        orig_fb_replay = getattr(fb, "replay_log_path", None)
        suppress_fb_log = (
            orig_fb_replay is not None
            and self.replay_log_path is not None
            and Path(orig_fb_replay) == self.replay_log_path
        )
        if suppress_fb_log:
            try:
                fb.replay_log_path = None
            except AttributeError:
                suppress_fb_log = False
        try:
            action = fb.propose(obs, protocol_id)
        finally:
            if suppress_fb_log:
                try:
                    fb.replay_log_path = orig_fb_replay
                except AttributeError:
                    pass
        if not isinstance(action, ActionProposal):
            action = ActionProposal.model_validate(action)

        diag_facts = [
            f"routing_decision={routing_decision}",
            f"proven_count={proven_count}",
            f"paradigm={obs_paradigm}",
            *(list(action.diagnosis.facts or [])),
        ]
        updated_diag = action.diagnosis.model_copy(update={"facts": diag_facts})
        return action.model_copy(update={"diagnosis": updated_diag})

    def propose(self, obs: ObservationPacket, protocol_id: str) -> ActionProposal:
        exp = dict(obs.exposure_stats or {})
        if obs.ssl_telemetry:
            is_ssl = True
        elif "is_ssl" in exp and exp["is_ssl"] is not None:
            is_ssl = bool(exp["is_ssl"])
        else:
            is_ssl = "ssl" in protocol_id.lower()

        obs_dict = obs.model_dump()
        obs_backbone = str(exp.get("backbone") or obs_dict.get("backbone") or "segresnet")
        obs_paradigm = classify_backbone_paradigm(obs_backbone)
        p_streak = _infer_plateau_streak_from_obs(obs_dict)

        proven_count = sum(
            1
            for n in self.store.nodes
            if n.status == "PROVEN"
            and n.paradigm == obs_paradigm
            and (not self.strict_ssl_match or bool(n.is_ssl) == is_ssl)
        )

        if self.require_proven_paradigm and proven_count == 0:
            routing_decision = "abstain_no_proven_paradigm"
            self._last_template_id = None
            self._consecutive_template_repeats = 0
            self._last_macro_dice = float(obs.macro_dice)
            action = self._invoke_fallback(
                obs,
                protocol_id,
                is_ssl=is_ssl,
                routing_decision=routing_decision,
                proven_count=proven_count,
                obs_paradigm=obs_paradigm,
            )
            self._write_replay_record(
                obs,
                action,
                routing_decision=routing_decision,
                proven_count=proven_count,
                obs_paradigm=obs_paradigm,
            )
            return action

        priors = self.store.retrieve_prior(
            obs,
            plateau_streak=p_streak,
            top_k=3,
            min_similarity=self.min_similarity,
            require_paradigm=(obs_paradigm if self.require_proven_paradigm else None),
            require_is_ssl=(is_ssl if self.strict_ssl_match else None),
        )
        # Prefer PROVEN or positive-utility priors, enforcing anti-repeat lock-in guard
        candidates = [
            p
            for p in priors
            if p["status"] == "PROVEN" or float(p["mean_detrended_utility"]) > 0.0
        ]
        chosen = None
        anti_repeat_skipped = False
        for cand in candidates:
            tpl_id = str(cand["template_id"])
            if (
                self.max_consecutive_template_repeats >= 1
                and self._last_template_id is not None
                and tpl_id == self._last_template_id
                and self._consecutive_template_repeats >= int(self.max_consecutive_template_repeats)
                and self._last_macro_dice is not None
                and float(obs.macro_dice) <= float(self._last_macro_dice)
            ):
                anti_repeat_skipped = True
                continue
            chosen = cand
            break

        if chosen is not None:
            routing_decision = "distilled_template"
            chosen_id = str(chosen["template_id"])
            if chosen_id == self._last_template_id:
                self._consecutive_template_repeats += 1
            else:
                self._consecutive_template_repeats = 1
            self._last_template_id = chosen_id
            self._last_macro_dice = float(obs.macro_dice)

            tpl = dict(chosen["role_slot_template"])
            inst = instantiate_template_for_obs(tpl, obs)
            inst["run_id"] = obs.run_id
            inst["episode_id"] = obs.episode_id
            inst["expected_state_version"] = obs.state_version
            inst["parent_checkpoint_id"] = obs.current_checkpoint_id
            inst["evaluation_protocol_id"] = protocol_id
            inst["action_id"] = f"distilled-{uuid.uuid4().hex[:8]}"

            if is_ssl and float(inst.get("unlabeled_consistency_weight", 0.0)) == 0.0:
                inst["unlabeled_consistency_weight"] = 0.5
                inst["bcp_prob"] = max(float(inst.get("bcp_prob", 0.0)), 0.5)

            diag = dict(inst.get("diagnosis") or {})
            diag["facts"] = [
                f"Matched {chosen['status']} template {chosen['template_id']} (sim={chosen['similarity']:.3f}, util={chosen['mean_detrended_utility']:+.4f})",
                f"routing_decision={routing_decision}, proven_count={proven_count}, paradigm={obs_paradigm}",
                *(diag.get("facts") or [])[:2],
            ]
            diag["evidence_refs"] = [
                f"template:{chosen['template_id']}",
                f"episode:{obs.episode_id}",
            ]
            inst["diagnosis"] = diag
            action = ActionProposal.model_validate(inst)
        else:
            routing_decision = (
                "abstain_anti_repeat_fallback"
                if anti_repeat_skipped
                else "fallback_no_matching_prior"
            )
            self._last_template_id = None
            self._consecutive_template_repeats = 0
            self._last_macro_dice = float(obs.macro_dice)
            action = self._invoke_fallback(
                obs,
                protocol_id,
                is_ssl=is_ssl,
                routing_decision=routing_decision,
                proven_count=proven_count,
                obs_paradigm=obs_paradigm,
            )

        self._write_replay_record(
            obs,
            action,
            routing_decision=routing_decision,
            proven_count=proven_count,
            obs_paradigm=obs_paradigm,
        )
        return action
