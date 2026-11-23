"""Thin nnU-Net v2 adapter supporting zero-intervention equivalence, policy_version sync, and Drive rolling checkpoints."""

from __future__ import annotations

import contextlib
import copy
import inspect
import json
import math
import os
import re
import shutil

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np


@dataclass
class PolicyRuntimeConfig:
    """Executable runtime policy parameters synchronized across dataloader workers and loss."""

    policy_version: int = 0
    focus_ratio: float = 0.0
    class_sampling_weights: dict[str, float] = field(
        default_factory=lambda: {"RV": 1.0, "MLV": 1.0, "LVC": 1.0}
    )
    case_hardness_gamma: float = 0.0
    min_patient_sampling_floor: float = 0.2
    augmentation_profile: str = "default"
    class_loss_weights: dict[str, float] = field(
        default_factory=lambda: {"RV": 1.0, "MLV": 1.0, "LVC": 1.0}
    )
    boundary_emphasis_weight: float = 0.0
    retain_kl_weight: float = 0.0
    trainable_scope: str = "all"
    lr_scale: float = 1.0
    ssl_enabled: bool = False
    unlabeled_consistency_weight: float = 0.0
    bcp_prob: float = 0.0
    pseudo_label_class_thresholds: dict[str, float] = field(
        default_factory=lambda: {"RV": 0.85, "MLV": 0.85, "LVC": 0.85}
    )
    uncertainty_weight: float = 1.0
    ema_decay: float = 0.995
    diffusion_timestep_mode: str = "uniform"
    prompt_bbox_jitter: int = 2
    prompt_trust_weight: float = 0.5
    protected_classes: list[str] = field(default_factory=list)
    stage: str = "adaptive_training"
    continual_mode: bool = False
    continual_old_num_classes: int | None = None
    continual_pseudo_threshold: float = 0.75
    continual_unbiased_ce: bool = True

    @classmethod
    def from_action_dict(
        cls,
        data: dict[str, Any],
        policy_version: int,
        ssl_enabled: bool | None = None,
        stage: str | None = None,
        budget: Any | None = None,
    ) -> "PolicyRuntimeConfig":
        raw_ssl = bool(data.get("ssl_enabled", False)) if data else False
        resolved_ssl = raw_ssl if ssl_enabled is None else bool(ssl_enabled)
        resolved_stage = str(
            stage if stage is not None else (data.get("stage", "adaptive_training") if data else "adaptive_training")
        )
        c_mode = bool(
            data["continual_mode"]
            if data and "continual_mode" in data
            else (getattr(budget, "continual_mode", False) if budget is not None else False)
        )
        raw_old_k = (
            data["continual_old_num_classes"]
            if data and "continual_old_num_classes" in data
            else (getattr(budget, "continual_old_num_classes", None) if budget is not None else None)
        )
        c_old_k = int(raw_old_k) if raw_old_k is not None else None
        c_thr = float(
            data["continual_pseudo_threshold"]
            if data and "continual_pseudo_threshold" in data
            else (getattr(budget, "continual_pseudo_threshold", 0.75) if budget is not None else 0.75)
        )
        c_unb = bool(
            data["continual_unbiased_ce"]
            if data and "continual_unbiased_ce" in data
            else (getattr(budget, "continual_unbiased_ce", True) if budget is not None else True)
        )
        if not data:
            return cls(
                policy_version=0,
                ssl_enabled=resolved_ssl,
                stage=resolved_stage,
                continual_mode=c_mode,
                continual_old_num_classes=c_old_k,
                continual_pseudo_threshold=c_thr,
                continual_unbiased_ce=c_unb,
            )
        diag = data.get("diagnosis") or {}
        prot = list(diag.get("protected_classes", data.get("protected_classes", [])))
        u_weight = float(data.get("unlabeled_consistency_weight", 0.0))
        return cls(
            policy_version=policy_version,
            focus_ratio=float(data.get("focus_ratio", 0.0)),
            class_sampling_weights=dict(
                data.get("class_sampling_weights", {"RV": 1.0, "MLV": 1.0, "LVC": 1.0})
            ),
            case_hardness_gamma=float(data.get("case_hardness_gamma", 0.0)),
            min_patient_sampling_floor=float(data.get("min_patient_sampling_floor", 0.2)),
            augmentation_profile=str(data.get("augmentation_profile", "default")),
            class_loss_weights=dict(
                data.get("class_loss_weights", {"RV": 1.0, "MLV": 1.0, "LVC": 1.0})
            ),
            boundary_emphasis_weight=float(data.get("boundary_emphasis_weight", 0.0)),
            retain_kl_weight=float(data.get("retain_kl_weight", 0.0)),
            trainable_scope=str(data.get("trainable_scope", "all")),
            lr_scale=float(data.get("lr_scale", 1.0)),
            ssl_enabled=resolved_ssl or (u_weight > 0.0),
            unlabeled_consistency_weight=u_weight,
            bcp_prob=float(data.get("bcp_prob", 0.0)),
            pseudo_label_class_thresholds=dict(
                data.get("pseudo_label_class_thresholds", {"RV": 0.85, "MLV": 0.85, "LVC": 0.85})
            ),
            uncertainty_weight=float(data.get("uncertainty_weight", 1.0)),
            ema_decay=float(data.get("ema_decay", 0.995)),
            diffusion_timestep_mode=str(data.get("diffusion_timestep_mode", "uniform")),
            prompt_bbox_jitter=int(data.get("prompt_bbox_jitter", 2)),
            prompt_trust_weight=float(data.get("prompt_trust_weight", 0.5)),
            protected_classes=prot,
            stage=resolved_stage,
            continual_mode=c_mode,
            continual_old_num_classes=c_old_k,
            continual_pseudo_threshold=c_thr,
            continual_unbiased_ce=c_unb,
        )


def compute_case_sampling_probs(
    case_keys: Sequence[str],
    case_hardness_scores: dict[str, float] | None,
    policy: PolicyRuntimeConfig,
) -> np.ndarray | None:
    """
    Return None when policy_version == 0 so native uniform sampling is strictly preserved.
    When active, mixes uniform base coverage (1 - focus_ratio) with hardness-weighted focus
    while respecting min_patient_sampling_floor per patient.
    """
    if policy.policy_version == 0 or policy.focus_ratio <= 0.0 or not case_keys:
        return None

    n = len(case_keys)
    uniform = np.full(n, 1.0 / n, dtype=np.float64)
    scores = np.array(
        [max(1e-6, float((case_hardness_scores or {}).get(k, 1.0))) for k in case_keys],
        dtype=np.float64,
    )
    focus = np.power(scores, policy.case_hardness_gamma)
    focus = focus / focus.sum()

    mixed = (1.0 - policy.focus_ratio) * uniform + policy.focus_ratio * focus
    floor_val = policy.min_patient_sampling_floor / n
    mixed = np.maximum(mixed, floor_val)
    return mixed / mixed.sum()


def compute_class_sampling_probs(
    eligible_classes: Sequence[int],
    class_id_to_name: dict[int, str],
    policy: PolicyRuntimeConfig,
) -> np.ndarray | None:
    """
    Return None when policy_version == 0 (preserving native np.random.choice unweighted path).
    """
    if policy.policy_version == 0 or policy.focus_ratio <= 0.0 or not eligible_classes:
        return None
    n = len(eligible_classes)
    uniform = np.full(n, 1.0 / n, dtype=np.float64)
    weights = np.array(
        [
            float(policy.class_sampling_weights.get(class_id_to_name.get(int(cid), ""), 1.0))
            for cid in eligible_classes
        ],
        dtype=np.float64,
    )
    weights = np.maximum(weights, 1e-6)
    focus = weights / weights.sum()
    mixed = (1.0 - policy.focus_ratio) * uniform + policy.focus_ratio * focus
    return mixed / mixed.sum()


class PolicyControlledSampler:
    """
    Lightweight batch-sampling simulator & worker policy carrier.
    When policy_version == 0, consumes the exact same RNG sequence as native baseline.
    """

    def __init__(
        self,
        case_keys: Sequence[str],
        class_id_to_name: dict[int, str],
        policy: PolicyRuntimeConfig | None = None,
        case_hardness_scores: dict[str, float] | None = None,
    ) -> None:
        self.case_keys = list(case_keys)
        self.class_id_to_name = dict(class_id_to_name)
        self.policy = policy or PolicyRuntimeConfig(policy_version=0)
        self.case_hardness_scores = case_hardness_scores or {}

    def sample_batch_indices(
        self,
        batch_size: int,
        rng: np.random.RandomState,
    ) -> dict[str, Any]:
        case_probs = compute_case_sampling_probs(
            self.case_keys, self.case_hardness_scores, self.policy
        )
        # Native path: uniform np.random.choice without p argument
        chosen_idx = (
            rng.choice(len(self.case_keys), size=batch_size, replace=True)
            if case_probs is None
            else rng.choice(len(self.case_keys), size=batch_size, replace=True, p=case_probs)
        )
        chosen_cases = [self.case_keys[i] for i in chosen_idx]

        eligible = sorted(self.class_id_to_name.keys())
        cls_probs = compute_class_sampling_probs(eligible, self.class_id_to_name, self.policy)
        chosen_classes = [
            int(
                rng.choice(eligible)
                if cls_probs is None
                else rng.choice(eligible, p=cls_probs)
            )
            for _ in range(batch_size)
        ]
        return {
            "keys": chosen_cases,
            "chosen_classes": chosen_classes,
            "policy_version": self.policy.policy_version,
        }


def compute_weighted_loss_numpy(
    probs: np.ndarray,
    target_onehot: np.ndarray,
    policy: PolicyRuntimeConfig,
    class_id_to_name: dict[int, str],
) -> float:
    """Pure-NumPy reference weighted Dice+CE calculation for tests without PyTorch."""
    eps = 1e-7
    p = np.clip(probs, eps, 1.0 - eps)
    ce_per_class = -np.sum(target_onehot * np.log(p), axis=tuple(range(2, p.ndim)))
    if policy.policy_version == 0:
        return float(np.mean(ce_per_class))

    weights = np.array(
        [
            1.0
            if cid == 0
            else float(policy.class_loss_weights.get(class_id_to_name.get(cid, ""), 1.0))
            for cid in range(p.shape[1])
        ],
        dtype=np.float64,
    )
    return float(np.mean(ce_per_class * weights[None, :]))


def compute_foreground_protected_boundary_loss(
    logits: Any,
    target_idx: Any,
    *,
    probs: Any | None = None,
) -> Any:
    """
    Compute autocast-safe fp32 foreground-protected boundary loss:
      1) asymmetric boundary CE (`fg_b + 0.25 * bg_b`), and
      2) foreground boundary Dice (`1 - (2*(p_fg*fg_b).sum()+1) / ((p_fg*b_mask).sum()+fg_b.sum()+1)`),
    preventing outer background boundary pixels from overwhelming OOD foreground logits.
    """
    import torch
    import torch.nn.functional as F

    amp_ctx = (
        torch.amp.autocast(device_type=logits.device.type, enabled=False)
        if hasattr(torch, "amp") and logits.device.type in ("cuda", "cpu")
        else contextlib.nullcontext()
    )
    with amp_ctx:
        logits_f32 = logits.float()
        tgt = target_idx.long()
        fg = (tgt > 0).float().unsqueeze(1)
        if fg.ndim == 5:
            dil = F.max_pool3d(fg, kernel_size=3, stride=1, padding=1)
            ero = -F.max_pool3d(-fg, kernel_size=3, stride=1, padding=1)
        elif fg.ndim == 4:
            dil = F.max_pool2d(fg, kernel_size=3, stride=1, padding=1)
            ero = -F.max_pool2d(-fg, kernel_size=3, stride=1, padding=1)
        else:
            raise ValueError(
                f"Expected 4D (2D) or 5D (3D) foreground mask for boundary loss, got shape {tuple(fg.shape)}"
            )
        b_mask = (dil - ero).clamp(0.0, 1.0).squeeze(1)
        if float(b_mask.sum().item()) <= 0.0:
            return logits_f32.sum() * 0.0

        fg_b = b_mask * (tgt > 0).float()
        bg_b = b_mask * (tgt == 0).float()
        b_weight = fg_b + 0.25 * bg_b
        vox_ce = F.cross_entropy(logits_f32, tgt, reduction="none")
        b_ce = (vox_ce * b_weight).sum() / (b_weight.sum() + 1e-6)

        probs_f32 = probs.float() if probs is not None else torch.softmax(logits_f32, dim=1)
        if probs_f32.shape[1] > 1:
            p_fg_prob = probs_f32[:, 1:].sum(dim=1)
        else:
            p_fg_prob = 1.0 - probs_f32[:, 0]
        b_dice = 1.0 - (2.0 * (p_fg_prob * fg_b).sum() + 1.0) / (
            (p_fg_prob * b_mask).sum() + fg_b.sum() + 1.0
        )
        return 0.5 * b_ce + 0.5 * b_dice


class RollingCheckpointManager:
    """Maintains at most 3 Drive checkpoints (ref, best, prev) while keeping all JSON ledgers."""

    ROLES = ("ref", "best", "prev")

    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.role_paths: dict[str, Path] = {}

    def save_role(self, role: str, src_file: str | Path) -> Path:
        if role not in self.ROLES:
            raise ValueError(f"Unsupported rolling checkpoint role: {role}")
        src = Path(src_file)
        dst = self.checkpoint_dir / f"checkpoint_{role}{src.suffix}"
        tmp = self.checkpoint_dir / f".tmp_checkpoint_{role}{src.suffix}"
        shutil.copy2(src, tmp)
        tmp.replace(dst)
        for existing in self.checkpoint_dir.glob(f"checkpoint_{role}.*"):
            if existing.name != dst.name and existing.is_file():
                existing.unlink()
        self.role_paths[role] = dst
        return dst

    def list_retained_files(self) -> list[Path]:
        return sorted(p for p in self.checkpoint_dir.iterdir() if p.is_file())


def build_agent_nnunet_trainer_class() -> type:
    """
    Lazily build nnUNetTrainerAgent subclassing MIC-DKFZ/nnUNet's nnUNetTrainer.
    Only imports torch & nnunetv2 when called inside the GPU runtime (e.g. Colab).
    """
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from batchgenerators.dataloading.nondet_multi_threaded_augmenter import (
        NonDetMultiThreadedAugmenter,
    )
    from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
    from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA

    from medagent.continual_organ import (
        apply_continual_adapter_and_heads_scope,
        attach_continual_bottleneck_adapter,
        build_ref_anchor_from_state_dict,
        complete_old_organ_pseudo_labels,
        compute_mib_unbiased_ce_loss,
        compute_mib_unbiased_kd_loss,
        expand_segmentation_head_mib,
        extract_num_classes_from_state_dict,
    )
    from medagent.semi_supervised import (
        build_bcp_or_strong_ssl_batch,
        compute_kl_retention_loss,
        compute_ssl_consistency_loss,
        compute_teacher_pseudo_labels,
        update_ema_parameters,
    )

    def _move_to_device(obj: Any, device: Any) -> Any:
        if isinstance(obj, (list, tuple)):
            return [_move_to_device(item, device) for item in obj]
        if hasattr(obj, "to"):
            return obj.to(device, non_blocking=True)
        return obj

    def _set_deep_supervision_flag(net: Any, enabled: bool) -> None:
        raw = getattr(net, "_orig_mod", net)
        dec = getattr(raw, "decoder", None)
        if dec is not None and hasattr(dec, "deep_supervision"):
            dec.deep_supervision = bool(enabled)

    class AgentCompoundLoss(nn.Module):
        """Transparent pass-through at policy_version == 0; bounded class & boundary weighting when active."""

        def __init__(
            self,
            base_loss: nn.Module,
            policy_getter: Callable[[], PolicyRuntimeConfig],
            class_id_to_name: dict[int, str],
        ) -> None:
            super().__init__()
            self.base_loss = base_loss
            self._policy_getter = policy_getter
            self.class_id_to_name = class_id_to_name

        def forward(self, net_output: Any, target: Any) -> torch.Tensor:
            cfg = self._policy_getter()
            # Handle DeepSupervision lists cleanly by computing auxiliary term on highest-res output
            pred_hi = net_output[0] if isinstance(net_output, (list, tuple)) else net_output
            tgt_hi = target[0] if isinstance(target, (list, tuple)) else target
            if tgt_hi.ndim == pred_hi.ndim:
                tgt_idx = tgt_hi[:, 0].long()
            else:
                tgt_idx = tgt_hi.long()

            num_c = int(pred_hi.shape[1])
            old_k = cfg.continual_old_num_classes
            if (
                cfg.continual_mode
                and cfg.continual_unbiased_ce
                and old_k is not None
                and 1 <= int(old_k) < num_c
            ):
                class_weights = torch.ones(num_c, device=pred_hi.device, dtype=torch.float32)
                for cid, cname in self.class_id_to_name.items():
                    if 0 <= cid < num_c:
                        class_weights[cid] = float(cfg.class_loss_weights.get(cname, 1.0))
                ce_mib = compute_mib_unbiased_ce_loss(
                    pred_hi,
                    tgt_idx,
                    old_num_classes=int(old_k),
                    class_weights=class_weights,
                )
                probs = torch.softmax(pred_hi.float(), dim=1)
                tgt_oh = F.one_hot(tgt_idx.clamp(0, num_c - 1), num_classes=num_c)
                perm_dims = (0, tgt_idx.ndim) + tuple(range(1, tgt_idx.ndim))
                tgt_oh = tgt_oh.permute(*perm_dims).float()
                reduce_dims = (0,) + tuple(range(2, pred_hi.ndim))
                p_fg = probs[:, 1:]
                g_fg = tgt_oh[:, 1:]
                present = g_fg.sum(dim=reduce_dims) > 0
                if bool(present.any()):
                    inter = (p_fg * g_fg).sum(dim=reduce_dims)[present]
                    denom = (p_fg + g_fg).sum(dim=reduce_dims)[present]
                    dice_c = (2.0 * inter + 1.0) / (denom + 1.0)
                    w_fg = class_weights[1:][present]
                    dice_loss = ((1.0 - dice_c) * w_fg).sum() / w_fg.sum().clamp_min(1e-6)
                else:
                    dice_loss = pred_hi.float().sum() * 0.0
                total_mib = 0.5 * ce_mib + 0.5 * dice_loss
                if cfg.boundary_emphasis_weight > 0.0:
                    b_loss = compute_foreground_protected_boundary_loss(pred_hi, tgt_idx, probs=probs)
                    total_mib = total_mib + float(cfg.boundary_emphasis_weight) * 0.2 * b_loss
                return total_mib

            base_val = self.base_loss(net_output, target)
            if cfg.policy_version == 0:
                return base_val

            class_weights = torch.ones(pred_hi.shape[1], device=pred_hi.device, dtype=pred_hi.dtype)
            for cid, cname in self.class_id_to_name.items():
                if 0 <= cid < pred_hi.shape[1]:
                    class_weights[cid] = float(cfg.class_loss_weights.get(cname, 1.0))

            extra = torch.tensor(0.0, device=pred_hi.device, dtype=pred_hi.dtype)
            if any(abs(float(w) - 1.0) > 1e-6 for w in class_weights):
                # Mild bounded residual class-weighted CE to shift focus without altering base loss scale abruptly
                ce_weighted = F.cross_entropy(pred_hi, tgt_idx, weight=class_weights)
                ce_unweighted = F.cross_entropy(pred_hi, tgt_idx)
                extra = extra + 0.25 * (ce_weighted - ce_unweighted)

            if cfg.boundary_emphasis_weight > 0.0:
                b_loss = compute_foreground_protected_boundary_loss(pred_hi, tgt_idx)
                extra = extra.float() + float(cfg.boundary_emphasis_weight) * 0.2 * b_loss

            return base_val + extra

    class AgentControlledDataLoader(nnUNetDataLoader):
        """nnUNetDataLoader extension honoring PolicyRuntimeConfig and tagging policy_version."""

        def __init__(
            self,
            *args: Any,
            policy_config: PolicyRuntimeConfig | None = None,
            class_id_to_name: dict[int, str] | None = None,
            **kwargs: Any,
        ) -> None:
            self.policy_config = policy_config or PolicyRuntimeConfig(policy_version=0)
            self.class_id_to_name = class_id_to_name or {1: "RV", 2: "MLV", 3: "LVC"}
            super().__init__(*args, **kwargs)

        def get_bbox(self, *args: Any, **kwargs: Any):
            uses_class_locations = (
                ("class_locations" in kwargs)
                or (
                    "identifier" not in kwargs
                    and "class_locations" in inspect.signature(nnUNetDataLoader.get_bbox).parameters
                )
            )
            if uses_class_locations:
                data_shape = kwargs.get("data_shape", args[0] if len(args) > 0 else None)
                force_fg = bool(kwargs.get("force_fg", args[1] if len(args) > 1 else False))
                class_locations = kwargs.get("class_locations", args[2] if len(args) > 2 else None)
                overwrite_class = kwargs.get("overwrite_class", args[3] if len(args) > 3 else None)
                verbose = bool(kwargs.get("verbose", args[4] if len(args) > 4 else False))

                if (
                    self.policy_config.policy_version > 0
                    and force_fg
                    and class_locations is not None
                    and overwrite_class is None
                    and self.policy_config.focus_ratio > 0.0
                ):
                    eligible = [
                        int(c)
                        for c, locs in class_locations.items()
                        if not isinstance(c, tuple)
                        and locs is not None
                        and len(locs) > 0
                        and int(c) in self.class_id_to_name
                    ]
                    probs = compute_class_sampling_probs(
                        eligible, self.class_id_to_name, self.policy_config
                    )
                    if probs is not None and len(eligible) > 0:
                        overwrite_class = int(np.random.choice(eligible, p=probs))
                return super().get_bbox(
                    data_shape, force_fg, class_locations, overwrite_class, verbose
                )

            identifier = kwargs.get("identifier", args[0] if len(args) > 0 else None)
            data_shape = kwargs.get("data_shape", args[1] if len(args) > 1 else None)
            force_fg = bool(kwargs.get("force_fg", args[2] if len(args) > 2 else False))
            overwrite_class = kwargs.get("overwrite_class", args[3] if len(args) > 3 else None)
            verbose = bool(kwargs.get("verbose", args[4] if len(args) > 4 else False))
            if (
                self.policy_config.policy_version > 0
                and force_fg
                and overwrite_class is None
                and self.policy_config.focus_ratio > 0.0
            ):
                fg_locations = self._data.foreground_locations
                eligible = [
                    int(c)
                    for c in fg_locations.eligible_classes(identifier)
                    if not isinstance(c, tuple) and int(c) in self.class_id_to_name
                ]
                probs = compute_class_sampling_probs(
                    eligible, self.class_id_to_name, self.policy_config
                )
                if probs is not None and len(eligible) > 0:
                    overwrite_class = int(np.random.choice(eligible, p=probs))
            return super().get_bbox(identifier, data_shape, force_fg, overwrite_class, verbose)

        def generate_train_batch(self) -> dict[str, Any]:
            batch = super().generate_train_batch()
            batch["policy_version"] = self.policy_config.policy_version
            return batch

    class UnlabeledDataLoader(nnUNetDataLoader):
        """
        DataLoader for unlabeled SSL cases:
        forces oversample_foreground_percent=0.0 (so force_fg=False and GT class_locations are never used)
        and strips batch['target'] = None to guarantee zero unlabeled GT leakage.
        """

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["oversample_foreground_percent"] = 0.0
            super().__init__(*args, **kwargs)

        def get_do_oversample(self, sample_idx: int) -> bool:
            del sample_idx
            return False

        def get_bbox(self, *args: Any, **kwargs: Any):
            uses_class_locations = (
                ("class_locations" in kwargs)
                or (
                    "identifier" not in kwargs
                    and "class_locations" in inspect.signature(nnUNetDataLoader.get_bbox).parameters
                )
            )
            if uses_class_locations:
                data_shape = kwargs.get("data_shape", args[0] if len(args) > 0 else None)
                verbose = bool(kwargs.get("verbose", args[4] if len(args) > 4 else False))
                return super().get_bbox(data_shape, False, None, None, verbose)

            identifier = kwargs.get("identifier", args[0] if len(args) > 0 else None)
            data_shape = kwargs.get("data_shape", args[1] if len(args) > 1 else None)
            verbose = bool(kwargs.get("verbose", args[4] if len(args) > 4 else False))
            return super().get_bbox(identifier, data_shape, False, None, verbose)

        def generate_train_batch(self) -> dict[str, Any]:
            batch = super().generate_train_batch()
            batch["target"] = None
            return batch

    class nnUNetTrainerAgent(nnUNetTrainer):
        """Thin nnU-Net v2 adapter supporting segmented runs, SSL, KL retention, and worker rebuilds."""

        def __init__(
            self,
            plans: dict,
            configuration: str,
            fold: int,
            dataset_json: dict,
            device: torch.device = torch.device("cuda"),
        ) -> None:
            plans_copy = copy.deepcopy(plans)
            plans_copy.setdefault("continue_training", False)
            self.policy_config = PolicyRuntimeConfig(policy_version=0)
            self.case_hardness_scores: dict[str, float] = {}
            self.class_id_to_name = {
                int(v): k
                for k, v in dataset_json.get("labels", {}).items()
                if isinstance(v, int) and v > 0
            }
            super().__init__(plans_copy, configuration, fold, dataset_json, device=device)
            self.optimizer_steps_executed = 0
            self._train_started = False
            self.ssl_partition: dict[str, Any] | None = None
            self.labeled_case_ids: list[str] | None = None
            self.unlabeled_case_ids: list[str] | None = None
            self.dataloader_unlabeled = None
            self.teacher_network = None
            self.ref_anchor_network = None
            self._ref_anchor_ckpt_path: str | None = None
            self.continual_mode: bool = False
            self.continual_old_num_classes: int | None = None

        def configure_ssl_partition(self, ssl_partition: dict[str, Any] | None) -> None:
            """Configure labeled/unlabeled SSL split after __init__ without altering nnUNetTrainer.__init__ signature."""
            self.ssl_partition = copy.deepcopy(ssl_partition) if ssl_partition is not None else None
            self.labeled_case_ids = (
                list(ssl_partition["labeled_cases"])
                if ssl_partition and "labeled_cases" in ssl_partition
                else None
            )
            self.unlabeled_case_ids = (
                list(ssl_partition["unlabeled_cases"])
                if ssl_partition and "unlabeled_cases" in ssl_partition
                else None
            )

        def _do_i_compile(self) -> bool:
            """Disable torch.compile/Triton recompilation across short multi-arm segments."""
            return False

        def do_split(self):
            """Restrict supervised training keys strictly to labeled_cases when ssl_partition is provided."""
            tr_keys, val_keys = super().do_split()
            if self.labeled_case_ids is not None:
                labeled_set = set(self.labeled_case_ids)
                filtered_tr = [k for k in tr_keys if k in labeled_set]
                if not filtered_tr:
                    filtered_tr = list(self.labeled_case_ids)
                if self.unlabeled_case_ids is not None:
                    overlap_u = set(filtered_tr) & set(self.unlabeled_case_ids)
                    if overlap_u:
                        raise ValueError(f"Labeled/unlabeled overlap in do_split: {sorted(overlap_u)}")
                overlap_v = set(filtered_tr) & set(val_keys)
                if overlap_v:
                    raise ValueError(f"Labeled/val overlap in do_split: {sorted(overlap_v)}")
                return filtered_tr, val_keys
            return tr_keys, val_keys

        def configure_total_steps(self, max_steps: int) -> int:
            """Set num_epochs so PolyLRScheduler decays smoothly over max_steps."""
            iters = max(1, int(getattr(self, "num_iterations_per_epoch", 250)))
            self.num_epochs = max(12, math.ceil(int(max_steps) / iters) + 2)
            if (
                getattr(self, "lr_scheduler", None) is not None
                and hasattr(self.lr_scheduler, "max_steps")
            ):
                self.lr_scheduler.max_steps = self.num_epochs
            return self.num_epochs

        def _ensure_teacher_network(self) -> None:
            if self.teacher_network is None and self.network is not None:
                net_src = getattr(self.network, "_orig_mod", self.network)
                teacher = copy.deepcopy(net_src)
                if hasattr(teacher, "to"):
                    teacher = teacher.to(self.device)
                if hasattr(teacher, "eval"):
                    teacher.eval()
                if hasattr(teacher, "parameters"):
                    for param in teacher.parameters():
                        param.requires_grad_(False)
                _set_deep_supervision_flag(teacher, False)
                self.teacher_network = teacher

        def set_ref_anchor_checkpoint(self, ckpt_path: str | Path | None) -> None:
            """Load (or clear) frozen reference anchor network for KL retention loss (supports K_old -> K_total)."""
            if ckpt_path is None:
                self._ref_anchor_ckpt_path = None
                self.ref_anchor_network = None
                return
            path_str = str(ckpt_path)
            if not Path(path_str).is_file():
                self._ref_anchor_ckpt_path = None
                self.ref_anchor_network = None
                return
            if path_str == self._ref_anchor_ckpt_path and self.ref_anchor_network is not None:
                return
            self._ref_anchor_ckpt_path = path_str
            if self.network is None or not hasattr(torch, "load"):
                return
            ckpt = torch.load(path_str, map_location="cpu", weights_only=False)
            if not isinstance(ckpt, dict):
                return
            weights = (
                ckpt.get("ema_network_weights")
                if self.policy_config.ssl_enabled and "ema_network_weights" in ckpt
                else ckpt.get("network_weights", ckpt.get("network_state_dict", ckpt))
            )
            net_base = getattr(self.network, "_orig_mod", self.network)
            old_k = self.policy_config.continual_old_num_classes or self.continual_old_num_classes
            inferred_k = extract_num_classes_from_state_dict(weights, net_base) if isinstance(weights, dict) else None
            if old_k is None and inferred_k is not None:
                old_k = inferred_k
            if isinstance(weights, dict) and (
                self.continual_mode
                or self.policy_config.continual_mode
                or (old_k is not None and inferred_k is not None and int(inferred_k) == int(old_k))
                or any(
                    k in net_base.state_dict() and hasattr(v, "shape") and tuple(net_base.state_dict()[k].shape) != tuple(v.shape)
                    for k, v in weights.items()
                )
            ):
                ref_net = build_ref_anchor_from_state_dict(net_base, weights, old_num_classes=old_k)
            else:
                ref_net = copy.deepcopy(net_base)
                ref_net.load_state_dict(weights)
            ref_net = ref_net.to(self.device)
            ref_net.eval()
            for param in ref_net.parameters():
                param.requires_grad_(False)
            _set_deep_supervision_flag(ref_net, False)
            self.ref_anchor_network = ref_net

        def warm_start_continual_from_checkpoint(
            self,
            ckpt_path: str | Path,
            old_num_classes: int | None = None,
            attach_adapter: bool = True,
        ) -> None:
            """Warm-start student via MiB head expansion + attach frozen K_old ref_anchor."""
            if self.network is None:
                raise RuntimeError("Cannot warm-start before network is initialized")
            ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            weights = (
                ckpt.get("ema_network_weights")
                if self.policy_config.ssl_enabled and "ema_network_weights" in ckpt
                else ckpt.get("network_weights", ckpt.get("network_state_dict", ckpt))
            )
            net_base = getattr(self.network, "_orig_mod", self.network)
            new_k = int(getattr(self.label_manager, "num_segmentation_heads", len(self.class_id_to_name) + 1))
            old_k = (
                int(old_num_classes)
                if old_num_classes is not None
                else (extract_num_classes_from_state_dict(weights, net_base) or new_k)
            )
            k_old_net = build_ref_anchor_from_state_dict(net_base, weights, old_num_classes=old_k)
            expanded = expand_segmentation_head_mib(k_old_net, old_k, new_k, inplace=False)
            if attach_adapter:
                attach_continual_bottleneck_adapter(expanded)
            self.network = expanded.to(self.device)
            self.continual_mode = True
            self.continual_old_num_classes = int(old_k)
            self.policy_config.continual_mode = True
            self.policy_config.continual_old_num_classes = int(old_k)
            if self.optimizer is not None:
                lr = self.optimizer.param_groups[0].get("lr", getattr(self, "initial_lr", 1e-2))
                self.optimizer = type(self.optimizer)(self.network.parameters(), lr=lr)
            self._ref_anchor_ckpt_path = None
            self.set_ref_anchor_checkpoint(ckpt_path)

        def save_checkpoint(self, filename_file: Any) -> None:
            if hasattr(super(), "save_checkpoint"):
                super().save_checkpoint(filename_file)
            if (
                isinstance(filename_file, (str, Path))
                and Path(filename_file).is_file()
                and hasattr(torch, "load")
                and hasattr(torch, "save")
            ):
                p = Path(filename_file)
                try:
                    ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
                except Exception:
                    return
                if not isinstance(ckpt, dict):
                    return
                ckpt["optimizer_steps_executed"] = int(self.optimizer_steps_executed)
                if self.teacher_network is not None:
                    t_raw = getattr(self.teacher_network, "_orig_mod", self.teacher_network)
                    if hasattr(t_raw, "state_dict"):
                        ckpt["ema_network_weights"] = {
                            k: (v.detach().cpu() if hasattr(v, "detach") else v)
                            for k, v in t_raw.state_dict().items()
                        }
                tmp = p.with_name(f".tmp_save_{p.name}")
                torch.save(ckpt, str(tmp))
                os.replace(tmp, p)

        def load_checkpoint(
            self,
            filename_or_checkpoint: Any,
            optimizer_steps_executed: int | None = None,
        ) -> None:
            """Reload checkpoint, EMA teacher weights, and explicit optimizer_steps_executed."""
            tmp_pth: Path | None = None
            target_arg: Any = filename_or_checkpoint
            if isinstance(filename_or_checkpoint, (str, Path)):
                p = Path(filename_or_checkpoint)
                if p.suffix == ".safetensors" and p.is_file():
                    tmp_pth = p.with_name(f".torchload_{p.stem}.pth")
                    if tmp_pth.exists():
                        tmp_pth.unlink()
                    try:
                        os.link(p, tmp_pth)
                    except OSError:
                        shutil.copy2(p, tmp_pth)
                    target_arg = str(tmp_pth)
                else:
                    target_arg = str(p)

            ckpt_meta: dict[str, Any] = {}
            if isinstance(filename_or_checkpoint, dict):
                ckpt_meta = filename_or_checkpoint
            elif isinstance(target_arg, str) and Path(target_arg).is_file() and hasattr(torch, "load"):
                try:
                    loaded = torch.load(target_arg, map_location="cpu", weights_only=False)
                    if isinstance(loaded, dict):
                        ckpt_meta = loaded
                except Exception:
                    ckpt_meta = {}

            try:
                super().load_checkpoint(target_arg)
            finally:
                if tmp_pth is not None and tmp_pth.exists():
                    try:
                        tmp_pth.unlink()
                    except OSError:
                        pass

            if "ema_network_weights" in ckpt_meta and self.network is not None:
                self._ensure_teacher_network()
                if self.teacher_network is not None:
                    t_raw = getattr(self.teacher_network, "_orig_mod", self.teacher_network)
                    if hasattr(t_raw, "load_state_dict"):
                        t_raw.load_state_dict(ckpt_meta["ema_network_weights"])
                        _set_deep_supervision_flag(self.teacher_network, False)
            elif self.policy_config.ssl_enabled and self.network is not None:
                self._ensure_teacher_network()

            iters = max(1, int(getattr(self, "num_iterations_per_epoch", 250)))
            if optimizer_steps_executed is not None:
                self.optimizer_steps_executed = int(optimizer_steps_executed)
            elif "optimizer_steps_executed" in ckpt_meta:
                self.optimizer_steps_executed = int(ckpt_meta["optimizer_steps_executed"])
            else:
                self.optimizer_steps_executed = int(getattr(self, "current_epoch", 0)) * iters
            self.current_epoch = self.optimizer_steps_executed // iters
            if getattr(self, "lr_scheduler", None) is not None:
                self.lr_scheduler.step(self.current_epoch)

        def _finish_dataloaders(self) -> None:
            for attr in ("dataloader_train", "dataloader_unlabeled", "dataloader_val"):
                dl = getattr(self, attr, None)
                if dl is not None and hasattr(dl, "_finish"):
                    try:
                        dl._finish()
                    except Exception:
                        pass
                setattr(self, attr, None)

        def shutdown_dataloaders(self) -> None:
            """Cleanly finish initialized background dataloaders and release CUDA cache."""
            self._finish_dataloaders()
            self._train_started = False
            if hasattr(torch, "cuda") and callable(getattr(torch.cuda, "empty_cache", None)):
                torch.cuda.empty_cache()

        def _build_loss(self):
            base = super()._build_loss()
            return AgentCompoundLoss(
                base_loss=base,
                policy_getter=lambda: self.policy_config,
                class_id_to_name=self.class_id_to_name,
            )

        def apply_policy_and_rebuild_workers(
            self,
            policy_config: PolicyRuntimeConfig,
            case_hardness_scores: dict[str, float] | None = None,
        ) -> None:
            """Apply new policy at a segment boundary and rebuild DataLoader workers."""
            prev_lr_scale = self.policy_config.lr_scale
            if self.continual_mode and not policy_config.continual_mode:
                policy_config = copy.copy(policy_config)
                policy_config.continual_mode = True
                if policy_config.continual_old_num_classes is None:
                    policy_config.continual_old_num_classes = self.continual_old_num_classes
            elif policy_config.continual_mode:
                self.continual_mode = True
                if policy_config.continual_old_num_classes is not None:
                    self.continual_old_num_classes = int(policy_config.continual_old_num_classes)
            self.policy_config = policy_config
            if case_hardness_scores is not None:
                self.case_hardness_scores = dict(case_hardness_scores)
            if policy_config.lr_scale != prev_lr_scale and self.optimizer is not None:
                ratio = policy_config.lr_scale / max(1e-6, prev_lr_scale)
                for pg in self.optimizer.param_groups:
                    pg["lr"] *= ratio

            # Selective parameter freezing/unfreezing during targeted refinement
            if self.network is not None:
                scope = policy_config.trainable_scope
                if scope == "adapter_and_heads":
                    apply_continual_adapter_and_heads_scope(self.network)
                else:
                    named_params = list(self.network.named_parameters())
                    stage_indices = []
                    for pname, _ in named_params:
                        m = re.search(r"encoder\.stages\.(\d+)\.", pname)
                        if m:
                            stage_indices.append(int(m.group(1)))
                    max_enc_stage = max(stage_indices) if stage_indices else None

                    for name, param in named_params:
                        if scope == "decoder_and_heads":
                            is_dec = ("decoder" in name) or ("seg_layers" in name)
                            param.requires_grad = is_dec
                        elif scope == "last_encoder_and_decoder":
                            is_dec = ("decoder" in name) or ("seg_layers" in name)
                            is_last_enc = (
                                max_enc_stage is not None
                                and f"encoder.stages.{max_enc_stage}." in name
                            ) or ("bottleneck" in name)
                            param.requires_grad = is_dec or is_last_enc
                        else:
                            param.requires_grad = True

            if policy_config.ssl_enabled and self.network is not None:
                self._ensure_teacher_network()

            # Cleanly terminate old background augmenter workers before rebuilding
            self._finish_dataloaders()
            if self._train_started:
                self.dataloader_train, self.dataloader_val = self.get_dataloaders()

        def _build_unlabeled_dataset(self):
            if self.dataset_class is None:
                from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class

                self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
            kwargs: dict[str, Any] = {}
            if getattr(self, "folder_with_segs_from_previous_stage", None) is not None:
                kwargs["folder_with_segs_from_previous_stage"] = (
                    self.folder_with_segs_from_previous_stage
                )
            return self.dataset_class(
                self.preprocessed_dataset_folder,
                self.unlabeled_case_ids,
                **kwargs,
            )

        def get_dataloaders(self):
            if self.policy_config.policy_version == 0 and not self.policy_config.ssl_enabled:
                self.dataloader_unlabeled = None
                return super().get_dataloaders()

            if self.dataset_class is None:
                from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class

                self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

            patch_size = self.configuration_manager.patch_size
            deep_supervision_scales = self._get_deep_supervision_scales()
            (
                rotation_for_DA,
                do_dummy_2d_data_aug,
                initial_patch_size,
                mirror_axes,
            ) = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

            tr_transforms = self.get_training_transforms(
                patch_size,
                rotation_for_DA,
                deep_supervision_scales,
                mirror_axes,
                do_dummy_2d_data_aug,
                use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
                is_cascaded=self.is_cascaded,
                foreground_labels=self.label_manager.foreground_labels,
                regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
                ignore_label=self.label_manager.ignore_label,
            )
            val_transforms = self.get_validation_transforms(
                deep_supervision_scales,
                is_cascaded=self.is_cascaded,
                foreground_labels=self.label_manager.foreground_labels,
                regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
                ignore_label=self.label_manager.ignore_label,
            )

            dataset_tr, dataset_val = self.get_tr_and_val_datasets()
            case_probs = compute_case_sampling_probs(
                dataset_tr.identifiers, self.case_hardness_scores, self.policy_config
            )
            dl_tr = AgentControlledDataLoader(
                dataset_tr,
                self.batch_size,
                initial_patch_size,
                self.configuration_manager.patch_size,
                self.label_manager,
                oversample_foreground_percent=self.oversample_foreground_percent,
                sampling_probabilities=case_probs,
                pad_sides=None,
                transforms=tr_transforms,
                probabilistic_oversampling=self.probabilistic_oversampling,
                policy_config=self.policy_config,
                class_id_to_name=self.class_id_to_name,
            )
            dl_val = nnUNetDataLoader(
                dataset_val,
                self.batch_size,
                self.configuration_manager.patch_size,
                self.configuration_manager.patch_size,
                self.label_manager,
                oversample_foreground_percent=self.oversample_foreground_percent,
                sampling_probabilities=None,
                pad_sides=None,
                transforms=val_transforms,
                probabilistic_oversampling=self.probabilistic_oversampling,
            )

            dl_u = None
            if self.policy_config.ssl_enabled and self.unlabeled_case_ids:
                dataset_u = self._build_unlabeled_dataset()
                dl_u = UnlabeledDataLoader(
                    dataset_u,
                    self.batch_size,
                    initial_patch_size,
                    self.configuration_manager.patch_size,
                    self.label_manager,
                    oversample_foreground_percent=0.0,
                    sampling_probabilities=None,
                    pad_sides=None,
                    transforms=tr_transforms,
                    probabilistic_oversampling=False,
                )

            allowed_num_processes = get_allowed_n_proc_DA()
            if allowed_num_processes == 0:
                mt_gen_train = SingleThreadedAugmenter(dl_tr, None)
                mt_gen_val = SingleThreadedAugmenter(dl_val, None)
                mt_gen_unlabeled = SingleThreadedAugmenter(dl_u, None) if dl_u is not None else None
            else:
                if dl_u is not None:
                    n_tr = max(1, allowed_num_processes // 2)
                    rem = max(2, allowed_num_processes - n_tr)
                    n_u = max(1, rem // 2)
                    n_val = max(1, rem - n_u)
                else:
                    n_tr = allowed_num_processes
                    n_u = 0
                    n_val = max(1, allowed_num_processes // 2)

                mt_gen_train = NonDetMultiThreadedAugmenter(
                    data_loader=dl_tr,
                    transform=None,
                    num_processes=n_tr,
                    num_cached=max(4, n_tr // 2),
                    seeds=None,
                    pin_memory=self.device.type == "cuda",
                    wait_time=0.002,
                )
                mt_gen_val = NonDetMultiThreadedAugmenter(
                    data_loader=dl_val,
                    transform=None,
                    num_processes=n_val,
                    num_cached=max(2, n_val // 2),
                    seeds=None,
                    pin_memory=self.device.type == "cuda",
                    wait_time=0.002,
                )
                mt_gen_unlabeled = (
                    NonDetMultiThreadedAugmenter(
                        data_loader=dl_u,
                        transform=None,
                        num_processes=n_u,
                        num_cached=max(3, n_u // 2),
                        seeds=None,
                        pin_memory=self.device.type == "cuda",
                        wait_time=0.002,
                    )
                    if dl_u is not None
                    else None
                )

            _ = next(mt_gen_train)
            _ = next(mt_gen_val)
            if mt_gen_unlabeled is not None:
                _ = next(mt_gen_unlabeled)
            self.dataloader_unlabeled = mt_gen_unlabeled
            return mt_gen_train, mt_gen_val

        def _run_ssl_kl_step(
            self,
            batch_l: dict[str, Any],
            batch_u: dict[str, Any] | None,
        ) -> tuple[float, dict[str, Any]]:
            """Execute one AMP-safe supervised + SSL consistency + KL retention optimizer step."""
            if self.policy_config.ssl_enabled:
                self._ensure_teacher_network()
            continual_active = bool(self.policy_config.continual_mode or self.continual_mode)
            if (self.policy_config.retain_kl_weight > 0.0 or continual_active) and self._ref_anchor_ckpt_path:
                self.set_ref_anchor_checkpoint(self._ref_anchor_ckpt_path)

            data_l = _move_to_device(batch_l["data"], self.device)
            target_l = _move_to_device(batch_l["target"], self.device)

            use_ssl = (
                self.policy_config.ssl_enabled
                and batch_u is not None
                and self.policy_config.unlabeled_consistency_weight > 0.0
                and self.teacher_network is not None
            )
            step_tel: dict[str, Any] = {}
            x_ssl = target_ssl = weight_ssl = None

            use_amp = getattr(self.device, "type", "cpu") == "cuda"
            amp_ctx = (
                torch.autocast(self.device.type, enabled=True)
                if use_amp and hasattr(torch, "autocast")
                else contextlib.nullcontext()
            )

            ref_logits_l: Any | None = None
            old_k = self.policy_config.continual_old_num_classes or self.continual_old_num_classes
            if self.ref_anchor_network is not None and (
                continual_active or self.policy_config.retain_kl_weight > 0.0
            ):
                with torch.no_grad(), amp_ctx:
                    ref_logits_l = self.ref_anchor_network(data_l)

            eff_target_l = target_l
            if (
                continual_active
                and ref_logits_l is not None
                and old_k is not None
                and int(old_k) > 1
            ):
                if isinstance(target_l, (list, tuple)):
                    eff_target_l = [
                        complete_old_organ_pseudo_labels(
                            target_l[0],
                            ref_logits_l,
                            old_num_classes=int(old_k),
                            conf_threshold=float(self.policy_config.continual_pseudo_threshold),
                        ),
                        *list(target_l[1:]),
                    ]
                else:
                    eff_target_l = complete_old_organ_pseudo_labels(
                        target_l,
                        ref_logits_l,
                        old_num_classes=int(old_k),
                        conf_threshold=float(self.policy_config.continual_pseudo_threshold),
                    )

            if use_ssl:
                if batch_u.get("target") is not None:
                    raise RuntimeError("Unlabeled batch leaked non-None target!")
                data_u = _move_to_device(batch_u["data"], self.device)
                self.teacher_network.eval()
                _set_deep_supervision_flag(self.teacher_network, False)
                with torch.no_grad(), amp_ctx:
                    teacher_logits = self.teacher_network(data_u)
                pseudo_y_u, reliability_u, step_tel = compute_teacher_pseudo_labels(
                    teacher_logits=teacher_logits,
                    class_thresholds=self.policy_config.pseudo_label_class_thresholds,
                    class_id_to_name=self.class_id_to_name,
                    uncertainty_weight=self.policy_config.uncertainty_weight,
                )
                y_l_hi = eff_target_l[0] if isinstance(eff_target_l, (list, tuple)) else eff_target_l
                x_ssl, target_ssl, weight_ssl = build_bcp_or_strong_ssl_batch(
                    x_l=data_l,
                    y_l=y_l_hi,
                    x_u=data_u,
                    pseudo_y_u=pseudo_y_u,
                    reliability_u=reliability_u,
                    bcp_prob=self.policy_config.bcp_prob,
                )

            self.optimizer.zero_grad(set_to_none=True)
            sup_val = 0.0
            ssl_val = 0.0
            kl_val = 0.0
            with amp_ctx:
                out_l = self.network(data_l)
                loss_sup = self.loss(out_l, eff_target_l).float()
                sup_val = float(loss_sup.detach().item())
                total_loss = loss_sup

                if use_ssl and x_ssl is not None:
                    out_ssl = self.network(x_ssl)
                    hi_logits = out_ssl[0] if isinstance(out_ssl, (list, tuple)) else out_ssl
                    num_classes = int(hi_logits.shape[1])
                    cw_vec = [1.0] * num_classes
                    for cid, cname in self.class_id_to_name.items():
                        if 0 <= int(cid) < num_classes:
                            cw_vec[int(cid)] = float(
                                self.policy_config.class_loss_weights.get(cname, 1.0)
                            )
                    loss_ssl = compute_ssl_consistency_loss(
                        student_logits=out_ssl,
                        target_map=target_ssl,
                        pixel_weights=weight_ssl,
                        class_weights=cw_vec,
                    )
                    ssl_val = float(loss_ssl.detach().item())
                    total_loss = total_loss + float(
                        self.policy_config.unlabeled_consistency_weight
                    ) * loss_ssl

                if (
                    self.policy_config.retain_kl_weight > 0.0
                    and ref_logits_l is not None
                ):
                    if self.policy_config.protected_classes:
                        name_to_id = {v: int(k) for k, v in self.class_id_to_name.items()}
                        prot_ids = [
                            name_to_id[c]
                            for c in self.policy_config.protected_classes
                            if c in name_to_id
                        ]
                    else:
                        prot_ids = sorted(self.class_id_to_name.keys())
                    out_hi = out_l[0] if isinstance(out_l, (list, tuple)) else out_l
                    num_s_cls = int(out_hi.shape[1])
                    if continual_active and old_k is not None and 1 <= int(old_k) < num_s_cls:
                        loss_kl = compute_mib_unbiased_kd_loss(
                            student_logits=out_l,
                            ref_logits=ref_logits_l,
                            old_num_classes=int(old_k),
                            protected_class_ids=[pid for pid in prot_ids if pid < int(old_k)] or list(range(1, int(old_k))),
                            temperature=2.0,
                        )
                    else:
                        loss_kl = compute_kl_retention_loss(
                            student_logits=out_l,
                            ref_logits=ref_logits_l,
                            protected_class_ids=prot_ids,
                            temperature=2.0,
                        )
                    kl_val = float(loss_kl.detach().item())
                    total_loss = total_loss + float(self.policy_config.retain_kl_weight) * loss_kl

            grad_scaler = getattr(self, "grad_scaler", None)
            if grad_scaler is not None:
                grad_scaler.scale(total_loss).backward()
                grad_scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
                grad_scaler.step(self.optimizer)
                grad_scaler.update()
            else:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
                self.optimizer.step()

            if self.policy_config.ssl_enabled and self.teacher_network is not None:
                update_ema_parameters(
                    self.network,
                    self.teacher_network,
                    ema_decay=self.policy_config.ema_decay,
                )

            step_tel["sup_loss"] = sup_val
            step_tel["ssl_loss"] = ssl_val
            step_tel["kl_loss"] = kl_val
            return float(total_loss.detach().item()), step_tel

        def run_segment(self, num_steps: int) -> dict[str, Any]:
            """Execute exactly `num_steps` optimizer updates and report policy_version, exposure, and SSL telemetry."""
            if not self.was_initialized:
                self.initialize()
            if not self._train_started:
                self.on_train_start()
                self._train_started = True

            self.set_deep_supervision_enabled(self.enable_deep_supervision)
            self.network.train()
            if self.policy_config.ssl_enabled:
                self._ensure_teacher_network()
            iters = max(1, int(self.num_iterations_per_epoch))

            def _sync_epoch_and_lr() -> None:
                self.current_epoch = self.optimizer_steps_executed // iters
                self.lr_scheduler.step(self.current_epoch)
                if self.policy_config.lr_scale != 1.0 and self.optimizer is not None:
                    for pg in self.optimizer.param_groups:
                        pg["lr"] *= self.policy_config.lr_scale

            _sync_epoch_and_lr()

            use_custom_step = (
                self.policy_config.ssl_enabled
                or self.policy_config.continual_mode
                or self.continual_mode
                or (
                    self.policy_config.retain_kl_weight > 0.0
                    and (self.ref_anchor_network is not None or self._ref_anchor_ckpt_path is not None)
                )
            )

            losses: list[float] = []
            seen_policy_versions: set[int] = set()
            case_exposure_counts: dict[str, int] = {}
            unlabeled_case_counts: dict[str, int] = {}
            step_tels: list[dict[str, Any]] = []

            for step_idx in range(num_steps):
                if step_idx > 0 and (self.optimizer_steps_executed % iters == 0):
                    _sync_epoch_and_lr()
                batch = next(self.dataloader_train)
                seen_policy_versions.add(
                    int(batch.get("policy_version", self.policy_config.policy_version))
                )
                for k in batch.get("keys", []):
                    key_str = str(k)
                    case_exposure_counts[key_str] = case_exposure_counts.get(key_str, 0) + 1

                if use_custom_step:
                    batch_u = None
                    if (
                        self.policy_config.ssl_enabled
                        and self.dataloader_unlabeled is not None
                        and self.policy_config.unlabeled_consistency_weight > 0.0
                    ):
                        batch_u = next(self.dataloader_unlabeled)
                        for uk in batch_u.get("keys", []):
                            uk_str = str(uk)
                            unlabeled_case_counts[uk_str] = unlabeled_case_counts.get(uk_str, 0) + 1
                    loss_val, tel = self._run_ssl_kl_step(batch, batch_u)
                    losses.append(loss_val)
                    step_tels.append(tel)
                else:
                    out = self.train_step(batch)
                    losses.append(float(out["loss"]))
                self.optimizer_steps_executed += 1

            self.current_epoch = self.optimizer_steps_executed // iters
            unique_patients = sorted({k.split("_", 1)[0] for k in case_exposure_counts})

            ssl_telemetry: dict[str, Any] = {}
            if self.policy_config.ssl_enabled or step_tels:
                pass_by_cls: dict[str, float] = {}
                share_by_cls: dict[str, float] = {}
                for cname in self.class_id_to_name.values():
                    pr_vals = [
                        t["pass_rate_by_class"][cname]
                        for t in step_tels
                        if "pass_rate_by_class" in t and cname in t["pass_rate_by_class"]
                    ]
                    sh_vals = [
                        t["pred_voxel_share_by_class"][cname]
                        for t in step_tels
                        if "pred_voxel_share_by_class" in t and cname in t["pred_voxel_share_by_class"]
                    ]
                    pass_by_cls[cname] = float(np.mean(pr_vals)) if pr_vals else 0.0
                    share_by_cls[cname] = float(np.mean(sh_vals)) if sh_vals else 0.0

                ent_vals = [t["mean_entropy"] for t in step_tels if "mean_entropy" in t]
                sup_vals = [t["sup_loss"] for t in step_tels if "sup_loss" in t]
                ssl_vals = [t["ssl_loss"] for t in step_tels if "ssl_loss" in t]
                kl_vals = [t["kl_loss"] for t in step_tels if "kl_loss" in t]
                ssl_telemetry = {
                    "ssl_enabled": bool(self.policy_config.ssl_enabled),
                    "unlabeled_consistency_weight": float(self.policy_config.unlabeled_consistency_weight),
                    "bcp_prob": float(self.policy_config.bcp_prob),
                    "pseudo_label_class_thresholds": dict(
                        self.policy_config.pseudo_label_class_thresholds
                    ),
                    "uncertainty_weight": float(self.policy_config.uncertainty_weight),
                    "ema_decay": float(self.policy_config.ema_decay),
                    "pass_rate_by_class": pass_by_cls,
                    "pred_voxel_share_by_class": share_by_cls,
                    "mean_entropy": float(np.mean(ent_vals)) if ent_vals else 0.0,
                    "mean_sup_loss": float(np.mean(sup_vals)) if sup_vals else 0.0,
                    "mean_ssl_loss": float(np.mean(ssl_vals)) if ssl_vals else 0.0,
                    "mean_kl_loss": float(np.mean(kl_vals)) if kl_vals else 0.0,
                    "unlabeled_cases_covered": len(unlabeled_case_counts),
                }

            return {
                "steps_executed": num_steps,
                "total_optimizer_steps": self.optimizer_steps_executed,
                "mean_loss": float(np.mean(losses)) if losses else 0.0,
                "seen_policy_versions": sorted(seen_policy_versions),
                "case_exposure_counts": case_exposure_counts,
                "unique_patients_covered": len(unique_patients),
                "ssl_telemetry": ssl_telemetry,
            }

        def predict_cases_sliding_window(
            self,
            case_ids: Sequence[str],
            images_dir: str | Path,
            out_dir: str | Path,
        ) -> list[Path]:
            """Run frozen nnU-Net sliding-window inference (using EMA teacher when ssl_enabled)."""
            from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

            self.set_deep_supervision_enabled(False)
            eval_net = (
                self.teacher_network
                if (self.policy_config.ssl_enabled and self.teacher_network is not None)
                else self.network
            )
            _set_deep_supervision_flag(eval_net, False)
            eval_net.eval()
            predictor = nnUNetPredictor(
                tile_step_size=0.5,
                use_gaussian=True,
                use_mirroring=False,
                perform_everything_on_device=True,
                device=self.device,
                verbose=False,
                verbose_preprocessing=False,
                allow_tqdm=False,
            )
            net_for_sd = getattr(eval_net, "_orig_mod", eval_net)
            if hasattr(net_for_sd, "state_dict"):
                params: list[dict[str, Any]] = [
                    {
                        k: (v.detach().cpu() if hasattr(v, "detach") else v)
                        for k, v in net_for_sd.state_dict().items()
                    }
                ]
            else:
                params = [{}]
            predictor.manual_initialization(
                eval_net,
                self.plans_manager,
                self.configuration_manager,
                params,
                self.dataset_json,
                self.__class__.__name__,
                self.inference_allowed_mirroring_axes,
            )
            in_dir = Path(images_dir)
            out_root = Path(out_dir)
            out_root.mkdir(parents=True, exist_ok=True)
            input_lists = [[str(in_dir / f"{cid}_0000.nii.gz")] for cid in case_ids]
            # nnUNetPredictor appends dataset_json["file_ending"], so pass truncated paths without .nii.gz
            truncated_outputs = [str(out_root / cid) for cid in case_ids]
            predictor.predict_from_files_sequential(
                input_lists,
                truncated_outputs,
                save_probabilities=False,
                overwrite=True,
            )
            file_ending = str(self.dataset_json.get("file_ending", ".nii.gz"))
            return [out_root / f"{cid}{file_ending}" for cid in case_ids]

    return nnUNetTrainerAgent
