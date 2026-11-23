"""SOTA 3D backbone adapter registry (nnUNet-ResEnc, U-Mamba, SAM-Med3D, MedSegDiff3D) for MedAgent v4."""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import contextlib
import copy
import importlib
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from medagent.adapters.base import BaseTrainerAdapter
from medagent.adapters.monai_3d_adapter import (
    SUPPORTED_BACKBONES as _MONAI_BACKBONES,
    ConditionalDiffSeg3D,
    Monai3DTrainerAdapter,
    PromptConditioned3DSegNet,
    _FallbackResUNet3D,
    _ResBlock3D,
    _apply_3d_augmentation,
    _sliding_window_predict_fallback,
)
from medagent.adapters.simple_torch_adapter import SimpleTorchAdapter
from medagent.amos_prep import AMOS_CLASS_ID_TO_NAME, AMOS_SPACING_VOXELS
from medagent.nnunet_adapter import (
    PolicyRuntimeConfig,
    compute_case_sampling_probs,
    compute_class_sampling_probs,
)
from medagent.semi_supervised import (
    build_bcp_or_strong_ssl_batch,
    compute_kl_retention_loss,
    compute_ssl_consistency_loss,
    compute_teacher_pseudo_labels,
    update_ema_parameters,
)


def _try_import_optional(module_name: str) -> Any | None:
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


def apply_family_trainable_scope(
    network: nn.Module,
    family: str,
    scope: str,
) -> dict[str, int]:
    """
    Apply family-aware parameter freezing (`all`, `last_encoder_and_decoder`, `decoder_and_heads`)
    for nnUNet-ResEnc, U-Mamba-3D, SAM-Med3D (PEFT-aware), and MedSegDiff-3D.
    Returns `{"trainable": n_trainable, "frozen": n_frozen}`.
    """
    fam = str(family or "").lower()
    if scope == "all":
        for p in network.parameters():
            p.requires_grad_(True)
        n_tr = sum(1 for p in network.parameters() if p.requires_grad)
        return {"trainable": n_tr, "frozen": 0}

    if fam == "nnunet_resenc":
        dec_tokens = (
            "decoder",
            "seg_layers",
            "up_layers",
            "up_samples",
            "conv_final",
            "head",
            "out",
        )
        enc_tail_tokens = (
            "encoder.stages.3",
            "encoder.stages.4",
            "encoder.stages.5",
            "down_layers.3",
            "bottleneck",
        )
    elif fam == "umamba_3d":
        dec_tokens = (
            "decoder",
            "seg_layers",
            "up_layers",
            "up_samples",
            "conv_final",
            "head",
            "out",
        )
        enc_tail_tokens = (
            "mamba",
            "ssm",
            "bottleneck",
            "encoder.stages.3",
            "encoder.stages.4",
            "down_layers.3",
        )
    elif fam == "sam_med3d":
        dec_tokens = (
            "mask_decoder",
            "prompt_encoder",
            "prompt_net",
            "decoder",
            "seg_layers",
            "head",
            "out",
            "conv_final",
            "lora",
            "adapter",
            "peft",
        )
        enc_tail_tokens = (
            "neck",
            "image_encoder.neck",
            "image_encoder.blocks.3",
            "image_encoder.blocks.11",
            "image_encoder.stages.3",
            "bottleneck",
            "down_layers.3",
        )
    elif fam == "medsegdiff_3d":
        dec_tokens = (
            "denoiser",
            "out_head",
            "decoder",
            "output_blocks",
            "ff_parser",
            "hw_attn",
            "out",
        )
        enc_tail_tokens = (
            "time_mlp",
            "time_embed",
            "context_encoder.stages.3",
            "middle_block",
            "input_blocks.3",
            "bottleneck",
        )
    else:
        dec_tokens = ("decoder", "seg_layers", "up_layers", "up_samples", "conv_final", "head", "out")
        enc_tail_tokens = ("encoder.stages.3", "down_layers.3", "bottleneck")

    tokens = dec_tokens if scope == "decoder_and_heads" else (dec_tokens + enc_tail_tokens)
    matched_any = False
    for name, param in network.named_parameters():
        low = name.lower()
        keep = any(tok in low for tok in tokens)
        if scope == "decoder_and_heads" and fam in ("nnunet_resenc", "umamba_3d"):
            if "encoder" in low and "decoder" not in low:
                keep = False
        if scope == "decoder_and_heads" and fam == "sam_med3d":
            if "image_encoder" in low and not any(
                peft_tok in low for peft_tok in ("lora", "adapter", "peft")
            ):
                keep = False
        param.requires_grad_(bool(keep))
        if keep:
            matched_any = True

    if not matched_any:
        for p in network.parameters():
            p.requires_grad_(True)

    n_tr = sum(1 for p in network.parameters() if p.requires_grad)
    n_fr = sum(1 for p in network.parameters() if not p.requires_grad)
    return {"trainable": n_tr, "frozen": n_fr}


class _ResEncEncoder3D(nn.Module):
    def __init__(self, in_channels: int, base_ch: int = 16) -> None:
        super().__init__()
        self.stages = nn.ModuleList(
            [
                _ResBlock3D(in_channels, base_ch),
                nn.Sequential(nn.MaxPool3d(2), _ResBlock3D(base_ch, base_ch * 2)),
                nn.Sequential(nn.MaxPool3d(2), _ResBlock3D(base_ch * 2, base_ch * 4)),
                nn.Sequential(nn.MaxPool3d(2), _ResBlock3D(base_ch * 4, base_ch * 8)),
            ]
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        s0 = self.stages[0](x)
        s1 = self.stages[1](s0)
        s2 = self.stages[2](s1)
        s3 = self.stages[3](s2)
        return [s0, s1, s2, s3]


class _ResEncDecoder3D(nn.Module):
    def __init__(self, num_classes: int, base_ch: int = 16) -> None:
        super().__init__()
        self.up_samples = nn.ModuleList(
            [
                nn.ConvTranspose3d(base_ch * 8, base_ch * 4, kernel_size=2, stride=2),
                nn.ConvTranspose3d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2),
                nn.ConvTranspose3d(base_ch * 2, base_ch, kernel_size=2, stride=2),
            ]
        )
        self.stages = nn.ModuleList(
            [
                _ResBlock3D(base_ch * 8, base_ch * 4),
                _ResBlock3D(base_ch * 4, base_ch * 2),
                _ResBlock3D(base_ch * 2, base_ch),
            ]
        )
        self.seg_layers = nn.Conv3d(base_ch, num_classes, kernel_size=1)

    def forward(self, skips: list[torch.Tensor]) -> torch.Tensor:
        s0, s1, s2, s3 = skips
        u = self.stages[0](torch.cat([self.up_samples[0](s3), s2], dim=1))
        u = self.stages[1](torch.cat([self.up_samples[1](u), s1], dim=1))
        u = self.stages[2](torch.cat([self.up_samples[2](u), s0], dim=1))
        return self.seg_layers(u)


class _FallbackNNUNetResEnc3D(nn.Module):
    """Lightweight 3D Residual-Encoder UNet mirroring nnU-Net v2 ResEncPlans naming."""

    def __init__(self, in_channels: int = 1, num_classes: int = 16, base_ch: int = 16) -> None:
        super().__init__()
        self.encoder = _ResEncEncoder3D(in_channels=in_channels, base_ch=base_ch)
        self.decoder = _ResEncDecoder3D(num_classes=num_classes, base_ch=base_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class _GatedSSMBlock3D(nn.Module):
    """Lightweight 3D Mamba-inspired gated depthwise-conv state-space bottleneck block."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(min(8, channels), channels)
        self.in_proj = nn.Conv3d(channels, channels * 2, kernel_size=1)
        self.dw_conv = nn.Conv3d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.out_proj = nn.Conv3d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        u, gate = self.in_proj(h).chunk(2, dim=1)
        u = F.silu(self.dw_conv(u))
        return x + self.out_proj(u * torch.sigmoid(gate))


class _FallbackUMamba3D(nn.Module):
    """Lightweight 3D hybrid Conv-SSM U-Mamba network with explicit `mamba_bottleneck` module."""

    def __init__(self, in_channels: int = 1, num_classes: int = 16, base_ch: int = 16) -> None:
        super().__init__()
        self.encoder = _ResEncEncoder3D(in_channels=in_channels, base_ch=base_ch)
        self.mamba_bottleneck = _GatedSSMBlock3D(base_ch * 8)
        self.decoder = _ResEncDecoder3D(num_classes=num_classes, base_ch=base_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0, s1, s2, s3 = self.encoder(x)
        s3_ssm = self.mamba_bottleneck(s3)
        return self.decoder([s0, s1, s2, s3_ssm])


class _FallbackSAMMed3D(nn.Module):
    """
    Lightweight 3D promptable SAM-Med3D-style network exposing `image_encoder`,
    `prompt_encoder`, and `mask_decoder` (with optional LoRA/PEFT-compatible adapter hook).
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 16, base_ch: int = 16) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self.default_bbox_jitter: int = 2
        self.default_trust_weight: float = 0.5

        self.image_encoder = _ResEncEncoder3D(in_channels=self.in_channels, base_ch=base_ch)
        self.image_encoder.neck = nn.Conv3d(base_ch * 8, base_ch * 8, kernel_size=1)
        self.prompt_encoder = nn.Sequential(
            nn.Conv3d(3, base_ch, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.coarse_head = _ResEncDecoder3D(num_classes=self.num_classes, base_ch=base_ch)
        self.mask_decoder = _ResEncDecoder3D(num_classes=self.num_classes, base_ch=base_ch)
        self.prompt_fuse = nn.Conv3d(base_ch * 2, base_ch, kernel_size=1)

    @torch.no_grad()
    def _build_prompts(
        self,
        image: torch.Tensor,
        coarse_logits: torch.Tensor,
        gt_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        bsz, _, d, h, w = image.shape
        prompts = torch.zeros((bsz, 3, d, h, w), device=image.device, dtype=image.dtype)
        c_pred = coarse_logits.detach().argmax(dim=1)
        gt_idx = gt_mask.long() if (gt_mask is not None and gt_mask.ndim == 4) else (gt_mask[:, 0].long() if gt_mask is not None else None)
        for b in range(bsz):
            src = gt_idx[b] if (gt_idx is not None and ((not self.training) or b % 2 == 0)) else c_pred[b]
            fg = src > 0
            if bool(fg.any().item()):
                nz = torch.nonzero(fg, as_tuple=False)
                z0, z1 = int(nz[:, 0].min().item()), int(nz[:, 0].max().item()) + 1
                y0, y1 = int(nz[:, 1].min().item()), int(nz[:, 1].max().item()) + 1
                x0, x1 = int(nz[:, 2].min().item()), int(nz[:, 2].max().item()) + 1
                prompts[b, 0, z0:z1, y0:y1, x0:x1] = 1.0
                mid = nz[len(nz) // 2]
                prompts[b, 1, int(mid[0]), int(mid[1]), int(mid[2])] = 1.0
            bg = src == 0
            if bool(bg.any().item()):
                prompts[b, 2] = bg.to(dtype=image.dtype) * 0.1
        return prompts

    def forward(
        self,
        x: torch.Tensor,
        gt_mask: torch.Tensor | None = None,
        prompt_bbox_jitter: int | None = None,
        prompt_trust_weight: float | None = None,
        return_coarse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        del prompt_bbox_jitter
        skips = self.image_encoder(x)
        skips[3] = self.image_encoder.neck(skips[3])
        coarse_logits = self.coarse_head(skips)
        prompts = self._build_prompts(x, coarse_logits, gt_mask)
        p_feat = self.prompt_encoder(prompts)
        fused_s0 = self.prompt_fuse(torch.cat([skips[0], p_feat], dim=1))
        prompt_logits = self.mask_decoder([fused_s0, skips[1], skips[2], skips[3]])
        trust = self.default_trust_weight if prompt_trust_weight is None else float(prompt_trust_weight)
        trust = max(0.0, min(1.0, trust))
        fused = (1.0 - trust) * coarse_logits + trust * prompt_logits
        if return_coarse:
            return fused, coarse_logits
        return fused


class _RegisteredSOTAAdapterBase(BaseTrainerAdapter):
    """
    Shared base for registered SOTA 3D backbone adapters.
    Supports either dataset-backed training (`labeled_dataset`, `control_dev_dataset`, optional SSL)
    OR injected `model` + `train_step_fn` / `eval_cases_fn` while enforcing family-aware `trainable_scope`.
    """

    FAMILY_NAME: str = "generic"

    def __init__(
        self,
        *,
        labeled_dataset: Any = None,
        unlabeled_dataset: Any | None = None,
        control_dev_dataset: Any = None,
        sealed_test_dataset: Any | None = None,
        num_classes: int = 16,
        class_id_to_name: dict[int, str] | None = None,
        patch_size: tuple[int, int, int] = (96, 96, 64),
        batch_size: int = 2,
        base_lr: float = 3e-4,
        device: str | torch.device | None = None,
        seed: int = 1234,
        spacing_mm: tuple[float, float, float] = AMOS_SPACING_VOXELS,
        sw_batch_size: int = 4,
        sw_overlap: float = 0.25,
        in_channels: int | None = None,
        model: nn.Module | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        train_step_fn: Callable[..., Any] | None = None,
        eval_cases_fn: Callable[..., Iterable[dict[str, Any]]] | None = None,
        lr_scheduler: Any | None = None,
        ema_model: nn.Module | None = None,
        **extra_kwargs: Any,
    ) -> None:
        del extra_kwargs
        if unlabeled_dataset is not None and not unlabeled_dataset.is_unlabeled:
            raise ValueError("unlabeled_dataset MUST have is_unlabeled=True to prevent label leakage")

        self.backbone = self.FAMILY_NAME
        self.labeled_dataset = labeled_dataset
        self.unlabeled_dataset = unlabeled_dataset
        self.control_dev_dataset = control_dev_dataset
        self.sealed_test_dataset = sealed_test_dataset
        self.num_classes = int(num_classes)
        if class_id_to_name is not None:
            self.class_id_to_name = dict(class_id_to_name)
        elif self.num_classes == 16:
            self.class_id_to_name = dict(AMOS_CLASS_ID_TO_NAME)
        else:
            self.class_id_to_name = {cid: f"Class_{cid}" for cid in range(1, int(self.num_classes))}

        self.in_channels = max(
            1,
            int(
                in_channels
                if in_channels is not None
                else (getattr(labeled_dataset, "in_channels", 1) or 1)
            ),
        )
        self.patch_size = tuple(int(v) for v in patch_size)
        self.batch_size = max(1, int(batch_size))
        self.base_lr = float(base_lr)
        self.spacing_mm = tuple(float(v) for v in spacing_mm)
        self.sw_batch_size = max(1, int(sw_batch_size))
        self.sw_overlap = float(sw_overlap)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.rng = np.random.RandomState(int(seed))
        torch.manual_seed(int(seed))

        self.network: nn.Module = (
            model
            if model is not None
            else self._build_default_network(
                in_channels=self.in_channels,
                num_classes=self.num_classes,
                patch_size=self.patch_size,  # type: ignore[arg-type]
            )
        ).to(self.device)
        self.optimizer = (
            optimizer
            if optimizer is not None
            else torch.optim.AdamW(self.network.parameters(), lr=self.base_lr, weight_decay=1e-4)
        )
        self._simple_delegate: SimpleTorchAdapter | None = None
        if train_step_fn is not None and eval_cases_fn is not None:
            self._simple_delegate = SimpleTorchAdapter(
                model=self.network,
                optimizer=self.optimizer,
                train_step_fn=train_step_fn,
                eval_cases_fn=eval_cases_fn,
                lr_scheduler=lr_scheduler,
                ema_model=ema_model,
                base_lr=self.base_lr,
                seed=seed,
                backbone_name=self.FAMILY_NAME,
                device=self.device,
            )

        self.total_steps = 1500
        self.optimizer_steps_executed = 0
        self.ssl_steps_executed = 0
        self.policy_config = PolicyRuntimeConfig(policy_version=0)
        self.case_hardness_scores: dict[str, float] = {}
        self.teacher_network: nn.Module | None = ema_model.to(self.device) if ema_model is not None else None
        self.ref_anchor_network: nn.Module | None = None
        self._ref_anchor_ckpt_path: str | None = None

    def _build_default_network(
        self,
        in_channels: int,
        num_classes: int,
        patch_size: tuple[int, int, int],
    ) -> nn.Module:
        raise NotImplementedError

    def configure_total_steps(self, max_steps: int) -> int:
        self.total_steps = max(1, int(max_steps))
        if self._simple_delegate is not None:
            return self._simple_delegate.configure_total_steps(max_steps)
        return self.total_steps

    def _current_lr(self) -> float:
        progress = min(0.99, float(self.optimizer_steps_executed) / float(max(1, self.total_steps)))
        poly = (1.0 - progress) ** 0.9
        return float(self.base_lr * max(0.01, poly) * float(self.policy_config.lr_scale))

    def _sync_optimizer_lr(self) -> None:
        lr = self._current_lr()
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def _ensure_teacher_network(self) -> None:
        if self.teacher_network is None:
            teacher = copy.deepcopy(self.network).to(self.device)
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad_(False)
            self.teacher_network = teacher

    def set_ref_anchor_checkpoint(self, ckpt_path: str | Path | None) -> None:
        if ckpt_path is None or not Path(str(ckpt_path)).is_file():
            self._ref_anchor_ckpt_path = None
            self.ref_anchor_network = None
            return
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        weights = ckpt.get("network_state_dict", ckpt.get("model_state_dict", ckpt))
        ref_net = copy.deepcopy(self.network)
        ref_net.load_state_dict(weights)
        ref_net = ref_net.to(self.device)
        ref_net.eval()
        for p in ref_net.parameters():
            p.requires_grad_(False)
        self._ref_anchor_ckpt_path = str(ckpt_path)
        self.ref_anchor_network = ref_net

    def apply_policy(
        self,
        policy_cfg: PolicyRuntimeConfig,
        case_hardness: dict[str, float] | None = None,
    ) -> None:
        self.policy_config = policy_cfg
        if case_hardness is not None:
            self.case_hardness_scores = dict(case_hardness)

        if self._simple_delegate is not None:
            self._simple_delegate.apply_policy(policy_cfg, case_hardness=case_hardness)
        apply_family_trainable_scope(self.network, self.FAMILY_NAME, policy_cfg.trainable_scope)
        if hasattr(self.network, "default_bbox_jitter"):
            setattr(self.network, "default_bbox_jitter", int(policy_cfg.prompt_bbox_jitter))
        if hasattr(self.network, "default_trust_weight"):
            setattr(self.network, "default_trust_weight", float(policy_cfg.prompt_trust_weight))
        if self._simple_delegate is None:
            if policy_cfg.ssl_enabled:
                self._ensure_teacher_network()
            self._sync_optimizer_lr()

    def run_segment(self, num_steps: int) -> dict[str, Any]:
        if self._simple_delegate is not None:
            out = self._simple_delegate.run_segment(num_steps)
            self.optimizer_steps_executed = self._simple_delegate.optimizer_steps_executed
            self.ssl_steps_executed = self._simple_delegate.ssl_steps_executed
            out["backbone"] = self.FAMILY_NAME
            return out

        if self.labeled_dataset is None:
            raise RuntimeError(
                f"{self.__class__.__name__} requires either `labeled_dataset` or (`train_step_fn`, `eval_cases_fn`)."
            )

        self.network.train()
        if self.policy_config.ssl_enabled:
            self._ensure_teacher_network()
        losses: list[float] = []
        case_exposure: dict[str, int] = {}
        keys = self.labeled_dataset.case_ids
        use_ssl = (
            self.policy_config.ssl_enabled
            and self.unlabeled_dataset is not None
            and len(self.unlabeled_dataset) > 0
            and self.policy_config.unlabeled_consistency_weight > 0.0
            and self.teacher_network is not None
        )
        step_tels: list[dict[str, Any]] = []

        for _ in range(int(num_steps)):
            self._sync_optimizer_lr()
            probs = compute_case_sampling_probs(keys, self.case_hardness_scores, self.policy_config)
            chosen_idx = (
                self.rng.choice(len(keys), size=self.batch_size, replace=True)
                if probs is None
                else self.rng.choice(len(keys), size=self.batch_size, replace=True, p=probs)
            )
            imgs, lbls = [], []
            for idx in chosen_idx:
                cid = keys[int(idx)]
                case_exposure[cid] = case_exposure.get(cid, 0) + 1
                img_np, lbl_np = self.labeled_dataset.sample_patch(
                    cid, patch_size=self.patch_size, rng=self.rng, force_fg=True
                )
                assert lbl_np is not None
                img_t = Monai3DTrainerAdapter._to_channel_first_tensor(img_np, self.in_channels)
                lbl_t = torch.from_numpy(np.ascontiguousarray(lbl_np)).long()
                img_t, lbl_t = _apply_3d_augmentation(
                    img_t, lbl_t, self.policy_config.augmentation_profile, self.rng
                )
                assert lbl_t is not None
                imgs.append(img_t)
                lbls.append(lbl_t)

            x_l = torch.stack(imgs, dim=0).to(self.device)
            y_l = torch.stack(lbls, dim=0).to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            if isinstance(self.network, (PromptConditioned3DSegNet, _FallbackSAMMed3D)):
                out_l, coarse_l = self.network(x_l, gt_mask=y_l, return_coarse=True)
                loss = F.cross_entropy(out_l.float(), y_l) + 0.5 * F.cross_entropy(coarse_l.float(), y_l)
            elif isinstance(self.network, ConditionalDiffSeg3D):
                t_l = self.network.sample_training_timesteps(
                    x_l.shape[0], self.policy_config.diffusion_timestep_mode, self.device
                )
                x_t_l = self.network.q_sample(self.network.target_to_x0(y_l), t_l)
                out_l = self.network(x_l, x_t=x_t_l, t=t_l)
                loss = F.cross_entropy(out_l.float(), y_l)
            else:
                out_l = self.network(x_l)
                if isinstance(out_l, (list, tuple)):
                    out_l = out_l[0]
                loss = F.cross_entropy(out_l.float(), y_l)

            if self.policy_config.retain_kl_weight > 0.0 and self.ref_anchor_network is not None:
                with torch.no_grad():
                    ref_out = self.ref_anchor_network(x_l)
                    if isinstance(ref_out, (list, tuple)):
                        ref_out = ref_out[0]
                loss = loss + float(self.policy_config.retain_kl_weight) * compute_kl_retention_loss(
                    out_l, ref_out, temperature=2.0
                )

            if use_ssl and self.unlabeled_dataset is not None and self.teacher_network is not None:
                u_keys = self.unlabeled_dataset.case_ids
                u_idx = self.rng.choice(len(u_keys), size=self.batch_size, replace=True)
                u_imgs = []
                for idx in u_idx:
                    img_u, lbl_u = self.unlabeled_dataset.sample_patch(
                        u_keys[int(idx)], patch_size=self.patch_size, rng=self.rng, force_fg=False
                    )
                    if lbl_u is not None:
                        raise RuntimeError("Unlabeled dataset returned non-None label")
                    u_imgs.append(Monai3DTrainerAdapter._to_channel_first_tensor(img_u, self.in_channels))
                x_u = torch.stack(u_imgs, dim=0).to(self.device)
                self.teacher_network.eval()
                with torch.no_grad():
                    t_logits = self.teacher_network(x_u)
                    if isinstance(t_logits, (list, tuple)):
                        t_logits = t_logits[0]
                    py_u, rel_u, tel = compute_teacher_pseudo_labels(
                        t_logits,
                        self.policy_config.pseudo_label_class_thresholds,
                        self.class_id_to_name,
                        uncertainty_weight=self.policy_config.uncertainty_weight,
                    )
                    step_tels.append(tel)
                x_ssl, tgt_ssl, w_ssl = build_bcp_or_strong_ssl_batch(
                    x_l, y_l, x_u, py_u, rel_u, bcp_prob=self.policy_config.bcp_prob, rng=self.rng
                )
                if isinstance(self.network, ConditionalDiffSeg3D):
                    t_u = self.network.sample_training_timesteps(
                        x_ssl.shape[0], self.policy_config.diffusion_timestep_mode, self.device
                    )
                    x_t_u = self.network.q_sample(self.network.target_to_x0(tgt_ssl), t_u)
                    out_ssl = self.network(x_ssl, x_t=x_t_u, t=t_u)
                else:
                    out_ssl = self.network(x_ssl)
                    if isinstance(out_ssl, (list, tuple)):
                        out_ssl = out_ssl[0]
                loss = loss + float(self.policy_config.unlabeled_consistency_weight) * compute_ssl_consistency_loss(
                    out_ssl, tgt_ssl, w_ssl
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12.0)
            self.optimizer.step()
            self.optimizer_steps_executed += 1
            losses.append(float(loss.detach().item()))

            if self.policy_config.ssl_enabled and self.teacher_network is not None:
                self.ssl_steps_executed += 1
                update_ema_parameters(
                    self.network, self.teacher_network, ema_decay=float(self.policy_config.ema_decay)
                )

        ssl_telemetry: dict[str, Any] = {}
        if step_tels:
            ssl_telemetry = {
                "ssl_enabled": True,
                "mean_entropy": float(np.mean([t["mean_entropy"] for t in step_tels])),
                "overall_pass_rate": float(np.mean([t["overall_pass_rate"] for t in step_tels])),
                "pass_rate_by_class": {
                    cname: float(
                        np.mean([t["pass_rate_by_class"].get(cname, 0.0) for t in step_tels])
                    )
                    for cname in self.class_id_to_name.values()
                },
                "pred_voxel_share_by_class": {
                    cname: float(
                        np.mean([t["pred_voxel_share_by_class"].get(cname, 0.0) for t in step_tels])
                    )
                    for cname in self.class_id_to_name.values()
                },
            }

        return {
            "backbone": self.FAMILY_NAME,
            "steps_executed": int(num_steps),
            "total_optimizer_steps": int(self.optimizer_steps_executed),
            "mean_loss": float(np.mean(losses)) if losses else 0.0,
            "seen_policy_versions": [int(self.policy_config.policy_version)],
            "case_exposure_counts": case_exposure,
            "unique_patients_covered": len(case_exposure),
            "ssl_telemetry": ssl_telemetry,
        }

    def get_eval_cases(self, tier: str) -> Iterable[dict[str, Any]]:
        if self._simple_delegate is not None:
            return self._simple_delegate.get_eval_cases(tier)
        if tier == "control_dev":
            ds = self.control_dev_dataset
        elif tier == "train_monitor":
            ds = self.labeled_dataset
        elif tier == "sealed_test":
            ds = self.sealed_test_dataset
        else:
            raise ValueError(f"Unsupported tier: {tier}")
        if ds is None:
            raise RuntimeError(f"Dataset for tier '{tier}' was not configured on {self.__class__.__name__}")
        if ds.is_unlabeled:
            raise RuntimeError(f"Refusing to evaluate tier '{tier}' on unlabeled dataset")

        eval_net = (
            self.teacher_network
            if (self.policy_config.ssl_enabled and self.teacher_network is not None)
            else self.network
        )
        eval_net.eval()
        has_sp = hasattr(ds, "get_spacing_mm")
        out_cases: list[dict[str, Any]] = []
        for idx in range(len(ds)):
            cid, pid, img_arr, gt_arr = ds.load_full_case(idx)
            assert gt_arr is not None
            inp = (
                Monai3DTrainerAdapter._to_channel_first_tensor(img_arr, self.in_channels)
                .unsqueeze(0)
                .to(self.device)
            )
            with torch.no_grad():
                logits = _sliding_window_predict_fallback(
                    volume=inp,
                    roi_size=self.patch_size,
                    sw_batch_size=self.sw_batch_size,
                    predictor=eval_net,
                    overlap=self.sw_overlap,
                )
            pred_arr = logits.argmax(dim=1).squeeze(0).detach().cpu().numpy().astype(np.int16)
            sp = tuple(float(v) for v in ds.get_spacing_mm(cid)) if has_sp else self.spacing_mm
            out_cases.append(
                {
                    "case_id": cid,
                    "patient_id": pid,
                    "pred": pred_arr,
                    "gt": gt_arr,
                    "spacing_mm": sp,
                }
            )
        return out_cases

    def snapshot_to_file(self, dst_path: Path) -> Path:
        if self._simple_delegate is not None:
            return self._simple_delegate.snapshot_to_file(dst_path)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "backbone": self.FAMILY_NAME,
            "optimizer_steps_executed": int(self.optimizer_steps_executed),
            "ssl_steps_executed": int(self.ssl_steps_executed),
            "policy_version": int(self.policy_config.policy_version),
            "lr_scale": float(self.policy_config.lr_scale),
            "network_state_dict": {k: v.detach().cpu() for k, v in self.network.state_dict().items()},
            "optimizer_state_dict": self.optimizer.state_dict(),
            "np_rng_state": self.rng.get_state(),
            "torch_rng_state": torch.get_rng_state(),
        }
        if self.teacher_network is not None:
            payload["ema_network_weights"] = {
                k: v.detach().cpu() for k, v in self.teacher_network.state_dict().items()
            }
        tmp = dst_path.with_name(f".tmp_{dst_path.name}")
        torch.save(payload, str(tmp))
        os.replace(tmp, dst_path)
        return dst_path

    def restore_from_file(
        self,
        src_path: Path,
        optimizer_steps_executed: int | None = None,
    ) -> None:
        if self._simple_delegate is not None:
            self._simple_delegate.restore_from_file(src_path, optimizer_steps_executed=optimizer_steps_executed)
            self.optimizer_steps_executed = self._simple_delegate.optimizer_steps_executed
            self.ssl_steps_executed = self._simple_delegate.ssl_steps_executed
            return
        ckpt = torch.load(str(src_path), map_location="cpu", weights_only=False)
        self.network.load_state_dict(ckpt["network_state_dict"])
        self.network.to(self.device)
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "ema_network_weights" in ckpt:
            self._ensure_teacher_network()
            assert self.teacher_network is not None
            self.teacher_network.load_state_dict(ckpt["ema_network_weights"])
            self.teacher_network.to(self.device)
        if optimizer_steps_executed is not None:
            self.optimizer_steps_executed = int(optimizer_steps_executed)
        else:
            self.optimizer_steps_executed = int(ckpt.get("optimizer_steps_executed", 0))
        self.ssl_steps_executed = int(ckpt.get("ssl_steps_executed", 0))
        if "lr_scale" in ckpt:
            self.policy_config.lr_scale = float(ckpt["lr_scale"])
        if "np_rng_state" in ckpt and ckpt["np_rng_state"] is not None:
            self.rng.set_state(ckpt["np_rng_state"])
        if "torch_rng_state" in ckpt and ckpt["torch_rng_state"] is not None:
            trng = ckpt["torch_rng_state"]
            torch.set_rng_state(
                trng.to(device="cpu", dtype=torch.uint8)
                if isinstance(trng, torch.Tensor)
                else torch.as_tensor(trng, dtype=torch.uint8)
            )
        self._sync_optimizer_lr()

    def shutdown_dataloaders(self) -> None:
        if self._simple_delegate is not None:
            self._simple_delegate.shutdown_dataloaders()
        elif hasattr(torch, "cuda") and callable(getattr(torch.cuda, "empty_cache", None)):
            torch.cuda.empty_cache()


class NNUNetResEncAdapter(_RegisteredSOTAAdapterBase):
    """Adapter for nnU-Net v2 Residual-Encoder UNet (real `dynamic_network_architectures` hook + fallback)."""

    FAMILY_NAME = "nnunet_resenc"

    def _build_default_network(
        self,
        in_channels: int,
        num_classes: int,
        patch_size: tuple[int, int, int],
    ) -> nn.Module:
        del patch_size
        dna_unet = _try_import_optional("dynamic_network_architectures.architectures.unet")
        if dna_unet is not None and hasattr(dna_unet, "ResidualEncoderUNet"):
            return dna_unet.ResidualEncoderUNet(
                input_channels=in_channels,
                n_stages=4,
                features_per_stage=[16, 32, 64, 128],
                conv_op=nn.Conv3d,
                kernel_sizes=[[3, 3, 3]] * 4,
                strides=[[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2]],
                n_blocks_per_stage=[1, 2, 2, 2],
                num_classes=num_classes,
                n_conv_per_stage_decoder=[2, 2, 2],
                conv_bias=True,
                norm_op=nn.InstanceNorm3d,
                nonlin=nn.LeakyReLU,
                deep_supervision=False,
            )
        return _FallbackNNUNetResEnc3D(in_channels=in_channels, num_classes=num_classes, base_ch=16)


class UMamba3DAdapter(_RegisteredSOTAAdapterBase):
    """Adapter for 3D U-Mamba hybrid Conv-SSM backbones (real `umamba` hook + fallback)."""

    FAMILY_NAME = "umamba_3d"

    def _build_default_network(
        self,
        in_channels: int,
        num_classes: int,
        patch_size: tuple[int, int, int],
    ) -> nn.Module:
        del patch_size
        umamba_mod = _try_import_optional("umamba.nnunetv2.nets.UMambaBot_3d")
        if umamba_mod is not None and hasattr(umamba_mod, "UMambaBot"):
            try:
                return umamba_mod.UMambaBot(
                    input_channels=in_channels,
                    n_stages=4,
                    features_per_stage=[16, 32, 64, 128],
                    conv_op=nn.Conv3d,
                    kernel_sizes=[[3, 3, 3]] * 4,
                    strides=[[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2]],
                    n_conv_per_stage=[2, 2, 2, 2],
                    num_classes=num_classes,
                    n_conv_per_stage_decoder=[2, 2, 2],
                    conv_bias=True,
                    norm_op=nn.InstanceNorm3d,
                    nonlin=nn.LeakyReLU,
                    deep_supervision=False,
                )
            except Exception:
                pass
        return _FallbackUMamba3D(in_channels=in_channels, num_classes=num_classes, base_ch=16)


class SAMMed3DAdapter(_RegisteredSOTAAdapterBase):
    """Adapter for SAM-Med3D promptable 3D ViT + PEFT backbones (real `sam_med3d` hook + fallback)."""

    FAMILY_NAME = "sam_med3d"

    def _build_default_network(
        self,
        in_channels: int,
        num_classes: int,
        patch_size: tuple[int, int, int],
    ) -> nn.Module:
        del patch_size
        sam_mod = _try_import_optional("sam_med3d")
        if sam_mod is not None and hasattr(sam_mod, "build_sam3d_vit_b"):
            try:
                return sam_mod.build_sam3d_vit_b()
            except Exception:
                pass
        return _FallbackSAMMed3D(in_channels=in_channels, num_classes=num_classes, base_ch=16)


class MedSegDiff3DAdapter(_RegisteredSOTAAdapterBase):
    """Adapter for MedSegDiff-3D conditional diffusion segmentation (real hook + `ConditionalDiffSeg3D`)."""

    FAMILY_NAME = "medsegdiff_3d"

    def _build_default_network(
        self,
        in_channels: int,
        num_classes: int,
        patch_size: tuple[int, int, int],
    ) -> nn.Module:
        del patch_size
        diff_mod = _try_import_optional("medsegdiff")
        if diff_mod is not None and hasattr(diff_mod, "MedSegDiff3D"):
            try:
                return diff_mod.MedSegDiff3D(in_channels=in_channels, num_classes=num_classes)
            except Exception:
                pass
        return ConditionalDiffSeg3D(num_classes=num_classes, base_ch=16, in_channels=in_channels)


def _make_2d_adapter_factory(backbone_name: str) -> Callable[..., BaseTrainerAdapter]:
    def _factory(**kwargs: Any) -> BaseTrainerAdapter:
        from medagent.adapters.vision_2d_adapter import Vision2DTrainerAdapter

        return Vision2DTrainerAdapter(backbone=backbone_name, **kwargs)

    return _factory


def _make_3d_adapter_factory(backbone_name: str) -> Callable[..., BaseTrainerAdapter]:
    def _factory(**kwargs: Any) -> BaseTrainerAdapter:
        return Monai3DTrainerAdapter(backbone=backbone_name, **kwargs)

    return _factory


BACKBONE_ADAPTER_REGISTRY: dict[str, Any] = {
    "nnunet_resenc": NNUNetResEncAdapter,
    "umamba_3d": UMamba3DAdapter,
    "sam_med3d": SAMMed3DAdapter,
    "medsegdiff_3d": MedSegDiff3DAdapter,
    "nnunet_resenc_3d": _make_3d_adapter_factory("nnunet_resenc_3d"),
    "primus_3d": _make_3d_adapter_factory("primus_3d"),
    "segmamba_3d": _make_3d_adapter_factory("segmamba_3d"),
    "medsam2_3d": _make_3d_adapter_factory("medsam2_3d"),
    "att_unet_r34": _make_2d_adapter_factory("att_unet_r34"),
    "polyp_pvt": _make_2d_adapter_factory("polyp_pvt"),
    "medsam_2d": _make_2d_adapter_factory("medsam_2d"),
    "medsegdiff_2d": _make_2d_adapter_factory("medsegdiff_2d"),
    "sam2_unet": _make_2d_adapter_factory("sam2_unet"),
    "unimatch_v2_dinov2": _make_2d_adapter_factory("unimatch_v2_dinov2"),
    "vm_unet_2d": _make_2d_adapter_factory("vm_unet_2d"),
}


def register_backbone_adapter(
    name: str,
    adapter_cls_or_factory: Any,
    *,
    overwrite: bool = True,
) -> None:
    """Register a custom or SOTA segmentation adapter factory under `name`."""
    key = str(name or "").strip().lower()
    if not key:
        raise ValueError("Backbone name must be non-empty")
    if (not overwrite) and key in BACKBONE_ADAPTER_REGISTRY:
        raise ValueError(f"Backbone '{key}' is already registered")
    BACKBONE_ADAPTER_REGISTRY[key] = adapter_cls_or_factory


def list_registered_backbones() -> list[str]:
    """Return sorted registered SOTA/custom backbone names."""
    return sorted(BACKBONE_ADAPTER_REGISTRY.keys())


def build_registered_adapter(backbone: str, **kwargs: Any) -> BaseTrainerAdapter:
    """
    Build a trainer adapter from `BACKBONE_ADAPTER_REGISTRY` (or `Monai3DTrainerAdapter`
    when `backbone` is one of `segresnet`, `swin_unetr`, `prompt_seg3d`, `diff_unet`).
    """
    key = str(backbone or "").strip().lower()
    if key in BACKBONE_ADAPTER_REGISTRY:
        factory = BACKBONE_ADAPTER_REGISTRY[key]
        return factory(**kwargs)
    if key in _MONAI_BACKBONES:
        return Monai3DTrainerAdapter(backbone=key, **kwargs)
    available = sorted(set(BACKBONE_ADAPTER_REGISTRY.keys()) | set(_MONAI_BACKBONES))
    raise KeyError(
        f"Unknown backbone '{backbone}'. Available registered/built-in backbones: {available}"
    )
