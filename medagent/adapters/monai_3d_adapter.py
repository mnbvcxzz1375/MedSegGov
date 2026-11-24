"""Unified MONAI & 3D multi-backbone trainer adapter (CNN, Transformer, Prompt-Guided, Diffusion)."""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import contextlib
import copy
import inspect
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler, WeightedRandomSampler

from medagent.adapters.base import BaseTrainerAdapter
from medagent.adapters.sota_3d_2025 import (
    SOTA_3D_2025_BACKBONES,
    apply_sota_3d_2025_trainable_scope,
    build_sota_3d_2025_backbone,
)
from medagent.amos_prep import AMOS_CLASS_ID_TO_NAME, AMOS_SPACING_VOXELS, AMOSVolumeDataset
from medagent.continual_organ import (
    apply_continual_adapter_and_heads_scope,
    attach_continual_bottleneck_adapter,
    build_ref_anchor_from_state_dict,
    complete_old_organ_pseudo_labels,
    compute_mib_unbiased_ce_loss,
    compute_mib_unbiased_kd_loss,
    expand_segmentation_head_mib,
    extract_num_classes_from_state_dict,
    has_continual_bottleneck_adapter,
)
from medagent.crest_v45 import DualStudentCRESTv45Hook
from medagent.nnunet_adapter import (
    PolicyRuntimeConfig,
    compute_case_sampling_probs,
    compute_class_sampling_probs,
    compute_foreground_protected_boundary_loss,
)
from medagent.semi_supervised import (
    ADMTManager,
    DHCWeightingManager,
    _first_scale,
    apply_3d_strong_perturbation,
    build_bcp_or_strong_ssl_batch,
    compute_ad_mt_loss,
    compute_cps_loss,
    compute_dhc_loss,
    compute_dhc_supervised_loss,
    compute_kl_retention_loss,
    compute_ssl_consistency_loss,
    compute_teacher_pseudo_labels,
    update_ema_parameters,
)

try:
    from monai.inferers import sliding_window_inference as _monai_sw_infer
    from monai.networks.nets import SegResNet as _MonaiSegResNet
    from monai.networks.nets import SwinUNETR as _MonaiSwinUNETR

    _HAS_MONAI = True
except ImportError:  # pragma: no cover - fallback verified when monai absent
    _monai_sw_infer = None
    _MonaiSegResNet = None
    _MonaiSwinUNETR = None
    _HAS_MONAI = False


SUPPORTED_BACKBONES = (
    "segresnet",
    "swin_unetr",
    "prompt_seg3d",
    "diff_unet",
    *SOTA_3D_2025_BACKBONES,
)
SUPPORTED_3D_SSL_ENGINES: tuple[str, ...] = ("bcp", "ad_mt", "cps", "dhc")


class _ResBlock3D(nn.Module):
    """Lightweight 3D residual conv block for fallback/diffusion/prompt modules."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int = 0) -> None:
        super().__init__()
        g1 = min(8, out_ch)
        while out_ch % g1 != 0 and g1 > 1:
            g1 -= 1
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(g1, out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(g1, out_ch)
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()
        self.time_proj = nn.Linear(time_dim, out_ch) if time_dim > 0 else None

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor | None = None) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        if self.time_proj is not None and t_emb is not None:
            h = h + self.time_proj(t_emb)[:, :, None, None, None]
        h = self.norm2(self.conv2(h))
        return F.silu(h + self.skip(x))


class _FallbackResUNet3D(nn.Module):
    """Pure-PyTorch 3D ResUNet fallback used only when MONAI is unavailable."""

    def __init__(self, in_channels: int = 1, out_channels: int = 16, base_filters: int = 16) -> None:
        super().__init__()
        f = int(base_filters)
        self.convInit = nn.Conv3d(in_channels, f, kernel_size=3, padding=1, bias=False)
        self.down_layers = nn.ModuleList(
            [
                _ResBlock3D(f, f),
                nn.Sequential(nn.MaxPool3d(2), _ResBlock3D(f, f * 2)),
                nn.Sequential(nn.MaxPool3d(2), _ResBlock3D(f * 2, f * 4)),
                nn.Sequential(nn.MaxPool3d(2), _ResBlock3D(f * 4, f * 8)),
            ]
        )
        self.up_samples = nn.ModuleList(
            [
                nn.ConvTranspose3d(f * 8, f * 4, kernel_size=2, stride=2),
                nn.ConvTranspose3d(f * 4, f * 2, kernel_size=2, stride=2),
                nn.ConvTranspose3d(f * 2, f, kernel_size=2, stride=2),
            ]
        )
        self.up_layers = nn.ModuleList(
            [
                _ResBlock3D(f * 8, f * 4),
                _ResBlock3D(f * 4, f * 2),
                _ResBlock3D(f * 2, f),
            ]
        )
        self.conv_final = nn.Conv3d(f, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.convInit(x)
        s0 = self.down_layers[0](h0)
        s1 = self.down_layers[1](s0)
        s2 = self.down_layers[2](s1)
        s3 = self.down_layers[3](s2)

        u = self.up_layers[0](torch.cat([self.up_samples[0](s3), s2], dim=1))
        u = self.up_layers[1](torch.cat([self.up_samples[1](u), s1], dim=1))
        u = self.up_layers[2](torch.cat([self.up_samples[2](u), s0], dim=1))
        return self.conv_final(u)


def _build_segresnet_module(in_channels: int, out_channels: int, init_filters: int = 16) -> nn.Module:
    if _HAS_MONAI and _MonaiSegResNet is not None:
        return _MonaiSegResNet(
            spatial_dims=3,
            init_filters=int(init_filters),
            in_channels=int(in_channels),
            out_channels=int(out_channels),
        )
    return _FallbackResUNet3D(
        in_channels=int(in_channels),
        out_channels=int(out_channels),
        base_filters=int(init_filters),
    )


def _build_swin_unetr_module(
    in_channels: int,
    out_channels: int,
    patch_size: Sequence[int],
    feature_size: int = 24,
    use_checkpoint: bool = True,
) -> nn.Module:
    if not (_HAS_MONAI and _MonaiSwinUNETR is not None):
        return _FallbackResUNet3D(
            in_channels=int(in_channels),
            out_channels=int(out_channels),
            base_filters=int(feature_size),
        )
    sig_params = set(inspect.signature(_MonaiSwinUNETR.__init__).parameters.keys())
    candidates: dict[str, Any] = {
        "in_channels": int(in_channels),
        "out_channels": int(out_channels),
        "feature_size": int(feature_size),
        "use_checkpoint": bool(use_checkpoint),
        "spatial_dims": 3,
        "use_v2": True,
    }
    if "img_size" in sig_params:
        candidates["img_size"] = tuple(int(v) for v in patch_size)
    kwargs = {k: v for k, v in candidates.items() if k in sig_params}
    return _MonaiSwinUNETR(**kwargs)


class PromptConditioned3DSegNet(nn.Module):
    """
    Prompt-Guided 3D Segmentation paradigm:
    Coarse 3D specialist branch + prompt-conditioned 3D branch consuming
    [image, noisy_3d_bbox_mask, pos_point_heatmap, neg_point_heatmap] (4 channels).
    Auto-generates coarse prompts at inference / unlabeled inputs when gt_mask is None.
    """

    def __init__(
        self,
        num_classes: int = 16,
        coarse_filters: int = 8,
        prompt_filters: int = 16,
        in_channels: int = 1,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.coarse_filters = int(coarse_filters)
        self.prompt_filters = int(prompt_filters)
        self.in_channels = max(1, int(in_channels))
        self.coarse_net = _build_segresnet_module(
            in_channels=self.in_channels, out_channels=self.num_classes, init_filters=coarse_filters
        )
        self.prompt_net = _build_segresnet_module(
            in_channels=self.in_channels + 3,
            out_channels=self.num_classes,
            init_filters=prompt_filters,
        )
        self.default_bbox_jitter: int = 2
        self.default_trust_weight: float = 0.5

    @staticmethod
    def _splat_points_3d(
        heat: torch.Tensor,
        coords: Sequence[tuple[int, int, int]],
        radius: int = 2,
    ) -> None:
        d, h, w = heat.shape
        for cz, cy, cx in coords:
            z0, z1 = max(0, cz - radius), min(d, cz + radius + 1)
            y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
            x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
            heat[z0:z1, y0:y1, x0:x1] = 1.0

    @torch.no_grad()
    def build_prompt_channels(
        self,
        image: torch.Tensor,
        coarse_logits: torch.Tensor,
        gt_mask: torch.Tensor | None = None,
        bbox_jitter: int = 2,
        training: bool = False,
    ) -> torch.Tensor:
        """Build 3-channel 3D prompts: [noisy_bbox_mask, pos_point_heatmap, neg_point_heatmap]."""
        bsz, _, d, h, w = image.shape
        prompts = torch.zeros((bsz, 3, d, h, w), device=image.device, dtype=image.dtype)
        coarse_probs = torch.softmax(coarse_logits.detach().float(), dim=1)
        coarse_pred = coarse_probs.argmax(dim=1)
        fg_prob = 1.0 - coarse_probs[:, 0]

        use_gt = gt_mask is not None
        gt_idx = (
            (gt_mask[:, 0].long() if gt_mask.ndim == 5 else gt_mask.long())
            if gt_mask is not None
            else None
        )

        for b in range(bsz):
            use_gt_b = use_gt and ((not training) or (bsz == 1) or (b % 2 == 0))
            jitter_b = max(0, int(bbox_jitter)) if use_gt_b else 0
            if use_gt_b and gt_idx is not None:
                fg = gt_idx[b] > 0
                bg_cand = (gt_idx[b] == 0) & (coarse_pred[b] > 0)
                if not bool(bg_cand.any().item()):
                    bg_cand = gt_idx[b] == 0
            else:
                fg = coarse_pred[b] > 0
                bg_cand = (coarse_pred[b] == 0) & (fg_prob[b] > 0.15)
                if not bool(bg_cand.any().item()):
                    bg_cand = coarse_pred[b] == 0

            if bool(fg.any().item()):
                nz = torch.nonzero(fg, as_tuple=False)
                z0 = int(nz[:, 0].min().item())
                z1 = int(nz[:, 0].max().item()) + 1
                y0 = int(nz[:, 1].min().item())
                y1 = int(nz[:, 1].max().item()) + 1
                x0 = int(nz[:, 2].min().item())
                x1 = int(nz[:, 2].max().item()) + 1
                if jitter_b > 0:
                    offs = torch.randint(-jitter_b, jitter_b + 1, (6,), device=image.device).tolist()
                    z0 = max(0, min(d - 1, z0 + offs[0]))
                    z1 = max(z0 + 1, min(d, z1 + offs[1]))
                    y0 = max(0, min(h - 1, y0 + offs[2]))
                    y1 = max(y0 + 1, min(h, y1 + offs[3]))
                    x0 = max(0, min(w - 1, x0 + offs[4]))
                    x1 = max(x0 + 1, min(w, x1 + offs[5]))
                prompts[b, 0, z0:z1, y0:y1, x0:x1] = 1.0

                pos_coords: list[tuple[int, int, int]] = []
                if use_gt_b and gt_idx is not None:
                    present_cls = torch.unique(gt_idx[b][fg]).tolist()
                    for cid in present_cls[:4]:
                        c_pts = torch.nonzero(gt_idx[b] == int(cid), as_tuple=False)
                        if len(c_pts) > 0:
                            pick = c_pts[int(torch.randint(0, len(c_pts), (1,)).item())]
                            pos_coords.append((int(pick[0]), int(pick[1]), int(pick[2])))
                else:
                    step = max(1, len(nz) // 4)
                    for idx_p in range(0, len(nz), step)[:4]:
                        pt = nz[idx_p]
                        pos_coords.append((int(pt[0]), int(pt[1]), int(pt[2])))
                self._splat_points_3d(prompts[b, 1], pos_coords, radius=2)

            if bool(bg_cand.any().item()):
                bg_nz = torch.nonzero(bg_cand, as_tuple=False)
                neg_coords: list[tuple[int, int, int]] = []
                n_picks = min(4, len(bg_nz))
                if use_gt_b:
                    r_idx = torch.randint(0, len(bg_nz), (n_picks,)).tolist()
                else:
                    step = max(1, len(bg_nz) // max(1, n_picks))
                    r_idx = list(range(0, len(bg_nz), step))[:n_picks]
                for ri in r_idx:
                    pt = bg_nz[int(ri)]
                    neg_coords.append((int(pt[0]), int(pt[1]), int(pt[2])))
                self._splat_points_3d(prompts[b, 2], neg_coords, radius=2)

        return prompts

    def forward(
        self,
        x: torch.Tensor,
        gt_mask: torch.Tensor | None = None,
        prompt_bbox_jitter: int | None = None,
        prompt_trust_weight: float | None = None,
        return_coarse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        coarse_logits = self.coarse_net(x)
        jitter = self.default_bbox_jitter if prompt_bbox_jitter is None else int(prompt_bbox_jitter)
        trust = self.default_trust_weight if prompt_trust_weight is None else float(prompt_trust_weight)
        trust = max(0.0, min(1.0, trust))

        prompt_channels = self.build_prompt_channels(
            image=x,
            coarse_logits=coarse_logits,
            gt_mask=gt_mask,
            bbox_jitter=jitter,
            training=self.training,
        )
        prompt_input = torch.cat([x, prompt_channels], dim=1)
        prompt_logits = self.prompt_net(prompt_input)
        fused = (1.0 - trust) * coarse_logits + trust * prompt_logits
        if return_coarse:
            return fused, coarse_logits
        return fused


class SinusoidalTimeEmbedding(nn.Module):
    """Standard sinusoidal diffusion timestep embedding."""

    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(0, half, device=timesteps.device, dtype=torch.float32)
            / max(1, half)
        )
        args = timesteps.float()[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class _ContextEncoder3D(nn.Module):
    """4-stage 3D context encoder extracting multi-scale anatomical skips."""

    def __init__(self, in_channels: int = 1, base_ch: int = 16) -> None:
        super().__init__()
        c0, c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8
        self.stages = nn.ModuleList(
            [
                _ResBlock3D(in_channels, c0),
                nn.Sequential(nn.MaxPool3d(2), _ResBlock3D(c0, c1)),
                nn.Sequential(nn.MaxPool3d(2), _ResBlock3D(c1, c2)),
                nn.Sequential(nn.MaxPool3d(2), _ResBlock3D(c2, c3)),
            ]
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        f0 = self.stages[0](x)
        f1 = self.stages[1](f0)
        f2 = self.stages[2](f1)
        f3 = self.stages[3](f2)
        return [f0, f1, f2, f3]


class _TimestepDenoiser3D(nn.Module):
    """Sinusoidal timestep-embedded 3D residual logit denoiser conditioned on context skips."""

    def __init__(self, num_classes: int, base_ch: int = 16, time_dim: int = 128) -> None:
        super().__init__()
        c0, c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8
        self.in_mask_conv = _ResBlock3D(num_classes, c0, time_dim=time_dim)
        self.enc0 = _ResBlock3D(c0 * 2, c0, time_dim=time_dim)
        self.down1 = nn.MaxPool3d(2)
        self.enc1 = _ResBlock3D(c0 + c1, c1, time_dim=time_dim)
        self.down2 = nn.MaxPool3d(2)
        self.enc2 = _ResBlock3D(c1 + c2, c2, time_dim=time_dim)
        self.down3 = nn.MaxPool3d(2)
        self.bot = _ResBlock3D(c2 + c3, c3, time_dim=time_dim)

        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = _ResBlock3D(c2 * 2, c2, time_dim=time_dim)
        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = _ResBlock3D(c1 * 2, c1, time_dim=time_dim)
        self.up0 = nn.ConvTranspose3d(c1, c0, kernel_size=2, stride=2)
        self.dec0 = _ResBlock3D(c0 * 2, c0, time_dim=time_dim)

    def forward(
        self,
        x_t: torch.Tensor,
        ctx_feats: list[torch.Tensor],
        t_emb: torch.Tensor,
    ) -> torch.Tensor:
        f0, f1, f2, f3 = ctx_feats
        m0 = self.in_mask_conv(x_t, t_emb)
        e0 = self.enc0(torch.cat([m0, f0], dim=1), t_emb)
        e1 = self.enc1(torch.cat([self.down1(e0), f1], dim=1), t_emb)
        e2 = self.enc2(torch.cat([self.down2(e1), f2], dim=1), t_emb)
        b = self.bot(torch.cat([self.down3(e2), f3], dim=1), t_emb)

        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1), t_emb)
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1), t_emb)
        d0 = self.dec0(torch.cat([self.up0(d1), e0], dim=1), t_emb)
        return d0


class ConditionalDiffSeg3D(nn.Module):
    """
    Conditional 3D Diffusion Segmentation (T=100) with curriculum timestep sampling,
    3-step DDIM (99->50->10) inference, 2-step (99->20) teacher SSL, and 2-sample DDIM uncertainty estimation.
    """

    def __init__(
        self,
        num_classes: int = 16,
        base_ch: int = 16,
        num_timesteps: int = 100,
        in_channels: int = 1,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.num_timesteps = int(num_timesteps)
        self.in_channels = max(1, int(in_channels))
        self.ddim_steps: tuple[int, ...] = (99, 50, 10)
        self.teacher_ddim_steps: tuple[int, ...] = (99, 20)
        self._det_noise_cache: dict[tuple[Any, ...], torch.Tensor] = {}
        time_dim = base_ch * 8

        self.context_encoder = _ContextEncoder3D(in_channels=self.in_channels, base_ch=base_ch)
        self.time_embed = SinusoidalTimeEmbedding(dim=64)
        self.time_mlp = nn.Sequential(
            nn.Linear(64, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.denoiser = _TimestepDenoiser3D(
            num_classes=self.num_classes, base_ch=base_ch, time_dim=time_dim
        )
        self.out_head = nn.Conv3d(base_ch, self.num_classes, kernel_size=1)

        # Cosine schedule alphas_cumprod[0..T]
        steps = torch.arange(0, self.num_timesteps + 1, dtype=torch.float32) / float(self.num_timesteps)
        s = 0.008
        f_t = torch.cos(((steps + s) / (1.0 + s)) * (math.pi * 0.5)) ** 2
        alphas_cumprod = (f_t / f_t[0]).clamp(1e-4, 1.0)
        self.register_buffer("alphas_cumprod", alphas_cumprod)

    def sample_timesteps(
        self,
        batch_size: int,
        mode: str,
        device: torch.device,
    ) -> torch.Tensor:
        if mode == "high_noise_topology":
            lo, hi = 45, min(95, self.num_timesteps)
        elif mode == "low_noise_boundary":
            lo, hi = 1, min(35, self.num_timesteps)
        else:
            lo, hi = 1, self.num_timesteps
        return torch.randint(lo, hi + 1, (batch_size,), device=device, dtype=torch.long)

    def sample_training_timesteps(
        self,
        batch_size: int,
        mode: str,
        device: torch.device,
    ) -> torch.Tensor:
        t = self.sample_timesteps(batch_size, mode, device)
        if mode != "uniform" and batch_size >= 2:
            if float(torch.rand(1).item()) < 0.5:
                anchors = tuple(a for a in (10, 20, 50, 99) if 1 <= a <= self.num_timesteps)
                if anchors:
                    t[-1] = anchors[int(torch.randint(0, len(anchors), (1,)).item())]
            else:
                t[-1] = int(torch.randint(1, self.num_timesteps + 1, (1,)).item())
        return t

    def target_to_x0(self, target: torch.Tensor) -> torch.Tensor:
        tgt_idx = target[:, 0].long() if target.ndim == 5 else target.long()
        onehot = F.one_hot(tgt_idx.clamp(0, self.num_classes - 1), num_classes=self.num_classes)
        x0 = onehot.permute(0, 4, 1, 2, 3).float()
        return 2.0 * x0 - 1.0

    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        eps = torch.randn_like(x0) if noise is None else noise
        ab = self.alphas_cumprod[t].to(dtype=x0.dtype).view(-1, 1, 1, 1, 1)
        return torch.sqrt(ab) * x0 + torch.sqrt((1.0 - ab).clamp_min(1e-6)) * eps

    def denoise_from_context(
        self,
        ctx_feats: list[torch.Tensor],
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        t_emb = self.time_mlp(self.time_embed(t)).to(dtype=x_t.dtype)
        feat = self.denoiser(x_t, ctx_feats, t_emb)
        return self.out_head(feat)

    def _ddim_with_ctx(
        self,
        ctx_feats: list[torch.Tensor],
        spatial_shape: tuple[int, int, int],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        steps: Sequence[int] | None = None,
        init_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        d, h, w = spatial_shape
        shape = (batch_size, self.num_classes, d, h, w)
        if init_noise is not None:
            x_t = init_noise.to(device=device, dtype=dtype)
        else:
            x_t = torch.randn(shape, device=device, dtype=dtype)

        last_logits = x_t
        step_list = list(self.ddim_steps if steps is None else steps)
        for idx, t_curr in enumerate(step_list):
            t_tensor = torch.full((batch_size,), int(t_curr), device=device, dtype=torch.long)
            last_logits = self.denoise_from_context(ctx_feats, x_t, t_tensor)
            if idx + 1 < len(step_list):
                t_next = int(step_list[idx + 1])
                ab_curr = self.alphas_cumprod[int(t_curr)].to(dtype=torch.float32)
                ab_next = self.alphas_cumprod[t_next].to(dtype=torch.float32)
                probs = torch.softmax(last_logits.float(), dim=1)
                x0_hat = 2.0 * probs - 1.0
                eps_hat = (x_t.float() - torch.sqrt(ab_curr) * x0_hat) / torch.sqrt(
                    (1.0 - ab_curr).clamp_min(1e-6)
                )
                x_t = (
                    torch.sqrt(ab_next) * x0_hat
                    + torch.sqrt((1.0 - ab_next).clamp_min(1e-6)) * eps_hat
                ).to(dtype=dtype)
        return last_logits

    def ddim_sample(
        self,
        image: torch.Tensor,
        steps: Sequence[int] | None = None,
        deterministic: bool = True,
    ) -> torch.Tensor:
        ctx_feats = self.context_encoder(image)
        bsz, _, d, h, w = image.shape
        init_noise = None
        if deterministic:
            cache_key = (bsz, d, h, w, str(image.device), str(image.dtype))
            init_noise = self._det_noise_cache.get(cache_key)
            if init_noise is None:
                gen = torch.Generator(device="cpu").manual_seed(1234)
                init_noise = torch.randn(
                    (bsz, self.num_classes, d, h, w), generator=gen, dtype=torch.float32
                ).to(device=image.device, dtype=image.dtype)
                if len(self._det_noise_cache) >= 8:
                    self._det_noise_cache.pop(next(iter(self._det_noise_cache)), None)
                self._det_noise_cache[cache_key] = init_noise
        return self._ddim_with_ctx(
            ctx_feats=ctx_feats,
            spatial_shape=(d, h, w),
            batch_size=bsz,
            device=image.device,
            dtype=image.dtype,
            steps=steps,
            init_noise=init_noise,
        )

    @torch.no_grad()
    def ddim_sample_two_views(
        self,
        image: torch.Tensor,
        steps: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run 2 stochastic 3-step DDIM trajectories from shared context features -> (mean_logits, ddim_var, logits_1)."""
        ctx_feats = self.context_encoder(image)
        bsz, _, d, h, w = image.shape
        n1 = torch.randn((bsz, self.num_classes, d, h, w), device=image.device, dtype=image.dtype)
        n2 = torch.randn((bsz, self.num_classes, d, h, w), device=image.device, dtype=image.dtype)
        l1 = self._ddim_with_ctx(
            ctx_feats, (d, h, w), bsz, image.device, image.dtype, steps=steps, init_noise=n1
        )
        l2 = self._ddim_with_ctx(
            ctx_feats, (d, h, w), bsz, image.device, image.dtype, steps=steps, init_noise=n2
        )
        p1 = torch.softmax(l1.float(), dim=1)
        p2 = torch.softmax(l2.float(), dim=1)
        p_mean = (0.5 * (p1 + p2)).clamp_min(1e-7)
        mean_logits = torch.log(p_mean)
        ddim_var = (0.5 * ((p1 - p2) ** 2).sum(dim=1)).clamp(0.0, 1.0)
        return mean_logits, ddim_var, l1

    def forward(
        self,
        x: torch.Tensor,
        x_t: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x_t is not None and t is not None:
            ctx_feats = self.context_encoder(x)
            return self.denoise_from_context(ctx_feats, x_t, t)
        return self.ddim_sample(x, steps=self.ddim_steps, deterministic=True)


def build_3d_backbone(
    backbone: str,
    num_classes: int = 16,
    patch_size: tuple[int, int, int] = (96, 96, 64),
    use_checkpoint: bool = True,
    in_channels: int = 1,
    pretrained: bool = False,
    deep_supervision: bool = False,
) -> nn.Module:
    """Instantiate one of the 8 supported 3D backbones."""
    in_ch = max(1, int(in_channels))
    if backbone == "segresnet":
        return _build_segresnet_module(in_channels=in_ch, out_channels=num_classes, init_filters=16)
    if backbone == "swin_unetr":
        return _build_swin_unetr_module(
            in_channels=in_ch,
            out_channels=num_classes,
            patch_size=patch_size,
            feature_size=24,
            use_checkpoint=use_checkpoint,
        )
    if backbone == "prompt_seg3d":
        return PromptConditioned3DSegNet(
            num_classes=num_classes, coarse_filters=16, prompt_filters=16, in_channels=in_ch
        )
    if backbone == "diff_unet":
        return ConditionalDiffSeg3D(num_classes=num_classes, in_channels=in_ch)
    if backbone in SOTA_3D_2025_BACKBONES:
        return build_sota_3d_2025_backbone(
            backbone=backbone,
            num_classes=num_classes,
            in_channels=in_ch,
            pretrained=bool(pretrained),
            deep_supervision=bool(deep_supervision),
        )
    raise ValueError(f"Unsupported backbone '{backbone}', expected one of {SUPPORTED_BACKBONES}")


def apply_trainable_scope_to_backbone(
    network: nn.Module,
    backbone: str,
    scope: str,
) -> None:
    """Apply `all`, `adapter_and_heads`, `adapter_and_decoder`, `last_encoder_and_decoder`, or `decoder_and_heads` cleanly per backbone."""
    if scope == "adapter_and_heads":
        apply_continual_adapter_and_heads_scope(network)
        return
    if backbone in SOTA_3D_2025_BACKBONES:
        apply_sota_3d_2025_trainable_scope(network, backbone, scope)
        return
    if scope == "all":
        for p in network.parameters():
            p.requires_grad_(True)
        return

    for name, param in network.named_parameters():
        if backbone == "swin_unetr" and not isinstance(network, _FallbackResUNet3D):
            if scope == "decoder_and_heads":
                keep = name.startswith(("decoder", "out"))
            else:
                keep = name.startswith(("decoder", "out", "encoder10", "encoder4", "swinViT.layers4"))
        elif backbone == "diff_unet":
            if scope == "decoder_and_heads":
                keep = name.startswith(("denoiser", "out_head"))
            else:
                keep = name.startswith(("denoiser", "out_head", "time_mlp", "context_encoder.stages.3"))
        else:
            # segresnet & prompt_seg3d (& fallback ResUNet3D)
            if scope == "decoder_and_heads":
                keep = any(tok in name for tok in ("up_layers", "up_samples", "conv_final", "decoder", "seg_layers"))
            else:
                keep = any(
                    tok in name
                    for tok in (
                        "up_layers",
                        "up_samples",
                        "conv_final",
                        "down_layers.3",
                        "decoder",
                        "seg_layers",
                        "bottleneck",
                    )
                )
        param.requires_grad_(bool(keep))


def _fit_3d_spatial_shape(t: torch.Tensor, target_dhw: tuple[int, int, int]) -> torch.Tensor:
    """Center-crop and/or zero-pad a 3D or 4D (C, D, H, W) tensor to exact target_dhw."""
    td, th, tw = target_dhw
    cd, ch, cw = int(t.shape[-3]), int(t.shape[-2]), int(t.shape[-1])
    z0 = max(0, (cd - td) // 2)
    y0 = max(0, (ch - th) // 2)
    x0 = max(0, (cw - tw) // 2)
    t = t[..., z0 : z0 + min(cd, td), y0 : y0 + min(ch, th), x0 : x0 + min(cw, tw)]
    pd = max(0, td - int(t.shape[-3]))
    ph = max(0, th - int(t.shape[-2]))
    pw = max(0, tw - int(t.shape[-1]))
    if pd or ph or pw:
        t = F.pad(
            t,
            (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2, pd // 2, pd - pd // 2),
        )
    return t


def _has_asymmetric_anatomy(class_id_to_name: dict[int, str]) -> bool:
    """Return True when class map has paired Left/Right organs or asymmetric Liver+Spleen."""
    lower_names = {str(v).strip().lower() for v in class_id_to_name.values() if str(v).strip()}
    has_lr_prefix = any(n.startswith("left") for n in lower_names) and any(
        n.startswith("right") for n in lower_names
    )
    has_lr_suffix = any(n.endswith("_l") for n in lower_names) and any(
        n.endswith("_r") for n in lower_names
    )
    has_liver_spleen = ("liver" in lower_names) and ("spleen" in lower_names)
    return bool(has_lr_prefix or has_lr_suffix or has_liver_spleen)


def _apply_3d_augmentation(
    x: torch.Tensor,
    y: torch.Tensor | None,
    profile: str,
    rng: np.random.RandomState,
    *,
    backbone: str = "segresnet",
    flip_axes: Sequence[int] = (-3, -2, -1),
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply orientation-safe profile-conditioned 3D spatial & intensity augmentations on (C, D, H, W) tensor."""
    img = x
    lbl = y
    bb_low = str(backbone or "").lower()
    allow_warp = ("prompt" not in bb_low) and ("diff" not in bb_low)

    # Random flips ONLY along allowed anatomical axes (never 90/180/270 deg rot90)
    for axis in flip_axes:
        if rng.rand() < 0.5:
            ax = int(axis)
            img = torch.flip(img, dims=(ax,))
            if lbl is not None:
                lbl = torch.flip(lbl, dims=(ax,))

    if profile in ("light_spatial", "strong_spatial"):
        scale_lo, scale_hi, scale_thr = (
            (0.95, 1.05, 0.015) if profile == "light_spatial" else (0.92, 1.08, 0.02)
        )
        scale = float(rng.uniform(scale_lo, scale_hi))
        if abs(scale - 1.0) > scale_thr:
            _, d, h, w = img.shape
            sd = max(8, int(round(d * scale)))
            sh = max(8, int(round(h * scale)))
            sw = max(8, int(round(w * scale)))
            img_b = F.interpolate(
                img.unsqueeze(0), size=(sd, sh, sw), mode="trilinear", align_corners=False
            )
            img = _fit_3d_spatial_shape(img_b[0], (d, h, w))
            if lbl is not None:
                lbl_b = F.interpolate(
                    lbl.unsqueeze(0).unsqueeze(0).float(), size=(sd, sh, sw), mode="nearest"
                )
                lbl = _fit_3d_spatial_shape(lbl_b[0, 0], (d, h, w)).long()

        warp_prob = 0.20 if profile == "light_spatial" else 0.30
        warp_std = 0.015 if profile == "light_spatial" else 0.025
        if allow_warp and rng.rand() < warp_prob:
            _, d, h, w = img.shape
            if d >= 4 and h >= 4 and w >= 4:
                disp_np = rng.randn(1, 3, 4, 4, 4).astype(np.float32) * warp_std
                disp = F.interpolate(
                    torch.from_numpy(disp_np).to(device=img.device),
                    size=(d, h, w),
                    mode="trilinear",
                    align_corners=True,
                ).permute(0, 2, 3, 4, 1)
                ident = F.affine_grid(
                    torch.eye(3, 4, device=img.device, dtype=torch.float32).unsqueeze(0),
                    size=(1, 1, d, h, w),
                    align_corners=False,
                )
                warp_grid = (ident + disp).clamp(-1.0, 1.0)
                img = F.grid_sample(
                    img.unsqueeze(0).float(),
                    warp_grid,
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=False,
                )[0].to(dtype=img.dtype)
                if lbl is not None:
                    lbl = F.grid_sample(
                        lbl.unsqueeze(0).unsqueeze(0).float(),
                        warp_grid,
                        mode="nearest",
                        padding_mode="border",
                        align_corners=False,
                    )[0, 0].long()

    if profile in ("strong_contrast", "strong_spatial"):
        mult = float(rng.uniform(0.88, 1.12))
        shift = float(rng.uniform(-0.08, 0.08))
        img = img * mult + shift
        if rng.rand() < 0.5:
            img = img + torch.randn_like(img) * 0.03
        if rng.rand() < 0.35:
            gamma = float(rng.uniform(0.75, 1.35))
            chans: list[torch.Tensor] = []
            for c_idx in range(img.shape[0]):
                ch = img[c_idx]
                lo = ch.min()
                hi = ch.max()
                span = hi - lo
                if float(span.item()) > 1e-6:
                    norm_ch = ((ch - lo) / span).clamp(0.0, 1.0)
                    chans.append(lo + (norm_ch.pow(gamma)) * span)
                else:
                    chans.append(ch)
            img = torch.stack(chans, dim=0)
        if rng.rand() < 0.20:
            _, d, h, w = img.shape
            ax_choice = int(rng.randint(0, 3))
            low_shape = [d, h, w]
            if low_shape[ax_choice] >= 4:
                low_shape[ax_choice] = max(2, low_shape[ax_choice] // 2)
                low_img = F.interpolate(
                    img.unsqueeze(0),
                    size=tuple(low_shape),
                    mode="trilinear",
                    align_corners=False,
                )
                img = F.interpolate(
                    low_img,
                    size=(d, h, w),
                    mode="trilinear",
                    align_corners=False,
                )[0]
    else:
        mult = float(rng.uniform(0.95, 1.05))
        img = img * mult

    return img, lbl


_GAUSSIAN_WEIGHT_CACHE: dict[tuple[tuple[int, int, int], float, str, str], torch.Tensor] = {}


def _gaussian_weight_3d(
    roi_size: tuple[int, int, int],
    sigma_scale: float = 0.125,
    device: Any = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return cached 3D Gaussian importance window of shape `(1, 1, pd, ph, pw)`."""
    dev = torch.device(device) if device is not None else torch.device("cpu")
    key = (
        (int(roi_size[0]), int(roi_size[1]), int(roi_size[2])),
        float(sigma_scale),
        str(dev),
        str(dtype),
    )
    cached = _GAUSSIAN_WEIGHT_CACHE.get(key)
    if cached is not None:
        return cached

    axes_1d: list[torch.Tensor] = []
    for dim in key[0]:
        if dim <= 1:
            axes_1d.append(torch.ones((1,), device=dev, dtype=dtype))
            continue
        coords = torch.arange(dim, device=dev, dtype=dtype)
        center = 0.5 * float(dim - 1)
        sigma = max(1e-3, float(dim) * float(sigma_scale))
        g = torch.exp(-0.5 * ((coords - center) / sigma) ** 2)
        axes_1d.append(g)

    win_3d = axes_1d[0][:, None, None] * axes_1d[1][None, :, None] * axes_1d[2][None, None, :]
    win_3d = (win_3d / win_3d.max().clamp_min(1e-6)).clamp_min(1e-4)
    win = win_3d.unsqueeze(0).unsqueeze(0)
    if len(_GAUSSIAN_WEIGHT_CACHE) >= 32:
        _GAUSSIAN_WEIGHT_CACHE.pop(next(iter(_GAUSSIAN_WEIGHT_CACHE)), None)
    _GAUSSIAN_WEIGHT_CACHE[key] = win
    return win


def _sliding_window_predict_fallback(
    volume: torch.Tensor,
    roi_size: tuple[int, int, int],
    sw_batch_size: int,
    predictor: nn.Module,
    overlap: float = 0.25,
) -> torch.Tensor:
    """Pure-PyTorch Gaussian-weighted sliding-window 3D inference fallback when monai.inferers is absent."""
    del sw_batch_size
    _, _, d, h, w = volume.shape
    pd, ph, pw = roi_size
    sz = max(1, int(round(pd * (1.0 - overlap))))
    sy = max(1, int(round(ph * (1.0 - overlap))))
    sx = max(1, int(round(pw * (1.0 - overlap))))

    def _starts(dim: int, win: int, stride: int) -> list[int]:
        if dim <= win:
            return [0]
        pts = list(range(0, dim - win, stride))
        if not pts or pts[-1] != dim - win:
            pts.append(dim - win)
        return pts

    pad_d = max(0, pd - d)
    pad_h = max(0, ph - h)
    pad_w = max(0, pw - w)
    work = F.pad(volume, (0, pad_w, 0, pad_h, 0, pad_d)) if (pad_d or pad_h or pad_w) else volume
    _, _, wd, wh, ww = work.shape

    weight_win = _gaussian_weight_3d(
        (pd, ph, pw), sigma_scale=0.125, device=volume.device, dtype=torch.float32
    )
    out_acc: torch.Tensor | None = None
    cnt_acc = torch.zeros((1, 1, wd, wh, ww), device=volume.device, dtype=torch.float32)

    for z0 in _starts(wd, pd, sz):
        for y0 in _starts(wh, ph, sy):
            for x0 in _starts(ww, pw, sx):
                patch = work[:, :, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw]
                logits = predictor(patch).float()
                if out_acc is None:
                    out_acc = torch.zeros(
                        (1, logits.shape[1], wd, wh, ww), device=volume.device, dtype=torch.float32
                    )
                out_acc[:, :, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += logits * weight_win
                cnt_acc[:, :, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += weight_win

    assert out_acc is not None
    out_full = out_acc / cnt_acc.clamp_min(1e-6)
    return out_full[:, :, :d, :h, :w]


def _to_channel_first_3d_tensor_impl(img_np: np.ndarray, expected_channels: int) -> torch.Tensor:
    arr = np.ascontiguousarray(img_np, dtype=np.float32)
    if arr.ndim == 3:
        t = torch.from_numpy(arr).unsqueeze(0)
    elif arr.ndim == 4:
        t = torch.from_numpy(arr)
    else:
        raise ValueError(f"Expected 3D or 4D image patch/volume, got shape {arr.shape}")
    if int(t.shape[0]) == expected_channels:
        return t
    if int(t.shape[0]) == 1 and expected_channels > 1:
        return t.repeat(expected_channels, 1, 1, 1)
    if int(t.shape[0]) > expected_channels:
        return t[:expected_channels]
    pad = t[-1:].repeat(expected_channels - int(t.shape[0]), 1, 1, 1)
    return torch.cat([t, pad], dim=0)


def _worker_init_fn_3d(worker_id: int) -> None:
    np.random.seed(int(torch.initial_seed() + int(worker_id)) % (2**31 - 1))


class _WorkerPatchDataset3D(Dataset):
    """
    Picklable worker-safe 3D patch dataset for PyTorch multi-worker DataLoader.
    Reads mmap/disk volumes inside spawned/forked workers with independent per-draw RNG.
    """

    def __init__(
        self,
        dataset: Any,
        *,
        in_channels: int,
        patch_size: tuple[int, int, int],
        backbone: str,
        flip_axes: tuple[int, ...],
        aug_profile: str,
        is_labeled: bool,
        class_id_to_name: dict[int, str],
        policy_config: PolicyRuntimeConfig,
        batch_size: int = 2,
    ) -> None:
        self.dataset = dataset
        self.case_ids = list(dataset.case_ids)
        self.in_channels = int(in_channels)
        self.patch_size = tuple(int(v) for v in patch_size)
        self.backbone = str(backbone)
        self.flip_axes = tuple(int(a) for a in flip_axes)
        self.aug_profile = str(aug_profile)
        self.is_labeled = bool(is_labeled)
        self.class_id_to_name = dict(class_id_to_name)
        self.policy_config = PolicyRuntimeConfig(
            augmentation_profile=str(policy_config.augmentation_profile),
            class_sampling_weights=dict(policy_config.class_sampling_weights),
        )
        self.batch_size = max(1, int(batch_size))

    def __len__(self) -> int:
        return len(self.case_ids)

    def __getitem__(self, idx: int) -> tuple[Any, ...]:
        cid = self.case_ids[int(idx) % len(self.case_ids)]
        rng_local = np.random.RandomState(int(torch.randint(0, 2**31 - 1, (1,)).item()))
        if self.is_labeled:
            fg_prob = 1.0 if self.batch_size <= 1 else (0.5 + 0.5 * 0.75)
            force_fg = bool(rng_local.rand() < fg_prob)
            target_cls: int | None = None
            if force_fg:
                eligible = self.dataset.eligible_foreground_classes(cid)
                cls_probs = compute_class_sampling_probs(
                    eligible, self.class_id_to_name, self.policy_config
                )
                if eligible:
                    target_cls = int(
                        rng_local.choice(eligible)
                        if cls_probs is None
                        else rng_local.choice(eligible, p=cls_probs)
                    )
            img_np, lbl_np = self.dataset.sample_patch(
                cid,
                patch_size=self.patch_size,
                rng=rng_local,
                force_fg=force_fg,
                target_class=target_cls,
            )
            assert lbl_np is not None
            img_t = _to_channel_first_3d_tensor_impl(img_np, self.in_channels)
            lbl_t = torch.from_numpy(np.ascontiguousarray(lbl_np)).long()
            img_t, lbl_t = _apply_3d_augmentation(
                img_t,
                lbl_t,
                self.aug_profile,
                rng_local,
                backbone=self.backbone,
                flip_axes=self.flip_axes,
            )
            assert lbl_t is not None
            return img_t, lbl_t, cid

        img_np, lbl_np = self.dataset.sample_patch(
            cid,
            patch_size=self.patch_size,
            rng=rng_local,
            force_fg=False,
            target_class=None,
        )
        if lbl_np is not None:
            raise RuntimeError("Unlabeled dataset returned non-None label!")
        img_t = _to_channel_first_3d_tensor_impl(img_np, self.in_channels)
        img_t, _ = _apply_3d_augmentation(
            img_t,
            None,
            "default",
            rng_local,
            backbone=self.backbone,
            flip_axes=self.flip_axes,
        )
        return img_t, cid


class Monai3DTrainerAdapter(BaseTrainerAdapter):
    """
    Unified 3D Trainer Adapter supporting CNN (`segresnet`), Transformer (`swin_unetr`),
    Prompt-Guided (`prompt_seg3d`), and Diffusion (`diff_unet`) backbones under `BaseTrainerAdapter`.
    """

    def __init__(
        self,
        backbone: str,
        labeled_dataset: Any,
        unlabeled_dataset: Any | None,
        control_dev_dataset: Any,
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
        use_checkpoint: bool = True,
        in_channels: int | None = None,
        deep_supervision: bool = False,
        enable_mirror_tta: bool = False,
        anatomical_flip_guard: str = "off",
        pretrained: bool = False,
        ssl_engine: str = "bcp",
        ad_mt_min_switch: int = 8,
        ad_mt_max_switch: int = 20,
        train_monitor_max_cases: int | None = None,
        num_workers: int = 0,
        pin_memory: bool | None = None,
        persistent_workers: bool | None = None,
        prefetch_factor: int = 2,
        lr_scheduler: str = "poly",
        lr_warmup_steps: int = 0,
        weight_decay: float = 1e-4,
        dhc_beta: float = 0.99,
        dhc_tau: int = 50,
        dhc_alpha: float = 0.2,
        continual_mode: bool = False,
        continual_old_num_classes: int | None = None,
        continual_pseudo_threshold: float = 0.75,
        continual_unbiased_ce: bool = True,
        base_checkpoint_path: str | Path | None = None,
        use_crest_v45: bool = False,
        crest_trace_path: str | Path | None = None,
    ) -> None:
        if backbone not in SUPPORTED_BACKBONES:
            raise ValueError(f"Unsupported backbone '{backbone}', expected one of {SUPPORTED_BACKBONES}")
        eng = str(ssl_engine or "bcp").strip().lower()
        if eng in ("none", "supervised", "sup"):
            eng = "none"
        elif eng not in SUPPORTED_3D_SSL_ENGINES:
            raise ValueError(
                f"Unsupported 3D ssl_engine '{ssl_engine}', expected one of {(*SUPPORTED_3D_SSL_ENGINES, 'none')}"
            )
        if unlabeled_dataset is not None and not unlabeled_dataset.is_unlabeled:
            raise ValueError("unlabeled_dataset MUST have is_unlabeled=True to prevent label leakage")

        self.backbone = str(backbone)
        self.ssl_engine = eng
        self.pretrained = bool(pretrained)
        self.ad_mt_min_switch = max(1, int(ad_mt_min_switch))
        self.ad_mt_max_switch = max(self.ad_mt_min_switch, int(ad_mt_max_switch))
        self.seed = int(seed)
        self._ad_mt_seed = int(seed)
        self.train_monitor_max_cases: int | None = (
            None if train_monitor_max_cases is None else max(1, int(train_monitor_max_cases))
        )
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
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        self.rng = np.random.RandomState(int(seed))
        torch.manual_seed(int(seed))

        self.deep_supervision = bool(deep_supervision)
        self.use_checkpoint = bool(use_checkpoint)
        self.num_workers = max(0, int(num_workers))
        self.pin_memory = bool(pin_memory) if pin_memory is not None else (self.device.type == "cuda")
        self.persistent_workers = (
            bool(persistent_workers) if persistent_workers is not None else (self.num_workers > 0)
        )
        self.prefetch_factor = max(1, int(prefetch_factor))
        sched = str(lr_scheduler or "poly").strip().lower()
        if sched not in ("poly", "cosine"):
            raise ValueError(f"Unsupported lr_scheduler '{lr_scheduler}', expected 'poly' or 'cosine'")
        self.lr_scheduler = sched
        self.lr_warmup_steps = max(0, int(lr_warmup_steps))
        self.weight_decay = float(weight_decay)
        self.dhc_beta = float(dhc_beta)
        self.dhc_tau = max(2, int(dhc_tau))
        self.dhc_alpha = float(dhc_alpha)
        self.continual_mode = bool(continual_mode)
        self.continual_old_num_classes: int | None = (
            int(continual_old_num_classes) if continual_old_num_classes is not None else None
        )
        self.continual_pseudo_threshold = float(continual_pseudo_threshold)
        self.continual_unbiased_ce = bool(continual_unbiased_ce)

        self.network = build_3d_backbone(
            backbone=self.backbone,
            num_classes=self.num_classes,
            patch_size=self.patch_size,  # type: ignore[arg-type]
            use_checkpoint=self.use_checkpoint,
            in_channels=self.in_channels,
            pretrained=self.pretrained,
            deep_supervision=self.deep_supervision,
        ).to(self.device)
        if self.continual_mode:
            attach_continual_bottleneck_adapter(self.network, backbone=self.backbone)
            self.network = self.network.to(self.device)
        self.enable_mirror_tta = bool(enable_mirror_tta) and ("diff" not in self.backbone.lower())
        guard_mode = str(anatomical_flip_guard or "off").strip().lower()
        if guard_mode not in ("off", "auto", "disable_lr", "disable_all"):
            raise ValueError(
                f"Unsupported anatomical_flip_guard '{anatomical_flip_guard}', "
                "expected one of ('off', 'auto', 'disable_lr', 'disable_all')"
            )
        self.anatomical_flip_guard = guard_mode
        if guard_mode == "disable_all" or (
            guard_mode == "auto" and _has_asymmetric_anatomy(self.class_id_to_name)
        ):
            self._resolved_flip_axes: tuple[int, ...] = ()
        elif guard_mode == "disable_lr":
            self._resolved_flip_axes = (-3, -1)
        else:
            self._resolved_flip_axes = (-3, -2, -1)
        self.ds_aux_head: nn.Conv3d | None = None
        if self.deep_supervision and not hasattr(self.network, "forward_with_aux"):
            self.ds_aux_head = nn.Conv3d(
                self.num_classes, self.num_classes, kernel_size=1
            ).to(self.device)
            self.optimizer = torch.optim.AdamW(
                [
                    {"params": list(self.network.parameters())},
                    {"params": list(self.ds_aux_head.parameters())},
                ],
                lr=self.base_lr,
                weight_decay=self.weight_decay,
            )
        else:
            self.optimizer = torch.optim.AdamW(
                self.network.parameters(), lr=self.base_lr, weight_decay=self.weight_decay
            )
        self.total_steps = 1500
        self.optimizer_steps_executed = 0
        self.ssl_steps_executed = 0
        self.last_eff_cons_weight = 0.0
        self.last_eff_ema = 0.0
        self.policy_config = PolicyRuntimeConfig(policy_version=0)
        self.case_hardness_scores: dict[str, float] = {}
        self.teacher_network: nn.Module | None = None
        self.ad_mt_manager: ADMTManager | None = None
        self.peer_network: nn.Module | None = None
        self.peer_ds_aux_head: nn.Conv3d | None = None
        self.peer_optimizer: torch.optim.Optimizer | None = None
        self.dhc_manager: DHCWeightingManager | None = None
        self.use_crest_v45 = bool(use_crest_v45)
        self.crest_trace_path: Path | None = Path(crest_trace_path) if crest_trace_path is not None else None
        self.crest_v45_hook: DualStudentCRESTv45Hook | None = None
        self.ref_anchor_network: nn.Module | None = None
        self._ref_anchor_ckpt_path: str | None = None
        self._labeled_loader: DataLoader | None = None
        self._labeled_iter: Any = None
        self._labeled_loader_sig: Any = None
        self._unlabeled_loader: DataLoader | None = None
        self._unlabeled_iter: Any = None
        if self.ssl_engine in ("cps", "dhc"):
            self._ensure_peer_network()
            if self.use_crest_v45:
                self._ensure_crest_v45_hook()
        self.base_checkpoint_path: str | None = (
            str(base_checkpoint_path) if base_checkpoint_path is not None else None
        )
        if base_checkpoint_path is not None:
            self.warm_start_continual_from_checkpoint(
                base_checkpoint_path,
                old_num_classes=self.continual_old_num_classes,
                attach_adapter=bool(self.continual_mode),
                enable_continual=bool(self.continual_mode),
                set_ref_anchor=bool(self.continual_mode),
            )

    def _rebuild_optimizer(self) -> None:
        if self.deep_supervision and self.ds_aux_head is not None:
            self.optimizer = torch.optim.AdamW(
                [
                    {"params": list(self.network.parameters())},
                    {"params": list(self.ds_aux_head.parameters())},
                ],
                lr=self.base_lr,
                weight_decay=self.weight_decay,
            )
        else:
            self.optimizer = torch.optim.AdamW(
                self.network.parameters(), lr=self.base_lr, weight_decay=self.weight_decay
            )
        if self.crest_v45_hook is not None:
            self.crest_v45_hook.reattach_optimizer("A", self.optimizer)
        self._sync_optimizer_lr()

    def configure_total_steps(self, max_steps: int) -> int:
        self.total_steps = max(1, int(max_steps))
        if self.crest_v45_hook is not None:
            self.crest_v45_hook.total_steps = self.total_steps
        return self.total_steps

    def _current_lr(self) -> float:
        step = int(self.optimizer_steps_executed)
        total = max(1, int(self.total_steps))
        if self.lr_warmup_steps > 0 and step < self.lr_warmup_steps:
            warm_frac = max(0.05, float(step + 1) / float(self.lr_warmup_steps))
            lr = self.base_lr * warm_frac * float(self.policy_config.lr_scale)
            return float(lr)
        if self.lr_scheduler == "cosine":
            eff_total = max(1, total - self.lr_warmup_steps)
            eff_step = max(0, step - self.lr_warmup_steps)
            progress = min(1.0, float(eff_step) / float(eff_total))
            decay = max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))
            lr = self.base_lr * decay * float(self.policy_config.lr_scale)
            return float(lr)
        progress = min(0.99, float(step) / float(total))
        poly = (1.0 - progress) ** 0.9
        lr = self.base_lr * max(0.01, poly) * float(self.policy_config.lr_scale)
        return float(lr)

    def _sync_optimizer_lr(self) -> None:
        lr = self._current_lr()
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        if self.peer_optimizer is not None:
            for pg in self.peer_optimizer.param_groups:
                pg["lr"] = lr

    def _amp_context(self):
        if self.device.type == "cuda" and hasattr(torch, "autocast"):
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _ensure_peer_network(self) -> None:
        if self.ssl_engine not in ("cps", "dhc"):
            return
        if self.peer_network is None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(self.seed) + 10007)
                peer_net = build_3d_backbone(
                    backbone=self.backbone,
                    num_classes=self.num_classes,
                    patch_size=self.patch_size,  # type: ignore[arg-type]
                    use_checkpoint=self.use_checkpoint,
                    in_channels=self.in_channels,
                    pretrained=self.pretrained,
                    deep_supervision=self.deep_supervision,
                ).to(self.device)
            self.peer_network = peer_net
            if self.deep_supervision and not hasattr(self.peer_network, "forward_with_aux"):
                self.peer_ds_aux_head = nn.Conv3d(
                    self.num_classes, self.num_classes, kernel_size=1
                ).to(self.device)
                self.peer_optimizer = torch.optim.AdamW(
                    [
                        {"params": list(self.peer_network.parameters())},
                        {"params": list(self.peer_ds_aux_head.parameters())},
                    ],
                    lr=self.base_lr,
                    weight_decay=self.weight_decay,
                )
            else:
                self.peer_ds_aux_head = None
                self.peer_optimizer = torch.optim.AdamW(
                    self.peer_network.parameters(),
                    lr=self.base_lr,
                    weight_decay=self.weight_decay,
                )
        if self.ssl_engine == "dhc" and self.dhc_manager is None:
            self.dhc_manager = DHCWeightingManager(
                num_classes=self.num_classes,
                beta=self.dhc_beta,
                tau=self.dhc_tau,
                alpha=self.dhc_alpha,
            )

    def _ensure_crest_v45_hook(self) -> None:
        if not self.use_crest_v45 or self.ssl_engine not in ("cps", "dhc"):
            return
        self._ensure_peer_network()
        assert self.peer_network is not None and self.peer_optimizer is not None
        if self.crest_v45_hook is None:
            self.crest_v45_hook = DualStudentCRESTv45Hook(
                trace_path=self.crest_trace_path,
                total_steps=self.total_steps,
            )
        if not self.crest_v45_hook._initialized:
            patients = (
                [str(cid) for cid in getattr(self.labeled_dataset, "case_ids", [])]
                if self.labeled_dataset is not None
                else None
            )
            self.crest_v45_hook.initialize(
                self.network,
                self.optimizer,
                self.peer_network,
                self.peer_optimizer,
                num_classes=self.num_classes,
                patients=patients or None,
                total_steps=self.total_steps,
            )
        else:
            self.crest_v45_hook.total_steps = self.total_steps
            self.crest_v45_hook.reattach_optimizer("A", self.optimizer)
            self.crest_v45_hook.reattach_optimizer("B", self.peer_optimizer)

    def _ensure_teacher_network(self) -> None:
        if self.ssl_engine == "none":
            return
        if self.ssl_engine in ("cps", "dhc"):
            self._ensure_peer_network()
            return
        if self.ssl_engine == "ad_mt":
            if self.ad_mt_manager is None:
                self.ad_mt_manager = ADMTManager(
                    self.network,
                    ema_decay=float(self.policy_config.ema_decay),
                    min_switch_interval=self.ad_mt_min_switch,
                    max_switch_interval=self.ad_mt_max_switch,
                    seed=self._ad_mt_seed,
                ).to(self.device)
            self.teacher_network = self.ad_mt_manager.active_teacher_module
            return
        if self.teacher_network is None:
            teacher = copy.deepcopy(self.network).to(self.device)
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad_(False)
            self.teacher_network = teacher

    def set_ref_anchor_checkpoint(self, ckpt_path: str | Path | None) -> None:
        if ckpt_path is None:
            self._ref_anchor_ckpt_path = None
            self.ref_anchor_network = None
            return
        p_str = str(ckpt_path)
        if not Path(p_str).is_file():
            self._ref_anchor_ckpt_path = None
            self.ref_anchor_network = None
            return
        if p_str == self._ref_anchor_ckpt_path and self.ref_anchor_network is not None:
            return
        self._ref_anchor_ckpt_path = p_str
        ckpt = torch.load(p_str, map_location="cpu", weights_only=False)
        weights = (
            ckpt.get("ema_network_weights")
            if self.policy_config.ssl_enabled and isinstance(ckpt, dict) and "ema_network_weights" in ckpt
            else (
                ckpt.get("network_state_dict", ckpt.get("network_weights", ckpt))
                if isinstance(ckpt, dict)
                else ckpt
            )
        )
        old_k = self.policy_config.continual_old_num_classes or self.continual_old_num_classes
        inferred_k = (
            extract_num_classes_from_state_dict(weights, self.network)
            if isinstance(weights, dict)
            else None
        )
        if old_k is None and inferred_k is not None and int(inferred_k) < int(self.num_classes):
            old_k = int(inferred_k)
        net_sd = self.network.state_dict()
        has_mismatch = isinstance(weights, dict) and (
            set(weights.keys()) != set(net_sd.keys())
            or any(
                k in net_sd and hasattr(v, "shape") and tuple(net_sd[k].shape) != tuple(v.shape)
                for k, v in weights.items()
            )
        )
        if isinstance(weights, dict) and (
            self.continual_mode
            or self.policy_config.continual_mode
            or (old_k is not None and int(old_k) < int(self.num_classes))
            or has_mismatch
        ):
            ref_net = build_ref_anchor_from_state_dict(
                self.network, weights, old_num_classes=old_k
            )
        else:
            ref_net = copy.deepcopy(self.network)
            ref_net.load_state_dict(weights)
        ref_net = ref_net.to(self.device)
        ref_net.eval()
        for p in ref_net.parameters():
            p.requires_grad_(False)
        self.ref_anchor_network = ref_net

    def warm_start_continual_from_checkpoint(
        self,
        ckpt_path: str | Path,
        old_num_classes: int | None = None,
        *,
        attach_adapter: bool = True,
        enable_continual: bool = True,
        set_ref_anchor: bool = True,
    ) -> None:
        """Warm-start student via MiB head expansion from a `K_old` checkpoint."""
        p = Path(ckpt_path)
        if not p.is_file():
            raise FileNotFoundError(f"Base continual checkpoint not found: {p}")
        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
        weights = (
            ckpt.get("ema_network_weights")
            if self.policy_config.ssl_enabled and isinstance(ckpt, dict) and "ema_network_weights" in ckpt
            else (
                ckpt.get("network_state_dict", ckpt.get("network_weights", ckpt))
                if isinstance(ckpt, dict)
                else ckpt
            )
        )
        if not isinstance(weights, dict):
            raise ValueError(f"Checkpoint {p} does not contain a state_dict")
        inferred_k = extract_num_classes_from_state_dict(weights, self.network)
        old_k = (
            int(old_num_classes)
            if old_num_classes is not None
            else int(inferred_k if inferred_k is not None else self.num_classes)
        )
        k_old_net = build_ref_anchor_from_state_dict(
            self.network, weights, old_num_classes=old_k
        )
        if old_k < int(self.num_classes):
            expanded = expand_segmentation_head_mib(
                k_old_net, old_k, int(self.num_classes), inplace=False
            )
        else:
            expanded = k_old_net
        if attach_adapter:
            attach_continual_bottleneck_adapter(expanded, backbone=self.backbone)
        self.network = expanded.to(self.device)
        self.base_checkpoint_path = str(p)
        if enable_continual:
            self.continual_mode = True
            self.continual_old_num_classes = int(old_k)
            self.policy_config.continual_mode = True
            self.policy_config.continual_old_num_classes = int(old_k)
        self._rebuild_optimizer()
        if set_ref_anchor:
            self._ref_anchor_ckpt_path = None
            self.set_ref_anchor_checkpoint(p)

    def apply_policy(
        self,
        policy_cfg: PolicyRuntimeConfig,
        case_hardness: dict[str, float] | None = None,
    ) -> None:
        if self.ssl_engine == "none" and policy_cfg.ssl_enabled:
            policy_cfg = copy.copy(policy_cfg)
            policy_cfg.ssl_enabled = False
            policy_cfg.unlabeled_consistency_weight = 0.0
            policy_cfg.bcp_prob = 0.0
        if self.continual_mode and not policy_cfg.continual_mode:
            policy_cfg = copy.copy(policy_cfg)
            policy_cfg.continual_mode = True
            if policy_cfg.continual_old_num_classes is None:
                policy_cfg.continual_old_num_classes = self.continual_old_num_classes
        elif policy_cfg.continual_mode:
            self.continual_mode = True
            if policy_cfg.continual_old_num_classes is not None:
                self.continual_old_num_classes = int(policy_cfg.continual_old_num_classes)
            if not has_continual_bottleneck_adapter(self.network):
                attach_continual_bottleneck_adapter(self.network, backbone=self.backbone)
                self.network = self.network.to(self.device)
                self._rebuild_optimizer()
        self.policy_config = policy_cfg
        if case_hardness is not None:
            self.case_hardness_scores = dict(case_hardness)
        apply_trainable_scope_to_backbone(
            self.network, self.backbone, policy_cfg.trainable_scope
        )
        if self.ds_aux_head is not None:
            for p in self.ds_aux_head.parameters():
                p.requires_grad_(True)
        if isinstance(self.network, PromptConditioned3DSegNet):
            self.network.default_bbox_jitter = int(policy_cfg.prompt_bbox_jitter)
            self.network.default_trust_weight = float(policy_cfg.prompt_trust_weight)
        if self.peer_network is not None:
            apply_trainable_scope_to_backbone(
                self.peer_network, self.backbone, policy_cfg.trainable_scope
            )
            if self.peer_ds_aux_head is not None:
                for p in self.peer_ds_aux_head.parameters():
                    p.requires_grad_(True)
            if isinstance(self.peer_network, PromptConditioned3DSegNet):
                self.peer_network.default_bbox_jitter = int(policy_cfg.prompt_bbox_jitter)
                self.peer_network.default_trust_weight = float(policy_cfg.prompt_trust_weight)
        if policy_cfg.ssl_enabled and self.ssl_engine != "none":
            self._ensure_teacher_network()
            if self.ad_mt_manager is not None:
                self.ad_mt_manager.ema_decay = float(policy_cfg.ema_decay)
            if isinstance(self.teacher_network, PromptConditioned3DSegNet):
                self.teacher_network.default_bbox_jitter = 0
                self.teacher_network.default_trust_weight = float(policy_cfg.prompt_trust_weight)
        self._sync_optimizer_lr()

    @staticmethod
    def _to_channel_first_tensor(img_np: np.ndarray, expected_channels: int) -> torch.Tensor:
        arr = np.ascontiguousarray(img_np, dtype=np.float32)
        if arr.ndim == 3:
            img_t = torch.from_numpy(arr).unsqueeze(0)
        elif arr.ndim == 4:
            img_t = torch.from_numpy(arr)
        else:
            raise ValueError(f"Expected 3D (D,H,W) or 4D (C,D,H,W) image array, got shape {arr.shape}")
        if int(img_t.shape[0]) != int(expected_channels):
            raise ValueError(
                f"Channel count mismatch: model expects in_channels={expected_channels}, "
                f"but received array of shape {arr.shape}"
            )
        return img_t

    @staticmethod
    def _close_loader_handle(loader: DataLoader | None, loader_iter: Any) -> None:
        if loader_iter is not None and hasattr(loader_iter, "_shutdown_workers"):
            try:
                loader_iter._shutdown_workers()
            except Exception:
                pass
        del loader_iter, loader

    def _ensure_labeled_dataloader(self) -> DataLoader:
        keys = self.labeled_dataset.case_ids
        probs = compute_case_sampling_probs(keys, self.case_hardness_scores, self.policy_config)
        sig = (
            int(self.policy_config.policy_version),
            str(self.policy_config.augmentation_profile),
            str(getattr(self.policy_config, "case_sampling_mode", "uniform")),
            tuple(round(float(x), 6) for x in probs) if probs is not None else (),
            tuple(sorted((str(k), round(float(v), 5)) for k, v in self.policy_config.class_sampling_weights.items())),
            len(self.case_hardness_scores),
        )
        if self._labeled_loader is not None and self._labeled_loader_sig == sig:
            return self._labeled_loader

        self._close_loader_handle(self._labeled_loader, self._labeled_iter)
        self._labeled_loader = None
        self._labeled_iter = None

        worker_ds = _WorkerPatchDataset3D(
            self.labeled_dataset,
            in_channels=self.in_channels,
            patch_size=self.patch_size,
            backbone=self.backbone,
            flip_axes=self._resolved_flip_axes,
            aug_profile=self.policy_config.augmentation_profile,
            is_labeled=True,
            class_id_to_name=self.class_id_to_name,
            policy_config=self.policy_config,
            batch_size=self.batch_size,
        )
        epoch_samples = max(4096, self.batch_size * 512)
        gen = torch.Generator()
        gen.manual_seed(int(self.seed) + int(self.optimizer_steps_executed) + 17)
        if probs is not None:
            weights = torch.as_tensor(np.asarray(probs, dtype=np.float64).clip(min=1e-8), dtype=torch.double)
            sampler: Any = WeightedRandomSampler(
                weights=weights,
                num_samples=epoch_samples,
                replacement=True,
                generator=gen,
            )
        else:
            sampler = RandomSampler(
                worker_ds,
                replacement=True,
                num_samples=epoch_samples,
                generator=gen,
            )
        nw = int(self.num_workers)
        loader_kwargs: dict[str, Any] = {
            "batch_size": self.batch_size,
            "sampler": sampler,
            "num_workers": nw,
            "pin_memory": bool(self.pin_memory and self.device.type == "cuda"),
            "worker_init_fn": _worker_init_fn_3d if nw > 0 else None,
            "persistent_workers": bool(self.persistent_workers and nw > 0),
        }
        if nw > 0:
            loader_kwargs["prefetch_factor"] = int(self.prefetch_factor)
        self._labeled_loader = DataLoader(worker_ds, **loader_kwargs)
        self._labeled_iter = iter(self._labeled_loader)
        self._labeled_loader_sig = sig
        return self._labeled_loader

    def _ensure_unlabeled_dataloader(self) -> DataLoader | None:
        if self.unlabeled_dataset is None or len(self.unlabeled_dataset) == 0:
            return None
        if self._unlabeled_loader is not None:
            return self._unlabeled_loader
        worker_ds = _WorkerPatchDataset3D(
            self.unlabeled_dataset,
            in_channels=self.in_channels,
            patch_size=self.patch_size,
            backbone=self.backbone,
            flip_axes=self._resolved_flip_axes,
            aug_profile="default",
            is_labeled=False,
            class_id_to_name=self.class_id_to_name,
            policy_config=self.policy_config,
            batch_size=self.batch_size,
        )
        epoch_samples = max(4096, self.batch_size * 512)
        gen = torch.Generator()
        gen.manual_seed(int(self.seed) + 31337)
        sampler = RandomSampler(
            worker_ds,
            replacement=True,
            num_samples=epoch_samples,
            generator=gen,
        )
        nw = int(self.num_workers)
        loader_kwargs: dict[str, Any] = {
            "batch_size": self.batch_size,
            "sampler": sampler,
            "num_workers": nw,
            "pin_memory": bool(self.pin_memory and self.device.type == "cuda"),
            "worker_init_fn": _worker_init_fn_3d if nw > 0 else None,
            "persistent_workers": bool(self.persistent_workers and nw > 0),
        }
        if nw > 0:
            loader_kwargs["prefetch_factor"] = int(self.prefetch_factor)
        self._unlabeled_loader = DataLoader(worker_ds, **loader_kwargs)
        self._unlabeled_iter = iter(self._unlabeled_loader)
        return self._unlabeled_loader

    def _sample_labeled_batch(self) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        if self.num_workers > 0:
            loader = self._ensure_labeled_dataloader()
            if self._labeled_iter is None:
                self._labeled_iter = iter(loader)
            try:
                x_b, y_b, chosen_keys = next(self._labeled_iter)
            except StopIteration:
                self._labeled_iter = iter(loader)
                x_b, y_b, chosen_keys = next(self._labeled_iter)
            non_blk = bool(self.pin_memory and self.device.type == "cuda")
            return (
                x_b.to(self.device, non_blocking=non_blk),
                y_b.to(self.device, non_blocking=non_blk),
                [str(k) for k in chosen_keys],
            )

        keys = self.labeled_dataset.case_ids
        probs = compute_case_sampling_probs(keys, self.case_hardness_scores, self.policy_config)
        chosen_idx = (
            self.rng.choice(len(keys), size=self.batch_size, replace=True)
            if probs is None
            else self.rng.choice(len(keys), size=self.batch_size, replace=True, p=probs)
        )
        imgs: list[torch.Tensor] = []
        lbls: list[torch.Tensor] = []
        chosen_keys: list[str] = []

        for b_idx, idx in enumerate(chosen_idx):
            cid = keys[int(idx)]
            chosen_keys.append(cid)
            force_fg = bool(b_idx == 0 or self.rng.rand() < 0.75)
            target_cls: int | None = None
            if force_fg:
                eligible = self.labeled_dataset.eligible_foreground_classes(cid)
                cls_probs = compute_class_sampling_probs(
                    eligible, self.class_id_to_name, self.policy_config
                )
                if eligible:
                    target_cls = int(
                        self.rng.choice(eligible)
                        if cls_probs is None
                        else self.rng.choice(eligible, p=cls_probs)
                    )
            img_np, lbl_np = self.labeled_dataset.sample_patch(
                cid,
                patch_size=self.patch_size,
                rng=self.rng,
                force_fg=force_fg,
                target_class=target_cls,
            )
            assert lbl_np is not None
            img_t = self._to_channel_first_tensor(img_np, self.in_channels)
            lbl_t = torch.from_numpy(np.ascontiguousarray(lbl_np)).long()
            img_t, lbl_t = _apply_3d_augmentation(
                img_t,
                lbl_t,
                self.policy_config.augmentation_profile,
                self.rng,
                backbone=self.backbone,
                flip_axes=self._resolved_flip_axes,
            )
            assert lbl_t is not None
            imgs.append(img_t)
            lbls.append(lbl_t)

        x_b = torch.stack(imgs, dim=0).to(self.device, non_blocking=True)
        y_b = torch.stack(lbls, dim=0).to(self.device, non_blocking=True)
        return x_b, y_b, chosen_keys

    def _sample_unlabeled_batch(self) -> tuple[torch.Tensor, list[str]] | None:
        if self.unlabeled_dataset is None or len(self.unlabeled_dataset) == 0:
            return None
        if self.num_workers > 0:
            loader = self._ensure_unlabeled_dataloader()
            assert loader is not None
            if self._unlabeled_iter is None:
                self._unlabeled_iter = iter(loader)
            try:
                x_u, chosen_keys = next(self._unlabeled_iter)
            except StopIteration:
                self._unlabeled_iter = iter(loader)
                x_u, chosen_keys = next(self._unlabeled_iter)
            non_blk = bool(self.pin_memory and self.device.type == "cuda")
            return x_u.to(self.device, non_blocking=non_blk), [str(k) for k in chosen_keys]

        keys = self.unlabeled_dataset.case_ids
        chosen_idx = self.rng.choice(len(keys), size=self.batch_size, replace=True)
        imgs: list[torch.Tensor] = []
        chosen_keys: list[str] = []
        for idx in chosen_idx:
            cid = keys[int(idx)]
            chosen_keys.append(cid)
            img_np, lbl_np = self.unlabeled_dataset.sample_patch(
                cid,
                patch_size=self.patch_size,
                rng=self.rng,
                force_fg=False,
                target_class=None,
            )
            if lbl_np is not None:
                raise RuntimeError("Unlabeled dataset returned non-None label!")
            img_t = self._to_channel_first_tensor(img_np, self.in_channels)
            img_t, _ = _apply_3d_augmentation(
                img_t,
                None,
                "default",
                self.rng,
                backbone=self.backbone,
                flip_axes=self._resolved_flip_axes,
            )
            imgs.append(img_t)
        x_u = torch.stack(imgs, dim=0).to(self.device, non_blocking=True)
        return x_u, chosen_keys

    def _compute_supervised_loss(
        self,
        logits: torch.Tensor,
        target_idx: torch.Tensor,
        *,
        extra_class_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits_f32 = logits.float()
        if extra_class_weights is not None:
            inv_w = extra_class_weights.to(device=logits_f32.device, dtype=torch.float32)
        else:
            counts = torch.bincount(target_idx.reshape(-1), minlength=self.num_classes).float()
            inv_w = (
                float(target_idx.numel()) / (float(self.num_classes) * counts + 2000.0)
            ).sqrt().clamp(0.05, 8.0)

        continual_active = bool(self.policy_config.continual_mode or self.continual_mode)
        unbiased_ce = bool(self.policy_config.continual_unbiased_ce) if continual_active else False
        old_k = self.policy_config.continual_old_num_classes or self.continual_old_num_classes
        use_mib_ce = bool(
            continual_active
            and unbiased_ce
            and old_k is not None
            and 1 <= int(old_k) < int(self.num_classes)
        )
        if use_mib_ce:
            assert old_k is not None
            base_ce = compute_mib_unbiased_ce_loss(
                logits_f32,
                target_idx,
                old_num_classes=int(old_k),
                class_weights=inv_w,
            )
            if self.policy_config.policy_version > 0:
                cw_full = torch.ones((self.num_classes,), device=logits_f32.device, dtype=torch.float32)
                for cid in range(1, self.num_classes):
                    cname = self.class_id_to_name.get(cid, "")
                    cw_full[cid] = float(self.policy_config.class_loss_weights.get(cname, 1.0))
                if any(abs(float(w) - 1.0) > 1e-6 for w in cw_full):
                    ce_weighted = compute_mib_unbiased_ce_loss(
                        logits_f32,
                        target_idx,
                        old_num_classes=int(old_k),
                        class_weights=cw_full,
                    )
                    ce_unweighted = compute_mib_unbiased_ce_loss(
                        logits_f32,
                        target_idx,
                        old_num_classes=int(old_k),
                    )
                    ce_loss = base_ce + 0.25 * (ce_weighted - ce_unweighted)
                else:
                    ce_loss = base_ce
            else:
                ce_loss = base_ce
        else:
            base_ce = F.cross_entropy(logits_f32, target_idx, weight=inv_w)
            if self.policy_config.policy_version > 0:
                cw_full = torch.ones((self.num_classes,), device=logits_f32.device, dtype=torch.float32)
                for cid in range(1, self.num_classes):
                    cname = self.class_id_to_name.get(cid, "")
                    cw_full[cid] = float(self.policy_config.class_loss_weights.get(cname, 1.0))
                if any(abs(float(w) - 1.0) > 1e-6 for w in cw_full):
                    ce_weighted = F.cross_entropy(logits_f32, target_idx, weight=cw_full)
                    ce_unweighted = F.cross_entropy(logits_f32, target_idx)
                    ce_loss = base_ce + 0.25 * (ce_weighted - ce_unweighted)
                else:
                    ce_loss = base_ce
            else:
                ce_loss = base_ce

        probs = torch.softmax(logits_f32, dim=1)
        tgt_oh = F.one_hot(target_idx.clamp(0, self.num_classes - 1), num_classes=self.num_classes)
        tgt_oh = tgt_oh.permute(0, 4, 1, 2, 3).float()
        reduce_dims = (0, 2, 3, 4)

        if self.num_classes > 1:
            p_fg = probs[:, 1:]
            g_fg = tgt_oh[:, 1:]
            inter = (p_fg * g_fg).sum(dim=reduce_dims)
            denom = (p_fg + g_fg).sum(dim=reduce_dims)
            present = g_fg.sum(dim=reduce_dims) > 0
            cw_fg = torch.ones((self.num_classes - 1,), device=logits_f32.device, dtype=torch.float32)
            if self.policy_config.policy_version > 0:
                for cid in range(1, self.num_classes):
                    cname = self.class_id_to_name.get(cid, "")
                    cw_fg[cid - 1] = float(self.policy_config.class_loss_weights.get(cname, 1.0))
            if bool(present.any()):
                dice_c = (2.0 * inter[present] + 1.0) / (denom[present] + 1.0)
                w_p = (1.0 + 0.5 * (cw_fg[present] - 1.0)).clamp(0.5, 2.0)
                if extra_class_weights is not None:
                    ew_fg = extra_class_weights[1:].to(device=logits_f32.device, dtype=torch.float32)
                    w_p = (w_p * ew_fg[present]).clamp(0.1, 8.0)
                dice_loss = ((1.0 - dice_c) * w_p).sum() / w_p.sum().clamp_min(1e-6)
            else:
                dice_loss = logits_f32.sum() * 0.0
        else:
            dice_loss = logits_f32.sum() * 0.0

        total = 0.5 * ce_loss + 0.5 * dice_loss
        if self.policy_config.policy_version == 0:
            return total

        if self.policy_config.boundary_emphasis_weight > 0.0:
            b_loss = compute_foreground_protected_boundary_loss(logits_f32, target_idx, probs=probs)
            total = total + float(self.policy_config.boundary_emphasis_weight) * 0.2 * b_loss
        return total

    def _class_weight_vector(self, device: torch.device) -> torch.Tensor:
        cw = torch.ones((self.num_classes,), device=device, dtype=torch.float32)
        if self.num_classes > 5:
            cw[0] = 0.1
        for cid in range(1, self.num_classes):
            cname = self.class_id_to_name.get(cid, "")
            raw_w = float(self.policy_config.class_loss_weights.get(cname, 1.0))
            cw[cid] = max(0.6, min(1.75, 1.0 + 0.5 * (raw_w - 1.0)))
        return cw

    def _compute_eff_cons_weight(self) -> float:
        if self.num_classes > 5:
            next_ssl_step = self.ssl_steps_executed + 1
            if self.total_steps <= 2000:
                ramp_denom = 300.0
                max_cons = 0.5
            else:
                ramp_denom = min(3000.0, max(300.0, 0.10 * float(self.total_steps)))
                max_cons = 1.0
            ssl_ramp = min(1.0, float(next_ssl_step) / ramp_denom)
            eff_cons_weight = (
                min(float(self.policy_config.unlabeled_consistency_weight), max_cons)
                * ssl_ramp
            )
        else:
            eff_cons_weight = float(self.policy_config.unlabeled_consistency_weight)
        self.last_eff_cons_weight = float(eff_cons_weight)
        return float(eff_cons_weight)

    def _forward_supervised_loss_for_net(
        self,
        net: nn.Module,
        ds_aux: nn.Conv3d | None,
        x_l: torch.Tensor,
        y_l: torch.Tensor,
        *,
        aux_coarse_w: float,
        ds_aux_w: float,
        extra_class_weights: torch.Tensor | None = None,
        on_main_logits: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        x_t_l = t_l = None
        if isinstance(net, PromptConditioned3DSegNet):
            out_l, coarse_l = net(
                x_l,
                gt_mask=y_l,
                prompt_bbox_jitter=self.policy_config.prompt_bbox_jitter,
                prompt_trust_weight=self.policy_config.prompt_trust_weight,
                return_coarse=True,
            )
            eff_w = on_main_logits(out_l) if callable(on_main_logits) else extra_class_weights
            loss_sup = self._compute_supervised_loss(
                out_l, y_l, extra_class_weights=eff_w
            ) + aux_coarse_w * self._compute_supervised_loss(
                coarse_l, y_l, extra_class_weights=eff_w
            )
        elif isinstance(net, ConditionalDiffSeg3D):
            t_l = net.sample_training_timesteps(
                x_l.shape[0], self.policy_config.diffusion_timestep_mode, self.device
            )
            x0_l = net.target_to_x0(y_l)
            x_t_l = net.q_sample(x0_l, t_l)
            out_l = net(x_l, x_t=x_t_l, t=t_l)
            eff_w = on_main_logits(out_l) if callable(on_main_logits) else extra_class_weights
            loss_sup = self._compute_supervised_loss(
                out_l, y_l, extra_class_weights=eff_w
            )
        else:
            raw_out_l = net(x_l)
            if isinstance(raw_out_l, (tuple, list)):
                out_l = raw_out_l[0]
                aux_l = raw_out_l[1] if len(raw_out_l) > 1 else None
            else:
                out_l = raw_out_l
                aux_l = None
            eff_w = on_main_logits(out_l) if callable(on_main_logits) else extra_class_weights
            loss_sup = self._compute_supervised_loss(
                out_l, y_l, extra_class_weights=eff_w
            )
            if self.deep_supervision and aux_l is not None:
                if aux_l.shape[-3:] != y_l.shape[-3:]:
                    aux_tgt = (
                        F.interpolate(
                            y_l.unsqueeze(1).float(),
                            size=aux_l.shape[-3:],
                            mode="nearest",
                        )
                        .squeeze(1)
                        .long()
                    )
                else:
                    aux_tgt = y_l
                loss_sup = loss_sup + ds_aux_w * self._compute_supervised_loss(
                    aux_l, aux_tgt, extra_class_weights=eff_w
                )

        eff_w = extra_class_weights if not callable(on_main_logits) else on_main_logits(out_l, update=False)
        if self.deep_supervision and ds_aux is not None and min(out_l.shape[-3:]) >= 2:
            ds_feat = F.avg_pool3d(out_l.float(), kernel_size=2, stride=2)
            ds_logits = ds_aux(ds_feat)
            ds_target = (
                F.interpolate(
                    y_l.unsqueeze(1).float(),
                    size=ds_logits.shape[-3:],
                    mode="nearest",
                )
                .squeeze(1)
                .long()
            )
            loss_sup = loss_sup + ds_aux_w * self._compute_supervised_loss(
                ds_logits, ds_target, extra_class_weights=eff_w
            )
        return out_l, loss_sup, x_t_l, t_l

    def run_segment(self, num_steps: int) -> dict[str, Any]:
        self.network.train()
        if self.peer_network is not None:
            self.peer_network.train()
        if self.policy_config.ssl_enabled:
            self._ensure_teacher_network()
        elif self.ssl_engine in ("cps", "dhc"):
            self._ensure_peer_network()
        if self.use_crest_v45 and self.ssl_engine in ("cps", "dhc"):
            self._ensure_crest_v45_hook()
        crest = (
            self.crest_v45_hook
            if (self.use_crest_v45 and self.ssl_engine in ("cps", "dhc") and self.crest_v45_hook is not None)
            else None
        )
        continual_active = bool(self.policy_config.continual_mode or self.continual_mode)
        if (self.policy_config.retain_kl_weight > 0.0 or continual_active) and self._ref_anchor_ckpt_path:
            self.set_ref_anchor_checkpoint(self._ref_anchor_ckpt_path)

        losses: list[float] = []
        case_exposure_counts: dict[str, int] = {}
        unlabeled_case_counts: dict[str, int] = {}
        step_tels: list[dict[str, Any]] = []
        seen_policy_versions = {int(self.policy_config.policy_version)}

        has_ssl_peer = (
            self.teacher_network is not None
            or self.ad_mt_manager is not None
            or (self.ssl_engine in ("cps", "dhc") and self.peer_network is not None)
        )
        use_ssl_flag = (
            self.policy_config.ssl_enabled
            and self.unlabeled_dataset is not None
            and len(self.unlabeled_dataset) > 0
            and self.policy_config.unlabeled_consistency_weight > 0.0
            and has_ssl_peer
        )
        aux_coarse_w = 0.75 if self.total_steps > 2000 else 0.5
        stage_val = getattr(self.policy_config, "stage", "adaptive_training")
        ds_aux_w = 0.25 if stage_val == "targeted_refinement" else 0.5

        for _ in range(int(num_steps)):
            self._sync_optimizer_lr()
            x_l, y_l, l_keys = self._sample_labeled_batch()
            for k in l_keys:
                case_exposure_counts[k] = case_exposure_counts.get(k, 0) + 1

            step_tel: dict[str, Any] = {}
            x_ssl = target_ssl = weight_ssl = None
            x_u_strong = ta_logits = tb_logits = None
            x_u_co: torch.Tensor | None = None
            amp_ctx = self._amp_context()

            if use_ssl_flag:
                u_sample = self._sample_unlabeled_batch()
                if u_sample is not None:
                    x_u, u_keys = u_sample
                    for uk in u_keys:
                        unlabeled_case_counts[uk] = unlabeled_case_counts.get(uk, 0) + 1
                    if self.ssl_engine in ("cps", "dhc"):
                        x_u_co = x_u
                    elif self.ssl_engine == "ad_mt":
                        if self.ad_mt_manager is None:
                            self._ensure_teacher_network()
                        assert self.ad_mt_manager is not None
                        self.ad_mt_manager.teacher_a.eval()
                        self.ad_mt_manager.teacher_b.eval()
                        with torch.no_grad(), amp_ctx:
                            ta_logits = _first_scale(self.ad_mt_manager.teacher_a(x_u))
                            tb_logits = _first_scale(self.ad_mt_manager.teacher_b(x_u))
                        x_u_strong = apply_3d_strong_perturbation(x_u, rng=self.rng)
                    else:
                        assert self.teacher_network is not None
                        self.teacher_network.eval()
                        with torch.no_grad(), amp_ctx:
                            if isinstance(self.teacher_network, ConditionalDiffSeg3D):
                                t_logits, ddim_var, _ = self.teacher_network.ddim_sample_two_views(
                                    x_u,
                                    steps=(
                                        self.teacher_network.teacher_ddim_steps
                                        if self.total_steps > 2000
                                        else self.teacher_network.ddim_steps
                                    ),
                                )
                                pseudo_y_u, reliability_u, step_tel = compute_teacher_pseudo_labels(
                                    teacher_logits=t_logits,
                                    class_thresholds=self.policy_config.pseudo_label_class_thresholds,
                                    class_id_to_name=self.class_id_to_name,
                                    uncertainty_weight=self.policy_config.uncertainty_weight,
                                )
                                beta_u = float(self.policy_config.uncertainty_weight)
                                reliability_u = reliability_u * (
                                    (1.0 - ddim_var).clamp_min(0.0) ** beta_u
                                )
                                step_tel["mean_ddim_variance"] = float(ddim_var.mean().item())
                            else:
                                t_logits = _first_scale(self.teacher_network(x_u))
                                pseudo_y_u, reliability_u, step_tel = compute_teacher_pseudo_labels(
                                    teacher_logits=t_logits,
                                    class_thresholds=self.policy_config.pseudo_label_class_thresholds,
                                    class_id_to_name=self.class_id_to_name,
                                    uncertainty_weight=self.policy_config.uncertainty_weight,
                                )
                            step_tel["ssl_engine"] = "bcp"
                        x_ssl, target_ssl, weight_ssl = build_bcp_or_strong_ssl_batch(
                            x_l=x_l,
                            y_l=y_l,
                            x_u=x_u,
                            pseudo_y_u=pseudo_y_u,
                            reliability_u=reliability_u,
                            bcp_prob=self.policy_config.bcp_prob,
                            rng=self.rng,
                        )

            self.optimizer.zero_grad(set_to_none=True)
            if self.peer_optimizer is not None:
                self.peer_optimizer.zero_grad(set_to_none=True)
            sup_val = 0.0
            ssl_val = 0.0
            kl_val = 0.0
            diff_w_cache: torch.Tensor | None = None
            dist_w_cache: torch.Tensor | None = None
            old_k = self.policy_config.continual_old_num_classes or self.continual_old_num_classes

            def _compute_ref_anchor_logits(
                x_t_val: torch.Tensor | None = None,
                t_val: torch.Tensor | None = None,
            ) -> torch.Tensor | None:
                if self.ref_anchor_network is None:
                    return None
                with torch.no_grad():
                    if isinstance(self.ref_anchor_network, PromptConditioned3DSegNet):
                        ref_gt = (
                            torch.where(y_l < int(old_k), y_l, torch.zeros_like(y_l))
                            if (old_k is not None and int(old_k) < int(self.num_classes))
                            else y_l
                        )
                        return self.ref_anchor_network(
                            x_l,
                            gt_mask=ref_gt,
                            prompt_bbox_jitter=self.policy_config.prompt_bbox_jitter,
                            prompt_trust_weight=self.policy_config.prompt_trust_weight,
                        )
                    if isinstance(self.ref_anchor_network, ConditionalDiffSeg3D):
                        if x_t_val is None or t_val is None:
                            t_val = self.ref_anchor_network.sample_training_timesteps(
                                x_l.shape[0], self.policy_config.diffusion_timestep_mode, self.device
                            )
                            x0_l = self.ref_anchor_network.target_to_x0(
                                torch.where(y_l < int(old_k), y_l, torch.zeros_like(y_l))
                                if (old_k is not None and int(old_k) < int(self.num_classes))
                                else y_l
                            )
                            x_t_val = self.ref_anchor_network.q_sample(x0_l, t_val)
                        return self.ref_anchor_network(x_l, x_t=x_t_val, t=t_val)
                    return _first_scale(self.ref_anchor_network(x_l))

            ref_logits_pre: torch.Tensor | None = None
            y_l_sup = y_l
            if continual_active and self.ref_anchor_network is not None:
                with amp_ctx:
                    ref_logits_pre = _compute_ref_anchor_logits()
                if ref_logits_pre is not None:
                    eff_old_k = (
                        int(old_k)
                        if old_k is not None
                        else int(ref_logits_pre.shape[1])
                    )
                    if 1 <= eff_old_k < int(self.num_classes):
                        y_l_sup = complete_old_organ_pseudo_labels(
                            y_l,
                            ref_logits_pre,
                            old_num_classes=eff_old_k,
                            conf_threshold=float(self.policy_config.continual_pseudo_threshold),
                        )

            def _dhc_weight_hook(logits_main: torch.Tensor, update: bool = True) -> torch.Tensor | None:
                nonlocal diff_w_cache, dist_w_cache
                if self.ssl_engine != "dhc" or self.dhc_manager is None:
                    return None
                if update or diff_w_cache is None:
                    diff_w_cache = self.dhc_manager.update_diff_dw(logits_main.detach(), y_l_sup)
                    dist_w_cache = self.dhc_manager.get_dist_weights_tensor(device=logits_main.device)
                return diff_w_cache

            with amp_ctx:
                with crest.capture("A") if crest is not None else contextlib.nullcontext():
                    out_l, loss_sup, x_t_l, t_l = self._forward_supervised_loss_for_net(
                        self.network,
                        self.ds_aux_head,
                        x_l,
                        y_l_sup,
                        aux_coarse_w=aux_coarse_w,
                        ds_aux_w=ds_aux_w,
                        on_main_logits=_dhc_weight_hook,
                    )
                sup_val = float(loss_sup.detach().item())
                sup_and_kl = loss_sup

                if self.policy_config.retain_kl_weight > 0.0 and self.ref_anchor_network is not None:
                    ref_logits = (
                        ref_logits_pre
                        if ref_logits_pre is not None
                        else _compute_ref_anchor_logits(x_t_l, t_l)
                    )
                    assert ref_logits is not None

                    name_to_id = {v: int(k) for k, v in self.class_id_to_name.items()}
                    if self.policy_config.protected_classes:
                        prot_ids = [
                            name_to_id[c]
                            for c in self.policy_config.protected_classes
                            if c in name_to_id
                        ]
                    else:
                        prot_ids = sorted(self.class_id_to_name.keys())
                    num_ref_ch = int(_first_scale(ref_logits).shape[1])
                    num_stu_ch = int(_first_scale(out_l).shape[1])
                    if continual_active or num_ref_ch < num_stu_ch:
                        eff_kl_old_k = (
                            int(old_k)
                            if (old_k is not None and 1 <= int(old_k) <= num_ref_ch)
                            else num_ref_ch
                        )
                        old_prot = [cid for cid in prot_ids if 1 <= int(cid) < eff_kl_old_k]
                        if not old_prot and eff_kl_old_k > 1:
                            old_prot = list(range(1, eff_kl_old_k))
                        loss_kl = compute_mib_unbiased_kd_loss(
                            student_logits=out_l,
                            ref_logits=ref_logits,
                            old_num_classes=eff_kl_old_k,
                            protected_class_ids=old_prot,
                            temperature=2.0,
                        )
                    else:
                        loss_kl = compute_kl_retention_loss(
                            student_logits=out_l,
                            ref_logits=ref_logits,
                            protected_class_ids=prot_ids,
                            temperature=2.0,
                        )
                    kl_val = float(loss_kl.detach().item())
                    sup_and_kl = sup_and_kl + float(self.policy_config.retain_kl_weight) * loss_kl

            loss_a_total = sup_and_kl
            if crest is not None:
                loss_crest_l_a, _ = crest.compute_labeled_loss(
                    "A",
                    loss_sup=loss_sup,
                    logits_l=_first_scale(out_l),
                    labels_l=y_l_sup,
                    patient_ids=l_keys,
                )
                if torch.isfinite(loss_crest_l_a):
                    loss_a_total = loss_a_total + loss_crest_l_a
            loss_a_total.backward()
            total_val = float(loss_a_total.detach().item())

            if self.ssl_engine in ("cps", "dhc") and self.peer_network is not None:
                with amp_ctx:
                    peer_extra_w = (
                        dist_w_cache
                        if (self.ssl_engine == "dhc" and dist_w_cache is not None)
                        else None
                    )
                    with crest.capture("B") if crest is not None else contextlib.nullcontext():
                        out_l_peer, loss_sup_peer, _, _ = self._forward_supervised_loss_for_net(
                            self.peer_network,
                            self.peer_ds_aux_head,
                            x_l,
                            y_l,
                            aux_coarse_w=aux_coarse_w,
                            ds_aux_w=ds_aux_w,
                            extra_class_weights=peer_extra_w,
                        )
                loss_peer_total = loss_sup_peer
                if crest is not None:
                    loss_crest_l_b, _ = crest.compute_labeled_loss(
                        "B",
                        loss_sup=loss_sup_peer,
                        logits_l=_first_scale(out_l_peer),
                        labels_l=y_l,
                        patient_ids=l_keys,
                    )
                    if torch.isfinite(loss_crest_l_b):
                        loss_peer_total = loss_peer_total + loss_crest_l_b
                loss_peer_total.backward()
                peer_sup_val = float(loss_sup_peer.detach().item())
                sup_val = 0.5 * (sup_val + peer_sup_val)
                total_val += float(loss_peer_total.detach().item())

            if (
                use_ssl_flag
                and self.ssl_engine in ("cps", "dhc")
                and x_u_co is not None
                and self.peer_network is not None
            ):
                with amp_ctx:
                    cw_vec = self._class_weight_vector(x_u_co.device)
                    with crest.capture("A") if crest is not None else contextlib.nullcontext():
                        ua_logits = _first_scale(self.network(x_u_co))
                    with crest.capture("B") if crest is not None else contextlib.nullcontext():
                        ub_logits = _first_scale(self.peer_network(x_u_co))
                    if self.ssl_engine == "dhc":
                        assert self.dhc_manager is not None
                        dist_w_u = self.dhc_manager.update_dist_dw(
                            ua_logits.detach(), ub_logits.detach()
                        )
                        diff_w_u = self.dhc_manager.get_diff_weights_tensor(
                            device=ua_logits.device
                        )
                        loss_ssl, co_tel = compute_dhc_loss(
                            ua_logits,
                            ub_logits,
                            diff_weights=diff_w_u,
                            dist_weights=dist_w_u,
                            policy_class_weights=cw_vec,
                            class_id_to_name=self.class_id_to_name,
                        )
                    else:
                        loss_ssl, co_tel = compute_cps_loss(
                            ua_logits,
                            ub_logits,
                            class_weights=cw_vec,
                            class_id_to_name=self.class_id_to_name,
                        )
                    step_tel.update(co_tel)
                    ssl_val = float(loss_ssl.detach().item())
                    eff_cons_weight = self._compute_eff_cons_weight()
                    weighted_ssl = eff_cons_weight * loss_ssl
                total_u_loss = weighted_ssl
                if crest is not None:
                    loss_crest_u, _ = crest.compute_unlabeled_dual_loss(
                        logits_u_a=ua_logits,
                        logits_u_b=ub_logits,
                        step_idx=self.optimizer_steps_executed,
                    )
                    if torch.isfinite(loss_crest_u):
                        total_u_loss = total_u_loss + loss_crest_u
                total_u_loss.backward()
                total_val += float(total_u_loss.detach().item())
            elif (
                use_ssl_flag
                and self.ssl_engine == "ad_mt"
                and x_u_strong is not None
                and ta_logits is not None
                and tb_logits is not None
            ):
                with amp_ctx:
                    cw_vec = self._class_weight_vector(x_u_strong.device)
                    s_logits = _first_scale(self.network(x_u_strong))
                    loss_ssl, ad_tel = compute_ad_mt_loss(
                        s_logits,
                        ta_logits,
                        tb_logits,
                        class_thresholds=self.policy_config.pseudo_label_class_thresholds,
                        base_threshold=0.85,
                        uncertainty_weight=self.policy_config.uncertainty_weight,
                        class_weights=cw_vec,
                        class_id_to_name=self.class_id_to_name,
                    )
                    assert self.ad_mt_manager is not None
                    ad_tel["active_teacher"] = self.ad_mt_manager.active_teacher
                    step_tel.update(ad_tel)
                    ssl_val = float(loss_ssl.detach().item())
                    eff_cons_weight = self._compute_eff_cons_weight()
                    weighted_ssl = eff_cons_weight * loss_ssl
                weighted_ssl.backward()
                total_val += float(weighted_ssl.detach().item())
            elif use_ssl_flag and x_ssl is not None and target_ssl is not None and weight_ssl is not None:
                with amp_ctx:
                    if isinstance(self.network, PromptConditioned3DSegNet):
                        # Auto-generate coarse prompts on SSL batch without leaking GT
                        out_ssl, coarse_ssl = self.network(
                            x_ssl,
                            gt_mask=None,
                            prompt_bbox_jitter=0,
                            prompt_trust_weight=self.policy_config.prompt_trust_weight,
                            return_coarse=True,
                        )
                        cw_vec = self._class_weight_vector(x_ssl.device)
                        loss_ssl = compute_ssl_consistency_loss(
                            out_ssl, target_ssl, weight_ssl, class_weights=cw_vec
                        ) + aux_coarse_w * compute_ssl_consistency_loss(
                            coarse_ssl, target_ssl, weight_ssl, class_weights=cw_vec
                        )
                    elif isinstance(self.network, ConditionalDiffSeg3D):
                        t_u = self.network.sample_training_timesteps(
                            x_ssl.shape[0], self.policy_config.diffusion_timestep_mode, self.device
                        )
                        x0_u = self.network.target_to_x0(target_ssl)
                        x_t_u = self.network.q_sample(x0_u, t_u)
                        out_ssl = self.network(x_ssl, x_t=x_t_u, t=t_u)
                        cw_vec = self._class_weight_vector(x_ssl.device)
                        loss_ssl = compute_ssl_consistency_loss(
                            out_ssl, target_ssl, weight_ssl, class_weights=cw_vec
                        )
                    else:
                        out_ssl = _first_scale(self.network(x_ssl))
                        cw_vec = self._class_weight_vector(x_ssl.device)
                        loss_ssl = compute_ssl_consistency_loss(
                            out_ssl, target_ssl, weight_ssl, class_weights=cw_vec
                        )

                    ssl_val = float(loss_ssl.detach().item())
                    eff_cons_weight = self._compute_eff_cons_weight()
                    weighted_ssl = eff_cons_weight * loss_ssl
                weighted_ssl.backward()
                total_val += float(weighted_ssl.detach().item())

            params_a = list(self.network.parameters())
            if self.ds_aux_head is not None:
                params_a.extend(self.ds_aux_head.parameters())
            if crest is not None:
                params_a.extend(crest.branch_parameters("A"))
            torch.nn.utils.clip_grad_norm_(params_a, 12.0)
            self.optimizer.step()
            if self.peer_network is not None and self.peer_optimizer is not None:
                params_b = list(self.peer_network.parameters())
                if self.peer_ds_aux_head is not None:
                    params_b.extend(self.peer_ds_aux_head.parameters())
                if crest is not None:
                    params_b.extend(crest.branch_parameters("B"))
                torch.nn.utils.clip_grad_norm_(params_b, 12.0)
                self.peer_optimizer.step()
            self.optimizer_steps_executed += 1
            if crest is not None:
                crest.record_step(
                    step_idx=self.optimizer_steps_executed,
                    include_u=bool(
                        use_ssl_flag
                        and self.ssl_engine in ("cps", "dhc")
                        and x_u_co is not None
                        and self.peer_network is not None
                    ),
                )

            if self.policy_config.ssl_enabled and (
                self.teacher_network is not None
                or self.ad_mt_manager is not None
                or (self.ssl_engine in ("cps", "dhc") and self.peer_network is not None)
            ):
                self.ssl_steps_executed += 1
                if self.ssl_engine not in ("cps", "dhc"):
                    if self.total_steps <= 2000:
                        max_ema_cap = 0.985
                    elif self.total_steps >= 10000:
                        max_ema_cap = 0.999
                    else:
                        max_ema_cap = 0.995
                    max_ema = min(float(self.policy_config.ema_decay), max_ema_cap)
                    eff_ema = min(max_ema, 1.0 - 1.0 / float(self.ssl_steps_executed + 1))
                    self.last_eff_ema = float(eff_ema)
                    if self.ssl_engine == "ad_mt" and self.ad_mt_manager is not None:
                        self.ad_mt_manager.step(self.network, ema_decay=eff_ema)
                        self.teacher_network = self.ad_mt_manager.active_teacher_module
                    elif self.teacher_network is not None:
                        update_ema_parameters(
                            self.network,
                            self.teacher_network,
                            ema_decay=eff_ema,
                        )

            losses.append(total_val)
            if self.policy_config.ssl_enabled or step_tel:
                step_tel["sup_loss"] = sup_val
                step_tel["ssl_loss"] = ssl_val
                step_tel["kl_loss"] = kl_val
                step_tels.append(step_tel)

        self._sync_optimizer_lr()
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
            ddim_var_vals = [t["mean_ddim_variance"] for t in step_tels if "mean_ddim_variance" in t]
            agree_vals = [t["teacher_agreement_rate"] for t in step_tels if "teacher_agreement_rate" in t]
            ssl_telemetry = {
                "ssl_enabled": bool(self.policy_config.ssl_enabled),
                "ssl_engine": self.ssl_engine,
                "unlabeled_consistency_weight": float(self.policy_config.unlabeled_consistency_weight),
                "bcp_prob": float(self.policy_config.bcp_prob),
                "pseudo_label_class_thresholds": dict(
                    self.policy_config.pseudo_label_class_thresholds
                ),
                "uncertainty_weight": float(self.policy_config.uncertainty_weight),
                "ema_decay": float(self.policy_config.ema_decay),
                "diffusion_timestep_mode": self.policy_config.diffusion_timestep_mode,
                "prompt_bbox_jitter": int(self.policy_config.prompt_bbox_jitter),
                "prompt_trust_weight": float(self.policy_config.prompt_trust_weight),
                "pass_rate_by_class": pass_by_cls,
                "pred_voxel_share_by_class": share_by_cls,
                "mean_entropy": float(np.mean(ent_vals)) if ent_vals else 0.0,
                "mean_sup_loss": float(np.mean(sup_vals)) if sup_vals else 0.0,
                "mean_ssl_loss": float(np.mean(ssl_vals)) if ssl_vals else 0.0,
                "mean_kl_loss": float(np.mean(kl_vals)) if kl_vals else 0.0,
                "unlabeled_cases_covered": len(unlabeled_case_counts),
            }
            if ddim_var_vals:
                ssl_telemetry["mean_ddim_variance"] = float(np.mean(ddim_var_vals))
            if agree_vals:
                ssl_telemetry["teacher_agreement_rate"] = float(np.mean(agree_vals))
            if self.ad_mt_manager is not None:
                ssl_telemetry["ad_mt_active_teacher"] = self.ad_mt_manager.active_teacher
                ssl_telemetry["ad_mt_switch_count"] = int(self.ad_mt_manager.switch_count)
            if self.dhc_manager is not None:
                dist_arr = self.dhc_manager.get_dist_weights_tensor().detach().cpu().numpy()
                diff_arr = self.dhc_manager.get_diff_weights_tensor().detach().cpu().numpy()
                ssl_telemetry["dhc_dist_weights"] = {
                    cname: round(float(dist_arr[int(cid)]), 4)
                    for cid, cname in sorted(self.class_id_to_name.items())
                    if 0 <= int(cid) < len(dist_arr)
                }
                ssl_telemetry["dhc_diff_weights"] = {
                    cname: round(float(diff_arr[int(cid)]), 4)
                    for cid, cname in sorted(self.class_id_to_name.items())
                    if 0 <= int(cid) < len(diff_arr)
                }
        if crest is not None:
            ssl_telemetry["crest_v45"] = crest.consume_segment_summary()

        return {
            "backbone": self.backbone,
            "steps_executed": int(num_steps),
            "total_optimizer_steps": int(self.optimizer_steps_executed),
            "mean_loss": float(np.mean(losses)) if losses else 0.0,
            "seen_policy_versions": sorted(seen_policy_versions),
            "case_exposure_counts": case_exposure_counts,
            "unique_patients_covered": len(case_exposure_counts),
            "ssl_telemetry": ssl_telemetry,
        }

    def _predict_single_volume(self, image_np: np.ndarray) -> np.ndarray:
        use_co_ensemble = (
            self.ssl_engine in ("cps", "dhc") and self.peer_network is not None
        )
        if use_co_ensemble:
            self.network.eval()
            assert self.peer_network is not None
            self.peer_network.eval()
            for net in (self.network, self.peer_network):
                if isinstance(net, PromptConditioned3DSegNet):
                    net.default_bbox_jitter = 0
                    net.default_trust_weight = float(self.policy_config.prompt_trust_weight)
        else:
            eval_net = (
                self.teacher_network
                if (self.policy_config.ssl_enabled and self.teacher_network is not None)
                else self.network
            )
            eval_net.eval()
            if isinstance(eval_net, PromptConditioned3DSegNet):
                eval_net.default_bbox_jitter = 0
                eval_net.default_trust_weight = float(self.policy_config.prompt_trust_weight)

        inp = self._to_channel_first_tensor(image_np, self.in_channels).unsqueeze(0).to(self.device)

        def _eval_predictor(patch: torch.Tensor) -> torch.Tensor:
            if use_co_ensemble:
                assert self.peer_network is not None
                l1 = _first_scale(self.network(patch)).float()
                l2 = _first_scale(self.peer_network(patch)).float()
                p_ens = 0.5 * (F.softmax(l1, dim=1) + F.softmax(l2, dim=1))
                return torch.log(p_ens.clamp_min(1e-7))
            return _first_scale(eval_net(patch))

        def _infer_sw(vol_in: torch.Tensor) -> torch.Tensor:
            if _HAS_MONAI and _monai_sw_infer is not None:
                return _monai_sw_infer(
                    inputs=vol_in,
                    roi_size=self.patch_size,
                    sw_batch_size=self.sw_batch_size,
                    predictor=_eval_predictor,
                    overlap=self.sw_overlap,
                    mode="gaussian",
                )
            return _sliding_window_predict_fallback(
                volume=vol_in,
                roi_size=self.patch_size,
                sw_batch_size=self.sw_batch_size,
                predictor=_eval_predictor,
                overlap=self.sw_overlap,
            )

        with torch.no_grad(), self._amp_context():
            if not self.enable_mirror_tta:
                logits = _infer_sw(inp)
                pred = logits.argmax(dim=1).squeeze(0).detach().cpu().numpy().astype(np.int16)
                return pred

            probs_acc: torch.Tensor | None = None
            flip_configs: tuple[tuple[int, ...], ...] = ((),) + tuple(
                (ax,) for ax in self._resolved_flip_axes
            )
            for axes in flip_configs:
                view_in = torch.flip(inp, dims=axes) if axes else inp
                view_logits = _infer_sw(view_in).float()
                if axes:
                    view_logits = torch.flip(view_logits, dims=axes)
                view_probs = F.softmax(view_logits, dim=1)
                probs_acc = view_probs if probs_acc is None else (probs_acc + view_probs)
            assert probs_acc is not None
            mean_probs = probs_acc / float(len(flip_configs))
            pred = mean_probs.argmax(dim=1).squeeze(0).detach().cpu().numpy().astype(np.int16)
            return pred

    def get_eval_cases(self, tier: str) -> Iterable[dict[str, Any]]:
        if tier == "control_dev":
            ds = self.control_dev_dataset
        elif tier == "train_monitor":
            ds = self.labeled_dataset
        elif tier == "sealed_test":
            if self.sealed_test_dataset is None:
                raise RuntimeError("sealed_test_dataset was not configured on Monai3DTrainerAdapter")
            ds = self.sealed_test_dataset
        else:
            raise ValueError(f"Unsupported tier: {tier}")

        if ds.is_unlabeled:
            raise RuntimeError(f"Refusing to evaluate tier '{tier}' on unlabeled dataset")

        indices: Sequence[int] = range(len(ds))
        if (
            tier == "train_monitor"
            and self.train_monitor_max_cases is not None
            and len(ds) > self.train_monitor_max_cases
        ):
            rng_tm = np.random.RandomState(self.seed)
            indices = sorted(
                int(i) for i in rng_tm.permutation(len(ds))[: int(self.train_monitor_max_cases)]
            )

        has_spacing_fn = hasattr(ds, "get_spacing_mm")
        for idx in indices:
            cid, pid, img_arr, gt_arr = ds.load_full_case(idx)
            assert gt_arr is not None
            pred_arr = self._predict_single_volume(img_arr)
            case_spacing = tuple(float(v) for v in ds.get_spacing_mm(cid)) if has_spacing_fn else self.spacing_mm
            yield {
                "case_id": cid,
                "patient_id": pid,
                "pred": pred_arr,
                "gt": gt_arr,
                "spacing_mm": case_spacing,
            }

    def snapshot_to_file(self, dst_path: Path) -> Path:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "backbone": self.backbone,
            "ssl_engine": self.ssl_engine,
            "num_classes": self.num_classes,
            "in_channels": self.in_channels,
            "optimizer_steps_executed": int(self.optimizer_steps_executed),
            "ssl_steps_executed": int(self.ssl_steps_executed),
            "policy_version": int(self.policy_config.policy_version),
            "lr_scale": float(self.policy_config.lr_scale),
            "network_state_dict": {
                k: v.detach().cpu() for k, v in self.network.state_dict().items()
            },
            "optimizer_state_dict": self.optimizer.state_dict(),
            "np_rng_state": self.rng.get_state(),
            "torch_rng_state": torch.get_rng_state(),
        }
        if self.device.type == "cuda" and torch.cuda.is_available():
            payload["torch_cuda_rng_state"] = torch.cuda.get_rng_state(self.device).detach().cpu()
        if self.ad_mt_manager is not None:
            payload["ad_mt_state"] = self.ad_mt_manager.state_dict()
            payload["ema_network_weights"] = {
                k: v.detach().cpu()
                for k, v in self.ad_mt_manager.active_teacher_module.state_dict().items()
            }
        elif self.teacher_network is not None:
            payload["ema_network_weights"] = {
                k: v.detach().cpu() for k, v in self.teacher_network.state_dict().items()
            }
        if self.ds_aux_head is not None:
            payload["ds_aux_head_state_dict"] = {
                k: v.detach().cpu() for k, v in self.ds_aux_head.state_dict().items()
            }
        if self.peer_network is not None:
            payload["peer_network_state_dict"] = {
                k: v.detach().cpu() for k, v in self.peer_network.state_dict().items()
            }
        if self.peer_optimizer is not None:
            payload["peer_optimizer_state_dict"] = self.peer_optimizer.state_dict()
        if self.peer_ds_aux_head is not None:
            payload["peer_ds_aux_head_state_dict"] = {
                k: v.detach().cpu() for k, v in self.peer_ds_aux_head.state_dict().items()
            }
        if self.dhc_manager is not None:
            payload["dhc_state"] = self.dhc_manager.state_dict()
        if self.crest_v45_hook is not None and self.crest_v45_hook._initialized:
            payload["crest_v45_state"] = self.crest_v45_hook.checkpoint()
        tmp = dst_path.with_name(f".tmp_{dst_path.name}")
        torch.save(payload, str(tmp))
        os.replace(tmp, dst_path)
        return dst_path

    def restore_from_file(
        self,
        src_path: Path,
        optimizer_steps_executed: int | None = None,
    ) -> None:
        ckpt = torch.load(str(src_path), map_location="cpu", weights_only=False)
        net_sd = ckpt.get("network_state_dict", ckpt.get("network_weights")) if isinstance(ckpt, dict) else None
        if isinstance(net_sd, dict) and (
            (ckpt.get("num_classes") is not None and int(ckpt["num_classes"]) != int(self.num_classes))
            or set(net_sd.keys()) != set(self.network.state_dict().keys())
        ):
            self.warm_start_continual_from_checkpoint(
                src_path,
                old_num_classes=ckpt.get("num_classes") or self.continual_old_num_classes,
                attach_adapter=bool(self.continual_mode),
                enable_continual=bool(self.continual_mode),
                set_ref_anchor=bool(self.continual_mode and self.ref_anchor_network is not None),
            )
            self.optimizer_steps_executed = (
                int(optimizer_steps_executed)
                if optimizer_steps_executed is not None
                else int(ckpt.get("optimizer_steps_executed", 0))
            )
            return
        self.network.load_state_dict(ckpt["network_state_dict"])
        self.network.to(self.device)
        if self.ds_aux_head is not None and "ds_aux_head_state_dict" in ckpt:
            self.ds_aux_head.load_state_dict(ckpt["ds_aux_head_state_dict"])
            self.ds_aux_head.to(self.device)
        if self.ssl_engine in ("cps", "dhc"):
            self._ensure_peer_network()
            if self.use_crest_v45:
                self._ensure_crest_v45_hook()
                if (
                    self.crest_v45_hook is not None
                    and "crest_v45_state" in ckpt
                    and ckpt["crest_v45_state"] is not None
                ):
                    self.crest_v45_hook.load_checkpoint(ckpt["crest_v45_state"])
                    self.crest_v45_hook.to(self.device)
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if self.ssl_engine in ("cps", "dhc"):
            if self.peer_network is not None and "peer_network_state_dict" in ckpt:
                self.peer_network.load_state_dict(ckpt["peer_network_state_dict"])
                self.peer_network.to(self.device)
            if self.peer_ds_aux_head is not None and "peer_ds_aux_head_state_dict" in ckpt:
                self.peer_ds_aux_head.load_state_dict(ckpt["peer_ds_aux_head_state_dict"])
                self.peer_ds_aux_head.to(self.device)
            if self.peer_optimizer is not None and "peer_optimizer_state_dict" in ckpt:
                self.peer_optimizer.load_state_dict(ckpt["peer_optimizer_state_dict"])
            if self.dhc_manager is not None and "dhc_state" in ckpt and ckpt["dhc_state"] is not None:
                self.dhc_manager.load_state_dict(ckpt["dhc_state"])
        if "ad_mt_state" in ckpt and ckpt["ad_mt_state"] is not None:
            if self.ad_mt_manager is None:
                self.ad_mt_manager = ADMTManager(
                    self.network,
                    ema_decay=float(self.policy_config.ema_decay),
                    min_switch_interval=self.ad_mt_min_switch,
                    max_switch_interval=self.ad_mt_max_switch,
                    seed=self._ad_mt_seed,
                ).to(self.device)
            self.ad_mt_manager.load_state_dict(ckpt["ad_mt_state"])
            self.ad_mt_manager.to(self.device)
            self.teacher_network = self.ad_mt_manager.active_teacher_module
        elif "ema_network_weights" in ckpt:
            self.ad_mt_manager = None
            if self.ssl_engine == "ad_mt":
                teacher = copy.deepcopy(self.network).to(self.device)
                teacher.eval()
                for p in teacher.parameters():
                    p.requires_grad_(False)
                self.teacher_network = teacher
            else:
                self._ensure_teacher_network()
            assert self.teacher_network is not None
            self.teacher_network.load_state_dict(ckpt["ema_network_weights"])
            self.teacher_network.to(self.device)
        else:
            self.ad_mt_manager = None
            self.teacher_network = None
            if self.policy_config.ssl_enabled:
                self._ensure_teacher_network()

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
            torch_rng = ckpt["torch_rng_state"]
            if not isinstance(torch_rng, torch.Tensor):
                torch_rng = torch.as_tensor(torch_rng, dtype=torch.uint8)
            else:
                torch_rng = torch_rng.to(device="cpu", dtype=torch.uint8)
            torch.set_rng_state(torch_rng)
        if (
            "torch_cuda_rng_state" in ckpt
            and ckpt["torch_cuda_rng_state"] is not None
            and self.device.type == "cuda"
            and torch.cuda.is_available()
        ):
            cuda_rng = ckpt["torch_cuda_rng_state"]
            if isinstance(cuda_rng, torch.Tensor):
                torch.cuda.set_rng_state(cuda_rng.to(device="cpu", dtype=torch.uint8), self.device)
        self._sync_optimizer_lr()

    def shutdown_dataloaders(self) -> None:
        self._close_loader_handle(self._labeled_loader, self._labeled_iter)
        self._labeled_loader = None
        self._labeled_iter = None
        self._labeled_loader_sig = None
        self._close_loader_handle(self._unlabeled_loader, self._unlabeled_iter)
        self._unlabeled_loader = None
        self._unlabeled_iter = None
        if hasattr(torch, "cuda") and callable(getattr(torch.cuda, "empty_cache", None)):
            torch.cuda.empty_cache()

    def close(self) -> None:
        if self.crest_v45_hook is not None:
            self.crest_v45_hook.close()
        self.shutdown_dataloaders()
