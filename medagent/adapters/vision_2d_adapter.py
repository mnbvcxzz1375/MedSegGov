"""2D Vision Trainer Adapter and 2D SOTA architectures (AttUNet-R34, Polyp-PVT, MedSAM-2D, MedSegDiff-2D, SAM2-UNet, UniMatchV2-DINOv2, VM-UNet)."""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import contextlib
import copy
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler, WeightedRandomSampler

from medagent.adapters.base import BaseTrainerAdapter
from medagent.adapters.vision_2d_sota_2025 import (
    SAM2UNet2D,
    UniMatchV2DINOv2Net,
    VMUNet2D,
    apply_sota_2025_trainable_scope,
)
from medagent.nnunet_adapter import (
    PolicyRuntimeConfig,
    compute_case_sampling_probs,
    compute_class_sampling_probs,
    compute_foreground_protected_boundary_loss,
)
from medagent.semi_supervised import (
    ADMTManager,
    compute_ad_mt_loss,
    compute_kl_retention_loss,
    compute_ssl_consistency_loss,
    compute_teacher_pseudo_labels,
    compute_unimatch_v2_loss,
    update_ema_parameters,
)

SUPPORTED_2D_BACKBONES: tuple[str, ...] = (
    "att_unet_r34",
    "polyp_pvt",
    "medsam_2d",
    "medsegdiff_2d",
    "sam2_unet",
    "unimatch_v2_dinov2",
    "vm_unet_2d",
)
SUPPORTED_2D_SSL_ENGINES: tuple[str, ...] = ("bcp", "unimatch_v2", "ad_mt")


def _gn_groups(channels: int, max_groups: int = 8) -> int:
    g = min(max_groups, max(1, int(channels)))
    while channels % g != 0 and g > 1:
        g -= 1
    return g


class _ResBlock2D(nn.Module):
    """2D residual convolutional block with optional diffusion timestep conditioning."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int = 0) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(_gn_groups(out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(_gn_groups(out_ch), out_ch)
        self.skip = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )
        self.time_proj = nn.Linear(time_dim, out_ch) if time_dim > 0 else None

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor | None = None) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        if self.time_proj is not None and t_emb is not None:
            h = h + self.time_proj(t_emb)[:, :, None, None]
        h = self.norm2(self.conv2(h))
        return F.silu(h + self.skip(x))


class AttentionGate2D(nn.Module):
    """Additive soft Attention Gate for U-Net skip connections."""

    def __init__(self, f_g: int, f_l: int, f_int: int) -> None:
        super().__init__()
        inter = max(8, int(f_int))
        self.w_g = nn.Sequential(
            nn.Conv2d(f_g, inter, kernel_size=1, bias=True),
            nn.GroupNorm(_gn_groups(inter), inter),
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(f_l, inter, kernel_size=1, bias=True),
            nn.GroupNorm(_gn_groups(inter), inter),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if g.shape[-2:] != x.shape[-2:]:
            g = F.interpolate(g, size=x.shape[-2:], mode="bilinear", align_corners=False)
        att = self.psi(F.relu(self.w_g(g) + self.w_x(x), inplace=True))
        return x * att


class _R34BasicBlock(nn.Module):
    """ResNet34-compatible residual basic block."""

    expansion = 1

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.downsample: nn.Module | None = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity, inplace=True)


class _ResNet34Encoder2D(nn.Module):
    """ResNet34 encoder with optional torchvision ImageNet pretraining + safe offline fallback."""

    def __init__(self, in_channels: int = 3, pretrained: bool = False) -> None:
        super().__init__()
        self.using_pretrained = False
        loaded_tv = None
        if pretrained:
            try:
                import torchvision.models as tv_models

                weights = getattr(tv_models, "ResNet34_Weights", None)
                w_enum = weights.DEFAULT if weights is not None else None
                loaded_tv = tv_models.resnet34(weights=w_enum)
                self.using_pretrained = True
            except Exception:
                loaded_tv = None

        if loaded_tv is not None:
            if in_channels == 3:
                self.conv1 = loaded_tv.conv1
            else:
                self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.bn1 = loaded_tv.bn1
            self.relu = loaded_tv.relu
            self.maxpool = loaded_tv.maxpool
            self.layer1 = loaded_tv.layer1
            self.layer2 = loaded_tv.layer2
            self.layer3 = loaded_tv.layer3
            self.layer4 = loaded_tv.layer4
        else:
            self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            self.layer1 = self._make_layer(64, 64, blocks=3, stride=1)
            self.layer2 = self._make_layer(64, 128, blocks=4, stride=2)
            self.layer3 = self._make_layer(128, 256, blocks=6, stride=2)
            self.layer4 = self._make_layer(256, 512, blocks=3, stride=2)

    @staticmethod
    def _make_layer(in_ch: int, out_ch: int, blocks: int, stride: int) -> nn.Sequential:
        layers: list[nn.Module] = [_R34BasicBlock(in_ch, out_ch, stride=stride)]
        for _ in range(1, blocks):
            layers.append(_R34BasicBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        s0 = self.relu(self.bn1(self.conv1(x)))  # H/2, 64
        p = self.maxpool(s0)  # H/4
        s1 = self.layer1(p)  # H/4, 64
        s2 = self.layer2(s1)  # H/8, 128
        s3 = self.layer3(s2)  # H/16, 256
        s4 = self.layer4(s3)  # H/32, 512
        return [s0, s1, s2, s3, s4]


class _AttDecoderStage(nn.Module):
    def __init__(self, g_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.att = AttentionGate2D(f_g=g_ch, f_l=skip_ch, f_int=max(16, out_ch // 2))
        self.conv = _ResBlock2D(g_ch + skip_ch, out_ch)

    def forward(self, g: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(g, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        gated = self.att(up, skip)
        return self.conv(torch.cat([up, gated], dim=1))


class AttUNetR34(nn.Module):
    """Attention U-Net with ResNet34 encoder + optional deep supervision auxiliary head."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        pretrained: bool = False,
        deep_supervision: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.deep_supervision = bool(deep_supervision)
        self.encoder = _ResNet34Encoder2D(in_channels=self.in_channels, pretrained=pretrained)
        self.register_buffer(
            "_im_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "_im_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

        self.decoder = nn.ModuleDict(
            {
                "stage4": _AttDecoderStage(512, 256, 256),
                "stage3": _AttDecoderStage(256, 128, 128),
                "stage2": _AttDecoderStage(128, 64, 64),
                "stage1": _AttDecoderStage(64, 64, 48),
                "refine": _ResBlock2D(48, 32),
            }
        )
        self.head = nn.Conv2d(32, self.num_classes, kernel_size=1)
        self.aux_head = nn.Conv2d(64, self.num_classes, kernel_size=1)

    def _prep_input(self, x: torch.Tensor) -> torch.Tensor:
        if self.encoder.using_pretrained and x.shape[1] == 3:
            return (x - self._im_mean.to(device=x.device, dtype=x.dtype)) / self._im_std.to(
                device=x.device, dtype=x.dtype
            )
        return x

    def forward_with_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, w = int(x.shape[-2]), int(x.shape[-1])
        s0, s1, s2, s3, s4 = self.encoder(self._prep_input(x))
        d4 = self.decoder["stage4"](s4, s3)
        d3 = self.decoder["stage3"](d4, s2)
        d2 = self.decoder["stage2"](d3, s1)
        d1 = self.decoder["stage1"](d2, s0)
        up_full = F.interpolate(d1, size=(h, w), mode="bilinear", align_corners=False)
        feat = self.decoder["refine"](up_full)
        main_logits = self.head(feat)
        aux_logits = F.interpolate(self.aux_head(d2), size=(h, w), mode="bilinear", align_corners=False)
        return main_logits, aux_logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        main_logits, _ = self.forward_with_aux(x)
        return main_logits


class _OverlapPatchEmbed2D(nn.Module):
    def __init__(self, in_ch: int, embed_dim: int, kernel_size: int, stride: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(
            in_ch,
            embed_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        feat = self.proj(x)
        b, c, h, w = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)  # (B, H*W, C)
        tokens = self.norm(tokens)
        return tokens, h, w


class _WindowedTokenAttention2D(nn.Module):
    """Multi-head windowed self-attention over 2D feature maps."""

    def __init__(self, dim: int, num_heads: int = 4, window_size: int = 4) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_heads = max(1, min(int(num_heads), dim))
        while self.dim % self.num_heads != 0 and self.num_heads > 1:
            self.num_heads -= 1
        self.window_size = max(2, int(window_size))
        self.head_dim = self.dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim, bias=True)

    def forward(self, x_tokens: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, _, c = x_tokens.shape
        x_2d = x_tokens.view(b, h, w, c)
        ws = min(self.window_size, max(1, h), max(1, w))
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        if pad_h or pad_w:
            x_2d = F.pad(x_2d, (0, 0, 0, pad_w, 0, pad_h))
        hp, wp = h + pad_h, w + pad_w
        nh, nw = hp // ws, wp // ws

        # Partition windows: (B * nh * nw, ws*ws, C)
        xw = x_2d.view(b, nh, ws, nw, ws, c).permute(0, 1, 3, 2, 4, 5).contiguous()
        xw = xw.view(b * nh * nw, ws * ws, c)
        qkv = self.qkv(xw).view(xw.shape[0], ws * ws, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(xw.shape[0], ws * ws, c)
        out = self.proj(out)

        out = out.view(b, nh, nw, ws, ws, c).permute(0, 1, 3, 2, 4, 5).contiguous()
        out = out.view(b, hp, wp, c)
        if pad_h or pad_w:
            out = out[:, :h, :w, :]
        return out.reshape(b, h * w, c)


class _PVTBlock2D(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, window_size: int = 4, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _WindowedTokenAttention2D(dim=dim, num_heads=num_heads, window_size=window_size)
        self.norm2 = nn.LayerNorm(dim)
        hidden = max(dim, int(dim * mlp_ratio))
        self.fc1 = nn.Linear(dim, hidden)
        self.dwconv = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), h, w)
        y = self.norm2(x)
        y = self.fc1(y)
        b, _, ch = y.shape
        y_2d = y.transpose(1, 2).view(b, ch, h, w)
        y_2d = F.gelu(self.dwconv(y_2d))
        y = self.fc2(y_2d.flatten(2).transpose(1, 2))
        return x + y


class _NativePyramidViTEncoder(nn.Module):
    """4-stage hierarchical Pyramid Vision Transformer encoder (strides 4, 8, 16, 32)."""

    def __init__(self, in_channels: int = 3, dims: tuple[int, ...] = (32, 64, 128, 256)) -> None:
        super().__init__()
        self.dims = dims
        self.stages = nn.ModuleList()
        in_dims = (in_channels, dims[0], dims[1], dims[2])
        kernels = (7, 3, 3, 3)
        strides = (4, 2, 2, 2)
        heads = (1, 2, 4, 8)
        windows = (4, 4, 4, 2)

        for idx in range(4):
            patch_embed = _OverlapPatchEmbed2D(
                in_ch=in_dims[idx],
                embed_dim=dims[idx],
                kernel_size=kernels[idx],
                stride=strides[idx],
            )
            blocks = nn.ModuleList(
                [_PVTBlock2D(dims[idx], num_heads=heads[idx], window_size=windows[idx]) for _ in range(2)]
            )
            norm = nn.LayerNorm(dims[idx])
            self.stages.append(nn.ModuleDict({"patch_embed": patch_embed, "blocks": blocks, "norm": norm}))

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        feats: list[torch.Tensor] = []
        cur = x
        for stage in self.stages:
            tokens, h, w = stage["patch_embed"](cur)
            for blk in stage["blocks"]:
                tokens = blk(tokens, h, w)
            tokens = stage["norm"](tokens)
            cur = tokens.transpose(1, 2).contiguous().view(cur.shape[0], -1, h, w)
            feats.append(cur)
        return feats


class PolypPVT2D(nn.Module):
    """
    Hierarchical Pyramid Vision Transformer U-decoder (32-aligned sizing).
    Uses timm pretrained PVT/Swin backbone when `pretrained=True` & available, else native PVT.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        pretrained: bool = False,
        dec_ch: int = 64,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.using_pretrained = False
        self._timm_encoder: nn.Module | None = None
        dims = (32, 64, 128, 256)

        if pretrained:
            try:
                import timm

                for cand_name in ("pvt_v2_b1", "pvt_v2_b0"):
                    try:
                        m = timm.create_model(
                            cand_name,
                            pretrained=True,
                            features_only=True,
                            in_chans=self.in_channels,
                        )
                        ch_info = list(m.feature_info.channels())
                        if len(ch_info) >= 4:
                            self._timm_encoder = m
                            dims = tuple(int(c) for c in ch_info[-4:])  # type: ignore[assignment]
                            self.using_pretrained = True
                            break
                    except Exception:
                        continue
            except Exception:
                self._timm_encoder = None

        if self._timm_encoder is not None:
            self.encoder = self._timm_encoder
        else:
            self.encoder = _NativePyramidViTEncoder(in_channels=self.in_channels, dims=dims)

        self.register_buffer(
            "_im_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "_im_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

        self.decoder = nn.ModuleDict(
            {
                "proj": nn.ModuleList(
                    [nn.Conv2d(d, dec_ch, kernel_size=1, bias=False) for d in dims]
                ),
                "fuse3": _ResBlock2D(dec_ch * 2, dec_ch),
                "fuse2": _ResBlock2D(dec_ch * 2, dec_ch),
                "fuse1": _ResBlock2D(dec_ch * 2, dec_ch),
                "refine": _ResBlock2D(dec_ch, dec_ch),
            }
        )
        self.head = nn.Conv2d(dec_ch, self.num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32
        work = F.pad(x, (0, pad_w, 0, pad_h)) if (pad_h or pad_w) else x
        if self.using_pretrained and work.shape[1] == 3:
            work = (work - self._im_mean.to(device=work.device, dtype=work.dtype)) / self._im_std.to(
                device=work.device, dtype=work.dtype
            )

        feats = self.encoder(work)
        f0, f1, f2, f3 = feats[-4:]
        p0, p1, p2, p3 = [proj(f) for proj, f in zip(self.decoder["proj"], (f0, f1, f2, f3))]

        u3 = F.interpolate(p3, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.decoder["fuse3"](torch.cat([u3, p2], dim=1))
        u2 = F.interpolate(d2, size=p1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.decoder["fuse2"](torch.cat([u2, p1], dim=1))
        u1 = F.interpolate(d1, size=p0.shape[-2:], mode="bilinear", align_corners=False)
        d0 = self.decoder["fuse1"](torch.cat([u1, p0], dim=1))

        up = F.interpolate(d0, size=work.shape[-2:], mode="bilinear", align_corners=False)
        logits = self.head(self.decoder["refine"](up))
        return logits[..., :h, :w]


class _ViTPatchAdapterBlock2D(nn.Module):
    """2D ViT block with lightweight residual bottleneck adapter for PEFT tuning."""

    def __init__(self, dim: int, num_heads: int = 4, adapter_dim: int = 16) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _WindowedTokenAttention2D(dim=dim, num_heads=num_heads, window_size=8)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        self.adapter = nn.Sequential(
            nn.Linear(dim, adapter_dim),
            nn.GELU(),
            nn.Linear(adapter_dim, dim),
        )

    def forward(self, tokens: torch.Tensor, h: int, w: int) -> torch.Tensor:
        tokens = tokens + self.attn(self.norm1(tokens), h, w)
        h_mlp = self.mlp(self.norm2(tokens))
        tokens = tokens + h_mlp + self.adapter(h_mlp)
        return tokens


class _MedSAMImageEncoder2D(nn.Module):
    """2D patch ViT encoder exposing `blocks`, `adapter` PEFT layers, and `neck`."""

    def __init__(self, in_channels: int = 3, embed_dim: int = 96, depth: int = 4) -> None:
        super().__init__()
        self.stem = _ResBlock2D(in_channels, 32)
        self.patch_embed = nn.Conv2d(32, embed_dim, kernel_size=4, stride=4)
        self.blocks = nn.ModuleList(
            [_ViTPatchAdapterBlock2D(embed_dim, num_heads=4, adapter_dim=16) for _ in range(depth)]
        )
        self.neck = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(embed_dim), embed_dim),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(embed_dim), embed_dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s0 = self.stem(x)  # (B, 32, H, W)
        feat = self.patch_embed(s0)  # (B, D, H/4, W/4)
        b, d, h, w = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)
        for blk in self.blocks:
            tokens = blk(tokens, h, w)
        emb = tokens.transpose(1, 2).contiguous().view(b, d, h, w)
        return self.neck(emb), s0


class MedSAM2DNet(nn.Module):
    """
    Promptable 2D SAM-style architecture with ViT+Adapter encoder, coarse branch,
    bounding-box/point prompt encoder, and mask decoder honoring `prompt_bbox_jitter`,
    `prompt_trust_weight`, and PEFT `trainable_scope`.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        embed_dim: int = 96,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        del pretrained
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.default_bbox_jitter: int = 2
        self.default_trust_weight: float = 0.5

        self.image_encoder = _MedSAMImageEncoder2D(
            in_channels=self.in_channels, embed_dim=embed_dim, depth=4
        )
        self.prompt_encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, embed_dim, kernel_size=4, stride=4, bias=False),
            nn.GroupNorm(_gn_groups(embed_dim), embed_dim),
            nn.SiLU(),
        )
        self.coarse_head = nn.Sequential(
            _ResBlock2D(embed_dim + 32, 48),
            nn.Conv2d(48, self.num_classes, kernel_size=1),
        )
        self.prompt_fuse = _ResBlock2D(embed_dim * 2, embed_dim)
        self.mask_decoder = nn.Sequential(
            _ResBlock2D(embed_dim + 32, 64),
            _ResBlock2D(64, 32),
            nn.Conv2d(32, self.num_classes, kernel_size=1),
        )

    @staticmethod
    def _splat_points_2d(
        heat: torch.Tensor,
        coords: Sequence[tuple[int, int]],
        radius: int = 2,
    ) -> None:
        h, w = heat.shape
        for cy, cx in coords:
            y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
            x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
            heat[y0:y1, x0:x1] = 1.0

    @torch.no_grad()
    def build_prompt_channels(
        self,
        image: torch.Tensor,
        coarse_logits: torch.Tensor,
        gt_mask: torch.Tensor | None = None,
        bbox_jitter: int = 2,
        training: bool = False,
    ) -> torch.Tensor:
        """Build 3-channel 2D prompts: [noisy_bbox_mask, pos_point_heatmap, neg_point_heatmap]."""
        bsz, _, h, w = image.shape
        prompts = torch.zeros((bsz, 3, h, w), device=image.device, dtype=image.dtype)
        coarse_probs = torch.softmax(coarse_logits.detach().float(), dim=1)
        coarse_pred = coarse_probs.argmax(dim=1)
        fg_prob = 1.0 - coarse_probs[:, 0]

        use_gt = gt_mask is not None
        gt_idx = (
            (gt_mask[:, 0].long() if gt_mask.ndim == 4 else gt_mask.long())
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
                y0 = int(nz[:, 0].min().item())
                y1 = int(nz[:, 0].max().item()) + 1
                x0 = int(nz[:, 1].min().item())
                x1 = int(nz[:, 1].max().item()) + 1
                if jitter_b > 0:
                    offs = torch.randint(-jitter_b, jitter_b + 1, (4,), device=image.device).tolist()
                    y0 = max(0, min(h - 1, y0 + offs[0]))
                    y1 = max(y0 + 1, min(h, y1 + offs[1]))
                    x0 = max(0, min(w - 1, x0 + offs[2]))
                    x1 = max(x0 + 1, min(w, x1 + offs[3]))
                prompts[b, 0, y0:y1, x0:x1] = 1.0

                step = max(1, len(nz) // 4)
                pos_coords = [(int(nz[i, 0]), int(nz[i, 1])) for i in range(0, len(nz), step)[:4]]
                self._splat_points_2d(prompts[b, 1], pos_coords, radius=2)

            if bool(bg_cand.any().item()):
                bg_nz = torch.nonzero(bg_cand, as_tuple=False)
                n_picks = min(4, len(bg_nz))
                step = max(1, len(bg_nz) // max(1, n_picks))
                neg_coords = [
                    (int(bg_nz[i, 0]), int(bg_nz[i, 1]))
                    for i in range(0, len(bg_nz), step)[:n_picks]
                ]
                self._splat_points_2d(prompts[b, 2], neg_coords, radius=2)

        return prompts

    def forward(
        self,
        x: torch.Tensor,
        gt_mask: torch.Tensor | None = None,
        prompt_bbox_jitter: int | None = None,
        prompt_trust_weight: float | None = None,
        return_coarse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        _, _, h, w = x.shape
        pad_h = (4 - h % 4) % 4
        pad_w = (4 - w % 4) % 4
        work = F.pad(x, (0, pad_w, 0, pad_h)) if (pad_h or pad_w) else x
        gt_work = (
            F.pad(gt_mask, (0, pad_w, 0, pad_h))
            if (gt_mask is not None and (pad_h or pad_w))
            else gt_mask
        )

        emb, s0 = self.image_encoder(work)
        emb_up = F.interpolate(emb, size=s0.shape[-2:], mode="bilinear", align_corners=False)
        coarse_logits = self.coarse_head(torch.cat([emb_up, s0], dim=1))

        jitter = self.default_bbox_jitter if prompt_bbox_jitter is None else int(prompt_bbox_jitter)
        trust = self.default_trust_weight if prompt_trust_weight is None else float(prompt_trust_weight)
        trust = max(0.0, min(1.0, trust))

        prompt_ch = self.build_prompt_channels(
            work,
            coarse_logits,
            gt_mask=gt_work,
            bbox_jitter=jitter,
            training=self.training,
        )
        p_emb = self.prompt_encoder(prompt_ch)
        if p_emb.shape[-2:] != emb.shape[-2:]:
            p_emb = F.interpolate(p_emb, size=emb.shape[-2:], mode="bilinear", align_corners=False)
        fused_emb = self.prompt_fuse(torch.cat([emb, p_emb], dim=1))
        fused_up = F.interpolate(fused_emb, size=s0.shape[-2:], mode="bilinear", align_corners=False)
        prompt_logits = self.mask_decoder(torch.cat([fused_up, s0], dim=1))

        fused = (1.0 - trust) * coarse_logits + trust * prompt_logits
        fused = fused[..., :h, :w]
        coarse_out = coarse_logits[..., :h, :w]
        if return_coarse:
            return fused, coarse_out
        return fused


class _SinusoidalTimeEmbedding2D(nn.Module):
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


class _ContextEncoder2D(nn.Module):
    def __init__(self, in_channels: int = 3, base_ch: int = 24) -> None:
        super().__init__()
        c0, c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8
        self.stages = nn.ModuleList(
            [
                _ResBlock2D(in_channels, c0),
                nn.Sequential(nn.MaxPool2d(2), _ResBlock2D(c0, c1)),
                nn.Sequential(nn.MaxPool2d(2), _ResBlock2D(c1, c2)),
                nn.Sequential(nn.MaxPool2d(2), _ResBlock2D(c2, c3)),
            ]
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        f0 = self.stages[0](x)
        f1 = self.stages[1](f0)
        f2 = self.stages[2](f1)
        f3 = self.stages[3](f2)
        return [f0, f1, f2, f3]


class _TimestepDenoiser2D(nn.Module):
    def __init__(self, num_classes: int, base_ch: int = 24, time_dim: int = 128) -> None:
        super().__init__()
        c0, c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8
        self.in_mask_conv = _ResBlock2D(num_classes, c0, time_dim=time_dim)
        self.enc0 = _ResBlock2D(c0 * 2, c0, time_dim=time_dim)
        self.down1 = nn.MaxPool2d(2)
        self.enc1 = _ResBlock2D(c0 + c1, c1, time_dim=time_dim)
        self.down2 = nn.MaxPool2d(2)
        self.enc2 = _ResBlock2D(c1 + c2, c2, time_dim=time_dim)
        self.down3 = nn.MaxPool2d(2)
        self.bot = _ResBlock2D(c2 + c3, c3, time_dim=time_dim)

        self.dec2 = _ResBlock2D(c3 + c2, c2, time_dim=time_dim)
        self.dec1 = _ResBlock2D(c2 + c1, c1, time_dim=time_dim)
        self.dec0 = _ResBlock2D(c1 + c0, c0, time_dim=time_dim)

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

        u2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1), t_emb)
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1), t_emb)
        u0 = F.interpolate(d1, size=e0.shape[-2:], mode="bilinear", align_corners=False)
        d0 = self.dec0(torch.cat([u0, e0], dim=1), t_emb)
        return d0


class MedSegDiff2DNet(nn.Module):
    """
    Conditional 2D Diffusion Segmentation network with curriculum timestep sampling
    (`uniform | early_low_noise_focus | hard_high_noise_focus | high_noise_topology | low_noise_boundary`),
    fast deterministic 3-step DDIM evaluation, and 2-view DDIM uncertainty sampling.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        base_ch: int = 24,
        num_timesteps: int = 100,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        del pretrained
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.num_timesteps = int(num_timesteps)
        self.ddim_steps: tuple[int, ...] = (99, 50, 10)
        self.teacher_ddim_steps: tuple[int, ...] = (99, 20)
        self._det_noise_cache: dict[tuple[Any, ...], torch.Tensor] = {}
        time_dim = base_ch * 4

        self.context_encoder = _ContextEncoder2D(in_channels=self.in_channels, base_ch=base_ch)
        self.time_embed = _SinusoidalTimeEmbedding2D(dim=64)
        self.time_mlp = nn.Sequential(
            nn.Linear(64, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.denoiser = _TimestepDenoiser2D(
            num_classes=self.num_classes, base_ch=base_ch, time_dim=time_dim
        )
        self.out_head = nn.Conv2d(base_ch, self.num_classes, kernel_size=1)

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
        m = str(mode or "uniform").lower()
        if m in ("hard_high_noise_focus", "high_noise_topology"):
            lo, hi = min(45, self.num_timesteps), min(95, self.num_timesteps)
        elif m in ("early_low_noise_focus", "low_noise_boundary"):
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
        if str(mode or "uniform").lower() != "uniform" and batch_size >= 2:
            if float(torch.rand(1).item()) < 0.5:
                anchors = tuple(a for a in (10, 20, 50, 99) if 1 <= a <= self.num_timesteps)
                if anchors:
                    t[-1] = anchors[int(torch.randint(0, len(anchors), (1,)).item())]
            else:
                t[-1] = int(torch.randint(1, self.num_timesteps + 1, (1,)).item())
        return t

    def target_to_x0(self, target: torch.Tensor) -> torch.Tensor:
        tgt_idx = target[:, 0].long() if target.ndim == 4 else target.long()
        onehot = F.one_hot(tgt_idx.clamp(0, self.num_classes - 1), num_classes=self.num_classes)
        x0 = onehot.permute(0, 3, 1, 2).float()
        return 2.0 * x0 - 1.0

    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        eps = torch.randn_like(x0) if noise is None else noise
        ab = self.alphas_cumprod[t].to(dtype=x0.dtype).view(-1, 1, 1, 1)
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
        spatial_hw: tuple[int, int],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        steps: Sequence[int] | None = None,
        init_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h, w = spatial_hw
        shape = (batch_size, self.num_classes, h, w)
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
        _, _, h, w = image.shape
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        work = F.pad(image, (0, pad_w, 0, pad_h)) if (pad_h or pad_w) else image
        ctx_feats = self.context_encoder(work)
        bsz, _, wh, ww = work.shape

        init_noise = None
        if deterministic:
            cache_key = (bsz, wh, ww, str(image.device), str(image.dtype))
            init_noise = self._det_noise_cache.get(cache_key)
            if init_noise is None:
                gen = torch.Generator(device="cpu").manual_seed(1234)
                init_noise = torch.randn(
                    (bsz, self.num_classes, wh, ww), generator=gen, dtype=torch.float32
                ).to(device=image.device, dtype=image.dtype)
                if len(self._det_noise_cache) >= 8:
                    self._det_noise_cache.pop(next(iter(self._det_noise_cache)), None)
                self._det_noise_cache[cache_key] = init_noise
        out = self._ddim_with_ctx(
            ctx_feats=ctx_feats,
            spatial_hw=(wh, ww),
            batch_size=bsz,
            device=image.device,
            dtype=image.dtype,
            steps=steps,
            init_noise=init_noise,
        )
        return out[..., :h, :w]

    @torch.no_grad()
    def ddim_sample_two_views(
        self,
        image: torch.Tensor,
        steps: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, h, w = image.shape
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        work = F.pad(image, (0, pad_w, 0, pad_h)) if (pad_h or pad_w) else image
        ctx_feats = self.context_encoder(work)
        bsz, _, wh, ww = work.shape

        n1 = torch.randn((bsz, self.num_classes, wh, ww), device=image.device, dtype=image.dtype)
        n2 = torch.randn((bsz, self.num_classes, wh, ww), device=image.device, dtype=image.dtype)
        l1 = self._ddim_with_ctx(
            ctx_feats, (wh, ww), bsz, image.device, image.dtype, steps=steps, init_noise=n1
        )[..., :h, :w]
        l2 = self._ddim_with_ctx(
            ctx_feats, (wh, ww), bsz, image.device, image.dtype, steps=steps, init_noise=n2
        )[..., :h, :w]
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
            _, _, h, w = x.shape
            pad_h = (8 - h % 8) % 8
            pad_w = (8 - w % 8) % 8
            work_x = F.pad(x, (0, pad_w, 0, pad_h)) if (pad_h or pad_w) else x
            work_xt = F.pad(x_t, (0, pad_w, 0, pad_h)) if (pad_h or pad_w) else x_t
            ctx_feats = self.context_encoder(work_x)
            out = self.denoise_from_context(ctx_feats, work_xt, t)
            return out[..., :h, :w]
        return self.ddim_sample(x, steps=self.ddim_steps, deterministic=True)


def build_2d_backbone(
    backbone: str,
    num_classes: int = 2,
    in_channels: int = 3,
    pretrained: bool = False,
    deep_supervision: bool = False,
    freeze_encoder: bool = False,
) -> nn.Module:
    """Instantiate one of the supported 2D segmentation architectures."""
    bb = str(backbone or "").strip().lower()
    in_ch = max(1, int(in_channels))
    n_cls = max(2, int(num_classes))
    if bb == "att_unet_r34":
        return AttUNetR34(
            in_channels=in_ch,
            num_classes=n_cls,
            pretrained=pretrained,
            deep_supervision=deep_supervision,
        )
    if bb == "polyp_pvt":
        return PolypPVT2D(in_channels=in_ch, num_classes=n_cls, pretrained=pretrained)
    if bb == "medsam_2d":
        return MedSAM2DNet(in_channels=in_ch, num_classes=n_cls, pretrained=pretrained)
    if bb == "medsegdiff_2d":
        return MedSegDiff2DNet(in_channels=in_ch, num_classes=n_cls, pretrained=pretrained)
    if bb == "sam2_unet":
        return SAM2UNet2D(
            in_channels=in_ch,
            num_classes=n_cls,
            pretrained=pretrained,
            deep_supervision=deep_supervision,
            freeze_encoder=freeze_encoder,
        )
    if bb == "unimatch_v2_dinov2":
        return UniMatchV2DINOv2Net(in_channels=in_ch, num_classes=n_cls, pretrained=pretrained)
    if bb == "vm_unet_2d":
        return VMUNet2D(in_channels=in_ch, num_classes=n_cls, pretrained=pretrained)
    raise ValueError(f"Unsupported 2D backbone '{backbone}', expected one of {SUPPORTED_2D_BACKBONES}")


def apply_2d_trainable_scope(network: nn.Module, backbone: str, scope: str) -> dict[str, int]:
    """
    Apply `all`, `last_encoder_and_decoder`, `decoder_and_heads`, `adapter_and_decoder`,
    or `decoder_only` cleanly across 2D architectures (including MedSAM-2D & 2025 SOTA scopes).
    """
    sc = str(scope or "all").strip().lower()
    bb = str(backbone or "").strip().lower()

    if bb in ("sam2_unet", "unimatch_v2_dinov2", "vm_unet_2d"):
        return apply_sota_2025_trainable_scope(network, bb, sc)

    if sc == "all":
        for p in network.parameters():
            p.requires_grad_(True)
        return {"trainable": sum(1 for p in network.parameters() if p.requires_grad), "frozen": 0}

    matched_any = False
    for name, param in network.named_parameters():
        low = name.lower()
        if bb == "medsam_2d":
            is_dec = any(
                tok in low for tok in ("mask_decoder", "prompt_encoder", "prompt_fuse", "coarse_head")
            )
            is_peft = any(tok in low for tok in ("adapter", "lora", "peft", "neck"))
            is_last_blk = "image_encoder.blocks.3" in low
            if sc in ("decoder_only", "decoder_and_heads"):
                keep = is_dec
            elif sc == "adapter_and_decoder":
                keep = is_dec or is_peft
            elif sc == "last_encoder_and_decoder":
                keep = is_dec or is_peft or is_last_blk
            else:
                keep = True
        elif bb == "medsegdiff_2d":
            if sc in ("decoder_only", "decoder_and_heads"):
                keep = low.startswith(("denoiser", "out_head"))
            elif sc == "last_encoder_and_decoder":
                keep = low.startswith(("denoiser", "out_head", "time_mlp", "context_encoder.stages.3"))
            else:
                keep = True
        elif bb == "polyp_pvt":
            if sc in ("decoder_only", "decoder_and_heads"):
                keep = low.startswith(("decoder", "head"))
            elif sc == "last_encoder_and_decoder":
                keep = low.startswith(
                    (
                        "decoder",
                        "head",
                        "encoder.stages.3",
                        "encoder.stages_3",
                        "encoder.patch_embed4",
                        "encoder.block4",
                        "encoder.norm4",
                    )
                )
            else:
                keep = True
        else:
            # att_unet_r34
            if sc in ("decoder_only", "decoder_and_heads"):
                keep = low.startswith(("decoder", "head", "aux_head"))
            elif sc == "last_encoder_and_decoder":
                keep = low.startswith(("decoder", "head", "aux_head", "encoder.layer4"))
            else:
                keep = True
        param.requires_grad_(bool(keep))
        if keep:
            matched_any = True

    if not matched_any:
        for p in network.parameters():
            p.requires_grad_(True)

    return {
        "trainable": sum(1 for p in network.parameters() if p.requires_grad),
        "frozen": sum(1 for p in network.parameters() if not p.requires_grad),
    }


def _fit_2d_spatial_shape(t: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    th, tw = target_hw
    ch, cw = int(t.shape[-2]), int(t.shape[-1])
    y0 = max(0, (ch - th) // 2)
    x0 = max(0, (cw - tw) // 2)
    t = t[..., y0 : y0 + min(ch, th), x0 : x0 + min(cw, tw)]
    ph = max(0, th - int(t.shape[-2]))
    pw = max(0, tw - int(t.shape[-1]))
    if ph or pw:
        t = F.pad(t, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))
    return t


def _apply_2d_augmentation(
    x: torch.Tensor,
    y: torch.Tensor | None,
    profile: str,
    rng: np.random.RandomState,
    *,
    backbone: str = "att_unet_r34",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply 2D flips, rot90, color-jitter, gamma, blur, and optional warp (guarded for prompt/diff)."""
    img = x
    lbl = y
    bb_low = str(backbone or "").lower()
    allow_warp = ("prompt" not in bb_low) and ("sam" not in bb_low) and ("diff" not in bb_low)

    for axis in (-2, -1):
        if rng.rand() < 0.5:
            img = torch.flip(img, dims=(axis,))
            if lbl is not None:
                lbl = torch.flip(lbl, dims=(axis,))

    if profile in ("light_spatial", "strong_spatial"):
        _, h, w = img.shape
        if h == w:
            k = int(rng.randint(0, 4))
            if k > 0:
                img = torch.rot90(img, k=k, dims=(-2, -1))
                if lbl is not None:
                    lbl = torch.rot90(lbl, k=k, dims=(-2, -1))
        elif rng.rand() < 0.5:
            img = torch.rot90(img, k=2, dims=(-2, -1))
            if lbl is not None:
                lbl = torch.rot90(lbl, k=2, dims=(-2, -1))

    if profile == "strong_spatial":
        scale = float(rng.uniform(0.88, 1.12))
        if abs(scale - 1.0) > 0.03:
            _, h, w = img.shape
            sh = max(16, int(round(h * scale)))
            sw = max(16, int(round(w * scale)))
            img_b = F.interpolate(img.unsqueeze(0), size=(sh, sw), mode="bilinear", align_corners=False)
            img = _fit_2d_spatial_shape(img_b[0], (h, w))
            if lbl is not None:
                lbl_b = F.interpolate(lbl.unsqueeze(0).unsqueeze(0).float(), size=(sh, sw), mode="nearest")
                lbl = _fit_2d_spatial_shape(lbl_b[0, 0], (h, w)).long()

    if profile in ("light_spatial", "strong_spatial") and allow_warp and rng.rand() < 0.30:
        _, h, w = img.shape
        if h >= 8 and w >= 8:
            disp_np = rng.randn(1, 2, 4, 4).astype(np.float32) * 0.04
            disp = F.interpolate(
                torch.from_numpy(disp_np).to(device=img.device),
                size=(h, w),
                mode="bilinear",
                align_corners=True,
            ).permute(0, 2, 3, 1)
            ident = F.affine_grid(
                torch.eye(2, 3, device=img.device, dtype=torch.float32).unsqueeze(0),
                size=(1, 1, h, w),
                align_corners=False,
            )
            grid = (ident + disp).clamp(-1.0, 1.0)
            img = F.grid_sample(
                img.unsqueeze(0).float(), grid, mode="bilinear", padding_mode="border", align_corners=False
            )[0].to(dtype=img.dtype)
            if lbl is not None:
                lbl = F.grid_sample(
                    lbl.unsqueeze(0).unsqueeze(0).float(),
                    grid,
                    mode="nearest",
                    padding_mode="border",
                    align_corners=False,
                )[0, 0].long()

    if profile in ("strong_contrast", "strong_spatial"):
        # Color jitter: brightness, contrast, per-channel RGB gain
        ch_gains = torch.from_numpy(rng.uniform(0.88, 1.12, size=(img.shape[0], 1, 1)).astype(np.float32)).to(
            img.device
        )
        shift = float(rng.uniform(-0.08, 0.08))
        img = img * ch_gains + shift
        if rng.rand() < 0.40:
            gamma = float(rng.uniform(0.75, 1.40))
            lo = img.amin(dim=(-2, -1), keepdim=True)
            hi = img.amax(dim=(-2, -1), keepdim=True)
            span = (hi - lo).clamp_min(1e-5)
            norm = ((img - lo) / span).clamp(0.0, 1.0)
            img = lo + norm.pow(gamma) * span
        if rng.rand() < 0.25:
            # Mild 3x3 spatial blur
            img = F.avg_pool2d(img.unsqueeze(0), kernel_size=3, stride=1, padding=1)[0]
        if rng.rand() < 0.30:
            noise_np = rng.normal(0.0, 0.03, size=tuple(img.shape)).astype(np.float32)
            img = img + torch.from_numpy(noise_np).to(device=img.device)
        img = img.clamp(0.0, 1.0) if float(img.min()) >= -0.2 and float(img.max()) <= 1.2 else img
    else:
        img = img * float(rng.uniform(0.95, 1.05))

    return img, lbl


def generate_2d_bcp_box_mask(
    spatial_shape: Sequence[int],
    area_ratio: float = 0.33,
    batch_size: int = 1,
    device: Any = None,
    rng: np.random.RandomState | None = None,
) -> torch.Tensor:
    """Generate binary 2D Bidirectional Copy-Paste box mask(s) of shape `(B, 1, H, W)`."""
    if len(spatial_shape) == 4:
        batch_size = int(spatial_shape[0])
        h, w = int(spatial_shape[2]), int(spatial_shape[3])
    elif len(spatial_shape) == 2:
        h, w = int(spatial_shape[0]), int(spatial_shape[1])
    else:
        raise ValueError(f"Expected 2D (H,W) or 4D (B,C,H,W) shape, got {spatial_shape}")

    mask = torch.zeros((batch_size, 1, h, w), dtype=torch.float32, device=device)
    ratio = max(0.0, min(1.0, float(area_ratio)))
    if ratio <= 0.0:
        return mask
    if ratio >= 1.0:
        return torch.ones_like(mask)

    lin = math.sqrt(ratio)
    bh = max(1, min(h, int(round(h * lin))))
    bw = max(1, min(w, int(round(w * lin))))
    for b in range(batch_size):
        if rng is not None:
            y0 = int(rng.randint(0, max(1, h - bh + 1)))
            x0 = int(rng.randint(0, max(1, w - bw + 1)))
        else:
            y0 = int(torch.randint(0, max(1, h - bh + 1), (1,)).item())
            x0 = int(torch.randint(0, max(1, w - bw + 1), (1,)).item())
        mask[b, 0, y0 : y0 + bh, x0 : x0 + bw] = 1.0
    return mask


def _apply_2d_strong_perturbation(
    x: torch.Tensor,
    rng: np.random.RandomState | None = None,
) -> torch.Tensor:
    out = x.clone().float()
    bsz, _, h, w = out.shape
    for b in range(bsz):
        sample = out[b]
        s_min = sample.amin(dim=(-2, -1), keepdim=True)
        s_max = sample.amax(dim=(-2, -1), keepdim=True)
        span = (s_max - s_min).clamp_min(1e-5)
        gamma = float(rng.uniform(0.75, 1.35)) if rng is not None else float(0.75 + 0.60 * torch.rand(1).item())
        contrast = float(rng.uniform(0.85, 1.15)) if rng is not None else float(0.85 + 0.30 * torch.rand(1).item())
        cut_ratio = float(rng.uniform(0.10, 0.20)) if rng is not None else float(0.10 + 0.10 * torch.rand(1).item())

        norm = ((sample - s_min) / span).clamp(0.0, 1.0)
        sample = norm.pow(gamma) * span + s_min
        mean = sample.mean(dim=(-2, -1), keepdim=True)
        sample = (sample - mean) * contrast + mean
        if rng is not None:
            noise = torch.from_numpy(rng.normal(0.0, 0.03, size=tuple(sample.shape)).astype(np.float32)).to(
                sample.device
            )
        else:
            noise = torch.randn_like(sample) * 0.03
        sample = sample + noise

        ch = max(1, min(h // 3, int(round(h * cut_ratio))))
        cw = max(1, min(w // 3, int(round(w * cut_ratio))))
        if h > ch and w > cw:
            y0 = int(rng.randint(0, h - ch + 1)) if rng is not None else int(torch.randint(0, h - ch + 1, (1,)).item())
            x0 = int(rng.randint(0, w - cw + 1)) if rng is not None else int(torch.randint(0, w - cw + 1, (1,)).item())
            sample[:, y0 : y0 + ch, x0 : x0 + cw] = mean.expand(-1, ch, cw)
        out[b] = sample
    return out.to(dtype=x.dtype)


def build_2d_bcp_or_strong_ssl_batch(
    x_l: torch.Tensor,
    y_l: torch.Tensor,
    x_u: torch.Tensor,
    pseudo_y_u: torch.Tensor,
    reliability_u: torch.Tensor,
    bcp_prob: float = 0.5,
    rng: np.random.RandomState | None = None,
    area_ratio: float = 0.33,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build either 2D Bidirectional Copy-Paste (CutMix) batch or strongly perturbed SSL batch."""
    y_l_idx = y_l[:, 0].long() if y_l.ndim == x_l.ndim else y_l.long()
    pu_idx = pseudo_y_u[:, 0].long() if pseudo_y_u.ndim == x_u.ndim else pseudo_y_u.long()
    ru = reliability_u[:, 0].float() if reliability_u.ndim == x_u.ndim else reliability_u.float()

    draw = float(rng.rand()) if rng is not None else float(torch.rand(1).item())
    use_bcp = float(bcp_prob) > 0.0 and draw < float(bcp_prob)
    if not use_bcp:
        return _apply_2d_strong_perturbation(x_u, rng=rng), pu_idx, ru

    bsz = min(int(x_l.shape[0]), int(x_u.shape[0]))
    xl, yl = x_l[:bsz], y_l_idx[:bsz]
    xu, pu, rel_u = x_u[:bsz], pu_idx[:bsz], ru[:bsz]

    mask = generate_2d_bcp_box_mask(
        (int(xl.shape[2]), int(xl.shape[3])),
        area_ratio=area_ratio,
        batch_size=bsz,
        device=xl.device,
        rng=rng,
    ).to(dtype=xl.dtype)
    mask_2d = mask[:, 0] > 0.5

    x_mix = torch.empty_like(xl)
    y_mix = torch.empty_like(yl)
    w_mix = torch.empty_like(rel_u, dtype=torch.float32)

    for b in range(bsz):
        if bsz >= 2:
            l_inside = b < (bsz // 2)
        else:
            coin = float(rng.rand()) if rng is not None else float(torch.rand(1).item())
            l_inside = coin < 0.5
        m_sp = mask[b]
        m_b = mask_2d[b]
        if l_inside:
            x_mix[b] = m_sp * xl[b] + (1.0 - m_sp) * xu[b]
            y_mix[b] = torch.where(m_b, yl[b], pu[b])
            w_mix[b] = torch.where(m_b, torch.ones_like(rel_u[b]), rel_u[b])
        else:
            x_mix[b] = (1.0 - m_sp) * xl[b] + m_sp * xu[b]
            y_mix[b] = torch.where(m_b, pu[b], yl[b])
            w_mix[b] = torch.where(m_b, rel_u[b], torch.ones_like(rel_u[b]))
    return x_mix, y_mix, w_mix


def _to_2d_chw_tensor_impl(img_np: np.ndarray, expected_channels: int) -> torch.Tensor:
    arr = np.ascontiguousarray(img_np, dtype=np.float32)
    if arr.ndim == 2:
        img_t = torch.from_numpy(arr).unsqueeze(0)
    elif arr.ndim == 3:
        if arr.shape[0] == expected_channels:
            img_t = torch.from_numpy(arr)
        elif arr.shape[-1] == expected_channels:
            img_t = torch.from_numpy(np.transpose(arr, (2, 0, 1)))
        else:
            img_t = torch.from_numpy(arr)
    else:
        raise ValueError(f"Expected 2D (H,W) or 3D (C,H,W) image array, got shape {arr.shape}")
    if int(img_t.shape[0]) == 1 and expected_channels == 3:
        img_t = img_t.repeat(3, 1, 1)
    if int(img_t.shape[0]) != int(expected_channels):
        raise ValueError(
            f"Channel count mismatch: model expects in_channels={expected_channels}, got shape {arr.shape}"
        )
    return img_t


def _align_2d_sample_tensors(
    img_t: torch.Tensor,
    lbl_t: torch.Tensor | None,
    patch_size: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if tuple(img_t.shape[-2:]) != tuple(patch_size):
        img_t = F.interpolate(
            img_t.unsqueeze(0), size=patch_size, mode="bilinear", align_corners=False
        )[0]
        if lbl_t is not None:
            lbl_t = F.interpolate(
                lbl_t.unsqueeze(0).unsqueeze(0).float(), size=patch_size, mode="nearest"
            )[0, 0].long()
    return img_t, lbl_t


class _WorkerPatchDataset2D(Dataset):
    """Picklable multi-worker 2D patch + augmentation dataset for Windows/Linux/Colab DataLoader."""

    def __init__(
        self,
        dataset: Any,
        *,
        is_labeled: bool,
        in_channels: int,
        patch_size: tuple[int, int],
        backbone: str,
        augmentation_profile: str,
        class_id_to_name: dict[int, str],
        class_sampling_weights: dict[str, float],
        base_seed: int,
    ) -> None:
        self.dataset = dataset
        self.case_ids = list(dataset.case_ids)
        self.is_labeled = bool(is_labeled)
        self.in_channels = int(in_channels)
        self.patch_size = (int(patch_size[0]), int(patch_size[1]))
        self.backbone = str(backbone)
        self.augmentation_profile = str(augmentation_profile or "default")
        self.class_id_to_name = dict(class_id_to_name)
        self.class_sampling_weights = dict(class_sampling_weights)
        self.base_seed = int(base_seed)
        self._rng: np.random.RandomState | None = None

    def _get_rng(self) -> np.random.RandomState:
        if self._rng is None:
            w_info = torch.utils.data.get_worker_info()
            w_id = int(w_info.id) if w_info is not None else 0
            seed_val = (int(torch.initial_seed()) + self.base_seed + w_id * 1009) % (2**31 - 1)
            self._rng = np.random.RandomState(int(seed_val))
        return self._rng

    def __len__(self) -> int:
        return len(self.case_ids)

    def __getitem__(self, index: int) -> tuple[Any, ...]:
        rng = self._get_rng()
        cid = self.case_ids[int(index) % max(1, len(self.case_ids))]
        if not self.is_labeled:
            img_np, lbl_np = self.dataset.sample_patch(
                cid,
                patch_size=self.patch_size,
                rng=rng,
                force_fg=False,
                target_class=None,
            )
            if lbl_np is not None:
                raise RuntimeError("Unlabeled dataset returned non-None label!")
            img_t = _to_2d_chw_tensor_impl(img_np, self.in_channels)
            img_t, _ = _align_2d_sample_tensors(img_t, None, self.patch_size)
            img_t, _ = _apply_2d_augmentation(img_t, None, "default", rng, backbone=self.backbone)
            return img_t, cid

        force_fg = bool(rng.rand() < 0.78)
        target_cls: int | None = None
        if force_fg and hasattr(self.dataset, "eligible_foreground_classes"):
            eligible = self.dataset.eligible_foreground_classes(cid)
            if eligible:
                if self.class_sampling_weights:
                    raw_w = np.array(
                        [
                            float(self.class_sampling_weights.get(self.class_id_to_name.get(int(c), ""), 1.0))
                            for c in eligible
                        ],
                        dtype=np.float64,
                    )
                    raw_w = np.clip(raw_w, 1e-6, None)
                    raw_w = raw_w / raw_w.sum()
                    target_cls = int(rng.choice(eligible, p=raw_w))
                else:
                    target_cls = int(rng.choice(eligible))
        img_np, lbl_np = self.dataset.sample_patch(
            cid,
            patch_size=self.patch_size,
            rng=rng,
            force_fg=force_fg,
            target_class=target_cls,
        )
        assert lbl_np is not None
        img_t = _to_2d_chw_tensor_impl(img_np, self.in_channels)
        lbl_t = torch.from_numpy(np.ascontiguousarray(lbl_np)).long()
        img_t, lbl_t = _align_2d_sample_tensors(img_t, lbl_t, self.patch_size)
        img_t, lbl_t = _apply_2d_augmentation(
            img_t, lbl_t, self.augmentation_profile, rng, backbone=self.backbone
        )
        assert lbl_t is not None
        return img_t, lbl_t, cid


class Vision2DTrainerAdapter(BaseTrainerAdapter):
    """
    Unified 2D Trainer Adapter supporting legacy (`att_unet_r34`, `polyp_pvt`, `medsam_2d`, `medsegdiff_2d`)
    and 2025-2026 (`sam2_unet`, `unimatch_v2_dinov2`, `vm_unet_2d`) backbones with AMP (CUDA bf16/fp16),
    BCP / UniMatch V2 / AD-MT SSL engines, KL retention, deep supervision, and mirror TTA.
    """

    def __init__(
        self,
        backbone: str = "att_unet_r34",
        labeled_dataset: Any = None,
        unlabeled_dataset: Any | None = None,
        control_dev_dataset: Any = None,
        sealed_test_dataset: Any | None = None,
        num_classes: int = 2,
        class_id_to_name: dict[int, str] | None = None,
        patch_size: tuple[int, int] | Sequence[int] = (256, 256),
        batch_size: int = 8,
        base_lr: float = 3e-4,
        device: str | torch.device | None = None,
        seed: int = 1234,
        spacing_mm: Sequence[float] = (1.0, 1.0),
        in_channels: int | None = None,
        pretrained: bool = False,
        deep_supervision: bool = False,
        enable_mirror_tta: bool = False,
        eval_at_original_size: bool = False,
        ssl_engine: str = "bcp",
        ad_mt_min_switch: int = 8,
        ad_mt_max_switch: int = 20,
        encoder_lr_mult: float = 1.0,
        lr_warmup_steps: int = 0,
        weight_decay: float = 1e-4,
        freeze_encoder: bool = False,
        num_workers: int = 0,
        pin_memory: bool | None = None,
        persistent_workers: bool | None = None,
        prefetch_factor: int = 2,
        lr_scheduler: str = "poly",
        **extra_kwargs: Any,
    ) -> None:
        del extra_kwargs
        bb = str(backbone or "").strip().lower()
        if bb not in SUPPORTED_2D_BACKBONES:
            raise ValueError(f"Unsupported 2D backbone '{backbone}', expected one of {SUPPORTED_2D_BACKBONES}")
        eng = str(ssl_engine or "bcp").strip().lower()
        if eng not in SUPPORTED_2D_SSL_ENGINES:
            raise ValueError(
                f"Unsupported 2D ssl_engine '{ssl_engine}', expected one of {SUPPORTED_2D_SSL_ENGINES}"
            )
        if unlabeled_dataset is not None and not unlabeled_dataset.is_unlabeled:
            raise ValueError("unlabeled_dataset MUST have is_unlabeled=True to prevent label leakage")

        self.backbone = bb
        self.ssl_engine = eng
        self.ad_mt_min_switch = max(1, int(ad_mt_min_switch))
        self.ad_mt_max_switch = max(self.ad_mt_min_switch, int(ad_mt_max_switch))
        self.seed = int(seed)
        self._ad_mt_seed = int(seed)
        self.labeled_dataset = labeled_dataset
        self.unlabeled_dataset = unlabeled_dataset
        self.control_dev_dataset = control_dev_dataset
        self.sealed_test_dataset = sealed_test_dataset
        self.num_classes = max(2, int(num_classes))
        if class_id_to_name is not None:
            self.class_id_to_name = dict(class_id_to_name)
        elif self.num_classes == 2:
            self.class_id_to_name = {1: "Foreground"}
        else:
            self.class_id_to_name = {cid: f"Class_{cid}" for cid in range(1, self.num_classes)}

        self.in_channels = max(
            1,
            int(
                in_channels
                if in_channels is not None
                else (getattr(labeled_dataset, "in_channels", 3) or 3)
            ),
        )
        p_seq = tuple(int(v) for v in patch_size)
        self.patch_size: tuple[int, int] = (p_seq[-2], p_seq[-1]) if len(p_seq) >= 2 else (256, 256)
        self.batch_size = max(1, int(batch_size))
        self.base_lr = float(base_lr)
        self.encoder_lr_mult = float(encoder_lr_mult)
        self.lr_warmup_steps = max(0, int(lr_warmup_steps))
        self.weight_decay = float(weight_decay)
        self.freeze_encoder = bool(freeze_encoder)
        sp_seq = tuple(float(v) for v in spacing_mm)
        self.spacing_mm: tuple[float, float] = (sp_seq[-2], sp_seq[-1]) if len(sp_seq) >= 2 else (1.0, 1.0)
        self.pretrained = bool(pretrained)
        self.deep_supervision = bool(deep_supervision)
        # Diffusion eval uses deterministic DDIM; disable mirror TTA automatically for diffusion
        self.enable_mirror_tta = bool(enable_mirror_tta) and ("diff" not in self.backbone)
        self.eval_at_original_size = bool(eval_at_original_size)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        self.rng = np.random.RandomState(int(seed))
        torch.manual_seed(int(seed))

        self.network: nn.Module = build_2d_backbone(
            backbone=self.backbone,
            num_classes=self.num_classes,
            in_channels=self.in_channels,
            pretrained=self.pretrained,
            deep_supervision=self.deep_supervision,
            freeze_encoder=self.freeze_encoder,
        ).to(self.device)

        if self.freeze_encoder:
            freeze_scope = (
                "adapter_and_decoder"
                if self.backbone in ("sam2_unet", "medsam_2d")
                else "decoder_and_heads"
            )
            apply_2d_trainable_scope(self.network, self.backbone, freeze_scope)

        self.ds_aux_head: nn.Conv2d | None = None
        if self.deep_supervision and not hasattr(self.network, "forward_with_aux"):
            self.ds_aux_head = nn.Conv2d(self.num_classes, self.num_classes, kernel_size=1).to(
                self.device
            )

        enc_params = [p for n, p in self.network.named_parameters() if n.startswith("encoder.")]
        head_params = [p for n, p in self.network.named_parameters() if not n.startswith("encoder.")]
        if self.ds_aux_head is not None:
            head_params.extend(list(self.ds_aux_head.parameters()))
        param_groups: list[dict[str, Any]] = []
        if enc_params:
            param_groups.append(
                {
                    "params": enc_params,
                    "lr": self.base_lr * self.encoder_lr_mult,
                    "lr_mult": self.encoder_lr_mult,
                }
            )
        if head_params:
            param_groups.append(
                {
                    "params": head_params,
                    "lr": self.base_lr,
                    "lr_mult": 1.0,
                }
            )
        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=self.base_lr,
            weight_decay=self.weight_decay,
        )

        self._use_bf16 = bool(
            self.device.type == "cuda"
            and hasattr(torch.cuda, "is_bf16_supported")
            and torch.cuda.is_bf16_supported()
        )
        self._use_fp16_scaler = bool(self.device.type == "cuda" and not self._use_bf16)
        self.scaler = (
            torch.amp.GradScaler("cuda", enabled=True)
            if self._use_fp16_scaler and hasattr(torch, "amp")
            else None
        )

        self.total_steps = 1200
        self.optimizer_steps_executed = 0
        self.ssl_steps_executed = 0
        self.policy_config = PolicyRuntimeConfig(policy_version=0)
        self.case_hardness_scores: dict[str, float] = {}
        self.teacher_network: nn.Module | None = None
        self.ad_mt_manager: ADMTManager | None = None
        self.ref_anchor_network: nn.Module | None = None
        self._ref_anchor_ckpt_path: str | None = None

        sched = str(lr_scheduler or "poly").strip().lower()
        if sched not in ("poly", "cosine"):
            raise ValueError(f"Unsupported lr_scheduler '{lr_scheduler}', expected 'poly' or 'cosine'")
        self.lr_scheduler = sched
        self.num_workers = max(0, int(num_workers))
        cuda_avail = bool(self.device.type == "cuda" and torch.cuda.is_available())
        self.pin_memory = bool(cuda_avail if pin_memory is None else (pin_memory and cuda_avail))
        self.persistent_workers = (
            bool(self.num_workers > 0)
            if persistent_workers is None
            else bool(persistent_workers and self.num_workers > 0)
        )
        self.prefetch_factor = max(1, int(prefetch_factor))
        self._labeled_loader: DataLoader | None = None
        self._labeled_iter: Any = None
        self._labeled_loader_sig: Any = None
        self._unlabeled_loader: DataLoader | None = None
        self._unlabeled_iter: Any = None

    def configure_total_steps(self, max_steps: int) -> int:
        self.total_steps = max(1, int(max_steps))
        return self.total_steps

    def _current_lr(self) -> float:
        if self.lr_warmup_steps > 0 and self.optimizer_steps_executed < self.lr_warmup_steps:
            warmup_factor = float(self.optimizer_steps_executed + 1) / float(self.lr_warmup_steps)
            return float(self.base_lr * warmup_factor * float(self.policy_config.lr_scale))
        if self.lr_scheduler == "cosine":
            progress = min(1.0, float(self.optimizer_steps_executed) / float(max(1, self.total_steps)))
            decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        else:
            progress = min(0.99, float(self.optimizer_steps_executed) / float(max(1, self.total_steps)))
            decay = (1.0 - progress) ** 0.9
        return float(self.base_lr * max(0.01, decay) * float(self.policy_config.lr_scale))

    def _sync_optimizer_lr(self) -> None:
        base_step_lr = self._current_lr()
        for pg in self.optimizer.param_groups:
            pg["lr"] = base_step_lr * float(pg.get("lr_mult", 1.0))

    def _amp_context(self):
        if self.device.type == "cuda" and hasattr(torch, "amp"):
            amp_dtype = torch.bfloat16 if self._use_bf16 else torch.float16
            return torch.amp.autocast("cuda", dtype=amp_dtype)
        return contextlib.nullcontext()

    def _ensure_teacher_network(self) -> None:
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
            if self.policy_config.ssl_enabled and "ema_network_weights" in ckpt
            else ckpt.get("network_state_dict", ckpt)
        )
        ref_net = copy.deepcopy(self.network)
        ref_net.load_state_dict(weights)
        ref_net = ref_net.to(self.device)
        ref_net.eval()
        for p in ref_net.parameters():
            p.requires_grad_(False)
        self.ref_anchor_network = ref_net

    def apply_policy(
        self,
        policy_cfg: PolicyRuntimeConfig,
        case_hardness: dict[str, float] | None = None,
    ) -> None:
        self.policy_config = policy_cfg
        if case_hardness is not None:
            self.case_hardness_scores = dict(case_hardness)
        scope_to_apply = str(policy_cfg.trainable_scope or "all")
        if self.freeze_encoder and scope_to_apply.strip().lower() == "all":
            scope_to_apply = (
                "adapter_and_decoder"
                if self.backbone in ("sam2_unet", "medsam_2d")
                else "decoder_and_heads"
            )
        apply_2d_trainable_scope(self.network, self.backbone, scope_to_apply)
        if self.ds_aux_head is not None:
            for p in self.ds_aux_head.parameters():
                p.requires_grad_(True)
        if isinstance(self.network, MedSAM2DNet):
            self.network.default_bbox_jitter = int(policy_cfg.prompt_bbox_jitter)
            self.network.default_trust_weight = float(policy_cfg.prompt_trust_weight)
        if policy_cfg.ssl_enabled:
            self._ensure_teacher_network()
            if self.ad_mt_manager is not None:
                self.ad_mt_manager.ema_decay = float(policy_cfg.ema_decay)
            if isinstance(self.teacher_network, MedSAM2DNet):
                self.teacher_network.default_bbox_jitter = 0
                self.teacher_network.default_trust_weight = float(policy_cfg.prompt_trust_weight)
        self._sync_optimizer_lr()

    @staticmethod
    def _to_2d_chw_tensor(img_np: np.ndarray, expected_channels: int) -> torch.Tensor:
        return _to_2d_chw_tensor_impl(img_np, expected_channels)

    def _align_tensor_2d(
        self,
        img_t: torch.Tensor,
        lbl_t: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return _align_2d_sample_tensors(img_t, lbl_t, self.patch_size)

    @staticmethod
    def _close_loader_handle(loader: DataLoader | None, iterator: Any) -> None:
        if iterator is not None:
            shutdown_fn = getattr(iterator, "_shutdown_workers", None)
            if callable(shutdown_fn):
                with contextlib.suppress(Exception):
                    shutdown_fn()
        del iterator, loader

    def _ensure_labeled_dataloader(self) -> DataLoader | None:
        if self.num_workers <= 0 or self.labeled_dataset is None or len(self.labeled_dataset) == 0:
            return None
        keys = list(self.labeled_dataset.case_ids)
        probs = compute_case_sampling_probs(keys, self.case_hardness_scores, self.policy_config)
        cls_weights = dict(getattr(self.policy_config, "target_class_weights", {}) or {})
        aug_profile = str(getattr(self.policy_config, "augmentation_profile", "default") or "default")
        probs_sig = tuple(round(float(x), 6) for x in probs) if probs is not None else None
        sig = (
            aug_profile,
            tuple(sorted((str(k), round(float(v), 6)) for k, v in cls_weights.items())),
            probs_sig,
            len(keys),
        )
        if self._labeled_loader is not None and self._labeled_loader_sig == sig:
            return self._labeled_loader

        self._close_loader_handle(self._labeled_loader, self._labeled_iter)
        self._labeled_loader = None
        self._labeled_iter = None

        ds = _WorkerPatchDataset2D(
            self.labeled_dataset,
            is_labeled=True,
            in_channels=self.in_channels,
            patch_size=self.patch_size,
            backbone=self.backbone,
            augmentation_profile=aug_profile,
            class_id_to_name=self.class_id_to_name,
            class_sampling_weights=cls_weights,
            base_seed=int(self.seed) + int(self.optimizer_steps_executed),
        )
        epoch_samples = max(self.batch_size * 256, len(keys))
        if probs is not None:
            sampler: Any = WeightedRandomSampler(
                weights=torch.as_tensor(probs, dtype=torch.double),
                num_samples=epoch_samples,
                replacement=True,
            )
        else:
            sampler = RandomSampler(ds, replacement=True, num_samples=epoch_samples)
        loader_kwargs: dict[str, Any] = {
            "batch_size": self.batch_size,
            "sampler": sampler,
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "persistent_workers": self.persistent_workers,
            "drop_last": True,
        }
        if self.num_workers > 0:
            loader_kwargs["prefetch_factor"] = self.prefetch_factor
        self._labeled_loader = DataLoader(ds, **loader_kwargs)
        self._labeled_iter = iter(self._labeled_loader)
        self._labeled_loader_sig = sig
        return self._labeled_loader

    def _ensure_unlabeled_dataloader(self) -> DataLoader | None:
        if (
            self.num_workers <= 0
            or self.unlabeled_dataset is None
            or len(self.unlabeled_dataset) == 0
        ):
            return None
        if self._unlabeled_loader is not None:
            return self._unlabeled_loader
        keys = list(self.unlabeled_dataset.case_ids)
        ds = _WorkerPatchDataset2D(
            self.unlabeled_dataset,
            is_labeled=False,
            in_channels=self.in_channels,
            patch_size=self.patch_size,
            backbone=self.backbone,
            augmentation_profile="default",
            class_id_to_name=self.class_id_to_name,
            class_sampling_weights={},
            base_seed=int(self.seed) + 5003,
        )
        epoch_samples = max(self.batch_size * 256, len(keys))
        sampler = RandomSampler(ds, replacement=True, num_samples=epoch_samples)
        loader_kwargs: dict[str, Any] = {
            "batch_size": self.batch_size,
            "sampler": sampler,
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "persistent_workers": self.persistent_workers,
            "drop_last": True,
        }
        if self.num_workers > 0:
            loader_kwargs["prefetch_factor"] = self.prefetch_factor
        self._unlabeled_loader = DataLoader(ds, **loader_kwargs)
        self._unlabeled_iter = iter(self._unlabeled_loader)
        return self._unlabeled_loader

    def _sample_labeled_batch(self) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        if self.num_workers > 0:
            loader = self._ensure_labeled_dataloader()
            if loader is not None:
                if self._labeled_iter is None:
                    self._labeled_iter = iter(loader)
                try:
                    imgs_b, lbls_b, keys_b = next(self._labeled_iter)
                except StopIteration:
                    self._labeled_iter = iter(loader)
                    imgs_b, lbls_b, keys_b = next(self._labeled_iter)
                return (
                    imgs_b.to(self.device, non_blocking=self.pin_memory),
                    lbls_b.to(self.device, non_blocking=self.pin_memory),
                    [str(k) for k in keys_b],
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
            if force_fg and hasattr(self.labeled_dataset, "eligible_foreground_classes"):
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
            img_t = self._to_2d_chw_tensor(img_np, self.in_channels)
            lbl_t = torch.from_numpy(np.ascontiguousarray(lbl_np)).long()
            img_t, lbl_t = self._align_tensor_2d(img_t, lbl_t)
            img_t, lbl_t = _apply_2d_augmentation(
                img_t, lbl_t, self.policy_config.augmentation_profile, self.rng, backbone=self.backbone
            )
            assert lbl_t is not None
            imgs.append(img_t)
            lbls.append(lbl_t)

        return (
            torch.stack(imgs, dim=0).to(self.device, non_blocking=True),
            torch.stack(lbls, dim=0).to(self.device, non_blocking=True),
            chosen_keys,
        )

    def _sample_unlabeled_batch(self) -> tuple[torch.Tensor, list[str]] | None:
        if self.unlabeled_dataset is None or len(self.unlabeled_dataset) == 0:
            return None
        if self.num_workers > 0:
            loader = self._ensure_unlabeled_dataloader()
            if loader is not None:
                if self._unlabeled_iter is None:
                    self._unlabeled_iter = iter(loader)
                try:
                    imgs_b, keys_b = next(self._unlabeled_iter)
                except StopIteration:
                    self._unlabeled_iter = iter(loader)
                    imgs_b, keys_b = next(self._unlabeled_iter)
                return imgs_b.to(self.device, non_blocking=self.pin_memory), [str(k) for k in keys_b]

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
            img_t = self._to_2d_chw_tensor(img_np, self.in_channels)
            img_t, _ = self._align_tensor_2d(img_t, None)
            img_t, _ = _apply_2d_augmentation(img_t, None, "default", self.rng, backbone=self.backbone)
            imgs.append(img_t)
        return torch.stack(imgs, dim=0).to(self.device, non_blocking=True), chosen_keys

    def _compute_supervised_loss(self, logits: torch.Tensor, target_idx: torch.Tensor) -> torch.Tensor:
        logits_f32 = logits.float()
        if self.policy_config.policy_version > 0:
            cw_full = torch.ones((self.num_classes,), device=logits_f32.device, dtype=torch.float32)
            for cid in range(1, self.num_classes):
                cname = self.class_id_to_name.get(cid, "")
                cw_full[cid] = float(self.policy_config.class_loss_weights.get(cname, 1.0))
        else:
            cw_full = torch.ones((self.num_classes,), device=logits_f32.device, dtype=torch.float32)

        ce_loss = F.cross_entropy(logits_f32, target_idx, weight=cw_full)
        probs = torch.softmax(logits_f32, dim=1)
        tgt_oh = F.one_hot(target_idx.clamp(0, self.num_classes - 1), num_classes=self.num_classes)
        tgt_oh = tgt_oh.permute(0, 3, 1, 2).float()

        p_fg = probs[:, 1:]
        g_fg = tgt_oh[:, 1:]
        inter = (p_fg * g_fg).sum(dim=(0, 2, 3))
        denom = (p_fg + g_fg).sum(dim=(0, 2, 3))
        present = g_fg.sum(dim=(0, 2, 3)) > 0
        if bool(present.any()):
            dice_c = (2.0 * inter[present] + 1.0) / (denom[present] + 1.0)
            w_p = cw_full[1:][present]
            dice_loss = ((1.0 - dice_c) * w_p).sum() / w_p.sum().clamp_min(1e-6)
        else:
            dice_loss = logits_f32.sum() * 0.0

        total = 0.5 * ce_loss + 0.5 * dice_loss
        if self.policy_config.policy_version > 0 and self.policy_config.boundary_emphasis_weight > 0.0:
            b_loss = compute_foreground_protected_boundary_loss(logits_f32, target_idx, probs=probs)
            total = total + float(self.policy_config.boundary_emphasis_weight) * 0.2 * b_loss
        return total

    def _class_weight_vector(self, device: torch.device) -> torch.Tensor:
        cw = torch.ones((self.num_classes,), device=device, dtype=torch.float32)
        for cid in range(1, self.num_classes):
            cname = self.class_id_to_name.get(cid, "")
            cw[cid] = float(self.policy_config.class_loss_weights.get(cname, 1.0))
        return cw

    def _backward_step(self, loss: torch.Tensor) -> None:
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

    def run_segment(self, num_steps: int) -> dict[str, Any]:
        if self.labeled_dataset is None:
            raise RuntimeError("Vision2DTrainerAdapter requires `labeled_dataset` to run training")

        self.network.train()
        if self.policy_config.ssl_enabled:
            self._ensure_teacher_network()
        if self.policy_config.retain_kl_weight > 0.0 and self._ref_anchor_ckpt_path:
            self.set_ref_anchor_checkpoint(self._ref_anchor_ckpt_path)

        losses: list[float] = []
        case_exposure_counts: dict[str, int] = {}
        unlabeled_case_counts: dict[str, int] = {}
        step_tels: list[dict[str, Any]] = []
        seen_policy_versions = {int(self.policy_config.policy_version)}

        use_ssl_flag = (
            self.policy_config.ssl_enabled
            and self.unlabeled_dataset is not None
            and len(self.unlabeled_dataset) > 0
            and self.policy_config.unlabeled_consistency_weight > 0.0
            and (self.teacher_network is not None or self.ad_mt_manager is not None)
        )
        aux_coarse_w = 0.5
        stage_val = getattr(self.policy_config, "stage", "adaptive_training")
        ds_aux_w = 0.25 if stage_val == "targeted_refinement" else 0.5

        for _ in range(int(num_steps)):
            self._sync_optimizer_lr()
            x_l, y_l, l_keys = self._sample_labeled_batch()
            for k in l_keys:
                case_exposure_counts[k] = case_exposure_counts.get(k, 0) + 1

            step_tel: dict[str, Any] = {}
            x_ssl = target_ssl = weight_ssl = None
            x_u = x_s1 = x_s2 = pseudo_y_u = reliability_u = ta_logits = tb_logits = None
            amp_ctx = self._amp_context()

            if use_ssl_flag:
                u_sample = self._sample_unlabeled_batch()
                if u_sample is not None:
                    x_u, u_keys = u_sample
                    for uk in u_keys:
                        unlabeled_case_counts[uk] = unlabeled_case_counts.get(uk, 0) + 1

                    if self.ssl_engine == "ad_mt":
                        if self.ad_mt_manager is None:
                            self._ensure_teacher_network()
                        assert self.ad_mt_manager is not None
                        self.ad_mt_manager.teacher_a.eval()
                        self.ad_mt_manager.teacher_b.eval()
                        with torch.no_grad(), amp_ctx:
                            ta_logits = self.ad_mt_manager.teacher_a(x_u)
                            tb_logits = self.ad_mt_manager.teacher_b(x_u)
                        x_s1 = _apply_2d_strong_perturbation(x_u, rng=self.rng)
                    elif self.ssl_engine == "unimatch_v2":
                        assert self.teacher_network is not None
                        self.teacher_network.eval()
                        with torch.no_grad(), amp_ctx:
                            t_logits = self.teacher_network(x_u)
                            pseudo_y_u, reliability_u, step_tel = compute_teacher_pseudo_labels(
                                teacher_logits=t_logits,
                                class_thresholds=self.policy_config.pseudo_label_class_thresholds,
                                class_id_to_name=self.class_id_to_name,
                                uncertainty_weight=self.policy_config.uncertainty_weight,
                            )
                            step_tel["ssl_engine"] = "unimatch_v2"
                        x_s1 = _apply_2d_strong_perturbation(x_u, rng=self.rng)
                        x_s2 = _apply_2d_strong_perturbation(x_u, rng=self.rng)
                    else:
                        assert self.teacher_network is not None
                        self.teacher_network.eval()
                        with torch.no_grad(), amp_ctx:
                            if isinstance(self.teacher_network, MedSegDiff2DNet):
                                t_logits, ddim_var, _ = self.teacher_network.ddim_sample_two_views(
                                    x_u,
                                    steps=self.teacher_network.teacher_ddim_steps,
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
                                t_logits = self.teacher_network(x_u)
                                pseudo_y_u, reliability_u, step_tel = compute_teacher_pseudo_labels(
                                    teacher_logits=t_logits,
                                    class_thresholds=self.policy_config.pseudo_label_class_thresholds,
                                    class_id_to_name=self.class_id_to_name,
                                    uncertainty_weight=self.policy_config.uncertainty_weight,
                                )
                            step_tel["ssl_engine"] = "bcp"
                        x_ssl, target_ssl, weight_ssl = build_2d_bcp_or_strong_ssl_batch(
                            x_l=x_l,
                            y_l=y_l,
                            x_u=x_u,
                            pseudo_y_u=pseudo_y_u,
                            reliability_u=reliability_u,
                            bcp_prob=self.policy_config.bcp_prob,
                            rng=self.rng,
                        )

            self.optimizer.zero_grad(set_to_none=True)
            sup_val = ssl_val = kl_val = 0.0
            x_t_l = t_l = None

            with amp_ctx:
                if isinstance(self.network, MedSAM2DNet):
                    out_l, coarse_l = self.network(
                        x_l,
                        gt_mask=y_l,
                        prompt_bbox_jitter=self.policy_config.prompt_bbox_jitter,
                        prompt_trust_weight=self.policy_config.prompt_trust_weight,
                        return_coarse=True,
                    )
                    loss_sup = self._compute_supervised_loss(
                        out_l, y_l
                    ) + aux_coarse_w * self._compute_supervised_loss(coarse_l, y_l)
                elif isinstance(self.network, MedSegDiff2DNet):
                    t_l = self.network.sample_training_timesteps(
                        x_l.shape[0], self.policy_config.diffusion_timestep_mode, self.device
                    )
                    x_t_l = self.network.q_sample(self.network.target_to_x0(y_l), t_l)
                    out_l = self.network(x_l, x_t=x_t_l, t=t_l)
                    loss_sup = self._compute_supervised_loss(out_l, y_l)
                elif self.deep_supervision and hasattr(self.network, "forward_with_aux"):
                    out_l, aux_l = self.network.forward_with_aux(x_l)
                    loss_sup = self._compute_supervised_loss(
                        out_l, y_l
                    ) + ds_aux_w * self._compute_supervised_loss(aux_l, y_l)
                else:
                    out_l = self.network(x_l)
                    loss_sup = self._compute_supervised_loss(out_l, y_l)

                if self.deep_supervision and self.ds_aux_head is not None and min(out_l.shape[-2:]) >= 4:
                    ds_feat = F.avg_pool2d(out_l.float(), kernel_size=2, stride=2)
                    ds_logits = self.ds_aux_head(ds_feat)
                    ds_target = (
                        F.interpolate(y_l.unsqueeze(1).float(), size=ds_logits.shape[-2:], mode="nearest")
                        .squeeze(1)
                        .long()
                    )
                    loss_sup = loss_sup + ds_aux_w * self._compute_supervised_loss(ds_logits, ds_target)

                sup_val = float(loss_sup.detach().item())
                sup_and_kl = loss_sup

                if self.policy_config.retain_kl_weight > 0.0 and self.ref_anchor_network is not None:
                    with torch.no_grad():
                        if isinstance(self.ref_anchor_network, MedSAM2DNet):
                            ref_logits = self.ref_anchor_network(
                                x_l,
                                gt_mask=y_l,
                                prompt_bbox_jitter=self.policy_config.prompt_bbox_jitter,
                                prompt_trust_weight=self.policy_config.prompt_trust_weight,
                            )
                        elif isinstance(self.ref_anchor_network, MedSegDiff2DNet):
                            ref_logits = self.ref_anchor_network(x_l, x_t=x_t_l, t=t_l)
                        else:
                            ref_logits = self.ref_anchor_network(x_l)

                    name_to_id = {v: int(k) for k, v in self.class_id_to_name.items()}
                    prot_ids = (
                        [name_to_id[c] for c in self.policy_config.protected_classes if c in name_to_id]
                        if self.policy_config.protected_classes
                        else sorted(self.class_id_to_name.keys())
                    )
                    loss_kl = compute_kl_retention_loss(
                        student_logits=out_l,
                        ref_logits=ref_logits,
                        protected_class_ids=prot_ids,
                        temperature=2.0,
                    )
                    kl_val = float(loss_kl.detach().item())
                    sup_and_kl = sup_and_kl + float(self.policy_config.retain_kl_weight) * loss_kl

            self._backward_step(sup_and_kl)
            total_val = float(sup_and_kl.detach().item())

            if use_ssl_flag and self.ssl_engine == "ad_mt" and x_s1 is not None and ta_logits is not None and tb_logits is not None:
                with amp_ctx:
                    cw_vec = self._class_weight_vector(x_s1.device)
                    s_logits = self.network(x_s1)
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
                    eff_cons_weight = float(self.policy_config.unlabeled_consistency_weight)
                    weighted_ssl = eff_cons_weight * loss_ssl
                self._backward_step(weighted_ssl)
                total_val += float(weighted_ssl.detach().item())
            elif use_ssl_flag and self.ssl_engine == "unimatch_v2" and x_u is not None and x_s1 is not None and x_s2 is not None and pseudo_y_u is not None and reliability_u is not None:
                with amp_ctx:
                    cw_vec = self._class_weight_vector(x_u.device)
                    logits_s1 = self.network(x_s1)
                    logits_s2 = self.network(x_s2)
                    feat_s1 = feat_s2 = None
                    if hasattr(self.network, "forward_dual_features"):
                        feat_s1, feat_s2 = self.network.forward_dual_features(x_u, p_drop=0.5)
                    loss_ssl = compute_unimatch_v2_loss(
                        logits_s1,
                        logits_s2,
                        pseudo_y_u,
                        reliability_u,
                        class_weights=cw_vec,
                        feat_logits_s1=feat_s1,
                        feat_logits_s2=feat_s2,
                    )
                    if feat_s1 is not None and feat_s2 is not None:
                        loss_ssl = loss_ssl + 0.5 * compute_unimatch_v2_loss(
                            feat_s1,
                            feat_s2,
                            pseudo_y_u,
                            reliability_u,
                            class_weights=cw_vec,
                        )
                    ssl_val = float(loss_ssl.detach().item())
                    eff_cons_weight = float(self.policy_config.unlabeled_consistency_weight)
                    weighted_ssl = eff_cons_weight * loss_ssl
                self._backward_step(weighted_ssl)
                total_val += float(weighted_ssl.detach().item())
            elif use_ssl_flag and x_ssl is not None and target_ssl is not None and weight_ssl is not None:
                with amp_ctx:
                    cw_vec = self._class_weight_vector(x_ssl.device)
                    if isinstance(self.network, MedSAM2DNet):
                        out_ssl, coarse_ssl = self.network(
                            x_ssl,
                            gt_mask=None,
                            prompt_bbox_jitter=0,
                            prompt_trust_weight=self.policy_config.prompt_trust_weight,
                            return_coarse=True,
                        )
                        loss_ssl = compute_ssl_consistency_loss(
                            out_ssl, target_ssl, weight_ssl, class_weights=cw_vec
                        ) + aux_coarse_w * compute_ssl_consistency_loss(
                            coarse_ssl, target_ssl, weight_ssl, class_weights=cw_vec
                        )
                    elif isinstance(self.network, MedSegDiff2DNet):
                        t_u = self.network.sample_training_timesteps(
                            x_ssl.shape[0], self.policy_config.diffusion_timestep_mode, self.device
                        )
                        x_t_u = self.network.q_sample(self.network.target_to_x0(target_ssl), t_u)
                        out_ssl = self.network(x_ssl, x_t=x_t_u, t=t_u)
                        loss_ssl = compute_ssl_consistency_loss(
                            out_ssl, target_ssl, weight_ssl, class_weights=cw_vec
                        )
                    else:
                        out_ssl = self.network(x_ssl)
                        loss_ssl = compute_ssl_consistency_loss(
                            out_ssl, target_ssl, weight_ssl, class_weights=cw_vec
                        )

                    ssl_val = float(loss_ssl.detach().item())
                    eff_cons_weight = float(self.policy_config.unlabeled_consistency_weight)
                    weighted_ssl = eff_cons_weight * loss_ssl
                self._backward_step(weighted_ssl)
                total_val += float(weighted_ssl.detach().item())

            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
            clip_params = [
                p
                for p in (
                    list(self.network.parameters())
                    + (list(self.ds_aux_head.parameters()) if self.ds_aux_head is not None else [])
                )
                if p.requires_grad and p.grad is not None
            ]
            if clip_params:
                torch.nn.utils.clip_grad_norm_(clip_params, 12.0)
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()

            self.optimizer_steps_executed += 1
            if self.policy_config.ssl_enabled and (self.teacher_network is not None or self.ad_mt_manager is not None):
                self.ssl_steps_executed += 1
                max_ema = min(float(self.policy_config.ema_decay), 0.995)
                eff_ema = min(max_ema, 1.0 - 1.0 / float(self.ssl_steps_executed + 1))
                if self.ssl_engine == "ad_mt" and self.ad_mt_manager is not None:
                    self.ad_mt_manager.step(self.network, ema_decay=eff_ema)
                    self.teacher_network = self.ad_mt_manager.active_teacher_module
                elif self.teacher_network is not None:
                    update_ema_parameters(self.network, self.teacher_network, ema_decay=eff_ema)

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
            agree_vals = [t["teacher_agreement_rate"] for t in step_tels if "teacher_agreement_rate" in t]
            ssl_telemetry = {
                "ssl_enabled": bool(self.policy_config.ssl_enabled),
                "ssl_engine": self.ssl_engine,
                "unlabeled_consistency_weight": float(self.policy_config.unlabeled_consistency_weight),
                "bcp_prob": float(self.policy_config.bcp_prob),
                "pseudo_label_class_thresholds": dict(self.policy_config.pseudo_label_class_thresholds),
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
            if agree_vals:
                ssl_telemetry["teacher_agreement_rate"] = float(np.mean(agree_vals))
            if self.ad_mt_manager is not None:
                ssl_telemetry["ad_mt_active_teacher"] = self.ad_mt_manager.active_teacher
                ssl_telemetry["ad_mt_switch_count"] = int(self.ad_mt_manager.switch_count)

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

    def _predict_single_2d_probs(
        self,
        image_np: np.ndarray,
        target_out_hw: tuple[int, int] | None = None,
    ) -> np.ndarray:
        eval_net = (
            self.teacher_network
            if (self.policy_config.ssl_enabled and self.teacher_network is not None)
            else self.network
        )
        eval_net.eval()
        if isinstance(eval_net, MedSAM2DNet):
            eval_net.default_bbox_jitter = 0
            eval_net.default_trust_weight = float(self.policy_config.prompt_trust_weight)

        inp = self._to_2d_chw_tensor(image_np, self.in_channels).unsqueeze(0).to(self.device)
        if tuple(inp.shape[-2:]) != self.patch_size:
            inp_net = F.interpolate(inp, size=self.patch_size, mode="bilinear", align_corners=False)
        else:
            inp_net = inp

        with torch.no_grad(), self._amp_context():
            if not self.enable_mirror_tta:
                logits = eval_net(inp_net).float()
                if target_out_hw is not None and tuple(logits.shape[-2:]) != target_out_hw:
                    logits = F.interpolate(logits, size=target_out_hw, mode="bilinear", align_corners=False)
                return F.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy().astype(np.float32)

            probs_acc: torch.Tensor | None = None
            flip_configs: tuple[tuple[int, ...], ...] = ((), (-2,), (-1,), (-2, -1))
            for axes in flip_configs:
                view_in = torch.flip(inp_net, dims=axes) if axes else inp_net
                view_logits = eval_net(view_in).float()
                if axes:
                    view_logits = torch.flip(view_logits, dims=axes)
                view_probs = F.softmax(view_logits, dim=1)
                probs_acc = view_probs if probs_acc is None else (probs_acc + view_probs)
            assert probs_acc is not None
            mean_probs = probs_acc / float(len(flip_configs))
            if target_out_hw is not None and tuple(mean_probs.shape[-2:]) != target_out_hw:
                mean_probs = F.interpolate(
                    mean_probs, size=target_out_hw, mode="bilinear", align_corners=False
                )
            return mean_probs.squeeze(0).detach().cpu().numpy().astype(np.float32)

    def _predict_single_2d(
        self,
        image_np: np.ndarray,
        target_out_hw: tuple[int, int] | None = None,
    ) -> np.ndarray:
        return self._predict_single_2d_probs(image_np, target_out_hw=target_out_hw).argmax(axis=0).astype(
            np.uint8
        )

    def get_eval_cases(self, tier: str) -> Iterable[dict[str, Any]]:
        if tier == "control_dev":
            ds = self.control_dev_dataset
        elif tier == "train_monitor":
            ds = self.labeled_dataset
        elif tier == "sealed_test":
            if self.sealed_test_dataset is None:
                raise RuntimeError("sealed_test_dataset was not configured on Vision2DTrainerAdapter")
            ds = self.sealed_test_dataset
        else:
            raise ValueError(f"Unsupported tier: {tier}")
        if ds is None:
            raise RuntimeError(f"Dataset for tier '{tier}' was not configured on Vision2DTrainerAdapter")
        if ds.is_unlabeled:
            raise RuntimeError(f"Refusing to evaluate tier '{tier}' on unlabeled dataset")

        has_sp = hasattr(ds, "get_spacing_mm")
        for idx in range(len(ds)):
            if self.eval_at_original_size and hasattr(ds, "load_full_case"):
                try:
                    cid, pid, img_arr, gt_arr = ds.load_full_case(idx, use_original_size=True)
                except TypeError:
                    cid, pid, img_arr, gt_arr = ds.load_full_case(idx)
            else:
                cid, pid, img_arr, gt_arr = ds.load_full_case(idx)
            assert gt_arr is not None
            gt_u8 = (gt_arr > 0).astype(np.uint8) if self.num_classes == 2 else gt_arr.astype(np.uint8)
            pred_u8 = self._predict_single_2d(img_arr, target_out_hw=gt_u8.shape)  # type: ignore[arg-type]
            sp_raw = ds.get_spacing_mm(cid) if has_sp else self.spacing_mm
            sp_2d = (float(sp_raw[-2]), float(sp_raw[-1]))
            yield {
                "case_id": cid,
                "patient_id": pid,
                "pred": pred_u8,
                "gt": gt_u8,
                "spacing_mm": sp_2d,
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
                k: v.detach().cpu() for k, v in self.ad_mt_manager.active_teacher_module.state_dict().items()
            }
        elif self.teacher_network is not None:
            payload["ema_network_weights"] = {
                k: v.detach().cpu() for k, v in self.teacher_network.state_dict().items()
            }
        if self.ds_aux_head is not None:
            payload["ds_aux_head_state_dict"] = {
                k: v.detach().cpu() for k, v in self.ds_aux_head.state_dict().items()
            }
        if self.scaler is not None:
            payload["scaler_state_dict"] = self.scaler.state_dict()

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
        self.network.load_state_dict(ckpt["network_state_dict"])
        self.network.to(self.device)
        if self.ds_aux_head is not None and "ds_aux_head_state_dict" in ckpt:
            self.ds_aux_head.load_state_dict(ckpt["ds_aux_head_state_dict"])
            self.ds_aux_head.to(self.device)
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            for idx, pg in enumerate(self.optimizer.param_groups):
                if "lr_mult" not in pg:
                    pg["lr_mult"] = (
                        self.encoder_lr_mult
                        if (idx == 0 and len(self.optimizer.param_groups) > 1)
                        else 1.0
                    )
        if self.scaler is not None and "scaler_state_dict" in ckpt:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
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
            trng = ckpt["torch_rng_state"]
            torch.set_rng_state(
                trng.to(device="cpu", dtype=torch.uint8)
                if isinstance(trng, torch.Tensor)
                else torch.as_tensor(trng, dtype=torch.uint8)
            )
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
