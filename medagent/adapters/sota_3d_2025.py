"""2025-2026 True 3D SOTA Segmentation Architectures: nnU-Net ResEnc-M, Primus-3D, SegMamba-3D (ToM+GSC), and MedSAM2-3D."""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import math
from typing import Any

from einops import rearrange
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

from medagent.adapters.vision_2d_sota_2025 import (
    _SS2D,
    _create_timm_model_with_hf_fallback,
    _gn_groups,
)

SOTA_3D_2025_BACKBONES: tuple[str, ...] = (
    "nnunet_resenc_3d",
    "primus_3d",
    "segmamba_3d",
    "medsam2_3d",
)


def _pad_to_multiple_3d(
    x: torch.Tensor,
    multiple: int,
    *,
    min_size: int | None = None,
) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """Right-pad a 5D (B, C, D, H, W) tensor to multiples of `multiple` (and at least `min_size`)."""
    _, _, d, h, w = x.shape
    floor = int(min_size) if min_size is not None else int(multiple)

    def _target(val: int) -> int:
        aligned = ((int(val) + multiple - 1) // multiple) * multiple
        return max(floor, aligned)

    td, th, tw = _target(d), _target(h), _target(w)
    pd, ph, pw = td - d, th - h, tw - w
    if pd > 0 or ph > 0 or pw > 0:
        x = F.pad(x, (0, pw, 0, ph, 0, pd))
    return x, (d, h, w)


# ---------------------------------------------------------------------------
# 1. NNUNetResEnc3D (nnU-Net v2 ResEnc-M: 5-stage 3D Residual Encoder U-Net)
# ---------------------------------------------------------------------------


class _ResEncBlock3D(nn.Module):
    """3D pre-residual conv block with InstanceNorm3d(affine=True) and LeakyReLU(0.01)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=True)
        self.norm1 = nn.InstanceNorm3d(out_ch, eps=1e-5, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True)
        self.norm2 = nn.InstanceNorm3d(out_ch, eps=1e-5, affine=True)
        if stride != 1 or in_ch != out_ch:
            self.skip: nn.Module = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=True),
                nn.InstanceNorm3d(out_ch, eps=1e-5, affine=True),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(out + self.skip(x))


def _make_resenc_stage(
    in_ch: int,
    out_ch: int,
    n_blocks: int,
    stride: int,
) -> nn.Sequential:
    layers: list[nn.Module] = [_ResEncBlock3D(in_ch, out_ch, stride=stride)]
    for _ in range(1, max(1, int(n_blocks))):
        layers.append(_ResEncBlock3D(out_ch, out_ch, stride=1))
    return nn.Sequential(*layers)


class NNUNetResEnc3D(nn.Module):
    """
    nnU-Net v2 ResEnc-M 3D architecture:
    5-stage Residual Encoder ([32, 64, 128, 256, 320]), InstanceNorm3d(affine=True),
    LeakyReLU(0.01), strided-conv downsampling, transposed-conv U-decoder, and optional
    2x deep supervision head.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 16,
        pretrained: bool = False,
        deep_supervision: bool = False,
        channels: tuple[int, ...] = (32, 64, 128, 256, 320),
        blocks_per_stage: tuple[int, ...] = (1, 2, 2, 2, 2),
    ) -> None:
        super().__init__()
        del pretrained
        if len(channels) != 5 or len(blocks_per_stage) != 5:
            raise ValueError("NNUNetResEnc3D requires exactly 5 stages")
        self.in_channels = max(1, int(in_channels))
        self.num_classes = max(2, int(num_classes))
        self.deep_supervision = bool(deep_supervision)
        self.channels = tuple(int(c) for c in channels)
        c0, c1, c2, c3, c4 = self.channels

        self.encoder = nn.Module()
        self.encoder.stages = nn.ModuleList(
            [
                _make_resenc_stage(self.in_channels, c0, blocks_per_stage[0], stride=1),
                _make_resenc_stage(c0, c1, blocks_per_stage[1], stride=2),
                _make_resenc_stage(c1, c2, blocks_per_stage[2], stride=2),
                _make_resenc_stage(c2, c3, blocks_per_stage[3], stride=2),
                _make_resenc_stage(c3, c4, blocks_per_stage[4], stride=2),
            ]
        )

        self.decoder = nn.Module()
        self.decoder.up_samples = nn.ModuleList(
            [
                nn.ConvTranspose3d(c4, c3, kernel_size=2, stride=2, bias=True),
                nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2, bias=True),
                nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2, bias=True),
                nn.ConvTranspose3d(c1, c0, kernel_size=2, stride=2, bias=True),
            ]
        )
        self.decoder.stages = nn.ModuleList(
            [
                _ResEncBlock3D(c3 * 2, c3, stride=1),
                _ResEncBlock3D(c2 * 2, c2, stride=1),
                _ResEncBlock3D(c1 * 2, c1, stride=1),
                _ResEncBlock3D(c0 * 2, c0, stride=1),
            ]
        )
        self.decoder.seg_head = nn.Conv3d(c0, self.num_classes, kernel_size=1, bias=True)
        self.decoder.aux_head = nn.Conv3d(c1, self.num_classes, kernel_size=1, bias=True)

    def forward_with_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Keep deepest 16x stage >= (2,2,2) so InstanceNorm3d never sees 1x1x1 in training
        work, orig_dhw = _pad_to_multiple_3d(x, multiple=16, min_size=32)
        skips: list[torch.Tensor] = []
        cur = work
        for stage in self.encoder.stages:
            cur = stage(cur)
            skips.append(cur)

        s0, s1, s2, s3, s4 = skips
        d3 = self.decoder.stages[0](torch.cat([self.decoder.up_samples[0](s4), s3], dim=1))
        d2 = self.decoder.stages[1](torch.cat([self.decoder.up_samples[1](d3), s2], dim=1))
        d1 = self.decoder.stages[2](torch.cat([self.decoder.up_samples[2](d2), s1], dim=1))
        d0 = self.decoder.stages[3](torch.cat([self.decoder.up_samples[3](d1), s0], dim=1))

        main_logits = self.decoder.seg_head(d0)
        aux_logits = F.interpolate(
            self.decoder.aux_head(d1),
            size=work.shape[-3:],
            mode="trilinear",
            align_corners=False,
        )
        od, oh, ow = orig_dhw
        return main_logits[..., :od, :oh, :ow], aux_logits[..., :od, :oh, :ow]

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        main_logits, aux_logits = self.forward_with_aux(x)
        if self.deep_supervision:
            return main_logits, aux_logits
        return main_logits


# ---------------------------------------------------------------------------
# 2. Primus3D (DKFZ 2025 Pure-Transformer 3D with 3D RoPE EVA + SwiGLU)
# ---------------------------------------------------------------------------


def _build_3d_rope_cos_sin(
    gd: int,
    gh: int,
    gw: int,
    head_dim: int,
    device: torch.device,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 3D axial Rotary Position Embedding (cos, sin) of shape (1, 1, N, head_dim)."""
    # Split head_dim into 3 even per-axis parts
    dz = 2 * max(1, (head_dim // 3) // 2)
    dy = 2 * max(1, (head_dim // 3) // 2)
    dx = max(0, head_dim - dz - dy)
    if dx % 2 != 0:
        dx -= 1
    rem = head_dim - (dz + dy + dx)

    def _axis_angles(length: int, dim_part: int) -> torch.Tensor:
        if dim_part <= 0:
            return torch.empty((length, 0), device=device, dtype=torch.float32)
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, dim_part, 2, device=device, dtype=torch.float32) / float(dim_part))
        )
        pos = torch.arange(length, device=device, dtype=torch.float32)
        return pos[:, None] * inv_freq[None, :]  # (L, dim_part // 2)

    az = _axis_angles(gd, dz)[:, None, None, :].expand(gd, gh, gw, -1)
    ay = _axis_angles(gh, dy)[None, :, None, :].expand(gd, gh, gw, -1)
    ax = _axis_angles(gw, dx)[None, None, :, :].expand(gd, gh, gw, -1)
    parts = [az, ay, ax]
    if rem > 0:
        parts.append(torch.zeros((gd, gh, gw, rem // 2), device=device, dtype=torch.float32))
    half_angles = torch.cat(parts, dim=-1).reshape(gd * gh * gw, head_dim // 2)
    angles = torch.cat([half_angles, half_angles], dim=-1)  # (N, head_dim)
    return torch.cos(angles)[None, None, :, :], torch.sin(angles)[None, None, :, :]


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x_rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos.to(dtype=x.dtype) + x_rot * sin.to(dtype=x.dtype)


class _RoPEAttention3D(nn.Module):
    """Multi-head self-attention with 3D axial Rotary Position Embeddings."""

    def __init__(self, dim: int, num_heads: int = 8) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_heads = max(1, int(num_heads))
        while self.dim % self.num_heads != 0 and self.num_heads > 1:
            self.num_heads -= 1
        self.head_dim = self.dim // self.num_heads
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim, bias=True)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).view(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        attn_out = F.scaled_dot_product_attention(q, k, v)
        out = attn_out.transpose(1, 2).contiguous().view(b, n, c)
        return self.proj(out)


class _SwiGLU(nn.Module):
    """SwiGLU feed-forward network used in EVA / Primus Transformer blocks."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2, bias=True)
        self.w3 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(u) * v)


class _EVARoPEBlock3D(nn.Module):
    """EVA-style 3D Transformer block with 3D RoPE self-attention, SwiGLU, and LayerScale."""

    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 2.667) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _RoPEAttention3D(dim=dim, num_heads=num_heads)
        self.gamma_1 = nn.Parameter(torch.full((dim,), 1e-2))
        self.norm2 = nn.LayerNorm(dim)
        hidden = max(dim, ((int(round(dim * mlp_ratio)) + 31) // 32) * 32)
        self.mlp = _SwiGLU(dim=dim, hidden_dim=hidden)
        self.gamma_2 = nn.Parameter(torch.full((dim,), 1e-2))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.gamma_1 * self.attn(self.norm1(x), cos, sin)
        x = x + self.gamma_2 * self.mlp(self.norm2(x))
        return x


class Primus3D(nn.Module):
    """
    DKFZ 2025 Pure-Transformer 3D Architecture (Primus-3D):
    8x8x8 patch stem -> 3D RoPE EVA Transformer blocks with SwiGLU -> progressive
    transposed-conv decoder back to (D, H, W) with zero conv skip bypass.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 16,
        pretrained: bool = False,
        deep_supervision: bool = False,
        embed_dim: int = 384,
        depth: int = 8,
        num_heads: int = 8,
        mlp_ratio: float = 2.667,
    ) -> None:
        super().__init__()
        del pretrained
        self.in_channels = max(1, int(in_channels))
        self.num_classes = max(2, int(num_classes))
        self.deep_supervision = bool(deep_supervision)
        self.embed_dim = int(embed_dim)
        self.depth = max(2, int(depth))

        self.patch_embed = nn.Conv3d(
            self.in_channels,
            self.embed_dim,
            kernel_size=8,
            stride=8,
            bias=True,
        )
        self.blocks = nn.ModuleList(
            [
                _EVARoPEBlock3D(dim=self.embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio)
                for _ in range(self.depth)
            ]
        )
        self.norm = nn.LayerNorm(self.embed_dim)

        d1 = max(48, self.embed_dim // 2)
        d2 = max(32, d1 // 2)
        d3 = max(24, d2 // 2)
        self.decoder = nn.ModuleList(
            [
                nn.Sequential(
                    nn.ConvTranspose3d(self.embed_dim, d1, kernel_size=2, stride=2, bias=True),
                    nn.InstanceNorm3d(d1, eps=1e-5, affine=True),
                    nn.GELU(),
                    nn.Conv3d(d1, d1, kernel_size=3, padding=1, bias=True),
                    nn.InstanceNorm3d(d1, eps=1e-5, affine=True),
                    nn.GELU(),
                ),
                nn.Sequential(
                    nn.ConvTranspose3d(d1, d2, kernel_size=2, stride=2, bias=True),
                    nn.InstanceNorm3d(d2, eps=1e-5, affine=True),
                    nn.GELU(),
                    nn.Conv3d(d2, d2, kernel_size=3, padding=1, bias=True),
                    nn.InstanceNorm3d(d2, eps=1e-5, affine=True),
                    nn.GELU(),
                ),
                nn.Sequential(
                    nn.ConvTranspose3d(d2, d3, kernel_size=2, stride=2, bias=True),
                    nn.InstanceNorm3d(d3, eps=1e-5, affine=True),
                    nn.GELU(),
                    nn.Conv3d(d3, d3, kernel_size=3, padding=1, bias=True),
                    nn.InstanceNorm3d(d3, eps=1e-5, affine=True),
                    nn.GELU(),
                ),
            ]
        )
        self.head = nn.Conv3d(d3, self.num_classes, kernel_size=1, bias=True)
        self.aux_head = nn.Conv3d(d2, self.num_classes, kernel_size=1, bias=True)

    def forward_with_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        work, orig_dhw = _pad_to_multiple_3d(x, multiple=8, min_size=8)
        feat = self.patch_embed(work)  # (B, C, gd, gh, gw)
        bsz, ch, gd, gh, gw = feat.shape
        tokens = rearrange(feat, "b c d h w -> b (d h w) c")

        head_dim = self.blocks[0].attn.head_dim
        cos, sin = _build_3d_rope_cos_sin(gd, gh, gw, head_dim=head_dim, device=x.device)
        for blk in self.blocks:
            tokens = blk(tokens, cos, sin)
        tokens = self.norm(tokens)
        grid = rearrange(tokens, "b (d h w) c -> b c d h w", b=bsz, d=gd, h=gh, w=gw)

        u1 = self.decoder[0](grid)  # 1/4
        u2 = self.decoder[1](u1)  # 1/2
        u3 = self.decoder[2](u2)  # 1/1

        main_logits = self.head(u3)
        aux_logits = F.interpolate(
            self.aux_head(u2),
            size=work.shape[-3:],
            mode="trilinear",
            align_corners=False,
        )
        od, oh, ow = orig_dhw
        return main_logits[..., :od, :oh, :ow], aux_logits[..., :od, :oh, :ow]

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        main_logits, aux_logits = self.forward_with_aux(x)
        if self.deep_supervision:
            return main_logits, aux_logits
        return main_logits


# ---------------------------------------------------------------------------
# 3. SegMamba3D (Pure-PyTorch + einops Tri-Orientated Spatial Mamba + GSC)
# ---------------------------------------------------------------------------


class _ResFuse3D(nn.Module):
    """Lightweight 3D residual fusion block for decoders."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(_gn_groups(out_ch), out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(_gn_groups(out_ch), out_ch)
        self.skip = (
            nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.silu(h + self.skip(x))


class _GSCBlock3D(nn.Module):
    """Gated Spatial Convolution (GSC) block from SegMamba."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        g = _gn_groups(channels)
        self.branch_spatial = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g, channels),
            nn.SiLU(inplace=True),
        )
        self.branch_gate = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(g, channels),
            nn.Sigmoid(),
        )
        self.proj = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = self.branch_spatial(x) * self.branch_gate(x)
        return F.silu(x + self.proj(gated))


class _ToM3D(nn.Module):
    """
    Tri-Orientated Spatial Mamba (ToM) 3D block using pure-PyTorch + `einops` 3-axis
    forward+backward parallel associative selective scans (ZERO `mamba_ssm` dependency).
    """

    def __init__(self, d_model: int, expand: float = 1.0) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_inner = max(16, int(round(self.d_model * float(expand))))
        self.norm = nn.GroupNorm(_gn_groups(self.d_model), self.d_model)
        self.in_proj = nn.Conv3d(self.d_model, self.d_inner * 2, kernel_size=1, bias=True)
        self.dw_conv = nn.Conv3d(
            self.d_inner,
            self.d_inner,
            kernel_size=3,
            padding=1,
            groups=self.d_inner,
            bias=True,
        )
        self.dt_proj = nn.Conv3d(self.d_inner, self.d_inner, kernel_size=1, bias=True)
        self.b_proj = nn.Conv3d(self.d_inner, self.d_inner, kernel_size=1, bias=True)
        self.c_proj = nn.Conv3d(self.d_inner, self.d_inner, kernel_size=1, bias=True)
        self.out_norm = nn.GroupNorm(_gn_groups(self.d_inner), self.d_inner)
        self.out_proj = nn.Conv3d(self.d_inner, self.d_model, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, _, d, h, w = x.shape
        x_norm = self.norm(x)
        u, z = self.in_proj(x_norm).chunk(2, dim=1)
        u = F.silu(self.dw_conv(u))

        dt = F.softplus(self.dt_proj(u)) + 0.05
        a_gate = torch.exp(-dt)
        b_term = (1.0 - a_gate) * (u * torch.tanh(self.b_proj(u)))
        c_gate = torch.sigmoid(self.c_proj(u))

        # 3 spatial orientations x 2 directions (forward + backward) via einops
        a_df = rearrange(a_gate, "b c d h w -> b c (d h w)")
        b_df = rearrange(b_term, "b c d h w -> b c (d h w)")
        a_db = torch.flip(a_df, dims=(-1,))
        b_db = torch.flip(b_df, dims=(-1,))

        a_hf = rearrange(a_gate, "b c d h w -> b c (h w d)")
        b_hf = rearrange(b_term, "b c d h w -> b c (h w d)")
        a_hb = torch.flip(a_hf, dims=(-1,))
        b_hb = torch.flip(b_hf, dims=(-1,))

        a_wf = rearrange(a_gate, "b c d h w -> b c (w d h)")
        b_wf = rearrange(b_term, "b c d h w -> b c (w d h)")
        a_wb = torch.flip(a_wf, dims=(-1,))
        b_wb = torch.flip(b_wf, dims=(-1,))

        a_all = torch.cat([a_df, a_db, a_hf, a_hb, a_wf, a_wb], dim=0)
        b_all = torch.cat([b_df, b_db, b_hf, b_hb, b_wf, b_wb], dim=0)
        y_all = _SS2D._parallel_selective_scan(a_all, b_all).to(dtype=x.dtype)

        y_df, y_db, y_hf, y_hb, y_wf, y_wb = y_all.split(bsz, dim=0)
        m_df = rearrange(y_df, "b c (d h w) -> b c d h w", d=d, h=h, w=w)
        m_db = rearrange(torch.flip(y_db, dims=(-1,)), "b c (d h w) -> b c d h w", d=d, h=h, w=w)
        m_hf = rearrange(y_hf, "b c (h w d) -> b c d h w", d=d, h=h, w=w)
        m_hb = rearrange(torch.flip(y_hb, dims=(-1,)), "b c (h w d) -> b c d h w", d=d, h=h, w=w)
        m_wf = rearrange(y_wf, "b c (w d h) -> b c d h w", d=d, h=h, w=w)
        m_wb = rearrange(torch.flip(y_wb, dims=(-1,)), "b c (w d h) -> b c d h w", d=d, h=h, w=w)

        y_merged = ((m_df + m_db + m_hf + m_hb + m_wf + m_wb) / 6.0) * c_gate
        y_gated = self.out_norm(y_merged) * F.silu(z)
        return x + self.out_proj(y_gated)


class _SegMambaStage3D(nn.Module):
    """SegMamba encoder block: GSC + ToM + residual MLP."""

    def __init__(self, channels: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.gsc = _GSCBlock3D(channels)
        self.tom = _ToM3D(channels, expand=1.0)
        hidden = max(channels, int(round(channels * float(mlp_ratio))))
        self.ffn_norm = nn.GroupNorm(_gn_groups(channels), channels)
        self.ffn = nn.Sequential(
            nn.Conv3d(channels, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv3d(hidden, channels, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tom(self.gsc(x))
        return h + self.ffn(self.ffn_norm(h))


class SegMamba3D(nn.Module):
    """
    SegMamba-3D (2025): Pure-PyTorch + `einops` Tri-Orientated Spatial Mamba (ToM) +
    Gated Spatial Convolution (GSC) + hierarchical 3D U-decoder (ZERO `mamba_ssm` dependency).
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 16,
        pretrained: bool = False,
        deep_supervision: bool = False,
        dims: tuple[int, int, int, int] = (48, 96, 192, 384),
    ) -> None:
        super().__init__()
        del pretrained
        if len(dims) != 4:
            raise ValueError("SegMamba3D requires 4 stage channel dimensions")
        self.in_channels = max(1, int(in_channels))
        self.num_classes = max(2, int(num_classes))
        self.deep_supervision = bool(deep_supervision)
        self.dims = tuple(int(d) for d in dims)
        d0, d1, d2, d3 = self.dims

        self.encoder = nn.ModuleDict(
            {
                "patch_embed": nn.Sequential(
                    nn.Conv3d(self.in_channels, d0, kernel_size=4, stride=4, bias=False),
                    nn.GroupNorm(_gn_groups(d0), d0),
                    nn.GELU(),
                ),
                "stages": nn.ModuleList(
                    [
                        _SegMambaStage3D(d0),
                        nn.Sequential(
                            nn.Conv3d(d0, d1, kernel_size=2, stride=2, bias=False),
                            nn.GroupNorm(_gn_groups(d1), d1),
                            _SegMambaStage3D(d1),
                        ),
                        nn.Sequential(
                            nn.Conv3d(d1, d2, kernel_size=2, stride=2, bias=False),
                            nn.GroupNorm(_gn_groups(d2), d2),
                            _SegMambaStage3D(d2),
                        ),
                        nn.Sequential(
                            nn.Conv3d(d2, d3, kernel_size=2, stride=2, bias=False),
                            nn.GroupNorm(_gn_groups(d3), d3),
                            _SegMambaStage3D(d3),
                        ),
                    ]
                ),
            }
        )

        self.decoder = nn.ModuleDict(
            {
                "proj3": nn.Conv3d(d3, d2, kernel_size=1, bias=False),
                "fuse3": _ResFuse3D(d2 * 2, d2),
                "proj2": nn.Conv3d(d2, d1, kernel_size=1, bias=False),
                "fuse2": _ResFuse3D(d1 * 2, d1),
                "proj1": nn.Conv3d(d1, d0, kernel_size=1, bias=False),
                "fuse1": _ResFuse3D(d0 * 2, d0),
                "refine": _ResFuse3D(d0, d0),
            }
        )
        self.head = nn.Conv3d(d0, self.num_classes, kernel_size=1, bias=True)
        self.aux_head = nn.Conv3d(d1, self.num_classes, kernel_size=1, bias=True)

    def forward_with_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        work, orig_dhw = _pad_to_multiple_3d(x, multiple=32, min_size=32)
        cur = self.encoder["patch_embed"](work)
        skips: list[torch.Tensor] = []
        for stage in self.encoder["stages"]:
            cur = stage(cur)
            skips.append(cur)

        f0, f1, f2, f3 = skips
        u3 = F.interpolate(self.decoder["proj3"](f3), size=f2.shape[-3:], mode="trilinear", align_corners=False)
        x2 = self.decoder["fuse3"](torch.cat([u3, f2], dim=1))
        u2 = F.interpolate(self.decoder["proj2"](x2), size=f1.shape[-3:], mode="trilinear", align_corners=False)
        x1 = self.decoder["fuse2"](torch.cat([u2, f1], dim=1))
        u1 = F.interpolate(self.decoder["proj1"](x1), size=f0.shape[-3:], mode="trilinear", align_corners=False)
        x0 = self.decoder["fuse1"](torch.cat([u1, f0], dim=1))

        up = F.interpolate(x0, size=work.shape[-3:], mode="trilinear", align_corners=False)
        main_logits = self.head(self.decoder["refine"](up))
        aux_logits = F.interpolate(
            self.aux_head(x1), size=work.shape[-3:], mode="trilinear", align_corners=False
        )
        od, oh, ow = orig_dhw
        return main_logits[..., :od, :oh, :ow], aux_logits[..., :od, :oh, :ow]

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        main_logits, aux_logits = self.forward_with_aux(x)
        if self.deep_supervision:
            return main_logits, aux_logits
        return main_logits


# ---------------------------------------------------------------------------
# 4. MedSAM2_3D (Real timm sam2_hiera_tiny + Cross-Slice Memory + 3D PEFT)
# ---------------------------------------------------------------------------


class _BottleneckPEFTAdapter3D(nn.Module):
    """Lightweight 3D bottleneck PEFT adapter attached after Hiera 2D slice pyramid stages."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        bottle = max(16, int(channels) // max(1, int(reduction)))
        self.down = nn.Conv3d(channels, bottle, kernel_size=1, bias=True)
        self.act = nn.GELU()
        self.dw = nn.Conv3d(bottle, bottle, kernel_size=3, padding=1, groups=bottle, bias=True)
        self.up = nn.Conv3d(bottle, channels, kernel_size=1, bias=True)
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.down(x))
        h = self.act(self.dw(h))
        return x + self.scale * self.up(h)


class _CrossSliceMemoryAttention3D(nn.Module):
    """Cross-Slice Memory Attention propagating bidirectional slice context along the Z axis."""

    def __init__(self, channels: int, mem_dim: int = 256, num_heads: int = 8) -> None:
        super().__init__()
        self.channels = int(channels)
        self.mem_dim = int(mem_dim)
        self.in_proj = nn.Conv3d(self.channels, self.mem_dim, kernel_size=1, bias=True)
        self.norm1 = nn.LayerNorm(self.mem_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=self.mem_dim,
            num_heads=max(1, min(int(num_heads), self.mem_dim)),
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(self.mem_dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.mem_dim, self.mem_dim * 2),
            nn.GELU(),
            nn.Linear(self.mem_dim * 2, self.mem_dim),
        )
        self.out_proj = nn.Conv3d(self.mem_dim, self.channels, kernel_size=1, bias=True)
        self.gate = nn.Parameter(torch.full((1, self.channels, 1, 1, 1), 0.25))

    @staticmethod
    def _sinusoidal_z_pos(depth: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(0, half, device=device, dtype=torch.float32)
            / max(1, half)
        )
        pos = torch.arange(depth, device=device, dtype=torch.float32)[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(pos), torch.cos(pos)], dim=-1)
        if dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb.unsqueeze(0).to(dtype=dtype)  # (1, D, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, d, h, w = x.shape
        z_feat = self.in_proj(x)
        seq = rearrange(z_feat, "b c d h w -> (b h w) d c")
        z_pos = self._sinusoidal_z_pos(d, self.mem_dim, device=seq.device, dtype=seq.dtype)
        qkv = self.norm1(seq + z_pos)
        attn_out, _ = self.attn(qkv, qkv, qkv, need_weights=False)
        seq = seq + attn_out
        seq = seq + self.ffn(self.norm2(seq))
        mem_3d = rearrange(seq, "(b h w) d c -> b c d h w", b=b, h=h, w=w)
        return x + self.gate * self.out_proj(mem_3d)


class MedSAM2_3D(nn.Module):
    """
    MedSAM2-3D (2025): Real `timm` `sam2_hiera_tiny` slice encoder (without `img_size=` kwarg,
    with automatic `HF_ENDPOINT=https://hf-mirror.com` retry), chunked per-slice encoding
    keeping `(2, 1, 96, 96, 64)` well below 10 GB VRAM, bottleneck 3D PEFT adapters,
    Cross-Slice Memory Attention across Z, and 3D multi-scale decoder.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 16,
        pretrained: bool = False,
        deep_supervision: bool = False,
        dec_ch: int = 64,
        slice_chunk_size: int = 64,
        use_grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = max(1, int(in_channels))
        self.num_classes = max(2, int(num_classes))
        self.using_pretrained = bool(pretrained)
        self.deep_supervision = bool(deep_supervision)
        self.dec_ch = int(dec_ch)
        self.slice_chunk_size = max(1, int(slice_chunk_size))
        self.use_grad_checkpointing = bool(use_grad_checkpointing)

        self.input_stem: nn.Module = (
            nn.Conv2d(self.in_channels, 3, kernel_size=1, bias=True)
            if self.in_channels != 3
            else nn.Identity()
        )
        # IMPORTANT: Do NOT pass img_size= kwarg; sam2_hiera_tiny requires H,W % 32 == 0 (>=32)
        self.encoder = _create_timm_model_with_hf_fallback(
            "sam2_hiera_tiny",
            pretrained=bool(pretrained),
            features_only=True,
        )
        stage_dims = [int(c) for c in self.encoder.feature_info.channels()][-4:]

        self.register_buffer(
            "_im_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "_im_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

        self.adapters = nn.ModuleList([_BottleneckPEFTAdapter3D(ch, reduction=4) for ch in stage_dims])
        self.cross_slice_memory = _CrossSliceMemoryAttention3D(
            channels=stage_dims[-1], mem_dim=256, num_heads=8
        )

        self.decoder = nn.ModuleDict(
            {
                "proj": nn.ModuleList(
                    [
                        nn.Sequential(
                            nn.Conv3d(ch, self.dec_ch, kernel_size=1, bias=False),
                            nn.GroupNorm(_gn_groups(self.dec_ch), self.dec_ch),
                            nn.SiLU(inplace=True),
                        )
                        for ch in stage_dims
                    ]
                ),
                "fuse3": _ResFuse3D(self.dec_ch * 2, self.dec_ch),
                "fuse2": _ResFuse3D(self.dec_ch * 2, self.dec_ch),
                "fuse1": _ResFuse3D(self.dec_ch * 2, self.dec_ch),
                "refine": _ResFuse3D(self.dec_ch, self.dec_ch),
            }
        )
        self.head = nn.Conv3d(self.dec_ch, self.num_classes, kernel_size=1, bias=True)
        self.aux_head = nn.Conv3d(self.dec_ch, self.num_classes, kernel_size=1, bias=True)

    def _encode_slice_chunk(self, slices_chunk: torch.Tensor) -> tuple[torch.Tensor, ...]:
        rgb = self.input_stem(slices_chunk)
        if self.using_pretrained and rgb.shape[1] == 3:
            mean = self._im_mean.to(device=rgb.device, dtype=rgb.dtype)
            std = self._im_std.to(device=rgb.device, dtype=rgb.dtype)
            rgb = (rgb - mean) / std
        feats = self.encoder(rgb)[-4:]
        return tuple(feats)

    def forward_with_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, _, d, h, w = x.shape
        target_h = max(32, ((h + 31) // 32) * 32)
        target_w = max(32, ((w + 31) // 32) * 32)
        pad_h, pad_w = target_h - h, target_w - w

        slices_2d = rearrange(x, "b c d h w -> (b d) c h w")
        if pad_h > 0 or pad_w > 0:
            slices_2d = F.pad(slices_2d, (0, pad_w, 0, pad_h))

        total_slices = int(slices_2d.shape[0])
        auto_ckpt = (
            bool(self.use_grad_checkpointing)
            or total_slices > 256
            or (target_h * target_w) > (128 * 128)
        )
        need_ckpt = (
            auto_ckpt
            and self.training
            and torch.is_grad_enabled()
            and any(
                p.requires_grad
                for p in (*self.input_stem.parameters(), *self.encoder.parameters())
            )
        )
        stage_chunks: list[list[torch.Tensor]] = [[], [], [], []]
        for start in range(0, total_slices, self.slice_chunk_size):
            chunk = slices_2d[start : start + self.slice_chunk_size]
            if need_ckpt:
                feats_c = cp.checkpoint(self._encode_slice_chunk, chunk, use_reentrant=False)
            else:
                feats_c = self._encode_slice_chunk(chunk)
            for s_idx in range(4):
                stage_chunks[s_idx].append(feats_c[s_idx])

        feats_3d = [
            rearrange(torch.cat(chunks, dim=0), "(b d) c hs ws -> b c d hs ws", b=bsz, d=d)
            for chunks in stage_chunks
        ]
        adapted = [adp(f) for adp, f in zip(self.adapters, feats_3d)]
        adapted[-1] = self.cross_slice_memory(adapted[-1])

        p0, p1, p2, p3 = [proj(f) for proj, f in zip(self.decoder["proj"], adapted)]
        u3 = F.interpolate(p3, size=p2.shape[-3:], mode="trilinear", align_corners=False)
        d2 = self.decoder["fuse3"](torch.cat([u3, p2], dim=1))
        u2 = F.interpolate(d2, size=p1.shape[-3:], mode="trilinear", align_corners=False)
        d1 = self.decoder["fuse2"](torch.cat([u2, p1], dim=1))
        u1 = F.interpolate(d1, size=p0.shape[-3:], mode="trilinear", align_corners=False)
        d0 = self.decoder["fuse1"](torch.cat([u1, p0], dim=1))

        up = F.interpolate(d0, size=(d, target_h, target_w), mode="trilinear", align_corners=False)
        main_logits = self.head(self.decoder["refine"](up))[..., :h, :w]
        aux_logits = F.interpolate(
            self.aux_head(d1), size=(d, target_h, target_w), mode="trilinear", align_corners=False
        )[..., :h, :w]
        return main_logits, aux_logits

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        main_logits, aux_logits = self.forward_with_aux(x)
        if self.deep_supervision:
            return main_logits, aux_logits
        return main_logits


# ---------------------------------------------------------------------------
# Factory & Scope Helpers
# ---------------------------------------------------------------------------


def build_sota_3d_2025_backbone(
    backbone: str,
    *,
    num_classes: int = 16,
    in_channels: int = 1,
    pretrained: bool = False,
    deep_supervision: bool = False,
) -> nn.Module:
    """Instantiate one of the 4 2025-2026 3D SOTA backbones."""
    bb = str(backbone or "").strip().lower()
    if bb == "nnunet_resenc_3d":
        return NNUNetResEnc3D(
            in_channels=in_channels,
            num_classes=num_classes,
            pretrained=pretrained,
            deep_supervision=deep_supervision,
        )
    if bb == "primus_3d":
        return Primus3D(
            in_channels=in_channels,
            num_classes=num_classes,
            pretrained=pretrained,
            deep_supervision=deep_supervision,
        )
    if bb == "segmamba_3d":
        return SegMamba3D(
            in_channels=in_channels,
            num_classes=num_classes,
            pretrained=pretrained,
            deep_supervision=deep_supervision,
        )
    if bb == "medsam2_3d":
        return MedSAM2_3D(
            in_channels=in_channels,
            num_classes=num_classes,
            pretrained=pretrained,
            deep_supervision=deep_supervision,
        )
    raise ValueError(f"Unsupported 2025 3D backbone '{backbone}', expected one of {SOTA_3D_2025_BACKBONES}")


def apply_sota_3d_2025_trainable_scope(
    network: nn.Module,
    backbone: str,
    scope: str,
) -> dict[str, int]:
    """
    Apply `all`, `adapter_and_decoder`, `last_encoder_and_decoder`, or `decoder_and_heads`
    parameter freezing rules across `nnunet_resenc_3d`, `primus_3d`, `segmamba_3d`, and `medsam2_3d`.
    """
    sc = str(scope or "all").strip().lower()
    bb = str(backbone or "").strip().lower()

    if sc == "adapter_and_heads":
        from medagent.continual_organ import apply_continual_adapter_and_heads_scope

        return apply_continual_adapter_and_heads_scope(network)

    if sc == "all":
        for p in network.parameters():
            p.requires_grad_(True)
        return {"trainable": sum(1 for p in network.parameters() if p.requires_grad), "frozen": 0}

    matched_any = False
    for name, param in network.named_parameters():
        low = name.lower()
        has_cont_adp = "continual_bottleneck_adapter" in low
        if bb == "medsam2_3d":
            is_dec = low.startswith(("decoder.", "head.", "aux_head."))
            is_adp = low.startswith(("adapters.", "cross_slice_memory.", "input_stem.")) or has_cont_adp
            is_tail = "encoder.model.blocks.10." in low or "encoder.model.blocks.11." in low
            if sc in ("decoder_only", "decoder_and_heads"):
                keep = is_dec
            elif sc == "adapter_and_decoder":
                keep = is_dec or is_adp
            elif sc == "last_encoder_and_decoder":
                keep = is_dec or is_adp or is_tail
            else:
                keep = True
        elif bb == "nnunet_resenc_3d":
            is_dec = low.startswith(("decoder.", "head.", "aux_head."))
            is_tail = low.startswith("encoder.stages.4.")
            if sc in ("decoder_only", "decoder_and_heads"):
                keep = is_dec
            elif sc == "adapter_and_decoder":
                keep = is_dec or has_cont_adp
            elif sc == "last_encoder_and_decoder":
                keep = is_dec or is_tail or has_cont_adp
            else:
                keep = True
        elif bb == "primus_3d":
            is_dec = low.startswith(("decoder.", "head.", "aux_head.", "norm."))
            depth = int(getattr(network, "depth", 8))
            tail_prefixes = tuple(f"blocks.{idx}." for idx in range(max(0, depth - 2), depth))
            is_tail = low.startswith(tail_prefixes)
            if sc in ("decoder_only", "decoder_and_heads"):
                keep = is_dec
            elif sc == "adapter_and_decoder":
                keep = is_dec or has_cont_adp
            elif sc == "last_encoder_and_decoder":
                keep = is_dec or is_tail or has_cont_adp
            else:
                keep = True
        elif bb == "segmamba_3d":
            is_dec = low.startswith(("decoder.", "head.", "aux_head."))
            is_tail = low.startswith("encoder.stages.3.")
            if sc in ("decoder_only", "decoder_and_heads"):
                keep = is_dec
            elif sc == "adapter_and_decoder":
                keep = is_dec or has_cont_adp
            elif sc == "last_encoder_and_decoder":
                keep = is_dec or is_tail or has_cont_adp
            else:
                keep = True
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
