"""2025-2026 True-Pretrained & Mamba 2D Segmentation Backbones: SAM2-UNet, UniMatch V2 (DINOv2), and VM-UNet (SS2D)."""

from __future__ import annotations

import math
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from typing import Any

from einops import rearrange
import torch
import torch.nn as nn
import torch.nn.functional as F

from medagent.semi_supervised import complementary_channel_dropout_masks


def _gn_groups(channels: int, max_groups: int = 8) -> int:
    g = min(max_groups, max(1, int(channels)))
    while channels % g != 0 and g > 1:
        g -= 1
    return g


def _create_timm_model_with_hf_fallback(
    model_name: str,
    *,
    pretrained: bool,
    **kwargs: Any,
) -> nn.Module:
    """Instantiate a timm backbone with automatic HF_ENDPOINT=https://hf-mirror.com fallback on timeout."""
    import timm

    if not pretrained:
        return timm.create_model(model_name, pretrained=False, **kwargs)
    try:
        return timm.create_model(model_name, pretrained=True, **kwargs)
    except Exception as first_exc:
        prev_ep = os.environ.get("HF_ENDPOINT")
        prev_const_ep: str | None = None
        hf_const = None
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        try:
            try:
                import huggingface_hub.constants as _hf_const

                hf_const = _hf_const
                prev_const_ep = getattr(hf_const, "ENDPOINT", None)
                hf_const.ENDPOINT = "https://hf-mirror.com"
            except Exception:
                hf_const = None
            return timm.create_model(model_name, pretrained=True, **kwargs)
        except Exception:
            raise first_exc
        finally:
            if prev_ep is None:
                os.environ.pop("HF_ENDPOINT", None)
            else:
                os.environ["HF_ENDPOINT"] = prev_ep
            if hf_const is not None and prev_const_ep is not None:
                hf_const.ENDPOINT = prev_const_ep


class _ConvGNAct2D(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        padding: int = 1,
        dilation: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False,
        )
        self.norm = nn.GroupNorm(_gn_groups(out_ch), out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class _ResFuse2D(nn.Module):
    """Lightweight residual fusion block for 2D decoders."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.silu(h + self.skip(x))


class _BottleneckPEFTAdapter2D(nn.Module):
    """Lightweight bottleneck PEFT adapter module attached after frozen/tuned backbone stages."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        bottle = max(16, int(channels) // max(1, int(reduction)))
        self.down = nn.Conv2d(channels, bottle, kernel_size=1, bias=True)
        self.act = nn.GELU()
        self.dw = nn.Conv2d(bottle, bottle, kernel_size=3, padding=1, groups=bottle, bias=True)
        self.up = nn.Conv2d(bottle, channels, kernel_size=1, bias=True)
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.down(x))
        h = self.act(self.dw(h))
        return x + self.scale * self.up(h)


class _RFBBlock2D(nn.Module):
    """Multi-scale Receptive Field Block (RFB) projecting Hiera pyramid stages to decoder channels."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        inter = max(16, out_ch // 2)
        self.b0 = _ConvGNAct2D(in_ch, inter, kernel_size=1, padding=0)
        self.b1 = nn.Sequential(
            _ConvGNAct2D(in_ch, inter, kernel_size=1, padding=0),
            _ConvGNAct2D(inter, inter, kernel_size=3, padding=1, dilation=1),
        )
        self.b2 = nn.Sequential(
            _ConvGNAct2D(in_ch, inter, kernel_size=1, padding=0),
            _ConvGNAct2D(inter, inter, kernel_size=3, padding=3, dilation=3),
        )
        self.b3 = nn.Sequential(
            _ConvGNAct2D(in_ch, inter, kernel_size=1, padding=0),
            _ConvGNAct2D(inter, inter, kernel_size=3, padding=5, dilation=5),
        )
        self.merge = nn.Conv2d(inter * 4, out_ch, kernel_size=1, bias=False)
        self.merge_norm = nn.GroupNorm(_gn_groups(out_ch), out_ch)
        self.shortcut = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([self.b0(x), self.b1(x), self.b2(x), self.b3(x)], dim=1)
        out = self.merge_norm(self.merge(cat))
        return F.silu(out + self.shortcut(x))


class SAM2UNet2D(nn.Module):
    """
    SAM2-UNet (2025): Real `timm` `sam2_hiera_tiny` pyramid encoder + bottleneck PEFT adapters +
    RFB multi-scale U-decoder + optional deep supervision auxiliary head.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        pretrained: bool = False,
        dec_ch: int = 64,
        deep_supervision: bool = False,
        freeze_encoder: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = max(1, int(in_channels))
        self.num_classes = max(2, int(num_classes))
        self.using_pretrained = bool(pretrained)
        self.deep_supervision = bool(deep_supervision)
        self.freeze_encoder = bool(freeze_encoder)

        self.input_stem: nn.Module = (
            nn.Conv2d(self.in_channels, 3, kernel_size=1, bias=True)
            if self.in_channels != 3
            else nn.Identity()
        )
        # IMPORTANT: Do NOT pass img_size= kwarg; HieraDet emits [96, 192, 384, 768] natively
        self.encoder = _create_timm_model_with_hf_fallback(
            "sam2_hiera_tiny",
            pretrained=bool(pretrained),
            features_only=True,
        )
        stage_dims = [int(c) for c in self.encoder.feature_info.channels()][-4:]
        if self.freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad_(False)

        self.register_buffer(
            "_im_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "_im_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

        self.adapters = nn.ModuleList([_BottleneckPEFTAdapter2D(ch, reduction=4) for ch in stage_dims])
        self.rfb_blocks = nn.ModuleList([_RFBBlock2D(ch, dec_ch) for ch in stage_dims])
        self.decoder = nn.ModuleDict(
            {
                "fuse3": _ResFuse2D(dec_ch * 2, dec_ch),
                "fuse2": _ResFuse2D(dec_ch * 2, dec_ch),
                "fuse1": _ResFuse2D(dec_ch * 2, dec_ch),
                "refine": _ResFuse2D(dec_ch, dec_ch),
            }
        )
        self.head = nn.Conv2d(dec_ch, self.num_classes, kernel_size=1)
        self.aux_head = nn.Conv2d(dec_ch, self.num_classes, kernel_size=1)

    def _prep_input(self, x: torch.Tensor) -> torch.Tensor:
        rgb = self.input_stem(x)
        if self.using_pretrained and rgb.shape[1] == 3:
            mean = self._im_mean.to(device=rgb.device, dtype=rgb.dtype)
            std = self._im_std.to(device=rgb.device, dtype=rgb.dtype)
            return (rgb - mean) / std
        return rgb

    def forward_with_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, h, w = x.shape
        feats = self.encoder(self._prep_input(x))[-4:]
        adapted = [adp(f) for adp, f in zip(self.adapters, feats)]
        r0, r1, r2, r3 = [rfb(f) for rfb, f in zip(self.rfb_blocks, adapted)]

        u3 = F.interpolate(r3, size=r2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.decoder["fuse3"](torch.cat([u3, r2], dim=1))
        u2 = F.interpolate(d2, size=r1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.decoder["fuse2"](torch.cat([u2, r1], dim=1))
        u1 = F.interpolate(d1, size=r0.shape[-2:], mode="bilinear", align_corners=False)
        d0 = self.decoder["fuse1"](torch.cat([u1, r0], dim=1))

        up = F.interpolate(d0, size=(h, w), mode="bilinear", align_corners=False)
        main_logits = self.head(self.decoder["refine"](up))
        aux_logits = F.interpolate(self.aux_head(d1), size=(h, w), mode="bilinear", align_corners=False)
        return main_logits, aux_logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        main_logits, _ = self.forward_with_aux(x)
        return main_logits


class UniMatchV2DINOv2Net(nn.Module):
    """
    UniMatch V2 (TPAMI 2025) backbone: `vit_small_patch14_dinov2` (`out_indices=(2, 5, 8, 11)`)
    with dynamic 14-aligned resizing, DPT multi-layer fusion decoder, and `forward_dual_features`
    using complementary channel dropout masks.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        pretrained: bool = False,
        dec_ch: int = 96,
    ) -> None:
        super().__init__()
        self.in_channels = max(1, int(in_channels))
        self.num_classes = max(2, int(num_classes))
        self.using_pretrained = bool(pretrained)

        self.input_stem: nn.Module = (
            nn.Conv2d(self.in_channels, 3, kernel_size=1, bias=True)
            if self.in_channels != 3
            else nn.Identity()
        )
        self.encoder = _create_timm_model_with_hf_fallback(
            "vit_small_patch14_dinov2",
            pretrained=bool(pretrained),
            dynamic_img_size=True,
            features_only=True,
            out_indices=(2, 5, 8, 11),
        )
        in_dims = [int(c) for c in self.encoder.feature_info.channels()][-4:]

        self.register_buffer(
            "_im_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "_im_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

        self.decoder = nn.ModuleDict(
            {
                "proj": nn.ModuleList(
                    [
                        nn.Sequential(
                            nn.Conv2d(d, dec_ch, kernel_size=1, bias=False),
                            nn.GroupNorm(_gn_groups(dec_ch), dec_ch),
                            nn.SiLU(inplace=True),
                        )
                        for d in in_dims
                    ]
                ),
                "reassemble_conv": nn.ModuleList(
                    [_ResFuse2D(dec_ch, dec_ch) for _ in range(4)]
                ),
                "fuse3": _ResFuse2D(dec_ch * 2, dec_ch),
                "fuse2": _ResFuse2D(dec_ch * 2, dec_ch),
                "fuse1": _ResFuse2D(dec_ch * 2, dec_ch),
                "refine": _ResFuse2D(dec_ch, dec_ch),
            }
        )
        self.head = nn.Conv2d(dec_ch, self.num_classes, kernel_size=1)

    def _encode_14aligned(self, x: torch.Tensor) -> tuple[list[torch.Tensor], tuple[int, int]]:
        _, _, h, w = x.shape
        work = self.input_stem(x)
        if self.using_pretrained and work.shape[1] == 3:
            mean = self._im_mean.to(device=work.device, dtype=work.dtype)
            std = self._im_std.to(device=work.device, dtype=work.dtype)
            work = (work - mean) / std
        h14 = max(14, int(round(float(h) / 14.0)) * 14)
        w14 = max(14, int(round(float(w) / 14.0)) * 14)
        if (h14, w14) != (h, w):
            work = F.interpolate(work, size=(h14, w14), mode="bilinear", align_corners=False)
        feats = list(self.encoder(work)[-4:])
        return feats, (h, w)

    def _decode_features(
        self,
        feats: list[torch.Tensor],
        out_hw: tuple[int, int],
    ) -> torch.Tensor:
        gh, gw = int(feats[0].shape[-2]), int(feats[0].shape[-1])
        target_sizes = (
            (gh * 4, gw * 4),
            (gh * 2, gw * 2),
            (gh, gw),
            (max(1, gh // 2), max(1, gw // 2)),
        )
        pyr: list[torch.Tensor] = []
        for idx, feat in enumerate(feats):
            p = self.decoder["proj"][idx](feat)
            sz = target_sizes[idx]
            if tuple(p.shape[-2:]) != sz:
                p = F.interpolate(p, size=sz, mode="bilinear", align_corners=False)
            pyr.append(self.decoder["reassemble_conv"][idx](p))

        p0, p1, p2, p3 = pyr
        u3 = F.interpolate(p3, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.decoder["fuse3"](torch.cat([u3, p2], dim=1))
        u2 = F.interpolate(d2, size=p1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.decoder["fuse2"](torch.cat([u2, p1], dim=1))
        u1 = F.interpolate(d1, size=p0.shape[-2:], mode="bilinear", align_corners=False)
        d0 = self.decoder["fuse1"](torch.cat([u1, p0], dim=1))

        up = F.interpolate(d0, size=out_hw, mode="bilinear", align_corners=False)
        return self.head(self.decoder["refine"](up))

    def forward_dual_features(
        self,
        x: torch.Tensor,
        p_drop: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run encoder once and decode two complementary-channel-dropout feature streams."""
        feats, out_hw = self._encode_14aligned(x)
        c_dim = int(feats[0].shape[1])
        m1, m2 = complementary_channel_dropout_masks(
            c_dim,
            p=p_drop,
            device=feats[0].device,
            dtype=feats[0].dtype,
        )
        feats_1 = [f * m1 for f in feats]
        feats_2 = [f * m2 for f in feats]
        return (
            self._decode_features(feats_1, out_hw),
            self._decode_features(feats_2, out_hw),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats, out_hw = self._encode_14aligned(x)
        return self._decode_features(feats, out_hw)


class _SS2D(nn.Module):
    """
    Pure-PyTorch + `einops` 4-direction Selective Scan 2D (row-fwd, row-bwd, col-fwd, col-bwd)
    using O(log L) parallel associative selective recurrence (zero `mamba_ssm` dependency).
    """

    def __init__(self, d_model: int, expand: float = 1.5) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_inner = max(16, int(round(self.d_model * float(expand))))
        self.norm = nn.GroupNorm(_gn_groups(self.d_model), self.d_model)
        self.in_proj = nn.Conv2d(self.d_model, self.d_inner * 2, kernel_size=1, bias=True)
        self.dw_conv = nn.Conv2d(
            self.d_inner,
            self.d_inner,
            kernel_size=3,
            padding=1,
            groups=self.d_inner,
            bias=True,
        )
        self.dt_proj = nn.Conv2d(self.d_inner, self.d_inner, kernel_size=1, bias=True)
        self.b_proj = nn.Conv2d(self.d_inner, self.d_inner, kernel_size=1, bias=True)
        self.c_proj = nn.Conv2d(self.d_inner, self.d_inner, kernel_size=1, bias=True)
        self.out_norm = nn.GroupNorm(_gn_groups(self.d_inner), self.d_inner)
        self.out_proj = nn.Conv2d(self.d_inner, self.d_model, kernel_size=1, bias=True)

    @staticmethod
    def _parallel_selective_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Exact parallel prefix scan solving h_t = a_t * h_{t-1} + b_t in float32."""
        a_cur = a.float()
        b_cur = b.float()
        seq_len = int(a_cur.shape[-1])
        stride = 1
        while stride < seq_len:
            a_prev = a_cur[..., :-stride]
            b_prev = b_cur[..., :-stride]
            a_hi = a_cur[..., stride:]
            b_hi = b_cur[..., stride:]
            a_new = a_hi * a_prev
            b_new = a_hi * b_prev + b_hi
            a_cur = torch.cat([a_cur[..., :stride], a_new], dim=-1)
            b_cur = torch.cat([b_cur[..., :stride], b_new], dim=-1)
            stride *= 2
        return b_cur

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        x_norm = self.norm(x)
        u, z = self.in_proj(x_norm).chunk(2, dim=1)
        u = F.silu(self.dw_conv(u))

        dt = F.softplus(self.dt_proj(u)) + 0.05
        a_gate = torch.exp(-dt)
        b_term = (1.0 - a_gate) * (u * torch.tanh(self.b_proj(u)))
        c_gate = torch.sigmoid(self.c_proj(u))

        # 4 directional flattenings via einops: row-fwd, row-bwd, col-fwd, col-bwd
        a_rf = rearrange(a_gate, "b c h w -> b c (h w)")
        b_rf = rearrange(b_term, "b c h w -> b c (h w)")
        a_rb = torch.flip(a_rf, dims=(-1,))
        b_rb = torch.flip(b_rf, dims=(-1,))

        a_cf = rearrange(a_gate, "b c h w -> b c (w h)")
        b_cf = rearrange(b_term, "b c h w -> b c (w h)")
        a_cb = torch.flip(a_cf, dims=(-1,))
        b_cb = torch.flip(b_cf, dims=(-1,))

        a_all = torch.cat([a_rf, a_rb, a_cf, a_cb], dim=0)
        b_all = torch.cat([b_rf, b_rb, b_cf, b_cb], dim=0)
        y_all = self._parallel_selective_scan(a_all, b_all).to(dtype=x.dtype)

        bsz = int(x.shape[0])
        y_rf, y_rb, y_cf, y_cb = y_all.split(bsz, dim=0)

        m_rf = rearrange(y_rf, "b c (h w) -> b c h w", h=h, w=w)
        m_rb = rearrange(torch.flip(y_rb, dims=(-1,)), "b c (h w) -> b c h w", h=h, w=w)
        m_cf = rearrange(y_cf, "b c (w h) -> b c h w", h=h, w=w)
        m_cb = rearrange(torch.flip(y_cb, dims=(-1,)), "b c (w h) -> b c h w", h=h, w=w)

        y_merged = 0.25 * (m_rf + m_rb + m_cf + m_cb) * c_gate
        y_gated = self.out_norm(y_merged) * F.silu(z)
        return x + self.out_proj(y_gated)


class _VSSBlock2D(nn.Module):
    """Visual State-Space (VSS) block combining 4-direction SS2D with a residual Conv-FFN."""

    def __init__(self, channels: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.ss2d = _SS2D(d_model=channels, expand=1.5)
        hidden = max(channels, int(round(channels * float(mlp_ratio))))
        self.ffn_norm = nn.GroupNorm(_gn_groups(channels), channels)
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ss2d(x)
        return h + self.ffn(self.ffn_norm(h))


class VMUNet2D(nn.Module):
    """
    VM-UNet 2D: Pretrained `timm` `mambaout_tiny` encoder (`NHWC->NCHW`) when `pretrained=True`,
    or pure-PyTorch + `einops` 4-direction SS2D hierarchical encoder when `pretrained=False`,
    paired with `_ResFuse2D` + `_VSSBlock2D` (`_SS2D`) decoder.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        pretrained: bool = False,
        dims: tuple[int, int, int, int] = (48, 96, 192, 384),
    ) -> None:
        super().__init__()
        self.in_channels = max(1, int(in_channels))
        self.num_classes = max(2, int(num_classes))
        self.using_pretrained = bool(pretrained)

        if self.using_pretrained:
            self.input_stem: nn.Module = (
                nn.Conv2d(self.in_channels, 3, kernel_size=1, bias=True)
                if self.in_channels != 3
                else nn.Identity()
            )
            self.encoder: nn.Module = _create_timm_model_with_hf_fallback(
                "mambaout_tiny",
                pretrained=True,
                features_only=True,
            )
            stage_dims = [int(c) for c in self.encoder.feature_info.channels()][-4:]
            self.dims: tuple[int, int, int, int] = tuple(stage_dims)  # type: ignore[assignment]
            self.register_buffer(
                "_im_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
            )
            self.register_buffer(
                "_im_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
            )
        else:
            self.dims = tuple(int(d) for d in dims)  # type: ignore[assignment]
            d0, d1, d2, d3 = self.dims
            self.encoder = nn.ModuleDict(
                {
                    "patch_embed": nn.Sequential(
                        nn.Conv2d(self.in_channels, d0, kernel_size=4, stride=4, bias=False),
                        nn.GroupNorm(_gn_groups(d0), d0),
                        nn.GELU(),
                    ),
                    "stages": nn.ModuleList(
                        [
                            nn.Sequential(_VSSBlock2D(d0), _VSSBlock2D(d0)),
                            nn.Sequential(
                                nn.Conv2d(d0, d1, kernel_size=2, stride=2, bias=False),
                                nn.GroupNorm(_gn_groups(d1), d1),
                                _VSSBlock2D(d1),
                                _VSSBlock2D(d1),
                            ),
                            nn.Sequential(
                                nn.Conv2d(d1, d2, kernel_size=2, stride=2, bias=False),
                                nn.GroupNorm(_gn_groups(d2), d2),
                                _VSSBlock2D(d2),
                                _VSSBlock2D(d2),
                            ),
                            nn.Sequential(
                                nn.Conv2d(d2, d3, kernel_size=2, stride=2, bias=False),
                                nn.GroupNorm(_gn_groups(d3), d3),
                                _VSSBlock2D(d3),
                                _VSSBlock2D(d3),
                            ),
                        ]
                    ),
                }
            )

        d0, d1, d2, d3 = self.dims
        self.decoder = nn.ModuleDict(
            {
                "proj3": nn.Conv2d(d3, d2, kernel_size=1, bias=False),
                "fuse3": nn.Sequential(_ResFuse2D(d2 * 2, d2), _VSSBlock2D(d2)),
                "proj2": nn.Conv2d(d2, d1, kernel_size=1, bias=False),
                "fuse2": nn.Sequential(_ResFuse2D(d1 * 2, d1), _VSSBlock2D(d1)),
                "proj1": nn.Conv2d(d1, d0, kernel_size=1, bias=False),
                "fuse1": nn.Sequential(_ResFuse2D(d0 * 2, d0), _VSSBlock2D(d0)),
                "refine": _ResFuse2D(d0, d0),
            }
        )
        self.head = nn.Conv2d(d0, self.num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32
        work = F.pad(x, (0, pad_w, 0, pad_h)) if (pad_h or pad_w) else x

        if self.using_pretrained:
            rgb = self.input_stem(work)
            if rgb.shape[1] == 3:
                mean = self._im_mean.to(device=rgb.device, dtype=rgb.dtype)
                std = self._im_std.to(device=rgb.device, dtype=rgb.dtype)
                rgb = (rgb - mean) / std
            raw_feats = list(self.encoder(rgb)[-4:])
            skips: list[torch.Tensor] = []
            for f, exp_ch in zip(raw_feats, self.dims):
                if f.ndim == 4 and f.shape[-1] == exp_ch and f.shape[1] != exp_ch:
                    f = f.permute(0, 3, 1, 2).contiguous()
                skips.append(f)
        else:
            cur = self.encoder["patch_embed"](work)
            skips = []
            for stage in self.encoder["stages"]:
                cur = stage(cur)
                skips.append(cur)

        f0, f1, f2, f3 = skips
        u3 = F.interpolate(self.decoder["proj3"](f3), size=f2.shape[-2:], mode="bilinear", align_corners=False)
        x2 = self.decoder["fuse3"](torch.cat([u3, f2], dim=1))
        u2 = F.interpolate(self.decoder["proj2"](x2), size=f1.shape[-2:], mode="bilinear", align_corners=False)
        x1 = self.decoder["fuse2"](torch.cat([u2, f1], dim=1))
        u1 = F.interpolate(self.decoder["proj1"](x1), size=f0.shape[-2:], mode="bilinear", align_corners=False)
        x0 = self.decoder["fuse1"](torch.cat([u1, f0], dim=1))

        up = F.interpolate(x0, size=work.shape[-2:], mode="bilinear", align_corners=False)
        logits = self.head(self.decoder["refine"](up))
        return logits[..., :h, :w]


def apply_sota_2025_trainable_scope(
    network: nn.Module,
    backbone: str,
    scope: str,
) -> dict[str, int]:
    """
    Apply `all`, `adapter_and_decoder`, `last_encoder_and_decoder`, `decoder_and_heads`, or
    `decoder_only` freezing rules cleanly across `sam2_unet`, `unimatch_v2_dinov2`, and `vm_unet_2d`.
    """
    sc = str(scope or "all").strip().lower()
    bb = str(backbone or "").strip().lower()

    if sc == "all":
        for p in network.parameters():
            p.requires_grad_(True)
        return {"trainable": sum(1 for p in network.parameters() if p.requires_grad), "frozen": 0}

    matched_any = False
    for name, param in network.named_parameters():
        low = name.lower()
        if bb == "sam2_unet":
            is_dec = low.startswith(("rfb_blocks.", "decoder.", "head.", "aux_head.", "input_stem."))
            is_adp = low.startswith("adapters.")
            is_tail = "encoder.model.blocks.10." in low or "encoder.model.blocks.11." in low
            if sc == "decoder_only":
                keep = is_dec
            elif sc in ("decoder_and_heads", "adapter_and_decoder"):
                keep = is_dec or is_adp
            elif sc == "last_encoder_and_decoder":
                keep = is_dec or is_adp or is_tail
            else:
                keep = True
        elif bb == "unimatch_v2_dinov2":
            is_dec = low.startswith(("decoder.", "head.", "input_stem."))
            is_tail_2 = any(
                tok in low for tok in ("blocks.10.", "blocks.11.", "encoder.model.norm.")
            )
            is_tail_4 = any(
                tok in low
                for tok in ("blocks.8.", "blocks.9.", "blocks.10.", "blocks.11.", "encoder.model.norm.")
            )
            if sc in ("decoder_only", "decoder_and_heads"):
                keep = is_dec
            elif sc == "adapter_and_decoder":
                keep = is_dec or is_tail_2
            elif sc == "last_encoder_and_decoder":
                keep = is_dec or is_tail_4
            else:
                keep = True
        elif bb == "vm_unet_2d":
            is_dec = low.startswith(("decoder.", "head.", "aux_head.", "input_stem."))
            is_tail = (
                low.startswith(("encoder.stages.3.", "encoder.stages_3."))
                or ("stages.3." in low)
                or ("stages_3." in low)
            )
            if sc in ("decoder_only", "decoder_and_heads"):
                keep = is_dec
            elif sc in ("adapter_and_decoder", "last_encoder_and_decoder"):
                keep = is_dec or is_tail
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


def _to_unit_float_2d(image: Any) -> tuple[Any, bool]:
    """Normalize a 2D image tensor or NumPy array cleanly to [0, 1] float32 without mutation."""
    if isinstance(image, torch.Tensor):
        is_u8 = image.dtype == torch.uint8 or (
            image.numel() > 0 and float(image.max().item()) > 1.5
        )
        x = image.float() / 255.0 if is_u8 else image.float()
        return torch.clamp(x, 0.0, 1.0), True

    import numpy as np

    arr = np.asarray(image)
    is_u8_np = (arr.dtype == np.uint8 or float(np.max(arr)) > 1.5) if arr.size > 0 else False
    x_np = arr.astype(np.float32) / 255.0 if is_u8_np else arr.astype(np.float32)
    return np.clip(x_np, 0.0, 1.0).astype(np.float32, copy=False), False


def apply_deterministic_photometric_shift_2d(
    image: Any,
    *,
    contrast: float = 0.78,
    brightness: float = -0.08,
    gamma: float = 1.22,
) -> Any:
    """
    Apply a deterministic photometric domain-shift proxy in [0, 1] before ImageNet
    normalization (gamma -> contrast around 0.5 -> brightness -> clamp [0, 1]),
    leaving segmentation ground-truth masks completely untouched.
    """
    x01, is_torch = _to_unit_float_2d(image)
    if is_torch:
        shifted = (torch.pow(x01, float(gamma)) - 0.5) * float(contrast) + 0.5 + float(brightness)
        return torch.clamp(shifted, 0.0, 1.0)

    import numpy as np

    shifted_np = (np.power(x01, float(gamma)) - 0.5) * float(contrast) + 0.5 + float(brightness)
    return np.clip(shifted_np, 0.0, 1.0).astype(np.float32)


def _rgb_channel_axis(shape: tuple[int, ...]) -> int | None:
    if len(shape) == 3 and shape[0] == 3:
        return 0
    if len(shape) == 4 and shape[1] == 3:
        return 1
    if len(shape) == 3 and shape[-1] == 3:
        return -1
    return None


def apply_deterministic_color_nbi_shift_2d(image: Any) -> Any:
    """
    Apply a deterministic RGB color-temperature / hue-saturation shift in [0, 1]
    simulating white-light vs Narrow-Band Imaging (NBI) colonoscopy mucosa.
    """
    x01, is_torch = _to_unit_float_2d(image)
    c_axis = _rgb_channel_axis(tuple(x01.shape))
    if c_axis is None:
        return torch.clamp(0.78 * x01, 0.0, 1.0) if is_torch else (0.78 * x01).astype("float32")

    if is_torch:
        r, g, b = torch.unbind(x01, dim=c_axis)
        r_nbi = 0.42 * r + 0.28 * g + 0.05 * b
        g_nbi = 0.12 * r + 0.82 * g + 0.14 * b
        b_nbi = 0.06 * r + 0.24 * g + 0.85 * b
        return torch.clamp(torch.stack((r_nbi, g_nbi, b_nbi), dim=c_axis), 0.0, 1.0)

    import numpy as np

    if c_axis == 0:
        r, g, b = x01[0], x01[1], x01[2]
    elif c_axis == 1:
        r, g, b = x01[:, 0], x01[:, 1], x01[:, 2]
    else:
        r, g, b = x01[..., 0], x01[..., 1], x01[..., 2]
    r_nbi = 0.42 * r + 0.28 * g + 0.05 * b
    g_nbi = 0.12 * r + 0.82 * g + 0.14 * b
    b_nbi = 0.06 * r + 0.24 * g + 0.85 * b
    out = np.stack((r_nbi, g_nbi, b_nbi), axis=c_axis)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_deterministic_glare_lowcontrast_2d(image: Any) -> Any:
    """
    Apply deterministic endoscopic specular glare highlights + mild 3x3 spatial blur
    + low local contrast in [0, 1] without RNG or ground-truth leakage.
    """
    import numpy as np

    x01, is_torch = _to_unit_float_2d(image)
    arr_np = x01.detach().cpu().numpy().astype(np.float32) if is_torch else x01
    is_hwc = arr_np.ndim == 3 and arr_np.shape[-1] == 3 and arr_np.shape[0] != 3
    h_ax, w_ax = (0, 1) if is_hwc else (arr_np.ndim - 2, arr_np.ndim - 1)
    h, w = int(arr_np.shape[h_ax]), int(arr_np.shape[w_ax])

    # Separable 3x3 Gaussian blur [0.25, 0.5, 0.25] with edge replication
    pad_h = [(0, 0)] * arr_np.ndim
    pad_h[h_ax] = (1, 1)
    ph = np.pad(arr_np, pad_h, mode="edge")
    sl_h0 = [slice(None)] * arr_np.ndim
    sl_h1 = [slice(None)] * arr_np.ndim
    sl_h2 = [slice(None)] * arr_np.ndim
    sl_h0[h_ax] = slice(0, h)
    sl_h1[h_ax] = slice(1, h + 1)
    sl_h2[h_ax] = slice(2, h + 2)
    blur_h = 0.25 * ph[tuple(sl_h0)] + 0.50 * ph[tuple(sl_h1)] + 0.25 * ph[tuple(sl_h2)]

    pad_w = [(0, 0)] * arr_np.ndim
    pad_w[w_ax] = (1, 1)
    pw = np.pad(blur_h, pad_w, mode="edge")
    sl_w0 = [slice(None)] * arr_np.ndim
    sl_w1 = [slice(None)] * arr_np.ndim
    sl_w2 = [slice(None)] * arr_np.ndim
    sl_w0[w_ax] = slice(0, w)
    sl_w1[w_ax] = slice(1, w + 1)
    sl_w2[w_ax] = slice(2, w + 2)
    blurred = 0.25 * pw[tuple(sl_w0)] + 0.50 * pw[tuple(sl_w1)] + 0.25 * pw[tuple(sl_w2)]

    low_c = (blurred - 0.5) * 0.68 + 0.48
    yy = np.linspace(0.0, 1.0, max(1, h), dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, max(1, w), dtype=np.float32)[None, :]
    glare = (
        0.50 * np.exp(-((yy - 0.28) ** 2 + (xx - 0.32) ** 2) / (2.0 * (0.055**2)))
        + 0.42 * np.exp(-((yy - 0.68) ** 2 + (xx - 0.72) ** 2) / (2.0 * (0.045**2)))
    ).astype(np.float32)

    if is_hwc:
        glare_b = glare[:, :, None]
    else:
        b_shape = [1] * (arr_np.ndim - 2) + [h, w]
        glare_b = glare.reshape(b_shape)

    out_np = np.clip(low_c + glare_b, 0.0, 1.0).astype(np.float32)
    if is_torch:
        return torch.from_numpy(out_np).to(device=image.device, dtype=torch.float32)
    return out_np


def _mean_normalized_entropy_2d(probs: Any) -> float:
    import numpy as np

    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 2:
        p1 = np.clip(arr, 0.0, 1.0)
        arr = np.stack([1.0 - p1, p1], axis=0)
    if arr.ndim != 3:
        raise ValueError(f"Expected (C, H, W) probabilities, got shape {arr.shape}")
    p = np.clip(arr, 1e-12, 1.0)
    p = p / np.maximum(p.sum(axis=0, keepdims=True), 1e-12)
    num_classes = max(2, int(p.shape[0]))
    ent_map = -np.sum(p * np.log(p), axis=0) / math.log(float(num_classes))
    ent_all = float(np.mean(ent_map))
    fg_prob = 1.0 - p[0]
    fg_region = (np.argmax(p, axis=0) > 0) | (fg_prob > 0.1)
    if np.any(fg_region):
        val = 0.5 * ent_all + 0.5 * float(np.mean(ent_map[fg_region]))
    else:
        val = ent_all
    return float(max(0.0, min(1.0, val)))


def evaluate_shifted_dev_proxy_2d(
    trainer: Any,
    protocol: Any,
    *,
    clean_dev_dice: float | None = None,
    contrast: float = 0.78,
    brightness: float = -0.08,
    gamma: float = 1.22,
    max_cases: int | None = None,
) -> dict[str, float]:
    """
    Zero-leakage multi-probe shifted-dev proxy evaluated strictly on source `control_dev`.
    Evaluates `photometric_gamma`, `color_nbi_shift`, and `glare_lowcontrast`.
    Zero external target-center data is read and zero ground-truth labels are modified.
    Returns worst-case `shifted_dev_dice`, `shifted_dev_fn_empty_rate`,
    `clean_to_shifted_drop`, per-probe Dice diagnostics, and `shifted_dev_entropy_rise`
    when probability predictions are available.
    """
    import numpy as np
    from medagent.metrics import evaluate_dataset_cases

    if hasattr(trainer, "evaluate_shifted_dev"):
        res = trainer.evaluate_shifted_dev(
            protocol=protocol,
            clean_dev_dice=clean_dev_dice,
            contrast=contrast,
            brightness=brightness,
            gamma=gamma,
            max_cases=max_cases,
        )
        return {str(k): float(v) for k, v in dict(res or {}).items()}

    ds = getattr(trainer, "control_dev_dataset", None)
    pred_fn = getattr(trainer, "_predict_single_2d", None) or getattr(trainer, "predict_single_2d", None)
    prob_fn = getattr(trainer, "_predict_single_2d_probs", None) or getattr(
        trainer, "predict_single_2d_probs", None
    )
    if pred_fn is None and prob_fn is None:
        return {}

    zero_label_dev = bool(getattr(trainer, "control_dev_zero_label", False))
    is_label_free_dev = (ds is None) or bool(getattr(ds, "is_unlabeled", False)) or zero_label_dev
    if is_label_free_dev:
        u_ds = getattr(trainer, "unlabeled_dataset", None)
        if zero_label_dev and u_ds is not None and len(u_ds) > 0:
            lf_ds = u_ds
        elif ds is not None and len(ds) > 0:
            lf_ds = ds
        elif u_ds is not None and len(u_ds) > 0:
            lf_ds = u_ds
        else:
            lf_ds = getattr(trainer, "labeled_dataset", None)
        if lf_ds is None or len(lf_ds) <= 0:
            return {}
        ds = lf_ds
    elif ds is None or len(ds) <= 0:
        return {}

    n_total = len(ds)
    if n_total <= 0:
        return {}
    if is_label_free_dev:
        limit = min(n_total, max(1, int(max_cases))) if max_cases is not None else min(n_total, 32)
    else:
        limit = n_total if max_cases is None else min(n_total, max(1, int(max_cases)))

    num_classes = int(getattr(trainer, "num_classes", 2))
    eval_orig = bool(getattr(trainer, "eval_at_original_size", False))
    has_sp = hasattr(ds, "get_spacing_mm")
    default_sp = getattr(trainer, "spacing_mm", (1.0, 1.0))

    # Avoid double-forwarding when Vision2DTrainerAdapter._predict_single_2d is unpatched
    trainer_dict = getattr(trainer, "__dict__", {})
    derive_pred_from_probs = (
        prob_fn is not None
        and (
            pred_fn is None
            or (
                "_predict_single_2d" not in trainer_dict
                and "predict_single_2d" not in trainer_dict
                and getattr(getattr(type(trainer), "_predict_single_2d", None), "__qualname__", "")
                == "Vision2DTrainerAdapter._predict_single_2d"
            )
        )
    )

    def _infer(img_in: Any, target_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray | None]:
        probs_out: np.ndarray | None = None
        if prob_fn is not None:
            probs_out = np.asarray(prob_fn(img_in, target_out_hw=target_hw), dtype=np.float32)
        if derive_pred_from_probs and probs_out is not None:
            pred_out = probs_out.argmax(axis=0).astype(np.uint8)
        else:
            assert pred_fn is not None
            pred_out = pred_fn(img_in, target_out_hw=target_hw)
        return pred_out, probs_out

    probes: tuple[tuple[str, Any], ...] = (
        (
            "photometric_gamma",
            lambda img: apply_deterministic_photometric_shift_2d(
                img, contrast=contrast, brightness=brightness, gamma=gamma
            ),
        ),
        ("color_nbi_shift", apply_deterministic_color_nbi_shift_2d),
        ("glare_lowcontrast", apply_deterministic_glare_lowcontrast_2d),
    )

    if is_label_free_dev:
        from medagent.quality_estimator import LabelFreeQualityEstimator

        lf_est = LabelFreeQualityEstimator()
        clean_entropies_lf: list[float] = []
        clean_q_lf: list[float] = []
        probe_entropies_lf: dict[str, list[float]] = {name: [] for name, _ in probes}
        probe_q_lf: dict[str, list[float]] = {name: [] for name, _ in probes}
        probe_empty_lf: dict[str, list[float]] = {name: [] for name, _ in probes}
        default_hw = tuple(int(v) for v in getattr(trainer, "img_size", (352, 352))[:2])

        for idx in range(limit):
            # Strictly NEVER read gt in label-free dev0 mode
            _cid, _pid, img_arr, _ = ds.load_full_case(idx)
            arr_np = np.asarray(img_arr)
            if arr_np.ndim == 2:
                tgt_hw = (int(arr_np.shape[0]), int(arr_np.shape[1]))
            elif arr_np.ndim >= 3 and arr_np.shape[0] <= 4:
                tgt_hw = (int(arr_np.shape[1]), int(arr_np.shape[2]))
            elif arr_np.ndim >= 3:
                tgt_hw = (int(arr_np.shape[0]), int(arr_np.shape[1]))
            else:
                tgt_hw = default_hw

            pred_c, probs_c = _infer(img_arr, tgt_hw)
            if probs_c is not None:
                clean_entropies_lf.append(_mean_normalized_entropy_2d(probs_c))
                m_c = lf_est.score_logits_or_probs(probs_c, None, spatial_dims=2, is_batched=False)
                clean_q_lf.append(float(m_c.quality_score))
            for probe_name, probe_fn in probes:
                shifted_img = probe_fn(img_arr)
                pred_s, probs_s = _infer(shifted_img, tgt_hw)
                probe_empty_lf[probe_name].append(
                    0.0 if (pred_s is not None and bool(np.any(np.asarray(pred_s) > 0))) else 1.0
                )
                if probs_s is not None:
                    probe_entropies_lf[probe_name].append(_mean_normalized_entropy_2d(probs_s))
                    m_s = lf_est.score_logits_or_probs(
                        probs_c if probs_c is not None else probs_s,
                        probs_s,
                        spatial_dims=2,
                        is_batched=False,
                    )
                    probe_q_lf[probe_name].append(float(m_s.quality_score))

        out_lf: dict[str, float] = {
            "label_free_shifted_audit": 1.0,
            "shifted_dev_pred_empty_rate": round(
                max(
                    (sum(probe_empty_lf[n]) / max(1, len(probe_empty_lf[n])))
                    for n, _ in probes
                ),
                6,
            ),
        }
        if clean_entropies_lf and all(probe_entropies_lf[n] for n, _ in probes):
            clean_ent_val = float(sum(clean_entropies_lf) / len(clean_entropies_lf))
            worst_probe_ent = max(
                float(sum(probe_entropies_lf[n]) / len(probe_entropies_lf[n]))
                for n, _ in probes
            )
            out_lf["shifted_dev_entropy_rise"] = round(worst_probe_ent - clean_ent_val, 6)
        if clean_q_lf and all(probe_q_lf[n] for n, _ in probes):
            clean_q_val = float(sum(clean_q_lf) / len(clean_q_lf))
            worst_q_val = min(
                float(sum(probe_q_lf[n]) / len(probe_q_lf[n]))
                for n, _ in probes
            )
            out_lf["clean_dev_lfqe"] = round(clean_q_val, 6)
            out_lf["shifted_dev_lfqe"] = round(worst_q_val, 6)
            out_lf["clean_to_shifted_lfqe_drop"] = round(clean_q_val - worst_q_val, 6)
        return out_lf

    clean_cases: list[dict[str, Any]] = []
    clean_entropies: list[float] = []
    probe_cases: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in probes}
    probe_entropies: dict[str, list[float]] = {name: [] for name, _ in probes}

    for idx in range(limit):
        if eval_orig and hasattr(ds, "load_full_case"):
            try:
                cid, pid, img_arr, gt_arr = ds.load_full_case(idx, use_original_size=True)
            except TypeError:
                cid, pid, img_arr, gt_arr = ds.load_full_case(idx)
        else:
            cid, pid, img_arr, gt_arr = ds.load_full_case(idx)
        assert gt_arr is not None
        gt_u8 = (gt_arr > 0).astype(np.uint8) if num_classes == 2 else gt_arr.astype(np.uint8)
        sp_raw = ds.get_spacing_mm(cid) if has_sp else default_sp
        sp_2d = (float(sp_raw[-2]), float(sp_raw[-1]))

        if clean_dev_dice is None or prob_fn is not None:
            pred_clean, probs_clean = _infer(img_arr, gt_u8.shape)
            if clean_dev_dice is None:
                clean_cases.append(
                    {
                        "case_id": cid,
                        "patient_id": pid,
                        "pred": pred_clean,
                        "gt": gt_u8,
                        "spacing_mm": sp_2d,
                    }
                )
            if probs_clean is not None:
                clean_entropies.append(_mean_normalized_entropy_2d(probs_clean))

        for probe_name, probe_fn in probes:
            shifted_img = probe_fn(img_arr)
            pred_shifted, probs_shifted = _infer(shifted_img, gt_u8.shape)
            probe_cases[probe_name].append(
                {
                    "case_id": cid,
                    "patient_id": pid,
                    "pred": pred_shifted,
                    "gt": gt_u8,
                    "spacing_mm": sp_2d,
                }
            )
            if probs_shifted is not None:
                probe_entropies[probe_name].append(_mean_normalized_entropy_2d(probs_shifted))

    if clean_dev_dice is None:
        clean_rep = evaluate_dataset_cases(clean_cases, protocol, include_surface_metrics=False)
        clean_dice_val = float(clean_rep["macro_dice"])
    else:
        clean_dice_val = float(clean_dev_dice)

    probe_dices: dict[str, float] = {}
    probe_fn_empties: dict[str, float] = {}
    for probe_name, _ in probes:
        cases = probe_cases[probe_name]
        rep = evaluate_dataset_cases(cases, protocol, include_surface_metrics=False)
        probe_dices[probe_name] = float(rep["macro_dice"])

        nonempty_gt = 0
        fn_empty = 0
        for item in cases:
            if bool(np.any(item["gt"] > 0)):
                nonempty_gt += 1
                pred_arr = item.get("pred")
                if pred_arr is None or not bool(np.any(np.asarray(pred_arr) > 0)):
                    fn_empty += 1
        probe_fn_empties[probe_name] = (
            float(fn_empty) / float(nonempty_gt) if nonempty_gt > 0 else 0.0
        )

    worst_shifted_dice = min(probe_dices.values())
    worst_fn_empty_rate = max(probe_fn_empties.values())
    max_drop = clean_dice_val - worst_shifted_dice

    out: dict[str, float] = {
        "clean_dev_dice": round(clean_dice_val, 6),
        "shifted_dev_dice": round(worst_shifted_dice, 6),
        "shifted_dev_fn_empty_rate": round(worst_fn_empty_rate, 6),
        "clean_to_shifted_drop": round(max_drop, 6),
        "probe_photometric_gamma_dice": round(probe_dices["photometric_gamma"], 6),
        "probe_color_nbi_shift_dice": round(probe_dices["color_nbi_shift"], 6),
        "probe_glare_lowcontrast_dice": round(probe_dices["glare_lowcontrast"], 6),
    }
    if prob_fn is not None and clean_entropies and all(probe_entropies[n] for n, _ in probes):
        clean_ent_val = float(sum(clean_entropies) / len(clean_entropies))
        worst_probe_ent = max(
            float(sum(probe_entropies[n]) / len(probe_entropies[n]))
            for n, _ in probes
        )
        out["shifted_dev_entropy_rise"] = round(worst_probe_ent - clean_ent_val, 6)
    return out
