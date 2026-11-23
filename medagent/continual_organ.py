"""Stage 8D: Incremental / Continual New-Organ Anti-Forgetting Governance primitives (MiB + Pseudo-Completion + Bottleneck PEFT)."""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import copy
import json
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from medagent.schemas import ActionProposal, DiagnosisBlock, ObservationPacket


def _unwrap_model(model: Any) -> Any:
    return getattr(model, "_orig_mod", model)


def _first_scale(tensor_or_list: Any) -> Any:
    if isinstance(tensor_or_list, (list, tuple)):
        return tensor_or_list[0]
    return tensor_or_list


def _set_module_by_name(root: nn.Module, dotted_name: str, new_mod: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent: Any = root
    for part in parts[:-1]:
        if part.isdigit() and isinstance(parent, (nn.Sequential, nn.ModuleList)):
            parent = parent[int(part)]
        elif isinstance(parent, nn.ModuleDict):
            parent = parent[part]
        else:
            parent = getattr(parent, part)
    leaf = parts[-1]
    if leaf.isdigit() and isinstance(parent, (nn.Sequential, nn.ModuleList)):
        parent[int(leaf)] = new_mod
    elif isinstance(parent, nn.ModuleDict):
        parent[leaf] = new_mod
    else:
        setattr(parent, leaf, new_mod)


def _get_module_by_name(root: nn.Module, dotted_name: str) -> nn.Module:
    if not dotted_name:
        return root
    cur: Any = root
    for part in dotted_name.split("."):
        if part.isdigit() and isinstance(cur, (nn.Sequential, nn.ModuleList)):
            cur = cur[int(part)]
        elif isinstance(cur, nn.ModuleDict):
            cur = cur[part]
        else:
            cur = getattr(cur, part)
    return cur


# ---------------------------------------------------------------------------
# 1. Lossless Head Expansion + MiB Background-Shift Bias Init
# ---------------------------------------------------------------------------

_HEAD_CONTAINER_NAMES: tuple[str, ...] = (
    "seg_outputs",
    "seg_layers",
    "deep_supervision_heads",
    "ds_heads",
)

_HEAD_ATTR_NAMES: tuple[str, ...] = (
    "seg_head",
    "aux_head",
    "head",
    "out_head",
    "conv_final",
    "final_conv",
    "out_conv",
    "seg_layer",
    "classifier",
    "out",
    "outc",
)


def _expand_conv_layer_mib(
    conv: nn.Conv2d | nn.Conv3d,
    old_num_classes: int,
    new_num_classes: int,
) -> nn.Conv2d | nn.Conv3d:
    """
    Expand a Conv2d/Conv3d classification head from `old_num_classes` to `new_num_classes`
    using MiB background-shift initialization:
      w_new = w_bg (copied verbatim)
      b_bg' = b_new = b_bg - log(1 + K_new_added)
    Bias-less heads (`bias is None`) are cleanly converted to `bias=True` so step-0
    old-organ softmax probabilities remain invariant within floating-point precision (< 1e-5).
    """
    old_k = int(old_num_classes)
    new_k = int(new_num_classes)
    if old_k < 2:
        raise ValueError(f"old_num_classes must be >= 2, got {old_k}")
    if new_k < old_k:
        raise ValueError(f"new_num_classes ({new_k}) must be >= old_num_classes ({old_k})")
    if int(conv.out_channels) != old_k:
        raise ValueError(
            f"Expected conv.out_channels == old_num_classes ({old_k}), got {conv.out_channels}"
        )

    conv_cls = type(conv)
    if new_k == old_k:
        cloned = conv_cls(
            in_channels=conv.in_channels,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=(conv.bias is not None),
            padding_mode=conv.padding_mode,
            device=conv.weight.device,
            dtype=conv.weight.dtype,
        )
        with torch.no_grad():
            cloned.weight.copy_(conv.weight)
            if conv.bias is not None and cloned.bias is not None:
                cloned.bias.copy_(conv.bias)
        return cloned

    k_added = new_k - old_k
    groups = conv.groups if (conv.in_channels % conv.groups == 0 and new_k % conv.groups == 0) else 1
    expanded = conv_cls(
        in_channels=conv.in_channels,
        out_channels=new_k,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=groups,
        bias=True,
        padding_mode=conv.padding_mode,
        device=conv.weight.device,
        dtype=conv.weight.dtype,
    )
    with torch.no_grad():
        expanded.weight[:old_k].copy_(conv.weight[:old_k])
        w_bg = conv.weight[0:1].expand(k_added, *conv.weight.shape[1:])
        expanded.weight[old_k:new_k].copy_(w_bg)

        if conv.bias is not None:
            old_b = conv.bias[:old_k].detach().float()
        else:
            old_b = torch.zeros((old_k,), device=conv.weight.device, dtype=torch.float32)

        new_b = torch.empty((new_k,), device=conv.weight.device, dtype=torch.float32)
        new_b[:old_k].copy_(old_b)
        b_bg_shifted = float(old_b[0].item()) - math.log(1.0 + float(k_added))
        new_b[0] = b_bg_shifted
        new_b[old_k:new_k] = b_bg_shifted
        assert expanded.bias is not None
        expanded.bias.copy_(new_b.to(dtype=conv.weight.dtype))
    return expanded


def _find_head_conv_paths(root: nn.Module, old_num_classes: int) -> list[str]:
    """Locate segmentation head Conv2d/Conv3d module paths across supported 3D/2D architectures."""
    old_k = int(old_num_classes)
    found: list[str] = []
    seen: set[str] = set()

    def _record(path: str) -> None:
        if path not in seen:
            seen.add(path)
            found.append(path)

    for mod_name, mod in root.named_modules():
        leaf = mod_name.split(".")[-1] if mod_name else ""
        if leaf in _HEAD_CONTAINER_NAMES:
            for sub_name, sub_mod in mod.named_modules():
                if isinstance(sub_mod, (nn.Conv3d, nn.Conv2d)) and int(sub_mod.out_channels) == old_k:
                    full_p = f"{mod_name}.{sub_name}" if (mod_name and sub_name) else (mod_name or sub_name)
                    _record(full_p)
            continue
        if leaf in _HEAD_ATTR_NAMES:
            if isinstance(mod, (nn.Conv3d, nn.Conv2d)) and int(mod.out_channels) == old_k:
                _record(mod_name)
            else:
                inner_convs = [
                    (
                        f"{mod_name}.{sub_name}" if (mod_name and sub_name) else (mod_name or sub_name),
                        sub_mod,
                    )
                    for sub_name, sub_mod in mod.named_modules()
                    if isinstance(sub_mod, (nn.Conv3d, nn.Conv2d)) and int(sub_mod.out_channels) == old_k
                ]
                if inner_convs:
                    # Prefer the terminal conv inside compound blocks like MONAI Convolution / UnetOutBlock
                    _record(inner_convs[-1][0])

    if found:
        return found

    # Generic fallback: pick the final Conv3d/Conv2d matching old_num_classes
    candidates = [
        mod_name
        for mod_name, mod in root.named_modules()
        if isinstance(mod, (nn.Conv3d, nn.Conv2d)) and int(mod.out_channels) == old_k
    ]
    if candidates:
        _record(candidates[-1])
    return found


def expand_segmentation_head_mib(
    network: nn.Module,
    old_num_classes: int,
    new_num_classes: int,
    *,
    inplace: bool = False,
) -> nn.Module:
    """
    Expand segmentation head(s) from `old_num_classes -> new_num_classes` using MiB
    background-shift bias initialization across `NNUNetResEnc3D` (including `aux_head` / `seg_outputs`),
    `SegResNet`, `SwinUNETR`, `_FallbackResUNet3D`, `PromptConditioned3DSegNet`, and generic Conv3d/Conv2d heads.

    When `inplace=False` (default), returns an expanded deep copy without mutating `network`.
    """
    old_k = int(old_num_classes)
    new_k = int(new_num_classes)
    if old_k < 2:
        raise ValueError(f"old_num_classes must be >= 2, got {old_k}")
    if new_k < old_k:
        raise ValueError(f"new_num_classes ({new_k}) must be >= old_num_classes ({old_k})")

    target_net = network if inplace else copy.deepcopy(_unwrap_model(network))

    if isinstance(target_net, (nn.Conv3d, nn.Conv2d)):
        expanded_conv = _expand_conv_layer_mib(target_net, old_k, new_k)
        if not inplace:
            return expanded_conv
        with torch.no_grad():
            target_net.out_channels = int(expanded_conv.out_channels)
            target_net.weight = nn.Parameter(expanded_conv.weight.detach().clone())
            if expanded_conv.bias is not None:
                target_net.bias = nn.Parameter(expanded_conv.bias.detach().clone())
            else:
                target_net.bias = None
        return target_net

    head_paths = _find_head_conv_paths(target_net, old_k)
    if not head_paths:
        raise ValueError(
            f"No segmentation head Conv2d/Conv3d with out_channels={old_k} found in {type(target_net).__name__}"
        )

    for path in head_paths:
        old_conv = _get_module_by_name(target_net, path)
        if not isinstance(old_conv, (nn.Conv3d, nn.Conv2d)):
            raise TypeError(f"Expected Conv2d/Conv3d at '{path}', got {type(old_conv).__name__}")
        new_conv = _expand_conv_layer_mib(old_conv, old_k, new_k)
        _set_module_by_name(target_net, path, new_conv)

    # Sync class-count metadata attributes across root and submodules (e.g. PromptConditioned3DSegNet)
    for mod in target_net.modules():
        if hasattr(mod, "num_classes") and getattr(mod, "num_classes") == old_k:
            setattr(mod, "num_classes", new_k)
        if hasattr(mod, "out_channels") and not isinstance(mod, (nn.Conv2d, nn.Conv3d)):
            if getattr(mod, "out_channels") == old_k:
                setattr(mod, "out_channels", new_k)

    return target_net


def _shrink_conv_layer(
    conv: nn.Conv2d | nn.Conv3d,
    target_out_channels: int,
    *,
    has_bias: bool,
) -> nn.Conv2d | nn.Conv3d:
    """Create a Conv2d/Conv3d matching `target_out_channels` and bias flag for loading a K_old checkpoint."""
    conv_cls = type(conv)
    k = int(target_out_channels)
    groups = conv.groups if (conv.in_channels % conv.groups == 0 and k % conv.groups == 0) else 1
    return conv_cls(
        in_channels=conv.in_channels,
        out_channels=k,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=groups,
        bias=bool(has_bias),
        padding_mode=conv.padding_mode,
        device=conv.weight.device,
        dtype=conv.weight.dtype,
    )


def extract_num_classes_from_state_dict(
    state_dict: dict[str, Any],
    template_network: nn.Module | None = None,
) -> int | None:
    """Infer output class count from head weight tensors in a checkpoint state_dict."""
    if template_network is not None:
        raw = _unwrap_model(template_network)
        # Check current heads on template_network first
        cur_k = getattr(raw, "num_classes", None)
        if cur_k is not None:
            head_paths = _find_head_conv_paths(raw, int(cur_k))
            for hp in head_paths:
                wkey = f"{hp}.weight"
                if wkey in state_dict and hasattr(state_dict[wkey], "shape"):
                    return int(state_dict[wkey].shape[0])

    for key, val in state_dict.items():
        if not key.endswith(".weight") or not hasattr(val, "shape") or len(val.shape) < 2:
            continue
        stem = key[: -len(".weight")]
        parts = stem.split(".")
        if any(tok in parts for tok in _HEAD_ATTR_NAMES) or any(
            tok in parts for tok in _HEAD_CONTAINER_NAMES
        ):
            return int(val.shape[0])
    return None


def _strip_continual_adapters_for_load(
    network: nn.Module,
    state_dict: dict[str, Any],
) -> None:
    """Remove newly attached `continual_bottleneck_adapter` modules when absent in `state_dict`."""
    has_adapter_in_sd = any("continual_bottleneck_adapter" in k for k in state_dict.keys())
    if has_adapter_in_sd:
        return
    for mod in network.modules():
        if hasattr(mod, "continual_bottleneck_adapter"):
            delattr(mod, "continual_bottleneck_adapter")


def build_ref_anchor_from_state_dict(
    template_network: nn.Module,
    state_dict: dict[str, Any],
    old_num_classes: int | None = None,
) -> nn.Module:
    """
    Construct a frozen `K_old` reference anchor network cleanly from `state_dict`
    even when `template_network` has already been expanded to `K_total > K_old`
    or carries a freshly attached continual bottleneck adapter.
    """
    ref_net = copy.deepcopy(_unwrap_model(template_network))
    _strip_continual_adapters_for_load(ref_net, state_dict)

    inferred_k = (
        int(old_num_classes)
        if old_num_classes is not None
        else extract_num_classes_from_state_dict(state_dict, ref_net)
    )

    ref_params = dict(ref_net.named_parameters())
    mismatched_modules: list[tuple[str, int, bool]] = []
    seen_mod_paths: set[str] = set()
    for pname, param in ref_params.items():
        if pname not in state_dict:
            continue
        sd_tensor = state_dict[pname]
        if not hasattr(sd_tensor, "shape"):
            continue
        if tuple(param.shape) != tuple(sd_tensor.shape):
            mod_path = pname.rsplit(".", 1)[0] if "." in pname else ""
            if mod_path in seen_mod_paths:
                continue
            mod = _get_module_by_name(ref_net, mod_path)
            if isinstance(mod, (nn.Conv3d, nn.Conv2d)):
                target_out = int(sd_tensor.shape[0]) if pname.endswith(".weight") else int(sd_tensor.numel())
                has_bias = f"{mod_path}.bias" in state_dict if mod_path else ("bias" in state_dict)
                mismatched_modules.append((mod_path, target_out, has_bias))
                seen_mod_paths.add(mod_path)

    for mod_path, target_out, has_bias in mismatched_modules:
        old_mod = _get_module_by_name(ref_net, mod_path)
        assert isinstance(old_mod, (nn.Conv3d, nn.Conv2d))
        shrunk = _shrink_conv_layer(old_mod, target_out, has_bias=has_bias)
        _set_module_by_name(ref_net, mod_path, shrunk)

    # Also handle bias presence difference on matching-shape heads
    for mod_name, mod in list(ref_net.named_modules()):
        if isinstance(mod, (nn.Conv3d, nn.Conv2d)):
            w_key = f"{mod_name}.weight" if mod_name else "weight"
            b_key = f"{mod_name}.bias" if mod_name else "bias"
            if w_key in state_dict and (mod.bias is not None) != (b_key in state_dict):
                rebuilt = _shrink_conv_layer(mod, int(mod.out_channels), has_bias=(b_key in state_dict))
                _set_module_by_name(ref_net, mod_name, rebuilt)

    if inferred_k is not None:
        for mod in ref_net.modules():
            if hasattr(mod, "num_classes"):
                setattr(mod, "num_classes", int(inferred_k))
            if hasattr(mod, "out_channels") and not isinstance(mod, (nn.Conv2d, nn.Conv3d)):
                if getattr(mod, "out_channels") is not None:
                    setattr(mod, "out_channels", int(inferred_k))

    ref_net.load_state_dict(state_dict, strict=True)
    return ref_net


# ---------------------------------------------------------------------------
# 2. Frozen ref_anchor Pseudo-Label Completion + MiB Unbiased CE & KD
# ---------------------------------------------------------------------------


def complete_old_organ_pseudo_labels(
    targets: torch.Tensor,
    ref_logits: Any,
    old_num_classes: int,
    conf_threshold: float = 0.75,
) -> torch.Tensor:
    """
    Fill `targets == 0` voxels where the frozen `K_old` `ref_anchor` predicts an old
    foreground organ `c in [1, old_num_classes)` with probability `>= conf_threshold`.
    NEVER overwrites any non-zero new-organ GT label (`targets > 0`).
    """
    old_k = int(old_num_classes)
    if old_k <= 1:
        return targets.clone()

    r_logits = _first_scale(ref_logits)
    if int(r_logits.shape[1]) < old_k:
        raise ValueError(
            f"ref_logits channels ({int(r_logits.shape[1])}) < old_num_classes ({old_k})"
        )

    orig_dtype = targets.dtype
    orig_ndim = targets.ndim
    has_ch_dim = orig_ndim == r_logits.ndim and int(targets.shape[1]) == 1
    tgt_idx = targets[:, 0].long() if has_ch_dim else targets.long()

    with torch.no_grad():
        r_f32 = r_logits[:, :old_k].detach().float()
        if tuple(r_f32.shape[2:]) != tuple(tgt_idx.shape[1:]):
            raise ValueError(
                f"Spatial shape mismatch between targets {tuple(tgt_idx.shape)} and ref_logits {tuple(r_f32.shape)}"
            )
        probs = torch.softmax(r_f32, dim=1)
        conf, pred = torch.max(probs, dim=1)
        fill_mask = (
            (tgt_idx == 0)
            & (pred >= 1)
            & (pred < old_k)
            & (conf >= float(conf_threshold))
        )
        completed = torch.where(fill_mask, pred.to(dtype=tgt_idx.dtype), tgt_idx)

    out = completed.unsqueeze(1) if has_ch_dim else completed
    return out.to(dtype=orig_dtype)


def compute_mib_unbiased_ce_loss(
    student_logits: Any,
    targets: torch.Tensor,
    old_num_classes: int,
    *,
    class_weights: Sequence[float] | torch.Tensor | None = None,
    pixel_weights: torch.Tensor | None = None,
    ignore_index: int = -1,
) -> torch.Tensor:
    """
    MiB unbiased cross-entropy loss (Cermelli et al., CVPR 2020):
      - On foreground voxels `targets > 0` (new-organ GT or completed old-organ pseudo-labels):
        standard `-log(p_s[target])`.
      - On remaining `targets == 0` voxels:
        marginalize background + old foreground classes via `logsumexp(log_p_s[:, :old_num_classes])`
        so unannotated old organs are NOT penalized toward zero.
    """
    logits = _first_scale(student_logits).float()
    num_classes = int(logits.shape[1])
    old_k = max(1, min(int(old_num_classes), num_classes))

    tgt = targets[:, 0].long() if targets.ndim == logits.ndim else targets.long()
    valid_mask = (tgt != int(ignore_index)) & (tgt >= 0) & (tgt < num_classes)

    if not bool(valid_mask.any().item()):
        return logits.sum() * 0.0

    log_probs = F.log_softmax(logits, dim=1)
    log_p_bg = torch.logsumexp(log_probs[:, :old_k], dim=1)

    safe_tgt = tgt.clamp(0, num_classes - 1)
    log_p_fg = log_probs.gather(1, safe_tgt.unsqueeze(1)).squeeze(1)

    bg_mask = tgt == 0
    chosen_log_p = torch.where(bg_mask, log_p_bg, log_p_fg)
    vox_ce = -chosen_log_p

    if class_weights is not None:
        cw = (
            class_weights.to(device=logits.device, dtype=torch.float32)
            if isinstance(class_weights, torch.Tensor)
            else torch.tensor(list(class_weights), device=logits.device, dtype=torch.float32)
        )
        if int(cw.numel()) != num_classes:
            raise ValueError(f"Expected class_weights of length {num_classes}, got {int(cw.numel())}")
        eff_w = cw[safe_tgt]
    else:
        eff_w = torch.ones_like(vox_ce)

    if pixel_weights is not None:
        pw = (
            pixel_weights[:, 0].float()
            if pixel_weights.ndim == logits.ndim
            else pixel_weights.float()
        ).to(device=logits.device)
        eff_w = eff_w * pw

    eff_w = torch.where(valid_mask, eff_w, torch.zeros_like(eff_w))
    w_sum = eff_w.sum()
    if float(w_sum.detach().item()) <= 1e-8:
        return logits.sum() * 0.0
    return (vox_ce * eff_w).sum() / (w_sum + 1e-6)


def compute_mib_unbiased_kd_loss(
    student_logits: Any,
    ref_logits: Any,
    old_num_classes: int,
    protected_class_ids: Sequence[int] | None = None,
    temperature: float = 2.0,
) -> torch.Tensor:
    """
    Float32-safe MiB marginalized knowledge distillation loss matching a `K_total`-class student
    against a frozen `K_old` `ref_anchor` without channel mismatch:
      - Student `[bg] + [new_classes]` are marginalized via `logsumexp` into background `0`
      - Old foreground classes `1..old_num_classes-1` align one-to-one with `ref_logits`
      - Protected class voxels predicted by `ref_anchor` receive `2.0x` retention weight (`1.0x` elsewhere).
    """
    s_f32 = _first_scale(student_logits).float()
    r_f32 = _first_scale(ref_logits).detach().float()

    num_total = int(s_f32.shape[1])
    num_ref = int(r_f32.shape[1])
    old_k = int(old_num_classes)
    if old_k < 1 or old_k > num_total or old_k > num_ref:
        raise ValueError(
            f"Invalid old_num_classes={old_k} for student_channels={num_total}, ref_channels={num_ref}"
        )

    temp = max(1e-3, float(temperature))
    if num_total > old_k:
        bg_and_new = torch.cat([s_f32[:, 0:1], s_f32[:, old_k:]], dim=1)
        s_bg_marg = torch.logsumexp(bg_and_new, dim=1, keepdim=True)
        if old_k > 1:
            s_marg_raw = torch.cat([s_bg_marg, s_f32[:, 1:old_k]], dim=1)
        else:
            s_marg_raw = s_bg_marg
    else:
        s_marg_raw = s_f32[:, :old_k]

    s_marg = s_marg_raw / temp
    r_scaled = r_f32[:, :old_k] / temp

    log_p_s = F.log_softmax(s_marg, dim=1)
    p_r = F.softmax(r_scaled, dim=1)
    kl_vox = F.kl_div(log_p_s, p_r, reduction="none").sum(dim=1).clamp_min(0.0) * (temp * temp)

    vox_weight = torch.ones_like(kl_vox)
    if protected_class_ids:
        ref_pred = r_scaled.argmax(dim=1)
        prot_mask = torch.zeros_like(kl_vox, dtype=torch.bool)
        for cid in protected_class_ids:
            prot_mask = prot_mask | (ref_pred == int(cid))
        vox_weight = torch.where(prot_mask, torch.full_like(kl_vox, 2.0), vox_weight)

    return (kl_vox * vox_weight).sum() / (vox_weight.sum() + 1e-6)


# ---------------------------------------------------------------------------
# 3. Lightweight Bottleneck Adapter Isolation + `adapter_and_heads` Scope
# ---------------------------------------------------------------------------


class ContinualBottleneckAdapter3D(nn.Module):
    """
    Zero-initialized residual 3D bottleneck PEFT adapter (`x + scale * up(dw(down(x)))`)
    preserving step-0 MiB invariance while isolating Stage-1 incremental plasticity.
    """

    def __init__(
        self,
        channels: int,
        reduction: int = 4,
        init_scale: float = 0.1,
        zero_init: bool = True,
    ) -> None:
        super().__init__()
        ch = max(1, int(channels))
        bottle = max(8, ch // max(1, int(reduction)))
        self.down = nn.Conv3d(ch, bottle, kernel_size=1, bias=True)
        self.act = nn.GELU()
        self.dw = nn.Conv3d(bottle, bottle, kernel_size=3, padding=1, groups=bottle, bias=True)
        self.up = nn.Conv3d(bottle, ch, kernel_size=1, bias=True)
        self.scale = nn.Parameter(torch.full((1, ch, 1, 1, 1), float(init_scale)))
        if zero_init:
            nn.init.zeros_(self.up.weight)
            if self.up.bias is not None:
                nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.down(x))
        h = self.act(self.dw(h))
        return x + self.scale * self.up(h)


def _bottleneck_adapter_hook(module: nn.Module, _inputs: Any, output: Any) -> Any:
    adp = getattr(module, "continual_bottleneck_adapter", None)
    if adp is not None and isinstance(output, torch.Tensor) and output.ndim == 5:
        return adp(output)
    return output


def has_continual_bottleneck_adapter(network: nn.Module) -> bool:
    raw = _unwrap_model(network)
    return any(hasattr(mod, "continual_bottleneck_adapter") for mod in raw.modules())


def _infer_bottleneck_module(network: nn.Module, backbone: str | None = None) -> tuple[nn.Module, int] | None:
    """Identify the bottleneck module and its output channel width cleanly per 3D architecture."""
    raw = _unwrap_model(network)
    bb = str(backbone or "").strip().lower()

    if bb == "medsam2_3d" and hasattr(raw, "adapters"):
        # MedSAM2_3D already ships _BottleneckPEFTAdapter3D modules
        return None

    # 1. Explicit named bottleneck/encoder terminal stage candidates
    candidates: list[nn.Module] = []
    if hasattr(raw, "encoder10") and isinstance(getattr(raw, "encoder10"), nn.Module):
        candidates.append(getattr(raw, "encoder10"))
    if hasattr(raw, "encoder"):
        enc = getattr(raw, "encoder")
        if hasattr(enc, "stages") and len(enc.stages) > 0:
            candidates.append(enc.stages[-1])
        elif isinstance(enc, nn.ModuleDict) and "stages" in enc and len(enc["stages"]) > 0:
            candidates.append(enc["stages"][-1])
    if hasattr(raw, "down_layers") and len(getattr(raw, "down_layers")) > 0:
        candidates.append(getattr(raw, "down_layers")[-1])
    if hasattr(raw, "denoiser") and hasattr(raw.denoiser, "bot"):
        candidates.append(raw.denoiser.bot)
    if hasattr(raw, "mamba_bottleneck") and isinstance(getattr(raw, "mamba_bottleneck"), nn.Module):
        candidates.append(getattr(raw, "mamba_bottleneck"))

    for cand in candidates:
        last_ch: int | None = None
        for m in cand.modules():
            if isinstance(m, (nn.Conv3d, nn.InstanceNorm3d, nn.GroupNorm, nn.BatchNorm3d)):
                if isinstance(m, nn.Conv3d):
                    last_ch = int(m.out_channels)
                elif hasattr(m, "num_features"):
                    last_ch = int(m.num_features)
                elif hasattr(m, "num_channels"):
                    last_ch = int(m.num_channels)
        if last_ch is not None and last_ch > 0:
            return cand, last_ch

    # 2. Fallback: find deepest Conv3d before final head
    conv3ds = [m for m in raw.modules() if isinstance(m, nn.Conv3d)]
    if len(conv3ds) >= 2:
        # Pick the conv3d with maximum out_channels (typical U-Net bottleneck)
        best_c = max(conv3ds[:-1], key=lambda c: int(c.out_channels))
        return best_c, int(best_c.out_channels)
    return None


def attach_continual_bottleneck_adapter(
    network: nn.Module,
    backbone: str | None = None,
    *,
    reduction: int = 4,
    zero_init: bool = True,
) -> nn.Module:
    """
    Attach a lightweight `ContinualBottleneckAdapter3D` at the network bottleneck via a
    deepcopy-safe forward hook without altering any existing backbone `state_dict` keys.
    Leaves non-continual backbones untouched when not called.
    """
    raw = _unwrap_model(network)
    if has_continual_bottleneck_adapter(raw):
        return raw

    found = _infer_bottleneck_module(raw, backbone=backbone)
    if found is None:
        return raw
    bot_mod, ch = found
    try:
        p = next(bot_mod.parameters())
        dev, dt = p.device, p.dtype
    except StopIteration:
        dev, dt = torch.device("cpu"), torch.float32

    adapter = ContinualBottleneckAdapter3D(
        channels=ch,
        reduction=reduction,
        init_scale=0.1,
        zero_init=zero_init,
    ).to(device=dev, dtype=dt)
    setattr(bot_mod, "continual_bottleneck_adapter", adapter)
    bot_mod.register_forward_hook(_bottleneck_adapter_hook)
    return raw


def _is_continual_adapter_param(param_name: str) -> bool:
    low = param_name.lower()
    return any(
        tok in low
        for tok in (
            "continual_bottleneck_adapter",
            ".adapters.",
            "adapters.",
            "_adapter",
            "adapter_",
            "lora",
            "peft",
        )
    )


def _is_segmentation_head_param(param_name: str) -> bool:
    low = param_name.lower()
    head_prefixes = ("head.", "aux_head.", "out_head.", "out.", "conv_final.", "seg_head.", "seg_layers.", "seg_outputs.")
    if low.startswith(head_prefixes):
        return True
    return any(
        tok in low
        for tok in (
            ".seg_head.",
            ".aux_head.",
            ".seg_layers.",
            ".seg_outputs.",
            ".conv_final.",
            ".out_head.",
            ".out.",
            ".head.",
            ".classifier.",
            ".deep_supervision_heads.",
        )
    )


def apply_continual_adapter_and_heads_scope(network: nn.Module) -> dict[str, int]:
    """
    Apply `"adapter_and_heads"` trainable scope: keep ONLY bottleneck PEFT adapters and
    segmentation heads trainable while freezing all encoder & decoder trunk representations.
    """
    matched_any = False
    for name, param in network.named_parameters():
        keep = _is_continual_adapter_param(name) or _is_segmentation_head_param(name)
        param.requires_grad_(bool(keep))
        if keep:
            matched_any = True

    if not matched_any:
        for param in network.parameters():
            param.requires_grad_(True)

    return {
        "trainable": sum(1 for p in network.parameters() if p.requires_grad),
        "frozen": sum(1 for p in network.parameters() if not p.requires_grad),
    }


# ---------------------------------------------------------------------------
# 4. Continual Class-Mask Dataset Wrapper & Deterministic Governance Planner
# ---------------------------------------------------------------------------


class ContinualLabelMaskDataset:
    """
    Picklable dataset wrapper masking out non-active foreground class IDs cleanly:
      - Step 0 (`allowed_class_ids=[1..8]`): masks labels `9..15` to `0`.
      - Step 1 (`allowed_class_ids=[9..15]`): masks labels `1..8` to `0`.
    NEVER alters `is_unlabeled=True` behavior.
    """

    def __init__(
        self,
        base_dataset: Any,
        allowed_class_ids: Sequence[int],
    ) -> None:
        self.base_dataset = base_dataset
        self.allowed_class_ids = tuple(sorted(int(c) for c in allowed_class_ids if int(c) > 0))
        self._allowed_set = frozenset(self.allowed_class_ids)
        self.case_ids = list(
            getattr(base_dataset, "case_ids", [f"case_{i}" for i in range(len(base_dataset))])
        )
        self.is_unlabeled = bool(getattr(base_dataset, "is_unlabeled", False))
        self.in_channels = int(getattr(base_dataset, "in_channels", 1) or 1)

    def __len__(self) -> int:
        return len(self.base_dataset)

    def _mask_labels(self, lbl: np.ndarray | None) -> np.ndarray | None:
        if lbl is None:
            return None
        arr = np.asarray(lbl, dtype=np.int64).copy()
        if not self._allowed_set:
            arr.fill(0)
            return arr.astype(lbl.dtype, copy=False)
        keep = np.isin(arr, list(self._allowed_set))
        arr[~keep] = 0
        return arr.astype(lbl.dtype, copy=False)

    def eligible_foreground_classes(self, case_id: str) -> list[int]:
        if self.is_unlabeled:
            return []
        base_cls = list(self.base_dataset.eligible_foreground_classes(case_id))
        filtered = [int(c) for c in base_cls if int(c) in self._allowed_set]
        return filtered

    def sample_patch(
        self,
        case_id: str,
        patch_size: tuple[int, int, int],
        rng: np.random.RandomState,
        force_fg: bool = False,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        tgt = (
            int(target_class)
            if (target_class is not None and int(target_class) in self._allowed_set)
            else None
        )
        img, lbl = self.base_dataset.sample_patch(
            case_id,
            patch_size=patch_size,
            rng=rng,
            force_fg=force_fg,
            target_class=tgt,
        )
        return img, self._mask_labels(lbl)

    def load_full_case(self, idx: int) -> tuple[str, str, np.ndarray, np.ndarray | None]:
        cid, pid, img, lbl = self.base_dataset.load_full_case(idx)
        return cid, pid, img, self._mask_labels(lbl)

    def get_spacing_mm(self, case_id: str) -> tuple[float, float, float]:
        if hasattr(self.base_dataset, "get_spacing_mm"):
            return tuple(float(v) for v in self.base_dataset.get_spacing_mm(case_id))
        return (1.0, 1.0, 1.0)


def _write_continual_replay_record(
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
        "skill_sha256": "continual-rule-planner",
        "episode_id": obs.episode_id,
        "state_version": obs.state_version,
        "observation": obs.model_dump(),
        "reasoning_content": "; ".join(action.diagnosis.facts) + " | " + action.diagnosis.hypothesis,
        "raw_content": action.model_dump_json(),
        "action": action.model_dump(),
        "usage": {},
    }
    with replay_log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


class ContinualRuleBasedPlanner:
    """
    Two-stage plasticity-stability continual governance planner for offline / synthetic execution:
      - Stage 1 (`adaptive_training`): `adapter_and_heads` (or `decoder_and_heads`), high `retain_kl_weight`,
        and `protected_classes = old_organs`.
      - Stage 2 (`targeted_refinement`): joint adaptation (`last_encoder_and_decoder`), `OrganAdjacencyGraph`
        conflict weight caps, and moderate `retain_kl_weight` against old-organ forgetting.
    """

    def __init__(
        self,
        old_organ_names: Sequence[str],
        new_organ_names: Sequence[str],
        replay_log_path: str | Path | None = None,
        stage1_scope: str = "adapter_and_heads",
    ) -> None:
        self.old_organ_names = list(old_organ_names)
        self.new_organ_names = list(new_organ_names)
        self.replay_log_path = Path(replay_log_path) if replay_log_path else None
        self.stage1_scope = stage1_scope if stage1_scope in ("adapter_and_heads", "decoder_and_heads") else "adapter_and_heads"

    def propose(self, obs: ObservationPacket, protocol_id: str) -> ActionProposal:
        all_names = list(obs.per_class_metrics.keys())
        old_set = set(self.old_organ_names)
        new_in_obs = [c for c in all_names if c not in old_set]
        if not new_in_obs:
            new_in_obs = list(self.new_organ_names)

        sorted_new = sorted(
            new_in_obs,
            key=lambda c: float((obs.per_class_metrics.get(c) or {}).get("dice", 0.0)),
        )
        weak_new = sorted_new[: min(3, len(sorted_new))]

        conflicting_new = {
            str(w.get("target_class"))
            for w in (obs.organ_conflict_warnings or [])
            if w.get("target_class")
        }

        loss_w: dict[str, float] = {}
        samp_w: dict[str, float] = {}
        for cname in all_names:
            if cname in old_set:
                loss_w[cname] = 1.0
                samp_w[cname] = 1.0
            elif cname in weak_new:
                cap = 1.35 if cname in conflicting_new else 1.50
                loss_w[cname] = cap
                samp_w[cname] = 1.60
            else:
                loss_w[cname] = 1.15
                samp_w[cname] = 1.25

        step0_old = dict((obs.exposure_stats or {}).get("step0_old_per_class_dice") or {})
        old_dropped = any(
            float((obs.per_class_metrics.get(c) or {}).get("dice", 0.0)) < float(step0_old[c]) - 0.01
            for c in self.old_organ_names
            if c in step0_old and c in obs.per_class_metrics
        )
        if obs.stage == "targeted_refinement":
            if old_dropped:
                scope = self.stage1_scope
                retain_w = 0.85
                lr_scale = 0.45
                be_weight = 0.15
            else:
                scope = "all"
                retain_w = 0.35
                lr_scale = 0.55
                be_weight = 0.20 if conflicting_new else 0.25
        else:
            scope = self.stage1_scope
            retain_w = 0.75
            lr_scale = 0.85
            be_weight = 0.10

        facts = [
            f"Continual stage={obs.stage}, macro_dice={obs.macro_dice:.4f}, weak_new={weak_new}",
            f"Protecting {len(self.old_organ_names)} old organs with retain_kl_weight={retain_w:.2f}, scope={scope}",
        ]
        if conflicting_new:
            facts.append(f"OrganAdjacencyGraph spillover guard active on {sorted(conflicting_new)}")

        action = ActionProposal(
            run_id=obs.run_id,
            episode_id=obs.episode_id,
            expected_state_version=obs.state_version,
            parent_checkpoint_id=obs.current_checkpoint_id,
            evaluation_protocol_id=protocol_id,
            action_id=f"cont-rule-{uuid.uuid4().hex[:8]}",
            action_type="update_policy",
            focus_ratio=0.25,
            class_sampling_weights=samp_w,
            case_hardness_gamma=0.0,
            min_patient_sampling_floor=0.2,
            augmentation_profile="light_spatial",
            class_loss_weights=loss_w,
            boundary_emphasis_weight=be_weight,
            retain_kl_weight=retain_w,
            trainable_scope=scope,  # type: ignore[arg-type]
            lr_scale=lr_scale,
            diagnosis=DiagnosisBlock(
                facts=facts,
                hypothesis=(
                    f"Two-stage continual governance ({scope}, retain_kl={retain_w}) stabilizes "
                    f"old organs while adapting new classes {weak_new}."
                ),
                target_classes=weak_new,
                protected_classes=[c for c in self.old_organ_names if c in all_names],
                evidence_refs=[f"episode:{obs.episode_id}"],
            ),
        )
        _write_continual_replay_record(self.replay_log_path, "continual_rule_planner", obs, action)
        return action
