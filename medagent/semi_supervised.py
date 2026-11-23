"""Semi-supervised segmentation primitives: Mean Teacher EMA, BCP, UniMatch V2, AD-MT, and KL retention."""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import copy
import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F


def _import_torch() -> tuple[Any, Any]:
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import torch
    import torch.nn.functional as F

    return torch, F


def _unwrap_model(model: Any) -> Any:
    return getattr(model, "_orig_mod", model)


def _first_scale(tensor_or_list: Any) -> Any:
    if isinstance(tensor_or_list, (list, tuple)):
        return tensor_or_list[0]
    return tensor_or_list


def update_ema_parameters(student: Any, teacher: Any, ema_decay: float = 0.995) -> None:
    """Update teacher network parameters and floating buffers via exponential moving average."""
    torch, _ = _import_torch()
    decay = float(ema_decay)
    s_net = _unwrap_model(student)
    t_net = _unwrap_model(teacher)

    with torch.no_grad():
        s_params = dict(s_net.named_parameters())
        for name, t_param in t_net.named_parameters():
            s_param = s_params.get(name)
            if s_param is not None:
                t_param.data.mul_(decay).add_(
                    s_param.data.to(device=t_param.device, dtype=t_param.dtype),
                    alpha=1.0 - decay,
                )
        s_bufs = dict(s_net.named_buffers())
        for name, t_buf in t_net.named_buffers():
            s_buf = s_bufs.get(name)
            if s_buf is None:
                continue
            if t_buf.is_floating_point():
                t_buf.data.mul_(decay).add_(
                    s_buf.data.to(device=t_buf.device, dtype=t_buf.dtype),
                    alpha=1.0 - decay,
                )
            else:
                t_buf.data.copy_(s_buf.data.to(device=t_buf.device))


def generate_3d_bcp_box_mask(
    spatial_shape: Sequence[int],
    volume_ratio: float = 0.33,
    batch_size: int = 1,
    device: Any = None,
    rng: np.random.RandomState | None = None,
) -> Any:
    """
    Generate binary 3D Bidirectional Copy-Paste box mask(s) of shape (B, 1, D, H, W)
    where ones occupy approximately `volume_ratio` of the 3D volume.
    """
    torch, _ = _import_torch()
    if len(spatial_shape) == 5:
        batch_size = int(spatial_shape[0])
        d, h, w = int(spatial_shape[2]), int(spatial_shape[3]), int(spatial_shape[4])
    elif len(spatial_shape) == 3:
        d, h, w = int(spatial_shape[0]), int(spatial_shape[1]), int(spatial_shape[2])
    else:
        raise ValueError(f"Expected 3D (D,H,W) or 5D (B,C,D,H,W) spatial_shape, got {spatial_shape}")

    mask = torch.zeros((batch_size, 1, d, h, w), dtype=torch.float32, device=device)
    ratio = max(0.0, min(1.0, float(volume_ratio)))
    if ratio <= 0.0:
        return mask
    if ratio >= 1.0:
        return torch.ones_like(mask)

    linear_ratio = ratio ** (1.0 / 3.0)
    bd = max(1, min(d, int(round(d * linear_ratio))))
    bh = max(1, min(h, int(round(h * linear_ratio))))
    bw = max(1, min(w, int(round(w * linear_ratio))))

    for b in range(batch_size):
        if rng is not None:
            z0 = int(rng.randint(0, max(1, d - bd + 1)))
            y0 = int(rng.randint(0, max(1, h - bh + 1)))
            x0 = int(rng.randint(0, max(1, w - bw + 1)))
        else:
            z0 = int(torch.randint(0, max(1, d - bd + 1), (1,)).item())
            y0 = int(torch.randint(0, max(1, h - bh + 1), (1,)).item())
            x0 = int(torch.randint(0, max(1, w - bw + 1), (1,)).item())
        mask[b, 0, z0 : z0 + bd, y0 : y0 + bh, x0 : x0 + bw] = 1.0
    return mask


def apply_3d_strong_perturbation(
    x: Any,
    rng: np.random.RandomState | None = None,
) -> Any:
    """
    Apply UniMatch-style 3D strong intensity perturbations:
    z-score-safe contrast-gamma transform, additive Gaussian noise, and small 3D cutout.
    """
    torch, _ = _import_torch()
    out = x.clone()
    added_batch = False
    if out.ndim == 4:
        out = out.unsqueeze(0)
        added_batch = True
    if out.ndim != 5:
        raise ValueError(f"Expected 4D or 5D tensor for 3D perturbation, got shape {tuple(out.shape)}")

    orig_dtype = out.dtype
    work = out.float()
    bsz, _, d, h, w = work.shape

    for b in range(bsz):
        sample = work[b]
        s_min = sample.amin(dim=(-3, -2, -1), keepdim=True)
        s_max = sample.amax(dim=(-3, -2, -1), keepdim=True)
        span = (s_max - s_min).clamp_min(1e-5)

        if rng is not None:
            gamma = float(rng.uniform(0.75, 1.35))
            contrast = float(rng.uniform(0.85, 1.15))
            noise_scale = float(rng.uniform(0.03, 0.12))
            cut_ratio = float(rng.uniform(0.10, 0.20))
        else:
            gamma = float(0.75 + 0.60 * torch.rand(1).item())
            contrast = float(0.85 + 0.30 * torch.rand(1).item())
            noise_scale = float(0.03 + 0.09 * torch.rand(1).item())
            cut_ratio = float(0.10 + 0.10 * torch.rand(1).item())

        # Safe gamma on normalized [0, 1] range avoids NaN on negative z-scored MRI intensities
        norm = ((sample - s_min) / span).clamp(0.0, 1.0)
        sample = norm.pow(gamma) * span + s_min
        mean = sample.mean(dim=(-3, -2, -1), keepdim=True)
        std = sample.std(dim=(-3, -2, -1), keepdim=True).clamp_min(1e-5)
        sample = (sample - mean) * contrast + mean

        if rng is not None:
            noise_np = rng.normal(0.0, 1.0, size=tuple(sample.shape)).astype(np.float32)
            noise = torch.from_numpy(noise_np).to(device=sample.device, dtype=sample.dtype)
        else:
            noise = torch.randn_like(sample)
        sample = sample + noise * (noise_scale * std)

        # Small 3D cutout filled with local sample mean
        cd = max(1, min(d // 3, int(round(d * cut_ratio))))
        ch = max(1, min(h // 3, int(round(h * cut_ratio))))
        cw = max(1, min(w // 3, int(round(w * cut_ratio))))
        if d > cd and h > ch and w > cw:
            if rng is not None:
                z0 = int(rng.randint(0, d - cd + 1))
                y0 = int(rng.randint(0, h - ch + 1))
                x0 = int(rng.randint(0, w - cw + 1))
            else:
                z0 = int(torch.randint(0, d - cd + 1, (1,)).item())
                y0 = int(torch.randint(0, h - ch + 1, (1,)).item())
                x0 = int(torch.randint(0, w - cw + 1, (1,)).item())
            sample[:, z0 : z0 + cd, y0 : y0 + ch, x0 : x0 + cw] = mean.expand(
                -1, cd, ch, cw
            )

        work[b] = sample

    res = work.to(dtype=orig_dtype)
    return res.squeeze(0) if added_batch else res


def compute_teacher_pseudo_labels(
    teacher_logits: Any,
    class_thresholds: dict[str, float],
    class_id_to_name: dict[int, str],
    uncertainty_weight: float = 1.0,
) -> tuple[Any, Any, dict[str, Any]]:
    """
    Compute teacher pseudo-labels, confidence + entropy-gated reliability weights:
        M_u(x) = I[c_t(x) >= tau_{c_hat}] * (1 - u(x)) ** beta_u
    and per-class batch SSL telemetry.
    """
    torch, _ = _import_torch()
    logits = _first_scale(teacher_logits)
    with torch.no_grad():
        logits_f32 = logits.float()
        num_classes = int(logits_f32.shape[1])
        probs = torch.softmax(logits_f32, dim=1)
        confidence, pseudo_y = torch.max(probs, dim=1)

        log_c = math.log(max(2, num_classes))
        entropy = -(probs * torch.log(probs.clamp_min(1e-7))).sum(dim=1)
        norm_entropy = (entropy / log_c).clamp(0.0, 1.0)

        thresh_vec = torch.full(
            (num_classes,),
            float(class_thresholds.get("background", 0.85)),
            device=logits_f32.device,
            dtype=torch.float32,
        )
        for cid, cname in class_id_to_name.items():
            if 0 <= int(cid) < num_classes:
                thresh_vec[int(cid)] = float(class_thresholds.get(cname, 0.85))

        tau_map = thresh_vec[pseudo_y]
        conf_mask = (confidence >= tau_map).float()
        beta_u = float(uncertainty_weight)
        reliability = conf_mask * ((1.0 - norm_entropy).clamp_min(0.0) ** beta_u)

        pass_rate_by_class: dict[str, float] = {}
        pred_voxel_share_by_class: dict[str, float] = {}
        for cid, cname in sorted(class_id_to_name.items()):
            cls_mask = pseudo_y == int(cid)
            share = float(cls_mask.float().mean().item())
            pred_voxel_share_by_class[cname] = share
            if bool(cls_mask.any().item()):
                pass_rate_by_class[cname] = float(conf_mask[cls_mask].mean().item())
            else:
                pass_rate_by_class[cname] = 0.0

        telemetry: dict[str, Any] = {
            "pass_rate_by_class": pass_rate_by_class,
            "pred_voxel_share_by_class": pred_voxel_share_by_class,
            "mean_entropy": float(norm_entropy.mean().item()),
            "overall_pass_rate": float(conf_mask.mean().item()),
        }
        return pseudo_y, reliability, telemetry


def build_bcp_or_strong_ssl_batch(
    x_l: Any,
    y_l: Any,
    x_u: Any,
    pseudo_y_u: Any,
    reliability_u: Any,
    bcp_prob: float = 0.5,
    rng: np.random.RandomState | None = None,
    volume_ratio: float = 0.33,
) -> tuple[Any, Any, Any]:
    """
    Build either a Bidirectional Copy-Paste (BCP) mixed batch (with prob `bcp_prob`)
    or a UniMatch-style strongly perturbed unlabeled batch (with prob `1 - bcp_prob`).
    """
    torch, _ = _import_torch()
    y_l_idx = y_l[:, 0].long() if y_l.ndim == x_l.ndim else y_l.long()
    pseudo_u_idx = pseudo_y_u[:, 0].long() if pseudo_y_u.ndim == x_u.ndim else pseudo_y_u.long()
    rel_u = reliability_u[:, 0].float() if reliability_u.ndim == x_u.ndim else reliability_u.float()

    draw = float(rng.rand()) if rng is not None else float(torch.rand(1).item())
    use_bcp = float(bcp_prob) > 0.0 and draw < float(bcp_prob)

    if not use_bcp:
        x_strong = apply_3d_strong_perturbation(x_u, rng=rng)
        return x_strong, pseudo_u_idx, rel_u

    bsz = min(int(x_l.shape[0]), int(x_u.shape[0]))
    xl = x_l[:bsz]
    yl = y_l_idx[:bsz]
    xu = x_u[:bsz]
    pu = pseudo_u_idx[:bsz]
    ru = rel_u[:bsz]

    spatial = (int(xl.shape[2]), int(xl.shape[3]), int(xl.shape[4]))
    mask = generate_3d_bcp_box_mask(
        spatial,
        volume_ratio=volume_ratio,
        batch_size=bsz,
        device=xl.device,
        rng=rng,
    ).to(dtype=xl.dtype)
    mask_3d = mask[:, 0].float()

    x_mix = torch.empty_like(xl)
    y_mix = torch.empty_like(yl)
    w_mix = torch.empty_like(ru, dtype=torch.float32)

    for b in range(bsz):
        if bsz >= 2:
            # Bidirectional pairing inside batch: first half L->U, second half U->L
            l_inside_box = b < (bsz // 2)
        else:
            coin = float(rng.rand()) if rng is not None else float(torch.rand(1).item())
            l_inside_box = coin < 0.5

        m_spatial = mask[b]
        m_3d = mask_3d[b]
        m_bool = m_3d > 0.5
        if l_inside_box:
            # Labeled box pasted into unlabeled volume
            x_mix[b] = m_spatial * xl[b] + (1.0 - m_spatial) * xu[b]
            y_mix[b] = torch.where(m_bool, yl[b], pu[b])
            w_mix[b] = torch.where(m_bool, torch.ones_like(ru[b]), ru[b])
        else:
            # Unlabeled box pasted into labeled volume
            x_mix[b] = (1.0 - m_spatial) * xl[b] + m_spatial * xu[b]
            y_mix[b] = torch.where(m_bool, pu[b], yl[b])
            w_mix[b] = torch.where(m_bool, ru[b], torch.ones_like(ru[b]))

    return x_mix, y_mix, w_mix


def _weighted_ce_and_fg_dice(
    student_logits: Any,
    target_map: Any,
    pixel_weights: Any,
    class_weights: Sequence[float] | Any | None = None,
    eps: float = 1e-6,
) -> Any:
    """Float32-safe weighted cross-entropy + present-only soft foreground Dice consistency loss."""
    logits = _first_scale(student_logits).float()
    num_classes = int(logits.shape[1])

    tgt = target_map[:, 0].long() if target_map.ndim == logits.ndim else target_map.long()
    weights = pixel_weights[:, 0].float() if pixel_weights.ndim == logits.ndim else pixel_weights.float()

    if class_weights is None:
        cw = torch.ones((num_classes,), device=logits.device, dtype=torch.float32)
    elif isinstance(class_weights, torch.Tensor):
        cw = class_weights.to(device=logits.device, dtype=torch.float32)
    else:
        cw = torch.tensor(list(class_weights), device=logits.device, dtype=torch.float32)

    w_sum = weights.sum()
    if float(w_sum.detach().item()) <= float(eps):
        return logits.sum() * 0.0

    vox_ce = F.cross_entropy(logits, tgt, weight=cw, reduction="none")
    ce_loss = (vox_ce * weights).sum() / (w_sum + float(eps))

    probs = torch.softmax(logits, dim=1)
    perm_dims = (0, tgt.ndim) + tuple(range(1, tgt.ndim))
    tgt_onehot = (
        F.one_hot(tgt.clamp(0, num_classes - 1), num_classes=num_classes)
        .permute(*perm_dims)
        .float()
    )
    w_exp = weights.unsqueeze(1)
    spatial_dims = tuple(range(2, logits.ndim))
    reduce_dims = (0,) + spatial_dims

    if num_classes > 1:
        p_fg = probs[:, 1:]
        g_fg = tgt_onehot[:, 1:]
        present = (w_exp * g_fg).sum(dim=reduce_dims) > 1e-4
        if bool(present.any()):
            inter = (w_exp * p_fg * g_fg).sum(dim=reduce_dims)[present]
            denom = (w_exp * (p_fg + g_fg)).sum(dim=reduce_dims)[present]
            dice_c = (2.0 * inter + 1.0) / (denom + 1.0)
            fg_cw = cw[1:][present]
            dice_loss = ((1.0 - dice_c) * fg_cw).sum() / fg_cw.sum().clamp_min(float(eps))
        else:
            dice_loss = logits.sum() * 0.0
    else:
        dice_loss = logits.sum() * 0.0

    return 0.5 * ce_loss + 0.5 * dice_loss


def compute_ssl_consistency_loss(
    student_logits: Any,
    target_map: Any,
    pixel_weights: Any,
    class_weights: Sequence[float] | Any | None = None,
) -> Any:
    """
    Float32-safe weighted cross-entropy + soft multi-class foreground Dice consistency loss.
    """
    return _weighted_ce_and_fg_dice(
        student_logits=student_logits,
        target_map=target_map,
        pixel_weights=pixel_weights,
        class_weights=class_weights,
        eps=1e-6,
    )


def compute_kl_retention_loss(
    student_logits: Any,
    ref_logits: Any,
    protected_class_ids: Sequence[int] | None = None,
    temperature: float = 2.0,
) -> Any:
    """
    Float32-safe temperature-scaled KL retention loss against a frozen reference anchor,
    weighted 2.0x on voxels predicted as protected classes by the reference model and 1.0x elsewhere.
    """
    torch, F = _import_torch()
    s_f32 = _first_scale(student_logits).float()
    r_f32 = _first_scale(ref_logits).detach().float()
    temp = max(1e-3, float(temperature))

    log_p_s = F.log_softmax(s_f32 / temp, dim=1)
    p_r = F.softmax(r_f32 / temp, dim=1)
    kl_vox = F.kl_div(log_p_s, p_r, reduction="none").sum(dim=1).clamp_min(0.0) * (temp * temp)

    vox_weight = torch.ones_like(kl_vox)
    if protected_class_ids:
        ref_pred = r_f32.argmax(dim=1)
        prot_mask = torch.zeros_like(kl_vox, dtype=torch.bool)
        for cid in protected_class_ids:
            prot_mask = prot_mask | (ref_pred == int(cid))
        vox_weight = torch.where(prot_mask, torch.full_like(kl_vox, 2.0), vox_weight)

    return (kl_vox * vox_weight).sum() / (vox_weight.sum() + 1e-6)


def complementary_channel_dropout_masks(
    num_channels: int,
    p: float = 0.5,
    device: Any = None,
    dtype: Any = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Create disjoint complementary channel-wise dropout masks scaled cleanly (`2.0` at `p=0.5`)
    for dual-stream feature perturbation consistency (UniMatch V2, TPAMI 2025).
    """
    c = int(num_channels)
    if c <= 0:
        raise ValueError(f"num_channels must be positive, got {num_channels}")
    resolved_dtype = torch.float32 if dtype is None else dtype
    if c == 1:
        ones = torch.ones((1, 1, 1, 1), device=device, dtype=resolved_dtype)
        return ones, ones.clone()

    p_val = max(1e-4, min(1.0 - 1e-4, float(p)))
    k = max(1, min(c - 1, int(round(c * (1.0 - p_val)))))
    perm = torch.randperm(c, device=device)

    scale_1 = 1.0 / max(1e-6, 1.0 - p_val)
    scale_2 = 1.0 / max(1e-6, p_val)
    m1 = torch.zeros((c,), device=device, dtype=resolved_dtype)
    m2 = torch.zeros((c,), device=device, dtype=resolved_dtype)
    m1[perm[:k]] = scale_1
    m2[perm[k:]] = scale_2
    return m1.view(1, c, 1, 1), m2.view(1, c, 1, 1)


def compute_unimatch_v2_loss(
    logits_s1: Any,
    logits_s2: Any,
    pseudo_targets: Any,
    pseudo_weights: Any,
    *,
    class_weights: Sequence[float] | Any | None = None,
    feat_logits_s1: Any | None = None,
    feat_logits_s2: Any | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    TPAMI 2025 UniMatch V2 unified weak-to-strong dual-view weighted CE + present-only soft
    foreground Dice loss, with optional symmetric KL + cosine feature-view consistency.
    """
    loss_s1 = _weighted_ce_and_fg_dice(
        logits_s1,
        pseudo_targets,
        pseudo_weights,
        class_weights=class_weights,
        eps=eps,
    )
    loss_s2 = _weighted_ce_and_fg_dice(
        logits_s2,
        pseudo_targets,
        pseudo_weights,
        class_weights=class_weights,
        eps=eps,
    )
    total = 0.5 * (loss_s1 + loss_s2)

    if feat_logits_s1 is not None and feat_logits_s2 is not None:
        f1 = _first_scale(feat_logits_s1).float()
        f2 = _first_scale(feat_logits_s2).float()
        s1_f32 = _first_scale(logits_s1)
        cos_loss = (1.0 - F.cosine_similarity(f1, f2, dim=1)).clamp_min(0.0).mean()
        if int(f1.shape[1]) >= 2 and int(f1.shape[1]) == int(s1_f32.shape[1]):
            p1 = torch.softmax(f1, dim=1)
            p2 = torch.softmax(f2, dim=1)
            log_p1 = F.log_softmax(f1, dim=1)
            log_p2 = F.log_softmax(f2, dim=1)
            kl_12 = (p1.detach() * (torch.log(p1.detach().clamp_min(float(eps))) - log_p2)).sum(dim=1)
            kl_21 = (p2.detach() * (torch.log(p2.detach().clamp_min(float(eps))) - log_p1)).sum(dim=1)
            sym_kl = (0.5 * (kl_12 + kl_21)).clamp_min(0.0).mean()
            total = total + 0.5 * sym_kl + 0.1 * cos_loss
        else:
            total = total + 0.25 * cos_loss

    return total


class ADMTManager:
    """
    ECCV 2024 Alternate Diverse Teaching (AD-MT) dual-EMA teacher manager with
    Random Periodic Alternate (RPA) updates and atomic state_dict save/restore.
    """

    def __init__(
        self,
        student: Any,
        *,
        ema_decay: float = 0.995,
        min_switch_interval: int = 8,
        max_switch_interval: int = 20,
        seed: int = 1234,
    ) -> None:
        min_iv = max(1, int(min_switch_interval))
        max_iv = max(min_iv, int(max_switch_interval))
        self.ema_decay = float(ema_decay)
        self.min_switch_interval = min_iv
        self.max_switch_interval = max_iv
        self._rng = np.random.RandomState(int(seed))

        base_net = _unwrap_model(student)
        self.teacher_a = copy.deepcopy(base_net)
        self.teacher_b = copy.deepcopy(base_net)
        for t_net in (self.teacher_a, self.teacher_b):
            t_net.eval()
            for p in t_net.parameters():
                p.requires_grad_(False)

        self.active_teacher: str = "a"
        self.steps_since_switch: int = 0
        self.current_switch_interval: int = int(self._rng.randint(self.min_switch_interval, self.max_switch_interval + 1))
        self.total_steps: int = 0
        self.switch_count: int = 0

    @property
    def active_teacher_module(self) -> Any:
        return self.teacher_a if self.active_teacher == "a" else self.teacher_b

    def to(self, device: Any) -> "ADMTManager":
        self.teacher_a = self.teacher_a.to(device)
        self.teacher_b = self.teacher_b.to(device)
        for t_net in (self.teacher_a, self.teacher_b):
            t_net.eval()
            for p in t_net.parameters():
                p.requires_grad_(False)
        return self

    def step(self, student: Any, ema_decay: float | None = None) -> str:
        """Update ONLY the active diverse EMA teacher and perform RPA alternation."""
        decay = float(self.ema_decay if ema_decay is None else ema_decay)
        target_teacher = self.teacher_a if self.active_teacher == "a" else self.teacher_b
        update_ema_parameters(student, target_teacher, ema_decay=decay)

        self.total_steps += 1
        self.steps_since_switch += 1
        if self.steps_since_switch >= self.current_switch_interval:
            self.active_teacher = "b" if self.active_teacher == "a" else "a"
            self.steps_since_switch = 0
            self.current_switch_interval = int(
                self._rng.randint(self.min_switch_interval, self.max_switch_interval + 1)
            )
            self.switch_count += 1
        return self.active_teacher

    def state_dict(self) -> dict[str, Any]:
        return {
            "teacher_a_state_dict": {
                k: v.detach().cpu() for k, v in self.teacher_a.state_dict().items()
            },
            "teacher_b_state_dict": {
                k: v.detach().cpu() for k, v in self.teacher_b.state_dict().items()
            },
            "active_teacher": str(self.active_teacher),
            "steps_since_switch": int(self.steps_since_switch),
            "current_switch_interval": int(self.current_switch_interval),
            "total_steps": int(self.total_steps),
            "switch_count": int(self.switch_count),
            "ema_decay": float(self.ema_decay),
            "min_switch_interval": int(self.min_switch_interval),
            "max_switch_interval": int(self.max_switch_interval),
            "rng_state": self._rng.get_state(),
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        try:
            dev = next(self.teacher_a.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")
        self.teacher_a.load_state_dict(payload["teacher_a_state_dict"])
        self.teacher_b.load_state_dict(payload["teacher_b_state_dict"])
        self.to(dev)
        act = str(payload.get("active_teacher", "a"))
        self.active_teacher = act if act in ("a", "b") else "a"
        self.steps_since_switch = int(payload.get("steps_since_switch", 0))
        self.current_switch_interval = max(
            1, int(payload.get("current_switch_interval", self.min_switch_interval))
        )
        self.total_steps = int(payload.get("total_steps", 0))
        self.switch_count = int(payload.get("switch_count", 0))
        self.ema_decay = float(payload.get("ema_decay", self.ema_decay))
        self.min_switch_interval = max(1, int(payload.get("min_switch_interval", self.min_switch_interval)))
        self.max_switch_interval = max(
            self.min_switch_interval, int(payload.get("max_switch_interval", self.max_switch_interval))
        )
        if payload.get("rng_state") is not None:
            self._rng.set_state(payload["rng_state"])


def compute_ad_mt_loss(
    logits_student: Any,
    teacher_a_logits: Any,
    teacher_b_logits: Any,
    *,
    class_thresholds: dict[str, float] | None = None,
    base_threshold: float = 0.85,
    uncertainty_weight: float = 1.0,
    class_weights: Sequence[float] | Any | None = None,
    class_id_to_name: dict[int, str] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    ECCV 2024 AD-MT Conflict-Combating Module (CCM):
    Computes inverse-entropy consensus targets/weights where teachers agree and resolves
    conflicting pixels toward the lower-entropy teacher with certainty-margin damping.
    """
    s_logits = _first_scale(logits_student).float()
    ta = _first_scale(teacher_a_logits).detach().float()
    tb = _first_scale(teacher_b_logits).detach().float()
    num_classes = int(s_logits.shape[1])

    thresholds = dict(class_thresholds or {})
    if class_id_to_name is not None:
        resolved_id_to_name = {int(k): str(v) for k, v in class_id_to_name.items()}
    else:
        non_bg_keys = [k for k in thresholds.keys() if k not in ("background", "0")]
        if num_classes == 2 and len(non_bg_keys) == 1:
            resolved_id_to_name = {1: non_bg_keys[0]}
        else:
            resolved_id_to_name = {cid: f"Class_{cid}" for cid in range(1, num_classes)}

    with torch.no_grad():
        pa = torch.softmax(ta, dim=1)
        pb = torch.softmax(tb, dim=1)
        conf_a, pred_a = pa.max(dim=1)
        conf_b, pred_b = pb.max(dim=1)

        log_c = math.log(max(2, num_classes))
        ent_a = (-(pa * torch.log(pa.clamp_min(1e-7))).sum(dim=1) / log_c).clamp(0.0, 1.0)
        ent_b = (-(pb * torch.log(pb.clamp_min(1e-7))).sum(dim=1) / log_c).clamp(0.0, 1.0)

        cert_a = (1.0 - ent_a).clamp_min(1e-4)
        cert_b = (1.0 - ent_b).clamp_min(1e-4)
        w_a = cert_a / (cert_a + cert_b)
        w_b = cert_b / (cert_a + cert_b)

        agree_mask = pred_a == pred_b
        p_blend = w_a.unsqueeze(1) * pa + w_b.unsqueeze(1) * pb
        conf_agree = p_blend.max(dim=1).values
        ent_agree = (w_a * ent_a + w_b * ent_b).clamp(0.0, 1.0)

        # CCM: on conflict pixels, select lower-entropy / higher-certainty teacher
        choose_a = cert_a >= cert_b
        pred_conflict = torch.where(choose_a, pred_a, pred_b)
        conf_conflict = torch.where(choose_a, conf_a, conf_b)
        ent_conflict = torch.where(choose_a, ent_a, ent_b)
        win_cert = torch.where(choose_a, cert_a, cert_b)
        lose_cert = torch.where(choose_a, cert_b, cert_a)
        margin_scale = 0.5 + 0.5 * (win_cert - lose_cert).clamp(0.0, 1.0)

        pseudo_y = torch.where(agree_mask, pred_a, pred_conflict)
        eff_conf = torch.where(agree_mask, conf_agree, conf_conflict)
        eff_ent = torch.where(agree_mask, ent_agree, ent_conflict)

        thresh_vec = torch.full(
            (num_classes,),
            float(thresholds.get("background", base_threshold)),
            device=s_logits.device,
            dtype=torch.float32,
        )
        for cid, cname in resolved_id_to_name.items():
            if 0 <= int(cid) < num_classes:
                val = thresholds.get(cname, thresholds.get(str(cid), base_threshold))
                thresh_vec[int(cid)] = float(val)

        tau_map = thresh_vec[pseudo_y]
        conf_mask = (eff_conf >= tau_map).float()
        beta_u = float(uncertainty_weight)
        base_rel = conf_mask * ((1.0 - eff_ent).clamp_min(0.0) ** beta_u)
        reliability = torch.where(agree_mask, base_rel, base_rel * margin_scale)

        pass_rate_by_class: dict[str, float] = {}
        pred_voxel_share_by_class: dict[str, float] = {}
        for cid, cname in sorted(resolved_id_to_name.items()):
            cls_mask = pseudo_y == int(cid)
            pred_voxel_share_by_class[cname] = float(cls_mask.float().mean().item())
            if bool(cls_mask.any().item()):
                pass_rate_by_class[cname] = float(conf_mask[cls_mask].mean().item())
            else:
                pass_rate_by_class[cname] = 0.0

        telemetry: dict[str, Any] = {
            "ssl_engine": "ad_mt",
            "pass_rate_by_class": pass_rate_by_class,
            "pred_voxel_share_by_class": pred_voxel_share_by_class,
            "mean_entropy": float(eff_ent.mean().item()),
            "overall_pass_rate": float(conf_mask.mean().item()),
            "teacher_agreement_rate": float(agree_mask.float().mean().item()),
        }

    loss = _weighted_ce_and_fg_dice(
        s_logits,
        pseudo_y,
        reliability,
        class_weights=class_weights,
        eps=1e-6,
    )
    return loss, telemetry


def _resolve_class_id_to_name(
    num_classes: int,
    class_id_to_name: dict[int, str] | None = None,
) -> dict[int, str]:
    if class_id_to_name is not None:
        return {int(k): str(v) for k, v in class_id_to_name.items() if 0 <= int(k) < num_classes}
    return {cid: f"Class_{cid}" for cid in range(1, num_classes)}


def _normalize_dhc_class_weights(
    raw_weights: torch.Tensor,
    *,
    bg_weight: float = 0.05,
    min_fg_weight: float = 0.1,
    max_fg_weight: float = 8.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Normalize DHC per-class weights cleanly: keep majority background class suppressed (`bg_weight > 0`
    to guarantee finite CE on all-background crops) and scale foreground weights to mean 1.0.
    """
    w = raw_weights.detach().float().clone()
    num_classes = int(w.numel())
    if num_classes <= 1:
        return torch.ones_like(w)
    fg = w[1:].clamp_min(0.0)
    fg_mean = float(fg.mean().item())
    if fg_mean > float(eps):
        fg = fg / fg_mean
    else:
        fg = torch.ones_like(fg)
    fg = fg.clamp(float(min_fg_weight), float(max_fg_weight))
    out = torch.empty_like(w)
    out[0] = float(bg_weight)
    out[1:] = fg
    return out


def compute_cps_loss(
    logits_a: Any,
    logits_b: Any,
    *,
    class_weights: Sequence[float] | Any | None = None,
    class_id_to_name: dict[int, str] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    CVPR 2021 Cross Pseudo Supervision (CPS):
        L_cps = L_ce(f1(x), argmax(f2(x))) + L_ce(f2(x), argmax(f1(x)))
    Computed float32-safe on raw logits with detached cross-network one-hot pseudo-labels.
    """
    z_a = _first_scale(logits_a).float()
    z_b = _first_scale(logits_b).float()
    num_classes = int(z_a.shape[1])

    cw: torch.Tensor | None = None
    if class_weights is not None:
        cw = (
            class_weights.to(device=z_a.device, dtype=torch.float32)
            if isinstance(class_weights, torch.Tensor)
            else torch.tensor(list(class_weights), device=z_a.device, dtype=torch.float32)
        )

    with torch.no_grad():
        pa = torch.softmax(z_a, dim=1)
        pb = torch.softmax(z_b, dim=1)
        pred_a = pa.argmax(dim=1)
        pred_b = pb.argmax(dim=1)

        log_c = math.log(max(2, num_classes))
        ent_a = (-(pa * torch.log(pa.clamp_min(1e-7))).sum(dim=1) / log_c).clamp(0.0, 1.0)
        ent_b = (-(pb * torch.log(pb.clamp_min(1e-7))).sum(dim=1) / log_c).clamp(0.0, 1.0)
        mean_ent = 0.5 * (ent_a + ent_b)
        agree_rate = float((pred_a == pred_b).float().mean().item())

        resolved_names = _resolve_class_id_to_name(num_classes, class_id_to_name)
        pass_rate_by_class: dict[str, float] = {}
        pred_voxel_share_by_class: dict[str, float] = {}
        for cid, cname in sorted(resolved_names.items()):
            mask_a = pred_a == int(cid)
            mask_b = pred_b == int(cid)
            pred_voxel_share_by_class[cname] = float(
                0.5 * (mask_a.float().mean().item() + mask_b.float().mean().item())
            )
            union = mask_a | mask_b
            if bool(union.any().item()):
                pass_rate_by_class[cname] = float((mask_a & mask_b)[union].float().mean().item())
            else:
                pass_rate_by_class[cname] = 0.0

        telemetry: dict[str, Any] = {
            "ssl_engine": "cps",
            "pass_rate_by_class": pass_rate_by_class,
            "pred_voxel_share_by_class": pred_voxel_share_by_class,
            "mean_entropy": float(mean_ent.mean().item()),
            "overall_pass_rate": 1.0,
            "teacher_agreement_rate": agree_rate,
        }

    loss_ab = F.cross_entropy(z_a, pred_b, weight=cw)
    loss_ba = F.cross_entropy(z_b, pred_a, weight=cw)
    return loss_ab + loss_ba, telemetry


class DHCWeightingManager:
    """
    MICCAI 2023 Dual-Debiased Heterogeneous Co-training (DHC, arXiv:2307.11960) weighting state:
      - DistDW (Model B): Distribution-aware inverse EMA log-ratio reweighting over unlabeled pseudo-labels:
            P_k = max_i(N_i) / N_k,  w_k = log(P_k) / max_i(log(P_i)),
            W^dist_t <- beta * W^dist_{t-1} + (1 - beta) * W^dist_t   (beta=0.99)
      - DiffDW (Model A): Difficulty-aware PSI learning-speed & reversed-Dice weighting over tau=50 steps:
            du_{k,t} = sum_{t-tau}^t I(Delta<=0) * ln(lambda_{k,s-1} / lambda_{k,s}),
            dl_{k,t} = sum_{t-tau}^t I(Delta>0)  * ln(lambda_{k,s} / lambda_{k,s-1}),
            d_{k,t} = (du_{k,t} + eps) / (dl_{k,t} + eps),
            w^{diff}_k = w_{lambda,k,t} * (d_{k,t})^alpha   (alpha=1/5)
    """

    def __init__(
        self,
        num_classes: int,
        *,
        beta: float = 0.99,
        tau: int = 50,
        alpha: float = 0.2,
        eps: float = 1e-4,
    ) -> None:
        self.num_classes = max(2, int(num_classes))
        self.beta = float(beta)
        self.tau = max(2, int(tau))
        self.alpha = float(alpha)
        self.eps = float(eps)

        init_w = np.ones((self.num_classes,), dtype=np.float32)
        init_w[0] = 0.05
        self.dist_weights: np.ndarray = init_w.copy()
        self.diff_weights: np.ndarray = init_w.copy()
        self.ema_counts: np.ndarray = np.ones((self.num_classes,), dtype=np.float64)
        self.dice_history: list[np.ndarray] = []
        self.last_dice: np.ndarray = np.full((self.num_classes,), self.eps, dtype=np.float32)
        self.total_steps: int = 0

    def update_dist_dw(self, pseudo_labels_a: Any, pseudo_labels_b: Any | None = None) -> torch.Tensor:
        """Update DistDW EMA weights from unlabeled pseudo-label voxel counts (Eq. 3 & 4)."""
        pa = _first_scale(pseudo_labels_a).detach()
        if pa.ndim == 5:
            pa = pa.argmax(dim=1)
        counts = torch.bincount(pa.reshape(-1).long(), minlength=self.num_classes).float().cpu().numpy()
        if pseudo_labels_b is not None:
            pb = _first_scale(pseudo_labels_b).detach()
            if pb.ndim == 5:
                pb = pb.argmax(dim=1)
            counts_b = (
                torch.bincount(pb.reshape(-1).long(), minlength=self.num_classes).float().cpu().numpy()
            )
            counts = 0.5 * (counts + counts_b)

        # Keep EMA of counts so classes absent from a single patch do not spike to infinity
        self.ema_counts = self.beta * self.ema_counts + (1.0 - self.beta) * np.maximum(counts, 0.0)
        eff_counts = np.maximum(counts, 0.0) + np.maximum(self.ema_counts, 1.0)
        max_n = max(1.0, float(np.max(eff_counts)))
        p_ratio = np.clip(max_n / np.maximum(eff_counts, 1.0), 1.0, None)
        log_p = np.log(p_ratio)
        max_log_p = float(np.max(log_p))
        if max_log_p > 1e-8:
            batch_w = log_p / max_log_p
        else:
            batch_w = np.ones((self.num_classes,), dtype=np.float64)
        batch_w[0] = 0.0

        self.dist_weights = (
            self.beta * self.dist_weights.astype(np.float64) + (1.0 - self.beta) * batch_w
        ).astype(np.float32)
        return self.get_dist_weights_tensor(device=pa.device)

    def update_diff_dw(self, logits_a_labeled: Any, target_labeled: Any) -> torch.Tensor:
        """Update DiffDW PSI learning-speed & reversed-Dice weights from Model A labeled batch (Eq. 5 & 6)."""
        z_a = _first_scale(logits_a_labeled).detach().float()
        tgt = (
            target_labeled[:, 0].long()
            if target_labeled.ndim == z_a.ndim
            else target_labeled.long()
        )
        with torch.no_grad():
            pred = z_a.argmax(dim=1)
            cur_dice = self.last_dice.copy()
            for cid in range(1, self.num_classes):
                p_m = pred == cid
                g_m = tgt == cid
                g_sum = int(g_m.sum().item())
                p_sum = int(p_m.sum().item())
                if g_sum > 0:
                    inter = int((p_m & g_m).sum().item())
                    d_val = (2.0 * float(inter)) / float(p_sum + g_sum)
                    # Smooth update so missing/noisy mini-patches remain stable
                    cur_dice[cid] = float(
                        np.clip(0.5 * float(self.last_dice[cid]) + 0.5 * d_val, self.eps, 1.0)
                    )
            cur_dice[0] = 1.0
            self.last_dice = cur_dice.astype(np.float32)
            self.dice_history.append(cur_dice.astype(np.float32))
            if len(self.dice_history) > (self.tau + 1):
                self.dice_history = self.dice_history[-(self.tau + 1) :]

            if len(self.dice_history) >= 2:
                hist = np.stack(self.dice_history, axis=0).astype(np.float64)  # (T, C)
                prev_d = np.clip(hist[:-1], self.eps, 1.0)
                curr_d = np.clip(hist[1:], self.eps, 1.0)
                delta = curr_d - prev_d
                du = np.sum(np.where(delta <= 0.0, np.log(prev_d / curr_d), 0.0), axis=0)
                dl = np.sum(np.where(delta > 0.0, np.log(curr_d / prev_d), 0.0), axis=0)
                d_ratio = (du + self.eps) / (dl + self.eps)
                w_rev_dice = np.mean(1.0 - curr_d, axis=0)
                raw_diff = np.maximum(w_rev_dice, self.eps) * np.power(
                    np.maximum(d_ratio, self.eps), self.alpha
                )
            else:
                raw_diff = np.clip(1.0 - cur_dice.astype(np.float64), self.eps, 1.0)

            raw_diff[0] = 0.0
            self.diff_weights = raw_diff.astype(np.float32)
            self.total_steps += 1
        return self.get_diff_weights_tensor(device=z_a.device)

    def get_dist_weights_tensor(self, device: Any = None) -> torch.Tensor:
        return _normalize_dhc_class_weights(
            torch.tensor(self.dist_weights, device=device, dtype=torch.float32)
        )

    def get_diff_weights_tensor(self, device: Any = None) -> torch.Tensor:
        return _normalize_dhc_class_weights(
            torch.tensor(self.diff_weights, device=device, dtype=torch.float32)
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "num_classes": int(self.num_classes),
            "beta": float(self.beta),
            "tau": int(self.tau),
            "alpha": float(self.alpha),
            "eps": float(self.eps),
            "dist_weights": self.dist_weights.tolist(),
            "diff_weights": self.diff_weights.tolist(),
            "ema_counts": self.ema_counts.tolist(),
            "dice_history": [arr.tolist() for arr in self.dice_history],
            "last_dice": self.last_dice.tolist(),
            "total_steps": int(self.total_steps),
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        self.num_classes = max(2, int(payload.get("num_classes", self.num_classes)))
        self.beta = float(payload.get("beta", self.beta))
        self.tau = max(2, int(payload.get("tau", self.tau)))
        self.alpha = float(payload.get("alpha", self.alpha))
        self.eps = float(payload.get("eps", self.eps))
        self.dist_weights = np.asarray(payload["dist_weights"], dtype=np.float32)
        self.diff_weights = np.asarray(payload["diff_weights"], dtype=np.float32)
        self.ema_counts = np.asarray(payload["ema_counts"], dtype=np.float64)
        self.dice_history = [np.asarray(x, dtype=np.float32) for x in payload.get("dice_history", [])]
        self.last_dice = np.asarray(payload["last_dice"], dtype=np.float32)
        self.total_steps = int(payload.get("total_steps", 0))


def compute_dhc_supervised_loss(
    logits_a: Any,
    logits_b: Any,
    target_idx: Any,
    *,
    diff_weights: Sequence[float] | Any,
    dist_weights: Sequence[float] | Any,
    policy_class_weights: Sequence[float] | Any | None = None,
) -> torch.Tensor:
    """
    MICCAI 2023 DHC Eq. (1) supervised objective:
        L_s_total = L_ce(p_A, y; W^diff) + L_ce(p_B, y; W^dist)
    Optionally modulated by MedAgent outer `policy_class_weights`.
    """
    z_a = _first_scale(logits_a).float()
    z_b = _first_scale(logits_b).float()
    tgt = target_idx[:, 0].long() if target_idx.ndim == z_a.ndim else target_idx.long()

    w_diff = (
        diff_weights.to(device=z_a.device, dtype=torch.float32)
        if isinstance(diff_weights, torch.Tensor)
        else torch.tensor(list(diff_weights), device=z_a.device, dtype=torch.float32)
    )
    w_dist = (
        dist_weights.to(device=z_b.device, dtype=torch.float32)
        if isinstance(dist_weights, torch.Tensor)
        else torch.tensor(list(dist_weights), device=z_b.device, dtype=torch.float32)
    )
    if policy_class_weights is not None:
        pw = (
            policy_class_weights.to(device=z_a.device, dtype=torch.float32)
            if isinstance(policy_class_weights, torch.Tensor)
            else torch.tensor(list(policy_class_weights), device=z_a.device, dtype=torch.float32)
        )
        w_diff = w_diff * pw
        w_dist = w_dist * pw

    loss_a = F.cross_entropy(z_a, tgt, weight=w_diff)
    loss_b = F.cross_entropy(z_b, tgt, weight=w_dist)
    return loss_a + loss_b


def compute_dhc_loss(
    logits_a: Any,
    logits_b: Any,
    *,
    diff_weights: Sequence[float] | Any,
    dist_weights: Sequence[float] | Any,
    policy_class_weights: Sequence[float] | Any | None = None,
    class_id_to_name: dict[int, str] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    MICCAI 2023 DHC Eq. (2) heterogeneous cross-pseudo supervision loss:
        L_u_total = W^diff * L_u(p_A, argmax(p_B)) + W^dist * L_u(p_B, argmax(p_A))
    where L_u(x, y) = 0.5 * [L_CE(x, y) + L_Dice(x, y)].
    """
    z_a = _first_scale(logits_a).float()
    z_b = _first_scale(logits_b).float()
    num_classes = int(z_a.shape[1])

    w_diff = (
        diff_weights.to(device=z_a.device, dtype=torch.float32)
        if isinstance(diff_weights, torch.Tensor)
        else torch.tensor(list(diff_weights), device=z_a.device, dtype=torch.float32)
    )
    w_dist = (
        dist_weights.to(device=z_b.device, dtype=torch.float32)
        if isinstance(dist_weights, torch.Tensor)
        else torch.tensor(list(dist_weights), device=z_b.device, dtype=torch.float32)
    )
    if policy_class_weights is not None:
        pw = (
            policy_class_weights.to(device=z_a.device, dtype=torch.float32)
            if isinstance(policy_class_weights, torch.Tensor)
            else torch.tensor(list(policy_class_weights), device=z_a.device, dtype=torch.float32)
        )
        w_diff = w_diff * pw
        w_dist = w_dist * pw

    with torch.no_grad():
        pa = torch.softmax(z_a, dim=1)
        pb = torch.softmax(z_b, dim=1)
        pred_a = pa.argmax(dim=1)
        pred_b = pb.argmax(dim=1)

        log_c = math.log(max(2, num_classes))
        ent_a = (-(pa * torch.log(pa.clamp_min(1e-7))).sum(dim=1) / log_c).clamp(0.0, 1.0)
        ent_b = (-(pb * torch.log(pb.clamp_min(1e-7))).sum(dim=1) / log_c).clamp(0.0, 1.0)
        mean_ent = 0.5 * (ent_a + ent_b)
        agree_rate = float((pred_a == pred_b).float().mean().item())

        resolved_names = _resolve_class_id_to_name(num_classes, class_id_to_name)
        pass_rate_by_class: dict[str, float] = {}
        pred_voxel_share_by_class: dict[str, float] = {}
        dist_by_cls: dict[str, float] = {}
        diff_by_cls: dict[str, float] = {}
        for cid, cname in sorted(resolved_names.items()):
            mask_a = pred_a == int(cid)
            mask_b = pred_b == int(cid)
            pred_voxel_share_by_class[cname] = float(
                0.5 * (mask_a.float().mean().item() + mask_b.float().mean().item())
            )
            union = mask_a | mask_b
            pass_rate_by_class[cname] = (
                float((mask_a & mask_b)[union].float().mean().item()) if bool(union.any().item()) else 0.0
            )
            dist_by_cls[cname] = round(float(w_dist[int(cid)].item()), 4)
            diff_by_cls[cname] = round(float(w_diff[int(cid)].item()), 4)

        telemetry: dict[str, Any] = {
            "ssl_engine": "dhc",
            "pass_rate_by_class": pass_rate_by_class,
            "pred_voxel_share_by_class": pred_voxel_share_by_class,
            "mean_entropy": float(mean_ent.mean().item()),
            "overall_pass_rate": 1.0,
            "teacher_agreement_rate": agree_rate,
            "distdw_weights_by_class": dist_by_cls,
            "diffdw_weights_by_class": diff_by_cls,
        }

    ones_w = torch.ones_like(pred_a, dtype=torch.float32)
    loss_a = _weighted_ce_and_fg_dice(z_a, pred_b, ones_w, class_weights=w_diff, eps=1e-6)
    loss_b = _weighted_ce_and_fg_dice(z_b, pred_a, ones_w, class_weights=w_dist, eps=1e-6)
    return loss_a + loss_b, telemetry
