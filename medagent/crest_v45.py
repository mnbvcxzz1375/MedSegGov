"""Exact CREST-v4.5 (`VCDP-Universal-v3` / `ADReT-v3`) plug-and-play module & dual-student hook."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import copy
import hashlib
import json
import math
import pickle
from pathlib import Path
import random
from typing import Any, Iterable, Iterator, Optional, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

VERSION = "VCDP-Universal-v3"
METHOD_VERSION = "ADReT-v3"
PLUGIN_REVISION = "CREST-v4.5"
METHOD_ARM = "HCRM_EDC_GMA"
PROJECTOR_SEED = 1337 + 134000
HEAD_SEED = 1337 + 135000
TEMPERATURE = 5.0
DOSE = 0.1

ADRET_V3_KWARGS: dict[str, Any] = dict(
    proj_channels=256,
    temperature=5.0,
    dose=0.1,
    block=8,
    warmup=50,
    apf_beta=0.96,
    kappa_u=1.0,
    lambda_u=0.35,
    r0_u=0.20,
    gamma_L=0.70,
    h_l_peak_floor=0.50,
    pcgrad_L_cos_thresh=-0.30,
    apf_clip_low=0.60,
    apf_clip_high=1.80,
    pure_bg_weight=0.05,
    pure_fg_weight=0.015,
    residual_l2_reg=4e-2,
    tau_0=None,
    gma_l_beta=0.95,
    rho_l_beta=0.95,
    eta_rho=1.0,
    residual_scale=0.25,
    isolated_seed=True,
)


def budget_gaussian_ramp(
    step: float,
    total_steps: float,
    rampup_frac: float = 0.50,
    max_rampup_steps: float = 10000.0,
    short_budget_steps: float = 5000.0,
    short_budget_floor: float = 0.50,
) -> float:
    """Unified CREST-v4.5 budget-aligned Gaussian ramp with capped rampup steps."""
    tot = max(1.0, float(total_steps))
    r_max = min(1.0, max(float(short_budget_floor), tot / max(1.0, float(short_budget_steps))))
    target = max(1.0, min(float(rampup_frac) * tot, float(max_rampup_steps)))
    progress = min(1.0, max(0.0, float(step) / target))
    return float(r_max * math.exp(-5.0 * (1.0 - progress) ** 2))


def parameter_digest(parameters: Iterable[torch.nn.Parameter]) -> str:
    """Compute a deterministic SHA256 digest of parameter shapes, dtypes, and bytes."""
    h = hashlib.sha256()
    for p in parameters:
        arr = p.detach().cpu().contiguous().numpy()
        h.update(str((arr.dtype, arr.shape)).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def _rng_snapshot() -> dict[str, Any]:
    return dict(
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        python=pickle.dumps(random.getstate()),
        numpy=pickle.dumps(np.random.get_state()),
    )


def _rng_restore(state: dict[str, Any]) -> None:
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    random.setstate(pickle.loads(state["python"]))
    np.random.set_state(pickle.loads(state["numpy"]))


def build_pairs(num_classes: int) -> list[tuple[int, int]]:
    if int(num_classes) < 2:
        raise ValueError("num_classes must be >= 2")
    return [(a, b) for a in range(num_classes) for b in range(a + 1, num_classes)]


def derive_valid(labels: torch.Tensor, valid: Optional[torch.Tensor], num_classes: int) -> torch.Tensor:
    if valid is None:
        return (labels >= 0) & (labels < num_classes)
    return valid.to(torch.bool)


def resolve_block(label_spatial: Sequence[int], feat_spatial: Sequence[int], block: Optional[int] = None) -> int:
    if len(label_spatial) != len(feat_spatial):
        raise ValueError(f"Spatial dims mismatch: label {tuple(label_spatial)} vs feat {tuple(feat_spatial)}")
    ratios = []
    for ls, fs in zip(label_spatial, feat_spatial):
        if fs <= 0 or ls % fs != 0:
            raise ValueError(
                f"Label spatial size {tuple(label_spatial)} must be divisible by feature size {tuple(feat_spatial)}"
            )
        ratios.append(ls // fs)
    if len(set(ratios)) != 1:
        raise ValueError(
            f"Anisotropic stride ratio {ratios} unsupported without matching grid; "
            f"got label {tuple(label_spatial)} vs feat {tuple(feat_spatial)}"
        )
    inferred = ratios[0]
    if block is not None and int(block) != inferred:
        raise ValueError(f"Requested block={block} conflicts with spatial ratio {inferred}")
    if inferred < 2:
        raise ValueError(f"Block downsample ratio must be >= 2, got {inferred}")
    return inferred


def build_simplex_etf_anchors(
    num_classes: int, dim: int, seed: int = HEAD_SEED, branch_index: int = 0
) -> torch.Tensor:
    """Construct exact unit-norm KxD Simplex Equiangular Tight Frame (inner product -1/(K-1))."""
    K = int(num_classes)
    D = int(dim)
    b_idx = int(branch_index)
    if K < 2:
        raise ValueError("num_classes must be >= 2")
    if b_idx < 0:
        raise ValueError(f"branch_index must be >= 0, got {b_idx}")
    if b_idx == 0:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        if D >= K:
            mat = torch.randn((D, K), generator=gen, dtype=torch.float64)
            Q, _ = torch.linalg.qr(mat)
            G = torch.eye(K, dtype=torch.float64) - (1.0 / float(K)) * torch.ones((K, K), dtype=torch.float64)
            E = math.sqrt(float(K) / float(K - 1)) * (Q @ G)
            return E.t().contiguous().float()
        raw = torch.randn((K, D), generator=gen, dtype=torch.float64)
        return F.normalize(raw, p=2, dim=-1).float()
    if D >= (b_idx + 1) * K:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        mat_0 = torch.randn((D, K), generator=gen, dtype=torch.float64)
        mat_rest = torch.randn((D, b_idx * K), generator=gen, dtype=torch.float64)
        mat = torch.cat([mat_0, mat_rest], dim=1)
        Q, _ = torch.linalg.qr(mat)
        G = torch.eye(K, dtype=torch.float64) - (1.0 / float(K)) * torch.ones((K, K), dtype=torch.float64)
        q_sub = Q[:, b_idx * K : (b_idx + 1) * K]
        E = math.sqrt(float(K) / float(K - 1)) * (q_sub @ G)
        return E.t().contiguous().float()
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 20011 * b_idx)
    if D >= K:
        mat = torch.randn((D, K), generator=gen, dtype=torch.float64)
        Q, _ = torch.linalg.qr(mat)
        G = torch.eye(K, dtype=torch.float64) - (1.0 / float(K)) * torch.ones((K, K), dtype=torch.float64)
        E = math.sqrt(float(K) / float(K - 1)) * (Q @ G)
        return E.t().contiguous().float()
    raw = torch.randn((K, D), generator=gen, dtype=torch.float64)
    return F.normalize(raw, p=2, dim=-1).float()


@torch.no_grad()
def batched_interface_mass2(
    labels: torch.Tensor,
    valid: torch.Tensor,
    num_classes: int,
    block: int = 8,
):
    """Exact N-D (2D or 3D) directional adjacent-voxel interface counts pooled into coarse cells."""
    d = valid.ndim - 1
    if d not in (2, 3) or labels.shape != valid.shape or valid.dtype != torch.bool:
        raise ValueError("aligned [B,*spatial] integer labels and boolean valid required")
    if any(s % block for s in labels.shape[1:]):
        raise ValueError(f"spatial shape {tuple(labels.shape[1:])} must be divisible by block={block}")

    B = labels.shape[0]
    grid = tuple(s // block for s in labels.shape[1:])
    n_cells = int(math.prod(grid))
    pairs = build_pairs(num_classes)
    num_pairs = len(pairs)
    device = labels.device

    pair_lut = torch.full((num_classes, num_classes), -1, dtype=torch.long, device=device)
    for idx, (a, c) in enumerate(pairs):
        pair_lut[a, c] = idx
        pair_lut[c, a] = idx

    safe = torch.where(valid, labels.long(), torch.zeros_like(labels, dtype=torch.long))
    mass = torch.zeros((B, num_pairs, n_cells), dtype=torch.int64, device=device)
    inc = torch.zeros((B, n_cells), dtype=torch.int64, device=device)

    batch_mul_pair = num_pairs * n_cells

    for axis in range(d):
        s_len = labels.shape[axis + 1]
        if s_len < 2:
            continue
        sl: list[Any] = [slice(None)] * (d + 1)
        sr: list[Any] = [slice(None)] * (d + 1)
        sl[axis + 1] = slice(None, -1)
        sr[axis + 1] = slice(1, None)
        sl_t, sr_t = tuple(sl), tuple(sr)

        a = safe[sl_t]
        c = safe[sr_t]
        ok = valid[sl_t] & valid[sr_t]
        if not bool(ok.any()):
            continue

        coords_ok = ok.nonzero(as_tuple=False)
        for endpoint in (0, 1):
            c_loc = coords_ok.clone()
            c_loc[:, axis + 1] += endpoint
            cell_coords = c_loc[:, 1:] // block
            flat_cell = torch.zeros(len(c_loc), dtype=torch.long, device=device)
            stride = 1
            for ax in range(d - 1, -1, -1):
                flat_cell = flat_cell + cell_coords[:, ax] * stride
                stride *= grid[ax]
            idx_inc = c_loc[:, 0] * n_cells + flat_cell
            inc_flat = torch.zeros(B * n_cells, dtype=torch.int64, device=device)
            inc_flat.scatter_add_(0, idx_inc, torch.ones_like(idx_inc))
            inc += inc_flat.reshape(B, n_cells)

        unequal = ok & (a != c)
        if bool(unequal.any()):
            coords_u = unequal.nonzero(as_tuple=False)
            p_ids = pair_lut[a[unequal], c[unequal]]
            b_ids = coords_u[:, 0]
            for endpoint in (0, 1):
                c_loc = coords_u.clone()
                c_loc[:, axis + 1] += endpoint
                cell_coords = c_loc[:, 1:] // block
                flat_cell = torch.zeros(len(c_loc), dtype=torch.long, device=device)
                stride = 1
                for ax in range(d - 1, -1, -1):
                    flat_cell = flat_cell + cell_coords[:, ax] * stride
                    stride *= grid[ax]
                idx_m = b_ids * batch_mul_pair + p_ids * n_cells + flat_cell
                m_flat = torch.zeros(B * batch_mul_pair, dtype=torch.int64, device=device)
                m_flat.scatter_add_(0, idx_m, torch.ones_like(idx_m))
                mass += m_flat.reshape(B, num_pairs, n_cells)

    mass_out = mass.reshape(B, num_pairs, *grid).movedim(1, 0)
    inc_out = inc.reshape(B, *grid)
    total = mass_out.sum(dim=0)
    density = total.double() / inc_out.clamp_min(1).double()
    q = mass_out.double() / total.unsqueeze(0).clamp_min(1).double()
    return mass_out, inc_out, density, q


@torch.no_grad()
def across_coefficients(
    q: torch.Tensor,
    density: torch.Tensor,
    organ_weights: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """Allocate batch-Across group-budget-preserving weights for BG-FG and FG-FG pairs."""
    q_d = q.detach().double()
    b_d = density.detach().double()
    w = organ_weights.detach().to(device=q_d.device, dtype=torch.float64)
    pairs = build_pairs(num_classes)
    num_pairs = len(pairs)
    if q_d.shape[0] != num_pairs or q_d.shape[1:] != b_d.shape or w.shape != (num_classes,):
        raise ValueError("across_coefficients shape mismatch")
    if float(w[0]) != 1.0 or bool((w < 0.5).any()) or not bool(torch.isfinite(w).all()):
        raise ValueError("invalid organ_weights in across_coefficients")

    old = q_d * b_d.unsqueeze(0)
    if bool((w == 1.0).all()):
        return old

    pair_w = torch.stack([w[c] if a == 0 else 0.5 * (w[a] + w[c]) for a, c in pairs])
    pair_w = pair_w.reshape((num_pairs,) + (1,) * b_d.ndim)

    parts = []
    for lo, hi in ((0, num_classes - 1), (num_classes - 1, num_pairs)):
        if hi <= lo:
            parts.append(old[lo:hi])
            continue
        native = old[lo:hi]
        s_val = native.sum()
        weighted = native * pair_w[lo:hi]
        d_val = weighted.sum()
        if bool(d_val > 0.0):
            part = weighted * (s_val / d_val)
        else:
            part = torch.zeros_like(weighted)
        parts.append(part)
    return torch.cat(parts, dim=0)


@torch.no_grad()
def cell_contact_bounds_nd(
    prob: torch.Tensor,
    valid: torch.Tensor,
    block: int = 8,
    alternative: Optional[torch.Tensor] = None,
):
    """Exact N-D (2D/3D) maximal-coupling contact existence lower & upper bounds."""
    d = valid.ndim
    if d not in (2, 3) or prob.ndim != d + 1 or valid.shape != prob.shape[1:] or valid.dtype != torch.bool:
        raise ValueError("aligned [K,*spatial] probabilities and boolean valid required")
    if block < 2 or any(s % block for s in valid.shape):
        raise ValueError("spatial shape must be divisible by block >= 2")

    avg_pool = F.avg_pool3d if d == 3 else F.avg_pool2d
    max_pool = F.max_pool3d if d == 3 else F.max_pool2d

    def _norm_prob(p: torch.Tensor) -> torch.Tensor:
        if p.shape != prob.shape or not bool(torch.isfinite(p).all()):
            raise ValueError("finite probabilities required")
        pd = p.double().clamp_min(0.0)
        s = pd.sum(dim=0, keepdim=True)
        if not bool(torch.allclose(s.squeeze(0), torch.ones_like(s.squeeze(0)), atol=1e-4, rtol=0.0)):
            raise ValueError("categorical probabilities must sum to 1 along class dim")
        return pd / s.clamp_min(1e-30)

    proposal = _norm_prob(prob)
    other = None if alternative is None else _norm_prob(alternative)
    plo = proposal if other is None else torch.minimum(proposal, other)
    phi = proposal if other is None else torch.maximum(proposal, other)

    hi = phi.double()
    deficit = 1.0 - plo.double()
    minimum = -max_pool(-hi.unsqueeze(0), block, stride=block)[0]
    missing = max_pool((~valid).double().unsqueeze(0).unsqueeze(0), block, stride=block)[0, 0]
    deficiency = avg_pool(deficit.unsqueeze(0), block, stride=block, divisor_override=1)[0]

    shape = valid.shape
    for axis in range(d):
        kernel = [block] * d
        kernel[axis] = 1
        stride = [block] * d
        stride[axis] = 1
        for side in (-1, 1):
            idx = torch.arange(0, shape[axis], block, device=prob.device)
            idx = idx - 1 if side == -1 else idx + block
            exists = (idx >= 0) & (idx < shape[axis])
            use = idx.clamp(0, shape[axis] - 1)
            face_p = hi.index_select(axis + 1, use)
            face_d = deficit.index_select(axis + 1, use)
            face_v = (~valid).double().index_select(axis, use)
            m = -max_pool(-face_p.unsqueeze(0), kernel, stride=stride)[0]
            ds = avg_pool(face_d.unsqueeze(0), kernel, stride=stride, divisor_override=1)[0]
            vm = max_pool(face_v.unsqueeze(0).unsqueeze(0), kernel, stride=stride)[0, 0]
            maskshape = [1] * d
            maskshape[axis] = len(exists)
            mask = exists.reshape(maskshape)
            minimum = torch.minimum(minimum, torch.where(mask.unsqueeze(0), m, torch.full_like(m, float("inf"))))
            deficiency += torch.where(mask.unsqueeze(0), ds, torch.zeros_like(ds))
            missing = torch.maximum(missing, torch.where(mask, vm, torch.zeros_like(vm)))

    observed = missing == 0.0
    anchor = proposal[(slice(None),) + tuple(slice(None, None, block) for _ in range(d))]
    lower = (anchor - minimum).sum(0).clamp(0.0, 1.0)
    upper = deficiency.amin(0).clamp(0.0, 1.0)
    lower = torch.where(observed, lower, torch.zeros_like(lower))
    upper = torch.where(observed, upper, torch.ones_like(upper))
    if not bool((lower <= upper + 4e-6).all()):
        raise AssertionError("inconsistent cell contact bounds")
    return lower, upper, observed


@torch.no_grad()
def transition_flux_nd(
    prob: torch.Tensor,
    valid: torch.Tensor,
    num_classes: int,
    block: int = 8,
    tau_0: Optional[float] = None,
    chunk: int = 7,
):
    """Margin-thresholded directional transition flux pooled into coarse cells (2D/3D, FP64)."""
    d = valid.ndim
    if d not in (2, 3) or prob.ndim != d + 1 or valid.shape != prob.shape[1:] or valid.dtype != torch.bool:
        raise ValueError("aligned [K,*spatial] prob and boolean valid required")
    if block < 2 or any(s % block for s in valid.shape):
        raise ValueError("spatial shape must be divisible by block >= 2")

    if tau_0 is None:
        tau_0 = min(0.20, 2.0 / float(num_classes))
    scale_tau = 1.0 / ((1.0 - tau_0) ** 2)

    pd = prob.double().clamp_min(0.0)
    pd = pd / pd.sum(dim=0, keepdim=True).clamp_min(1e-30)
    pt = (pd - tau_0).clamp_min(0.0)

    pairs = build_pairs(num_classes)
    pairs_t = torch.tensor(pairs, dtype=torch.long, device=prob.device)
    grid = tuple(s // block for s in valid.shape)
    mass = torch.zeros((len(pairs), *grid), dtype=torch.float64, device=prob.device)
    inc = torch.zeros(grid, dtype=torch.float64, device=prob.device)
    avg_pool = F.avg_pool3d if d == 3 else F.avg_pool2d

    def pool_endpoint(field: torch.Tensor, axis: int, endpoint: int) -> torch.Tensor:
        pad = [0] * (2 * d)
        pad[2 * (d - 1 - axis) + (0 if endpoint else 1)] = 1
        return avg_pool(F.pad(field, pad).unsqueeze(0), block, stride=block, divisor_override=1)[0].double()

    for axis in range(d):
        sl: list[Any] = [slice(None)] * d
        sr: list[Any] = [slice(None)] * d
        sl[axis] = slice(None, -1)
        sr[axis] = slice(1, None)
        sl_t, sr_t = tuple(sl), tuple(sr)
        ok = (valid[sl_t] & valid[sr_t]).to(torch.float64)
        for endpoint in (0, 1):
            inc += pool_endpoint(ok.unsqueeze(0), axis, endpoint)[0]
        p_l = pt[(slice(None),) + sl_t]
        p_r = pt[(slice(None),) + sr_t]
        diff = p_r - p_l
        pos = diff.clamp_min(0.0)
        neg = (-diff).clamp_min(0.0)
        for start in range(0, len(pairs), chunk):
            ii, jj = pairs_t[start : start + chunk].T
            flux = (neg[ii] * pos[jj] + neg[jj] * pos[ii]) * ok.unsqueeze(0)
            for endpoint in (0, 1):
                mass[start : start + len(ii)] += pool_endpoint(flux, axis, endpoint)

    return mass * scale_tau, inc


@torch.no_grad()
def dice_observations_nd(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    valid: torch.Tensor,
    patient_ids: Optional[Sequence[str]],
):
    p = probabilities.detach()
    y = labels.detach()
    v = valid.detach()
    pids = list(patient_ids) if patient_ids is not None else ["__generic__"] * p.shape[0]
    if len(pids) != p.shape[0]:
        raise ValueError("patient_ids batch length mismatch")
    rows = []
    for image, target, visible, patient in zip(p, y, v, pids):
        if not bool(visible.any()):
            rows.append((patient, {}))
            continue
        losses = {}
        t_vis = target[visible]
        for c in range(1, p.shape[1]):
            truth = t_vis == c
            if not bool(truth.any()):
                continue
            pred = image[c][visible].double()
            truth_d = truth.double()
            comp = (1.0 - pred).clamp(min=1e-10, max=1.0)
            fg = 2.0 * (pred * truth_d).sum() / (pred.sum() + truth_d.sum() + 1e-5)
            other = 1.0 - truth_d
            bg = 2.0 * (comp * other).sum() / (comp.sum() + other.sum() + 1e-5)
            losses[c] = float(1.0 - 0.5 * (fg + bg))
        rows.append((patient, losses))
    return rows


class AdaptiveEMAWeighting:
    """CREST-v4.5 online difficulty weighting: 50-step neutral warmup followed by clipped EMA priority."""

    def __init__(
        self,
        num_classes: int,
        patients: Optional[Sequence[str]] = None,
        window: int = 50,
        warmup: int = 50,
        beta: float = 0.96,
        clip_low: float = 0.60,
        clip_high: float = 1.80,
    ):
        self.num_classes = int(num_classes)
        self.patients = tuple(sorted(patients)) if patients is not None else None
        self.window = int(window)
        self.warmup = int(warmup)
        self.beta = float(beta)
        self.clip_low = float(clip_low)
        self.clip_high = float(clip_high)
        self.rows: deque[dict[str, Any]] = deque(maxlen=self.window)
        self.calls = 0
        self.ema_weights: Optional[list[float]] = None
        self.last_weights: list[float] = [1.0] * self.num_classes
        self.last_raw_weights: list[float] = [1.0] * self.num_classes

    def update(self, observations: list[tuple[str, dict[int, float]]]) -> list[float]:
        if self.patients is not None:
            for pid, _ in observations:
                if pid not in self.patients:
                    raise ValueError(f"Unauthorized patient ID in CREST training-L history: {pid!r}")
        total: list[list[float]] = [[] for _ in range(self.num_classes)]
        for _pid, losses in observations:
            for organ, val in losses.items():
                total[int(organ)].append(float(val))
        self.rows.append({
            "values": [math.fsum(x) / len(x) if x else 0.0 for x in total],
            "observed": [bool(x) for x in total],
        })

        means = []
        counts = []
        for c in range(self.num_classes):
            vals = [r["values"][c] for r in self.rows if r["observed"][c]]
            counts.append(len(vals))
            means.append(math.fsum(vals) / len(vals) if vals else 0.0)
        valid_cls = [c for c in range(1, self.num_classes) if counts[c] > 0]
        g_mean = math.fsum(means[c] for c in valid_cls) / len(valid_cls) if valid_cls else 0.0
        raw_w = [1.0] * self.num_classes
        if g_mean > 0.0:
            for c in valid_cls:
                raw_w[c] = min(self.clip_high, max(self.clip_low, math.sqrt(max(0.0, means[c] / g_mean))))
        self.last_raw_weights = list(raw_w)

        step_num = self.calls + 1
        if step_num <= self.warmup:
            weights = [1.0] * self.num_classes
        else:
            if self.ema_weights is None:
                self.ema_weights = list(raw_w)
            else:
                self.ema_weights = [1.0] + [
                    self.beta * ew + (1.0 - self.beta) * rw
                    for ew, rw in zip(self.ema_weights[1:], raw_w[1:])
                ]
            weights = [1.0] + [min(self.clip_high, max(self.clip_low, x)) for x in self.ema_weights[1:]]
        self.calls = step_num
        self.last_weights = list(weights)
        return weights

    def state_dict(self) -> dict[str, Any]:
        return {
            "num_classes": self.num_classes,
            "patients": list(self.patients) if self.patients is not None else None,
            "window": self.window,
            "warmup": self.warmup,
            "beta": self.beta,
            "clip_low": self.clip_low,
            "clip_high": self.clip_high,
            "rows": list(self.rows),
            "calls": self.calls,
            "ema_weights": None if self.ema_weights is None else list(self.ema_weights),
            "last_weights": list(self.last_weights),
            "last_raw_weights": list(self.last_raw_weights),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.calls = int(state["calls"])
        self.rows = deque(state["rows"], maxlen=self.window)
        self.ema_weights = None if state["ema_weights"] is None else list(state["ema_weights"])
        self.last_weights = list(state["last_weights"])
        self.last_raw_weights = list(state["last_raw_weights"])


def _spatial_inorm(xf: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Deterministic, parameter-free per-sample per-channel spatial standardization."""
    dims = tuple(range(2, xf.ndim))
    n_sp = 1
    for d in dims:
        n_sp *= int(xf.shape[d])
    if n_sp <= 1:
        return xf
    mean = xf.mean(dim=dims, keepdim=True)
    var = (xf - mean).pow(2).mean(dim=dims, keepdim=True)
    return (xf - mean) * torch.rsqrt(var + eps)


class _Projector(nn.Module):
    """Dimension- and channel-agnostic 1x1x1 (3D) or 1x1 (2D) modality-normalized GroupNorm spherical projector."""

    def __init__(self, in_channels: int, spatial_dims: int = 3, out_channels: int = 256):
        super().__init__()
        if spatial_dims not in (2, 3):
            raise ValueError(f"spatial_dims must be 2 or 3, got {spatial_dims}")
        conv = nn.Conv3d if spatial_dims == 3 else nn.Conv2d
        self.spatial_dims = spatial_dims
        self.conv1 = conv(in_channels, out_channels, kernel_size=1, bias=False)
        groups = math.gcd(32, out_channels) or 1
        self.norm = nn.GroupNorm(groups, out_channels)
        self.conv2 = conv(out_channels, out_channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = _spatial_inorm(x.float()).to(dtype=self.conv1.weight.dtype)
        return self.conv2(F.relu(self.norm(self.conv1(xn)), inplace=False))

    def forward_detached_params(self, x: torch.Tensor) -> torch.Tensor:
        xf = _spatial_inorm(x.float())
        conv_fn = F.conv3d if self.spatial_dims == 3 else F.conv2d
        h = conv_fn(xf, self.conv1.weight.detach().float())
        h = F.group_norm(
            h,
            self.norm.num_groups,
            weight=self.norm.weight.detach().float(),
            bias=self.norm.bias.detach().float(),
            eps=self.norm.eps,
        )
        h = F.relu(h, inplace=False)
        return conv_fn(h, self.conv2.weight.detach().float(), bias=self.conv2.bias.detach().float())


class _CompositionalSphericalHead(nn.Module):
    """Frozen orthogonal Simplex-ETF anchors + asymmetric (0, k) outer decoupling + bounded pair residuals."""

    def __init__(
        self,
        num_classes: int,
        proj_channels: int = 256,
        residual_scale: float = 0.25,
        seed: int = HEAD_SEED,
        branch_index: int = 0,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.proj_channels = int(proj_channels)
        self.residual_scale = float(residual_scale)
        self.max_residual_norm = 0.25
        pairs = build_pairs(self.num_classes)
        self.num_pairs = len(pairs)
        self.register_buffer("pair_a", torch.tensor([a for a, _ in pairs], dtype=torch.long), persistent=False)
        self.register_buffer("pair_b", torch.tensor([b for _, b in pairs], dtype=torch.long), persistent=False)
        alpha_a = torch.tensor([0.25 if a == 0 else 1.0 for a, _ in pairs], dtype=torch.float32).unsqueeze(-1)
        self.register_buffer("alpha_a", alpha_a, persistent=False)

        u0 = build_simplex_etf_anchors(self.num_classes, self.proj_channels, seed=seed, branch_index=branch_index)
        self.register_buffer("class_anchors", u0, persistent=True)
        self.pair_residuals = nn.Parameter(torch.zeros((self.num_pairs, self.proj_channels), dtype=torch.float32))

    def unit_anchors(self) -> torch.Tensor:
        return F.normalize(self.class_anchors.float(), p=2, dim=-1)

    def unit_anchors_detached(self) -> torch.Tensor:
        return F.normalize(self.class_anchors.detach().float(), p=2, dim=-1)

    def forward(self) -> torch.Tensor:
        u = self.unit_anchors()
        r_raw = self.residual_scale * self.pair_residuals.float()
        r_norm = torch.linalg.vector_norm(r_raw, dim=-1, keepdim=True)
        r_bounded = r_raw / (r_norm / self.max_residual_norm).clamp_min(1.0)
        w = self.alpha_a * u[self.pair_a] + u[self.pair_b] + r_bounded
        return F.normalize(w, p=2, dim=-1)

    def forward_detached(self) -> torch.Tensor:
        u = self.unit_anchors_detached()
        r_raw = self.residual_scale * self.pair_residuals.detach().float()
        r_norm = torch.linalg.vector_norm(r_raw, dim=-1, keepdim=True)
        r_bounded = r_raw / (r_norm / self.max_residual_norm).clamp_min(1.0)
        w = self.alpha_a * u[self.pair_a] + u[self.pair_b] + r_bounded
        return F.normalize(w, p=2, dim=-1)


class UniversalVCDPPlugin(nn.Module):
    """CREST-v4.5 unified plug-and-play CSE + SBD + TGS module."""

    VERSION = VERSION

    def __init__(
        self,
        num_classes: int,
        in_channels: int,
        spatial_dims: int = 3,
        *,
        proj_channels: int = 256,
        temperature: float = TEMPERATURE,
        dose: float = DOSE,
        block: Optional[int] = None,
        patients: Optional[Sequence[str]] = None,
        warmup: int = 50,
        apf_beta: float = 0.96,
        apf_clip_low: float = 0.60,
        apf_clip_high: float = 1.80,
        kappa_u: float = 1.0,
        lambda_u: float = 0.35,
        r0_u: float = 0.20,
        gamma_L: float = 0.70,
        h_l_peak_floor: float = 0.50,
        pcgrad_L_cos_thresh: float = -0.30,
        pure_bg_weight: float = 0.05,
        pure_fg_weight: float = 0.015,
        residual_l2_reg: float = 4e-2,
        tau_0: Optional[float] = None,
        gma_l_beta: float = 0.95,
        rho_l_beta: float = 0.95,
        eta_rho: float = 1.0,
        residual_scale: float = 0.25,
        isolated_seed: bool = True,
        branch_index: int = 0,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.num_pairs = self.num_classes * (self.num_classes - 1) // 2
        self.in_channels = int(in_channels)
        self.spatial_dims = int(spatial_dims)
        self.proj_channels = int(proj_channels)
        self.temperature = float(temperature)
        self.dose = float(dose)
        self.default_block = block
        self.apf_clip_low = float(apf_clip_low)
        self.apf_clip_high = float(apf_clip_high)
        self.kappa_u = float(kappa_u)
        self.lambda_u = float(lambda_u)
        self.r0_u = float(r0_u)
        self.gamma_L = float(gamma_L)
        self.h_l_peak_floor = float(h_l_peak_floor)
        self.pcgrad_L_cos_thresh = float(pcgrad_L_cos_thresh)
        self.tau_0 = float(min(0.20, 2.0 / self.num_classes)) if tau_0 is None else float(tau_0)
        self.gma_l_beta = float(gma_l_beta)
        self.rho_l_beta = float(rho_l_beta)
        self.eta_rho = float(eta_rho)
        self.residual_scale = float(residual_scale)
        self.branch_index = int(branch_index)

        proj_seed = PROJECTOR_SEED + 10007 * self.branch_index
        if isolated_seed:
            outer = _rng_snapshot()
            try:
                torch.manual_seed(proj_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(proj_seed)
                self.projector = _Projector(self.in_channels, self.spatial_dims, self.proj_channels)
                self.head = _CompositionalSphericalHead(
                    self.num_classes,
                    self.proj_channels,
                    residual_scale=self.residual_scale,
                    seed=HEAD_SEED,
                    branch_index=self.branch_index,
                )
            finally:
                _rng_restore(outer)
        else:
            self.projector = _Projector(self.in_channels, self.spatial_dims, self.proj_channels)
            self.head = _CompositionalSphericalHead(
                self.num_classes,
                self.proj_channels,
                residual_scale=self.residual_scale,
                seed=HEAD_SEED,
                branch_index=self.branch_index,
            )

        self.difficulty = AdaptiveEMAWeighting(
            self.num_classes,
            patients=patients,
            window=50,
            warmup=warmup,
            beta=apf_beta,
            clip_low=self.apf_clip_low,
            clip_high=self.apf_clip_high,
        )
        self.register_buffer(
            "g_host_cls_ema",
            torch.zeros((self.num_classes, self.in_channels), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "g_host_cls_seen",
            torch.zeros((self.num_classes,), dtype=torch.bool),
            persistent=True,
        )
        self.pure_cell_weight = 0.05
        self.pure_bg_weight = float(pure_bg_weight)
        self.pure_fg_weight = float(pure_fg_weight)
        self.residual_l2_reg = float(residual_l2_reg)
        self.H_L_ema: Optional[float] = None
        self.H_L_peak: Optional[float] = None
        self.G_L_ema: Optional[float] = None
        self.rho_L_ema: Optional[float] = None
        self._last_g_L_chan: Optional[torch.Tensor] = None
        self.l_calls = 0
        self.u_calls = 0
        self._hooks: list[Any] = []
        self._captured: dict[str, torch.Tensor] = {}

    def prototype_matrix(self) -> torch.Tensor:
        return self.head()

    def prototype_matrix_detached(self) -> torch.Tensor:
        return self.head.forward_detached()

    def attach(self, layer: nn.Module, name: str = "main"):
        """Attach a training-only forward hook to a host intermediate layer (eval mode is a no-op)."""
        def _hook(module, _inputs, output):
            if module.training and torch.is_grad_enabled():
                self._captured[name] = output

        handle = layer.register_forward_hook(_hook)
        self._hooks.append(handle)
        return handle

    def pop_captured(self, name: str = "main") -> torch.Tensor:
        if name not in self._captured:
            raise RuntimeError(f"No captured feature for hook {name!r}; ensure host forwarded in train() mode.")
        return self._captured.pop(name)

    def clear_captured(self) -> None:
        self._captured.clear()

    def detach(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._captured.clear()

    def state_dict_v2(self) -> dict[str, Any]:
        return copy.deepcopy(dict(
            version=VERSION,
            config=dict(
                num_classes=self.num_classes,
                in_channels=self.in_channels,
                spatial_dims=self.spatial_dims,
                proj_channels=self.proj_channels,
                temperature=self.temperature,
                dose=self.dose,
                default_block=self.default_block,
                apf_clip_low=self.apf_clip_low,
                apf_clip_high=self.apf_clip_high,
                kappa_u=self.kappa_u,
                lambda_u=self.lambda_u,
                r0_u=self.r0_u,
                gamma_L=self.gamma_L,
                h_l_peak_floor=self.h_l_peak_floor,
                pcgrad_L_cos_thresh=self.pcgrad_L_cos_thresh,
                tau_0=self.tau_0,
                gma_l_beta=self.gma_l_beta,
                rho_l_beta=self.rho_l_beta,
                eta_rho=self.eta_rho,
                residual_scale=self.residual_scale,
                branch_index=self.branch_index,
                pure_bg_weight=self.pure_bg_weight,
                pure_fg_weight=self.pure_fg_weight,
                residual_l2_reg=self.residual_l2_reg,
                plugin_revision=PLUGIN_REVISION,
            ),
            module=super().state_dict(),
            difficulty=self.difficulty.state_dict(),
            H_L_ema=self.H_L_ema,
            H_L_peak=self.H_L_peak,
            G_L_ema=self.G_L_ema,
            rho_L_ema=self.rho_L_ema,
            l_calls=self.l_calls,
            u_calls=self.u_calls,
        ))

    def load_state_dict_v2(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or state.get("version") != VERSION:
            raise ValueError("Incompatible plugin v3 state dict version")
        missing, unexpected = super().load_state_dict(state["module"], strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys in plugin state_dict: {unexpected}")
        allowed_missing = {"head.class_anchors", "g_host_cls_ema", "g_host_cls_seen"}
        if set(missing) - allowed_missing:
            raise RuntimeError(f"Missing required keys in plugin state_dict: {sorted(set(missing) - allowed_missing)}")
        self.difficulty.load_state_dict(state["difficulty"])
        self.H_L_ema = state.get("H_L_ema")
        self.H_L_peak = state.get("H_L_peak")
        self.G_L_ema = state["G_L_ema"]
        self.rho_L_ema = state.get("rho_L_ema")
        self.l_calls = int(state["l_calls"])
        self.u_calls = int(state["u_calls"])

    def _zero_touching(self, features: torch.Tensor, include_params: bool = True) -> torch.Tensor:
        z = (features.float() - features.detach().float()).sum() * 0.0
        if include_params:
            for p in [*self.head.parameters(), *self.projector.parameters()]:
                z = z + (p.float() - p.detach().float()).sum() * 0.0
        return z

    @torch.no_grad()
    def _update_g_host_cls_ema(
        self,
        g_src: torch.Tensor,
        labels_l: torch.Tensor,
        valid_mask: torch.Tensor,
        resolved_block: int,
        batch_l: int,
    ) -> None:
        avg_pool = F.avg_pool3d if self.spatial_dims == 3 else F.avg_pool2d
        gd = g_src.detach().double()
        safe_lbl = torch.where(
            valid_mask, labels_l.long().clamp(0, self.num_classes - 1), torch.zeros_like(labels_l, dtype=torch.long)
        )
        oh = F.one_hot(safe_lbl, num_classes=self.num_classes).movedim(-1, 1).float() * valid_mask.unsqueeze(1).float()
        cls_mass_cell = avg_pool(oh, resolved_block, stride=resolved_block, divisor_override=1).double()
        cls_flat = cls_mass_cell.reshape(batch_l, self.num_classes, -1)
        g_flat = gd.reshape(batch_l, self.in_channels, -1)
        g_cls_sum = torch.einsum("bkn,bcn->kc", cls_flat, g_flat)
        cls_tot = cls_flat.sum(dim=(0, 2))
        cls_norms = torch.linalg.vector_norm(g_cls_sum, dim=-1)
        for k in range(self.num_classes):
            if float(cls_tot[k]) > 0.0 and float(cls_norms[k]) > 1e-20:
                gk = (g_cls_sum[k] / cls_tot[k]).to(device=self.g_host_cls_ema.device, dtype=torch.float32)
                if not bool(self.g_host_cls_seen[k]):
                    self.g_host_cls_ema[k].copy_(gk)
                    self.g_host_cls_seen[k] = True
                else:
                    self.g_host_cls_ema[k].mul_(0.90).add_(gk, alpha=0.10)

    def labeled_loss(
        self,
        features_l: torch.Tensor,
        labels_l: torch.Tensor,
        valid_l: Optional[torch.Tensor] = None,
        student_prob_l: Optional[torch.Tensor] = None,
        patient_ids: Optional[Sequence[str]] = None,
        *,
        block: Optional[int] = None,
        g_host_l: Optional[torch.Tensor] = None,
        update_ema: bool = True,
    ):
        """CREST-v4.5 CSE (Unified K+P anchoring + Host-PCGrad-L + Host-Relative Trust-Region)."""
        if features_l.ndim != self.spatial_dims + 2 or features_l.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected features_l [B,{self.in_channels},*{self.spatial_dims}D], got {tuple(features_l.shape)}"
            )
        if labels_l.shape[0] != features_l.shape[0] or labels_l.ndim != self.spatial_dims + 1:
            raise ValueError(f"Expected labels_l [B,*{self.spatial_dims}D], got {tuple(labels_l.shape)}")

        resolved_block = resolve_block(labels_l.shape[1:], features_l.shape[2:], block or self.default_block)
        valid_mask = derive_valid(labels_l, valid_l, self.num_classes)
        outer_grad = torch.is_grad_enabled()

        if student_prob_l is not None and update_ema:
            obs = dice_observations_nd(student_prob_l, labels_l, valid_mask, patient_ids)
            w_list = self.difficulty.update(obs)
        else:
            w_list = list(self.difficulty.last_weights)
        if update_ema:
            self.l_calls += 1

        B_L = features_l.shape[0]
        params = [*self.head.parameters(), *self.projector.parameters()]
        with torch.autocast(device_type=features_l.device.type, enabled=False):
            with torch.no_grad():
                _mass, _inc, b, q = batched_interface_mass2(labels_l, valid_mask, self.num_classes, block=resolved_block)
                n_cells = b.numel()
                b_flat = b.reshape(n_cells)
                active = b_flat > 0.0
                w_vec = torch.tensor(w_list, dtype=torch.float64, device=features_l.device)
                is_neutral = bool((w_vec == 1.0).all())
                a_neutral = (q * b.unsqueeze(0)).movedim(0, -1).reshape(n_cells, self.num_pairs)[active]
                if not is_neutral:
                    a_hcrm_t = across_coefficients(q, b, w_vec, self.num_classes)
                    a_hcrm = a_hcrm_t.movedim(0, -1).reshape(n_cells, self.num_pairs)[active]
                else:
                    a_hcrm = a_neutral
                active_count = int(active.sum())
                sum_b = float(b_flat.sum())
                if update_ema and n_cells > 0:
                    rho_obs = min(0.35, max(0.02, float(active_count) / float(n_cells)))
                    self.rho_L_ema = rho_obs if self.rho_L_ema is None else (
                        self.rho_l_beta * self.rho_L_ema + (1.0 - self.rho_l_beta) * rho_obs
                    )

                avg_pool = F.avg_pool3d if self.spatial_dims == 3 else F.avg_pool2d
                cell_vol = float(resolved_block ** self.spatial_dims)
                v_cnt_l = avg_pool(
                    valid_mask.float().unsqueeze(1), resolved_block, stride=resolved_block, divisor_override=1
                )[:, 0]
                pure_cell = (b == 0.0) & (v_cnt_l >= cell_vol - 0.5)
                lbl_rep = labels_l[
                    (slice(None),) + tuple(slice(0, None, resolved_block) for _ in range(self.spatial_dims))
                ].long().clamp(0, self.num_classes - 1)
                pure_flat = pure_cell.reshape(n_cells)
                pure_targets = lbl_rep.reshape(n_cells)[pure_flat]
                pure_count = int(pure_flat.sum())

            has_g_host = (
                g_host_l is not None
                and g_host_l.shape == features_l.shape
                and bool(torch.isfinite(g_host_l).all())
            )
            if outer_grad and update_ema and has_g_host:
                host_norm_L = float(torch.linalg.vector_norm(g_host_l.double()))
                if host_norm_L > 1e-12 and math.isfinite(host_norm_L):
                    host_per_sample = host_norm_L / math.sqrt(float(B_L))
                    self.H_L_ema = host_per_sample if self.H_L_ema is None else (
                        self.gma_l_beta * self.H_L_ema + (1.0 - self.gma_l_beta) * host_per_sample
                    )
                    self.H_L_peak = self.H_L_ema if self.H_L_peak is None else max(self.H_L_peak, self.H_L_ema)

            h_l_ref = None
            if self.H_L_ema is not None:
                h_l_ref = (
                    max(self.H_L_ema, self.h_l_peak_floor * self.H_L_peak)
                    if self.H_L_peak is not None
                    else self.H_L_ema
                )

            has_bnd = active_count > 0 and sum_b > 0.0
            if (not has_bnd) and pure_count == 0:
                if outer_grad and update_ema and has_g_host:
                    self._update_g_host_cls_ema(g_host_l, labels_l, valid_mask, resolved_block, B_L)
                self._last_g_L_chan = None
                zero = self._zero_touching(features_l, include_params=True)
                meta = dict(
                    active_cells=0, pure_cells=0, sum_b=0.0, neutral=is_neutral, ratio_L=1.0,
                    norm_ref=0.0, norm_cand=0.0, achieved_norm=0.0, gma_rel_error=0.0,
                    H_L_ema=self.H_L_ema, H_L_peak=self.H_L_peak, H_L_ref=h_l_ref,
                    scale_L=1.0, norm_L_post_pc=0.0, norm_L_eff=0.0,
                    pcgrad_L_applied=False, pcgrad_L_cells=0, cos_L_before=None, cos_L_after=None,
                    G_L_ema=self.G_L_ema, rho_L_ema=self.rho_L_ema, weights=list(w_list), l_calls=self.l_calls,
                    loss_L=0.0,
                )
                return zero, meta

            den_L = b_flat[active].sum() if has_bnd else None

            def _eval_loss(feat_in: torch.Tensor):
                W_pair = self.head()
                raw = self.projector(feat_in)
                z_all = F.normalize(raw.float(), p=2, dim=1).movedim(1, -1).reshape(n_cells, self.proj_channels)
                zero_val = raw.sum().double() * 0.0
                if has_bnd:
                    z_bnd = F.normalize(z_all[active].float(), p=2, dim=-1)
                    logits = (self.temperature * (z_bnd @ W_pair.t())).double()
                    logp = F.log_softmax(logits, dim=-1)
                    loss_bnd_neu = (
                        self.dose
                        * (-torch.where(a_neutral > 0, a_neutral * logp, torch.zeros_like(logp)).sum(dim=-1)).sum()
                        / den_L
                    )
                    if is_neutral:
                        loss_bnd_hc = loss_bnd_neu
                    else:
                        loss_bnd_hc = (
                            self.dose
                            * (-torch.where(a_hcrm > 0, a_hcrm * logp, torch.zeros_like(logp)).sum(dim=-1)).sum()
                            / den_L
                        )
                else:
                    loss_bnd_neu = zero_val
                    loss_bnd_hc = zero_val
                if pure_count > 0:
                    U_anchor = self.head.unit_anchors()
                    z_pure = F.normalize(z_all[pure_flat].float(), p=2, dim=-1)
                    logits_pure = (self.temperature * (z_pure @ U_anchor.t())).double()
                    ce_pure = F.cross_entropy(logits_pure, pure_targets, reduction="none")
                    cls_losses = [
                        (self.pure_bg_weight if c == 0 else self.pure_fg_weight) * ce_pure[pure_targets == c].mean()
                        for c in range(self.num_classes)
                        if bool((pure_targets == c).any())
                    ]
                    loss_pure = self.dose * torch.stack(cls_losses).mean()
                else:
                    loss_pure = zero_val
                return loss_bnd_neu, loss_bnd_hc, loss_pure

            if not outer_grad:
                with torch.no_grad():
                    _ln, loss_bnd_hc, loss_pure = _eval_loss(features_l.detach().float())
                    loss_hcrm = loss_bnd_hc + loss_pure
                self._last_g_L_chan = None
                meta = dict(
                    active_cells=active_count, pure_cells=pure_count, sum_b=sum_b, neutral=is_neutral, ratio_L=1.0,
                    norm_ref=0.0, norm_cand=0.0, achieved_norm=0.0, gma_rel_error=0.0,
                    H_L_ema=self.H_L_ema, H_L_peak=self.H_L_peak, H_L_ref=h_l_ref,
                    scale_L=1.0, norm_L_post_pc=0.0, norm_L_eff=0.0,
                    pcgrad_L_applied=False, pcgrad_L_cells=0, cos_L_before=None, cos_L_after=None,
                    G_L_ema=self.G_L_ema, rho_L_ema=self.rho_L_ema, weights=list(w_list), l_calls=self.l_calls,
                    loss_L=float(loss_hcrm),
                )
                return loss_hcrm.detach().float(), meta

            f_L = features_l.detach().float().requires_grad_(True)
            with torch.enable_grad():
                loss_bnd_neu, loss_bnd_hc, loss_pure = _eval_loss(f_L)
                r_scaled = self.head.residual_scale * self.head.pair_residuals.float()
                loss_res_reg = self.residual_l2_reg * r_scaled.pow(2).sum(dim=-1).mean().double()
                bnd_norm_ref = 0.0
                if not has_bnd:
                    ratio_L = 1.0
                    selected = loss_pure
                    grads = torch.autograd.grad(
                        selected + loss_res_reg, [f_L, *params], retain_graph=False, allow_unused=True
                    )
                    grad_f_L = torch.zeros_like(f_L) if grads[0] is None else grads[0].detach()
                    norm_ref = float(torch.linalg.vector_norm(grad_f_L.double()))
                    norm_cand = norm_ref
                    achieved_norm = norm_ref
                    rel_err = 0.0
                    grad_params = [g.detach() if g is not None else None for g in grads[1:]]
                elif is_neutral:
                    ratio_L = 1.0
                    g_bnd_ref = torch.autograd.grad(loss_bnd_neu, f_L, retain_graph=True)[0].detach()
                    bnd_norm_ref = float(torch.linalg.vector_norm(g_bnd_ref.double()))
                    selected = loss_bnd_neu + loss_pure
                    grads = torch.autograd.grad(
                        selected + loss_res_reg, [f_L, *params], retain_graph=False, allow_unused=True
                    )
                    grad_f_L = torch.zeros_like(f_L) if grads[0] is None else grads[0].detach()
                    norm_ref = bnd_norm_ref
                    norm_cand = bnd_norm_ref
                    achieved_norm = bnd_norm_ref
                    rel_err = 0.0
                    grad_params = [g.detach() if g is not None else None for g in grads[1:]]
                else:
                    g_bnd_ref = torch.autograd.grad(loss_bnd_neu, f_L, retain_graph=True)[0].detach()
                    g_bnd_cand = torch.autograd.grad(loss_bnd_hc, f_L, retain_graph=True)[0].detach()
                    bnd_norm_ref = float(torch.linalg.vector_norm(g_bnd_ref.double()))
                    bnd_norm_cand = float(torch.linalg.vector_norm(g_bnd_cand.double()))
                    if not (math.isfinite(bnd_norm_ref) and math.isfinite(bnd_norm_cand)):
                        raise FloatingPointError("Nonfinite GMA-L feature gradient norm")
                    if bnd_norm_cand == 0.0 and bnd_norm_ref > 0.0:
                        ratio_L = 1.0
                        selected_bnd = loss_bnd_neu
                        achieved_norm = bnd_norm_ref
                    elif bnd_norm_ref == 0.0:
                        ratio_L = 0.0
                        selected_bnd = loss_bnd_hc * 0.0
                        achieved_norm = 0.0
                    else:
                        ratio_L = bnd_norm_ref / bnd_norm_cand
                        selected_bnd = loss_bnd_hc * ratio_L
                        achieved_norm = float(torch.linalg.vector_norm((g_bnd_cand * ratio_L).double()))
                    rel_err = abs(achieved_norm - bnd_norm_ref) / bnd_norm_ref if bnd_norm_ref > 0.0 else achieved_norm
                    norm_ref = bnd_norm_ref
                    norm_cand = bnd_norm_cand
                    selected = selected_bnd + loss_pure
                    grads = torch.autograd.grad(
                        selected + loss_res_reg, [f_L, *params], retain_graph=False, allow_unused=True
                    )
                    grad_f_L = torch.zeros_like(f_L) if grads[0] is None else grads[0].detach()
                    grad_params = [g.detach() if g is not None else None for g in grads[1:]]

            pcgrad_L_applied = False
            pcgrad_L_cells = 0
            cos_L_before = None
            cos_L_after = None
            if has_g_host:
                with torch.no_grad():
                    gl_d = grad_f_L.double()
                    gh_d = g_host_l.detach().double()
                    nl_glob = float(torch.linalg.vector_norm(gl_d))
                    nh_glob = float(torch.linalg.vector_norm(gh_d))
                    if nl_glob > 1e-12 and nh_glob > 1e-12:
                        dot_glob = float((gl_d * gh_d).sum())
                        cos_L_before = dot_glob / max(1e-30, nl_glob * nh_glob)
                        if cos_L_before < self.pcgrad_L_cos_thresh:
                            pcgrad_L_applied = True
                            proj_coeff = (dot_glob / max(1e-30, nh_glob * nh_glob)) - (
                                1e-5 * nl_glob / max(1e-30, nh_glob)
                            )
                            gl_d = gl_d - proj_coeff * gh_d
                            grad_f_L = gl_d.float()
                            nl2_glob = float(torch.linalg.vector_norm(gl_d))
                            cos_L_after = (
                                float((gl_d * gh_d).sum()) / max(1e-30, nl2_glob * nh_glob)
                                if nl2_glob > 1e-12
                                else 0.0
                            )
                        else:
                            cos_L_after = cos_L_before

            norm_L_post_pc = float(torch.linalg.vector_norm(grad_f_L.double()))
            if not math.isfinite(norm_L_post_pc):
                raise FloatingPointError("Nonfinite CREST-v4.5 L feature gradient norm")
            if self.l_calls > self.difficulty.warmup and h_l_ref is not None and norm_L_post_pc > 0.0:
                max_norm_L = self.gamma_L * h_l_ref * math.sqrt(float(B_L))
                scale_L = min(1.0, max_norm_L / norm_L_post_pc)
            else:
                scale_L = 1.0
            grad_f_L = (grad_f_L * scale_L).float()
            if scale_L < 1.0:
                grad_params = [None if gp is None else (gp * scale_L).float() for gp in grad_params]
            norm_L_eff = norm_L_post_pc * scale_L

            if update_ema and has_bnd and bnd_norm_ref > 0.0 and math.isfinite(bnd_norm_ref):
                per_sample = bnd_norm_ref / math.sqrt(float(B_L))
                self.G_L_ema = per_sample if self.G_L_ema is None else (
                    self.gma_l_beta * self.G_L_ema + (1.0 - self.gma_l_beta) * per_sample
                )
            reduce_dims = (0, *range(2, grad_f_L.ndim))
            self._last_g_L_chan = grad_f_L.detach().double().sum(dim=reduce_dims)
            if update_ema:
                g_src = g_host_l.detach().double() if has_g_host else grad_f_L.detach().double()
                self._update_g_host_cls_ema(g_src, labels_l, valid_mask, resolved_block, B_L)

            surrogate = (selected.detach() * scale_L).float()
            surrogate = surrogate + ((features_l.float() - features_l.detach().float()) * grad_f_L.float()).sum()
            for p, gp in zip(params, grad_params):
                if gp is not None:
                    surrogate = surrogate + ((p.float() - p.detach().float()) * gp.float()).sum()
                else:
                    surrogate = surrogate + (p.float() - p.detach().float()).sum() * 0.0

        meta = dict(
            active_cells=active_count,
            pure_cells=pure_count,
            sum_b=sum_b,
            neutral=is_neutral,
            ratio_L=float(ratio_L),
            norm_ref=norm_ref,
            norm_cand=norm_cand,
            achieved_norm=achieved_norm,
            gma_rel_error=rel_err,
            H_L_ema=self.H_L_ema,
            H_L_peak=self.H_L_peak,
            H_L_ref=h_l_ref,
            scale_L=float(scale_L),
            norm_L_post_pc=norm_L_post_pc,
            norm_L_eff=norm_L_eff,
            pcgrad_L_applied=pcgrad_L_applied,
            pcgrad_L_cells=pcgrad_L_cells,
            cos_L_before=cos_L_before,
            cos_L_after=cos_L_after,
            G_L_ema=self.G_L_ema,
            rho_L_ema=self.rho_L_ema,
            weights=list(w_list),
            l_calls=self.l_calls,
            loss_L=float(selected.detach()) * float(scale_L),
        )
        return surrogate, meta

    def unlabeled_loss(
        self,
        features_u: torch.Tensor,
        student_prob_u: torch.Tensor,
        teacher_prob_u: torch.Tensor,
        valid_u: Optional[torch.Tensor] = None,
        *,
        block: Optional[int] = None,
    ):
        """CREST-v4.5 SBD (Top-M_U anatomical sparsity + teacher advantage) + TGS + Stop-Proxy-U."""
        if features_u.ndim != self.spatial_dims + 2 or features_u.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected features_u [B,{self.in_channels},*{self.spatial_dims}D], got {tuple(features_u.shape)}"
            )
        if teacher_prob_u.shape[0] != features_u.shape[0] or student_prob_u.shape != teacher_prob_u.shape:
            raise ValueError("student_prob_u and teacher_prob_u must match [B,K,*spatial]")

        resolved_block = resolve_block(teacher_prob_u.shape[2:], features_u.shape[2:], block or self.default_block)
        valid_mask = (
            torch.ones_like(teacher_prob_u[:, 0], dtype=torch.bool) if valid_u is None else valid_u.to(torch.bool)
        )
        outer_grad = torch.is_grad_enabled()
        self.u_calls += 1
        B_U = features_u.shape[0]
        avg_pool = F.avg_pool3d if self.spatial_dims == 3 else F.avg_pool2d
        log_p_const = math.log(float(self.num_pairs))

        with torch.autocast(device_type=features_u.device.type, enabled=False):
            with torch.no_grad():
                def _fg_saliency(
                    prob_vol: torch.Tensor, vf_mask: torch.Tensor, v_cnt_cell: torch.Tensor
                ) -> torch.Tensor:
                    pd_v = prob_vol.double().clamp(0.0, 1.0)
                    ct_all = (
                        avg_pool(
                            (pd_v.max(dim=0).values * vf_mask).unsqueeze(0).unsqueeze(0),
                            resolved_block,
                            stride=resolved_block,
                            divisor_override=1,
                        )[0, 0]
                        / v_cnt_cell
                    )
                    p_fg = pd_v[1:].max(dim=0).values
                    fg_sup = (pd_v.argmax(dim=0) > 0).double() * vf_mask
                    fg_cnt = avg_pool(
                        fg_sup.unsqueeze(0).unsqueeze(0), resolved_block, stride=resolved_block, divisor_override=1
                    )[0, 0]
                    fg_frac = fg_cnt / v_cnt_cell
                    c_cond = (
                        avg_pool(
                            (p_fg * fg_sup).unsqueeze(0).unsqueeze(0),
                            resolved_block,
                            stride=resolved_block,
                            divisor_override=1,
                        )[0, 0]
                        / fg_cnt.clamp_min(1.0)
                    )
                    g_pres = ((fg_frac - 0.02) / 0.10).clamp(0.0, 1.0)
                    return torch.minimum(ct_all, c_cond * g_pres)

                m_ts, m_ss, incs, e_muts, obs_list, cts, css = [], [], [], [], [], [], []
                for tp, sp, v in zip(teacher_prob_u.detach(), student_prob_u.detach(), valid_mask):
                    mt, inc = transition_flux_nd(tp, v, self.num_classes, block=resolved_block, tau_0=self.tau_0)
                    ms, _ = transition_flux_nd(sp, v, self.num_classes, block=resolved_block, tau_0=self.tau_0)
                    em, _eu, obs = cell_contact_bounds_nd(tp, v, block=resolved_block, alternative=sp)
                    vf = v.double()
                    v_cnt = avg_pool(
                        vf.unsqueeze(0).unsqueeze(0), resolved_block, stride=resolved_block, divisor_override=1
                    )[0, 0].clamp_min(1.0)
                    ct = _fg_saliency(tp, vf, v_cnt)
                    cs = _fg_saliency(sp, vf, v_cnt)
                    m_ts.append(mt)
                    m_ss.append(ms)
                    incs.append(inc)
                    e_muts.append(em)
                    obs_list.append(obs)
                    cts.append(ct)
                    css.append(cs)

                m_t = torch.stack(m_ts, dim=1)
                m_s = torch.stack(m_ss, dim=1)
                inc_u = torch.stack(incs, dim=0)
                e_mut = torch.stack(e_muts, dim=0)
                observed = torch.stack(obs_list, dim=0)
                c_t = torch.stack(cts, dim=0)
                c_s = torch.stack(css, dim=0)

                m_cons = torch.minimum(m_t, m_s)
                m_cons = torch.where(m_cons > 1e-12, m_cons, torch.zeros_like(m_cons))
                sum_mt = m_t.sum(dim=0)
                sum_ms = m_s.sum(dim=0)
                sum_cons = m_cons.sum(dim=0)
                b_tilde = sum_cons / inc_u.clamp_min(1.0)
                b_t = sum_mt / inc_u.clamp_min(1.0)
                b_s = sum_ms / inc_u.clamp_min(1.0)

                q_t = m_t / sum_mt.clamp_min(1e-30)
                q_s = m_s / sum_ms.clamp_min(1e-30)
                alpha = torch.sqrt(q_t * q_s).sum(dim=0).clamp(0.0, 1.0)
                both_nonempty = (sum_mt > 1e-12) & (sum_ms > 1e-12)
                alpha = torch.where(both_nonempty, alpha, torch.zeros_like(alpha))

                h_t = -(
                    torch.where(q_t > 1e-30, q_t * q_t.clamp_min(1e-30).log(), torch.zeros_like(q_t)).sum(dim=0)
                ) / log_p_const
                h_s = -(
                    torch.where(q_s > 1e-30, q_s * q_s.clamp_min(1e-30).log(), torch.zeros_like(q_s)).sum(dim=0)
                ) / log_p_const
                c_abs = ((c_t - 0.35) / 0.65).clamp(0.0, 1.0)
                adv = (1.0 + 2.0 * (c_t - c_s) + 0.5 * (h_s - h_t)).clamp(0.0, 1.0)
                psi = c_abs * adv

                e_eff = ((e_mut - 0.30) / 0.70).clamp(0.0, 1.0)
                r_raw = e_eff * alpha * psi

                n_cells = b_tilde.numel()
                rho_ref = 0.15 if self.rho_L_ema is None else self.rho_L_ema
                m_cap = max(1, int(round(self.eta_rho * rho_ref * n_cells)))

                valid_cand = observed & (b_tilde > 1e-8)
                score = torch.where(c_abs > 0.0, c_abs * b_t, torch.zeros_like(b_t))
                flat_score = score.reshape(-1)
                pos_cnt = int((flat_score > 0.0).sum())
                if pos_cnt > m_cap:
                    _, top_idx = torch.topk(flat_score, m_cap, largest=True, sorted=False)
                    keep = torch.zeros_like(flat_score, dtype=torch.bool)
                    keep[top_idx] = True
                    r_cell = torch.where(keep.reshape_as(r_raw) & valid_cand, r_raw, torch.zeros_like(r_raw))
                else:
                    r_cell = torch.where(valid_cand, r_raw, torch.zeros_like(r_raw))

                weighted_b = r_cell * b_tilde
                sum_b_tilde = float(b_tilde.sum())
                den_U = torch.maximum(b_t, b_s).sum() + self.kappa_u
                r_bar_U = float(weighted_b.sum() / den_U)

                q_cons = m_cons / sum_cons.unsqueeze(0).clamp_min(1e-30)
                a_U = q_cons * weighted_b.unsqueeze(0)

                a_U_flat = a_U.movedim(0, -1).reshape(n_cells, self.num_pairs)
                w_cell_flat = a_U_flat.sum(dim=-1)
                active = w_cell_flat > 0.0
                active_count = int(active.sum())
                mean_r = float(r_cell[active.reshape_as(r_cell)].mean()) if active_count > 0 else 0.0
                mean_emut = float(e_mut[active.reshape_as(e_mut)].mean()) if active_count > 0 else 0.0
                mean_alpha = float(alpha[active.reshape_as(alpha)].mean()) if active_count > 0 else 0.0
                mean_psi = float(psi[active.reshape_as(psi)].mean()) if active_count > 0 else 0.0

            if active_count == 0 or r_bar_U <= 0.0:
                zero = self._zero_touching(features_u, include_params=False)
                meta = dict(
                    active_cells=0, m_cap=m_cap, rho_L_ema=self.rho_L_ema,
                    sum_b_tilde=sum_b_tilde, den_U=float(den_U), r_bar_U=r_bar_U,
                    mean_r_cell=mean_r, mean_e_mut=mean_emut, mean_alpha=mean_alpha, mean_psi=mean_psi,
                    pcgrad_applied=False, pcgrad_cells=0, cos_chan_before=None, cos_chan_after=None,
                    budget_u=0.0, scale_U=0.0, norm_U_raw=0.0, norm_U_capped=0.0, u_calls=self.u_calls, loss_U=0.0,
                )
                return zero, meta

            w_act = w_cell_flat[active]
            q_U_hcrm = a_U_flat[active] / w_act.unsqueeze(-1).clamp_min(1e-30)
            W_det = self.prototype_matrix_detached()

            def _eval_edc(feat_in: torch.Tensor) -> torch.Tensor:
                raw_U = self.projector.forward_detached_params(feat_in)
                z_U = F.normalize(raw_U, p=2, dim=1).movedim(1, -1).reshape(n_cells, self.proj_channels)[active]
                logits_U = (self.temperature * (F.normalize(z_U.float(), p=2, dim=-1) @ W_det.t())).double()
                logp_U = F.log_softmax(logits_U, dim=-1)
                kl_terms = torch.where(
                    q_U_hcrm > 0,
                    q_U_hcrm * (q_U_hcrm.clamp_min(1e-30).log() - logp_U),
                    torch.zeros_like(logp_U),
                )
                kl_n = kl_terms.sum(dim=-1).clamp_min(0.0)
                return self.dose * (w_act * kl_n).sum() / den_U

            r_clamped = min(1.0, max(0.0, r_bar_U))
            budget_u = self.lambda_u * (r_clamped / (r_clamped + self.r0_u)) if r_clamped > 0.0 else 0.0

            if not outer_grad:
                with torch.no_grad():
                    loss_edc = _eval_edc(features_u.detach().float())
                meta = dict(
                    active_cells=active_count, m_cap=m_cap, rho_L_ema=self.rho_L_ema,
                    sum_b_tilde=sum_b_tilde, den_U=float(den_U), r_bar_U=r_bar_U,
                    mean_r_cell=mean_r, mean_e_mut=mean_emut, mean_alpha=mean_alpha, mean_psi=mean_psi,
                    pcgrad_applied=False, pcgrad_cells=0, cos_chan_before=None, cos_chan_after=None,
                    budget_u=float(budget_u), scale_U=1.0, norm_U_raw=0.0, norm_U_capped=0.0,
                    u_calls=self.u_calls, loss_U=float(loss_edc),
                )
                return loss_edc.detach().float(), meta

            f_U = features_u.detach().float().requires_grad_(True)
            with torch.enable_grad():
                loss_edc = _eval_edc(f_U)
                grad_f_U = torch.autograd.grad(loss_edc, f_U, retain_graph=False)[0].detach()

            pcgrad_applied = False
            pcgrad_cells = 0
            cos_before = None
            cos_after = None
            grid_u = tuple(s // resolved_block for s in teacher_prob_u.shape[2:])
            active_spat = active.reshape(B_U, 1, *grid_u)
            if bool(self.g_host_cls_seen[1:].any()):
                with torch.no_grad():
                    p_t_cell = avg_pool(teacher_prob_u.detach().float(), resolved_block, stride=resolved_block).double()
                    p_t_fg = p_t_cell[:, 1:]
                    p_t_fg_sum = p_t_fg.sum(dim=1, keepdim=True)
                    w_t_fg = p_t_fg / p_t_fg_sum.clamp_min(1e-30)
                    ema_fg = self.g_host_cls_ema[1:].detach().to(device=grad_f_U.device, dtype=torch.float64)
                    ema_fg_n = torch.linalg.vector_norm(ema_fg, dim=-1, keepdim=True)
                    valid_k = self.g_host_cls_seen[1:].to(device=grad_f_U.device) & (ema_fg_n.squeeze(-1) > 1e-12)
                    u_host_fg = torch.where(
                        valid_k.unsqueeze(-1), ema_fg / ema_fg_n.clamp_min(1e-30), torch.zeros_like(ema_fg)
                    )
                    g_ref = torch.einsum("bk...,kc->bc...", w_t_fg, u_host_fg)
                    gu_d = grad_f_U.double()
                    dot_cell = (gu_d * g_ref).sum(dim=1, keepdim=True)
                    nu_cell = torch.linalg.vector_norm(gu_d, dim=1, keepdim=True)
                    nr_cell = torch.linalg.vector_norm(g_ref, dim=1, keepdim=True)
                    valid_proj = active_spat & (p_t_fg_sum > 0.02) & (nu_cell > 1e-12) & (nr_cell > 1e-12)
                    if bool(valid_proj.any()):
                        cos_map_before = dot_cell / (nu_cell * nr_cell).clamp_min(1e-30)
                        cos_before = float(cos_map_before[valid_proj].mean())
                        conflict = valid_proj & (dot_cell < 0.0)
                        pcgrad_cells = int(conflict.sum())
                        if pcgrad_cells > 0:
                            pcgrad_applied = True
                            proj_coeff = (dot_cell / (nr_cell * nr_cell).clamp_min(1e-30)) - (
                                1e-5 * nu_cell / nr_cell.clamp_min(1e-30)
                            )
                            gu_d = gu_d - torch.where(conflict, proj_coeff * g_ref, torch.zeros_like(gu_d))
                            grad_f_U = gu_d.float()
                            nu2_cell = torch.linalg.vector_norm(gu_d, dim=1, keepdim=True)
                            valid_proj2 = valid_proj & (nu2_cell > 1e-12)
                            cos_map_after = (gu_d * g_ref).sum(dim=1, keepdim=True) / (
                                nu2_cell * nr_cell
                            ).clamp_min(1e-30)
                            cos_after = float(cos_map_after[valid_proj2].mean()) if bool(valid_proj2.any()) else 0.0
                        else:
                            cos_after = cos_before
            elif self._last_g_L_chan is not None and self._last_g_L_chan.shape == (self.in_channels,):
                with torch.no_grad():
                    reduce_dims = (0, *range(2, grad_f_U.ndim))
                    g_u_c = grad_f_U.double().sum(dim=reduce_dims)
                    g_l_c = self._last_g_L_chan.to(device=grad_f_U.device, dtype=torch.float64)
                    nu = float(torch.linalg.vector_norm(g_u_c))
                    nl = float(torch.linalg.vector_norm(g_l_c))
                    if nu > 1e-12 and nl > 1e-12:
                        dot_lu = float(torch.dot(g_u_c, g_l_c))
                        cos_before = dot_lu / (nu * nl)
                        if dot_lu < 0.0:
                            pcgrad_applied = True
                            voxel_norm = torch.linalg.vector_norm(grad_f_U.double(), dim=1, keepdim=True)
                            voxel_norm = torch.where(active_spat, voxel_norm, torch.zeros_like(voxel_norm))
                            pcgrad_cells = int((active_spat & (voxel_norm > 1e-12)).sum())
                            w_spat = voxel_norm / voxel_norm.sum().clamp_min(1e-30)
                            proj_coeff = (dot_lu / (nl * nl)) - (1e-5 * nu / nl)
                            proj = w_spat * proj_coeff * g_l_c.view(1, -1, *([1] * self.spatial_dims))
                            grad_f_U = (grad_f_U.double() - proj).float()
                            g_u_c2 = grad_f_U.double().sum(dim=reduce_dims)
                            nu2 = float(torch.linalg.vector_norm(g_u_c2))
                            cos_after = float(torch.dot(g_u_c2, g_l_c) / (nu2 * nl)) if nu2 > 1e-12 else 0.0
                        else:
                            cos_after = cos_before

            norm_U = float(torch.linalg.vector_norm(grad_f_U.double()))
            if not math.isfinite(norm_U):
                raise FloatingPointError("Nonfinite EDC-v3 feature gradient norm")

            if self.G_L_ema is not None and norm_U > 0.0:
                max_norm_U = budget_u * (self.G_L_ema * math.sqrt(float(B_U)))
                scale_U = min(1.0, max_norm_U / norm_U)
            else:
                scale_U = 1.0

            scaled_grad = (grad_f_U * scale_U).float()
            surrogate_U = (loss_edc.detach() * scale_U).float() + (
                (features_u.float() - features_u.detach().float()) * scaled_grad
            ).sum()
            norm_U_capped = norm_U * scale_U

        meta = dict(
            active_cells=active_count,
            m_cap=m_cap,
            rho_L_ema=self.rho_L_ema,
            sum_b_tilde=sum_b_tilde,
            den_U=float(den_U),
            r_bar_U=r_bar_U,
            mean_r_cell=mean_r,
            mean_e_mut=mean_emut,
            mean_alpha=mean_alpha,
            mean_psi=mean_psi,
            pcgrad_applied=pcgrad_applied,
            pcgrad_cells=pcgrad_cells,
            cos_chan_before=cos_before,
            cos_chan_after=cos_after,
            budget_u=float(budget_u),
            scale_U=float(scale_U),
            norm_U_raw=norm_U,
            norm_U_capped=norm_U_capped,
            u_calls=self.u_calls,
            loss_U=float(loss_edc.detach()) * float(scale_U),
        )
        return surrogate_U, meta


def create_adret_v3_plugin(
    num_classes: int,
    in_channels: int,
    spatial_dims: int,
    patients: Sequence[str] | None,
    device: torch.device | str,
    branch_index: int = 0,
) -> UniversalVCDPPlugin:
    """Instantiate UniversalVCDPPlugin v3 with canonical CREST-v4.5 hyperparameters."""
    plugin = UniversalVCDPPlugin(
        num_classes=int(num_classes),
        in_channels=int(in_channels),
        spatial_dims=int(spatial_dims),
        patients=list(patients) if patients is not None else None,
        branch_index=int(branch_index),
        **ADRET_V3_KWARGS,
    ).to(device)
    if getattr(plugin, "VERSION", VERSION) != VERSION:
        raise RuntimeError(f"Unexpected plugin version: {getattr(plugin, 'VERSION', None)}")
    return plugin


def attach_plugin_to_optimizer(
    optimizer: torch.optim.Optimizer,
    plugin: UniversalVCDPPlugin,
) -> None:
    """Add plugin parameters as a zero-weight-decay param group mirroring group-0 optimizer hparams."""
    g0 = optimizer.param_groups[0]
    plugin_params = list(plugin.parameters())
    existing_ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
    if plugin_params and all(id(p) in existing_ids for p in plugin_params):
        return
    group: dict[str, Any] = {"params": plugin_params, "lr": g0["lr"], "weight_decay": 0.0}
    for key in ("momentum", "dampening", "nesterov", "betas", "eps"):
        if key in g0:
            group[key] = g0[key]
    optimizer.add_param_group(group)


def extract_native_feature_grads(
    native_loss: torch.Tensor | None,
    features: Sequence[torch.Tensor],
    pre_scale: float | None = None,
) -> list[torch.Tensor | None]:
    """Extract unscaled d(native_loss)/d(feature) in FP32 without freeing the forward graph."""
    feat_list = list(features)
    if native_loss is None or not feat_list or not bool(getattr(native_loss, "requires_grad", False)):
        return [None for _ in feat_list]
    if pre_scale is None:
        any_fp16 = any(f.dtype in (torch.float16, torch.bfloat16) for f in feat_list)
        use_scale = 32.0 if any_fp16 else 1.0
    else:
        use_scale = float(pre_scale)
    dev_type = native_loss.device.type
    with torch.autocast(device_type=dev_type, enabled=False):
        target = native_loss.float() * use_scale if use_scale != 1.0 else native_loss.float()
        grads = torch.autograd.grad(
            target,
            feat_list,
            retain_graph=True,
            allow_unused=True,
        )
    out: list[torch.Tensor | None] = []
    for _f, g in zip(feat_list, grads):
        if g is None:
            out.append(None)
            continue
        gf = g.detach().float() / use_scale if use_scale != 1.0 else g.detach().float()
        if not bool(torch.isfinite(gf).all()):
            out.append(None)
            continue
        out.append(gf)
    return out


def _summarize_meta(meta_l: dict[str, Any], meta_u: dict[str, Any], loss_l_val: float, loss_u_val: float) -> dict[str, Any]:
    return {
        "L": float(meta_l.get("loss_L", loss_l_val)),
        "U": float(meta_u.get("loss_U", loss_u_val)),
        "active_L": int(meta_l["active_cells"]),
        "pure_L": int(meta_l.get("pure_cells", 0)),
        "active_U": int(meta_u["active_cells"]),
        "m_cap": int(meta_u.get("m_cap", 0)),
        "r_bar_U": float(meta_u.get("r_bar_U", 0.0)),
        "mean_psi": float(meta_u.get("mean_psi", 0.0)),
        "pcgrad_applied": bool(meta_u.get("pcgrad_applied", False)),
        "pcgrad_cells": int(meta_u.get("pcgrad_cells", 0)),
        "pcgrad_L_applied": bool(meta_l.get("pcgrad_L_applied", False)),
        "pcgrad_L_cells": int(meta_l.get("pcgrad_L_cells", 0)),
        "cos_L_before": meta_l.get("cos_L_before"),
        "scale_L": float(meta_l.get("scale_L", 1.0)),
        "H_L_ema": meta_l.get("H_L_ema"),
        "H_L_peak": meta_l.get("H_L_peak"),
        "budget_u": float(meta_u.get("budget_u", 0.0)),
        "scale_U": float(meta_u.get("scale_U", 0.0)),
        "ratio_L": float(meta_l.get("ratio_L", 1.0)),
        "gma_rel_err": float(meta_l.get("gma_rel_error", 0.0)),
        "rho_L_ema": meta_l.get("rho_L_ema"),
    }


def resolve_crest_hook_target(model: nn.Module) -> tuple[nn.Module, int]:
    """Resolve the decoder intermediate module and channel count for CREST-v4.5 feature capture."""
    decoder = getattr(model, "decoder", None)
    stages = getattr(decoder, "stages", None) if decoder is not None else None
    if stages is not None and len(stages) >= 1:
        target = stages[0]
        channels = getattr(model, "channels", None)
        if isinstance(channels, (tuple, list)) and len(channels) >= 4:
            return target, int(channels[3])
        block_ch = getattr(target, "out_channels", None)
        if block_ch is None:
            for m in reversed(list(target.modules())):
                if isinstance(m, (nn.Conv3d, nn.Conv2d, nn.BatchNorm3d, nn.InstanceNorm3d)):
                    if hasattr(m, "out_channels"):
                        block_ch = int(m.out_channels)
                        break
                    if hasattr(m, "num_features"):
                        block_ch = int(m.num_features)
                        break
        if block_ch is not None:
            return target, int(block_ch)
    if hasattr(model, "block_six"):
        target = getattr(model, "block_six")
        for m in reversed(list(target.modules())):
            if isinstance(m, nn.Conv3d):
                return target, int(m.out_channels)
    raise ValueError(
        f"Unsupported model architecture '{type(model).__name__}' for CREST-v4.5 hook resolution; "
        "expected decoder.stages[0] (e.g. NNUNetResEnc3D) or block_six."
    )


class DualStudentCRESTv45Hook:
    """Zero-inference-overhead CREST-v4.5 dual-student adapter hooking `decoder.stages[0]` for A/B nets."""

    def __init__(self, trace_path: str | Path | None = None, *, total_steps: int = 30000) -> None:
        self.trace_path = Path(trace_path) if trace_path is not None else None
        self.total_steps = max(1, int(total_steps))
        self.num_classes: int = 2
        self.in_channels: int = 256
        self.branches: dict[str, dict[str, Any]] = {}
        self.handles: list[Any] = []
        self._capture_branch: str | None = None
        self._step_meta_l: dict[str, dict[str, Any]] = {}
        self._step_meta_u: dict[str, dict[str, Any]] = {}
        self._step_ramp: float = 0.0
        self.calls: int = 0
        self.last: dict[str, Any] = {}
        self._stream: Any = None
        self._initialized: bool = False
        self._seg_records: list[dict[str, Any]] = []

    def initialize(
        self,
        net_a: nn.Module,
        opt_a: torch.optim.Optimizer,
        net_b: nn.Module,
        opt_b: torch.optim.Optimizer,
        *,
        num_classes: int,
        patients: Sequence[str] | None,
        total_steps: int = 30000,
    ) -> dict[str, Any]:
        if self._initialized:
            self.total_steps = max(1, int(total_steps))
            return self.checkpoint()

        self.num_classes = int(num_classes)
        self.total_steps = max(1, int(total_steps))
        dev = next(net_a.parameters()).device
        mod_a, ch_a = resolve_crest_hook_target(net_a)
        mod_b, ch_b = resolve_crest_hook_target(net_b)
        if ch_a != ch_b:
            raise ValueError(f"Branch channel mismatch for CREST-v4.5: A={ch_a}, B={ch_b}")
        self.in_channels = int(ch_a)

        for b_idx, (name, mod, opt) in enumerate((("A", mod_a, opt_a), ("B", mod_b, opt_b))):
            plugin = create_adret_v3_plugin(
                num_classes=self.num_classes,
                in_channels=self.in_channels,
                spatial_dims=3,
                patients=patients,
                device=dev,
                branch_index=b_idx,
            )
            attach_plugin_to_optimizer(opt, plugin)
            st: dict[str, Any] = {"plugin": plugin, "features": None, "forwards": 0, "consumed": 0}
            self.branches[name] = st

            def _capture(module: nn.Module, _inputs: Any, output: torch.Tensor, b_name: str = name, state: dict[str, Any] = st) -> None:
                if self._capture_branch == b_name and module.training and torch.is_grad_enabled():
                    if output.ndim != 5 or int(output.shape[1]) != self.in_channels:
                        raise ValueError(
                            f"Unexpected CREST-v4.5 hooked feature shape {tuple(output.shape)} for branch {b_name} "
                            f"(expected C={self.in_channels})"
                        )
                    state["features"] = output
                    state["forwards"] += 1

            self.handles.append(mod.register_forward_hook(_capture))

        dig_a = parameter_digest(self.branches["A"]["plugin"].parameters())
        dig_b = parameter_digest(self.branches["B"]["plugin"].parameters())
        if dig_a == dig_b:
            raise RuntimeError("CREST-v4.5 dual branches must have distinct orthogonal initial plugin parameters")
        self._initialized = True
        return {
            "version": VERSION,
            "method_version": METHOD_VERSION,
            "plugin_revision": PLUGIN_REVISION,
            "method": METHOD_ARM,
            "in_channels": self.in_channels,
            "plugin_initial": {"A": dig_a, "B": dig_b},
            "parameters": {k: sum(p.numel() for p in st["plugin"].parameters()) for k, st in self.branches.items()},
        }

    def reattach_optimizer(self, branch: str, optimizer: torch.optim.Optimizer) -> None:
        if branch in self.branches:
            attach_plugin_to_optimizer(optimizer, self.branches[branch]["plugin"])

    def branch_parameters(self, branch: str) -> list[torch.nn.Parameter]:
        if branch not in self.branches:
            return []
        return list(self.branches[branch]["plugin"].parameters())

    def to(self, device: torch.device | str) -> None:
        for st in self.branches.values():
            st["plugin"].to(device)

    @contextmanager
    def capture(self, branch: str) -> Iterator[None]:
        prev = self._capture_branch
        self._capture_branch = branch
        try:
            yield
        finally:
            self._capture_branch = prev

    def _consume_feature(self, branch: str) -> torch.Tensor:
        st = self.branches[branch]
        feat = st["features"]
        st["features"] = None
        if feat is None or st["forwards"] != st["consumed"] + 1:
            raise ValueError(
                f"CREST-v4.5 branch {branch} capture mismatch: fwd={st['forwards']} cons={st['consumed']} feat={'set' if feat is not None else 'none'}"
            )
        st["consumed"] = st["forwards"]
        return feat

    def _resolve_block_from_tensors(self, label_spatial: Sequence[int], feat_spatial: Sequence[int]) -> int | None:
        ratios = [int(ls) // int(fs) for ls, fs in zip(label_spatial, feat_spatial)]
        if len(set(ratios)) == 1 and ratios[0] >= 2:
            return None if ratios[0] == 8 else int(ratios[0])
        return None

    def compute_labeled_loss(
        self,
        branch: str,
        *,
        loss_sup: torch.Tensor,
        logits_l: torch.Tensor,
        labels_l: torch.Tensor,
        patient_ids: Sequence[str] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        st = self.branches[branch]
        plugin: UniversalVCDPPlugin = st["plugin"]
        try:
            feat_l = self._consume_feature(branch)
        except Exception:
            st["features"] = None
            raise

        lbl = labels_l[:, 0] if (labels_l.ndim == 5 and labels_l.shape[1] == 1) else labels_l
        if lbl.shape[1:] != feat_l.shape[2:]:
            block_arg = self._resolve_block_from_tensors(lbl.shape[1:], feat_l.shape[2:])
        else:
            block_arg = None

        g_host_l = extract_native_feature_grads(loss_sup, [feat_l])[0]
        dev_type = feat_l.device.type
        with torch.autocast(device_type=dev_type, enabled=False):
            plugin.train()
            prob_l = torch.softmax(logits_l.detach().float(), dim=1)
            valid_l = torch.ones_like(lbl, dtype=torch.bool, device=lbl.device)
            loss_l, meta_l = plugin.labeled_loss(
                feat_l.float(),
                lbl.long(),
                valid_l,
                prob_l,
                patient_ids=list(patient_ids) if patient_ids is not None else None,
                block=block_arg,
                g_host_l=g_host_l.detach().float() if g_host_l is not None else None,
                update_ema=True,
            )
        if not bool(torch.isfinite(loss_l)):
            raise FloatingPointError(f"Non-finite CREST-v4.5 labeled loss on branch {branch}: {loss_l}")
        self._step_meta_l[branch] = meta_l
        return loss_l, meta_l

    def compute_unlabeled_dual_loss(
        self,
        *,
        logits_u_a: torch.Tensor,
        logits_u_b: torch.Tensor,
        step_idx: int,
    ) -> tuple[torch.Tensor, dict[str, dict[str, Any]]]:
        feat_u_a = None
        feat_u_b = None
        try:
            feat_u_a = self._consume_feature("A")
            feat_u_b = self._consume_feature("B")
        except Exception:
            for b in ("A", "B"):
                self.branches[b]["features"] = None
            raise

        ramp = budget_gaussian_ramp(float(step_idx), float(self.total_steps))
        self._step_ramp = ramp
        dev_type = feat_u_a.device.type
        loss_u_list: list[torch.Tensor] = []
        meta_u_map: dict[str, dict[str, Any]] = {}
        with torch.autocast(device_type=dev_type, enabled=False):
            prob_u_a = torch.softmax(logits_u_a.detach().float(), dim=1)
            prob_u_b = torch.softmax(logits_u_b.detach().float(), dim=1)
            valid_u = torch.ones_like(prob_u_a[:, 0], dtype=torch.bool, device=prob_u_a.device)
            block_arg = self._resolve_block_from_tensors(prob_u_a.shape[2:], feat_u_a.shape[2:])
            for branch, feat_u, s_prob, t_prob in (
                ("A", feat_u_a, prob_u_a, prob_u_b),
                ("B", feat_u_b, prob_u_b, prob_u_a),
            ):
                plugin: UniversalVCDPPlugin = self.branches[branch]["plugin"]
                plugin.train()
                loss_u, meta_u = plugin.unlabeled_loss(
                    feat_u.float(),
                    s_prob,
                    t_prob,
                    valid_u,
                    block=block_arg,
                )
                if not bool(torch.isfinite(loss_u)):
                    raise FloatingPointError(f"Non-finite CREST-v4.5 unlabeled loss on branch {branch}: {loss_u}")
                loss_u_list.append(loss_u)
                meta_u_map[branch] = meta_u
                self._step_meta_u[branch] = meta_u

        total_u = ramp * (loss_u_list[0] + loss_u_list[1])
        return total_u, meta_u_map

    def record_step(self, *, step_idx: int, include_u: bool) -> dict[str, Any]:
        self.calls += 1
        step_comp: dict[str, Any] = {}
        for branch in ("A", "B"):
            if branch not in self._step_meta_l:
                continue
            ml = self._step_meta_l[branch]
            mu = (
                self._step_meta_u[branch]
                if (include_u and branch in self._step_meta_u)
                else {
                    "active_cells": 0,
                    "m_cap": 0,
                    "r_bar_U": 0.0,
                    "mean_psi": 0.0,
                    "pcgrad_applied": False,
                    "pcgrad_cells": 0,
                    "budget_u": 0.0,
                    "scale_U": 0.0,
                    "loss_U": 0.0,
                }
            )
            summary = _summarize_meta(ml, mu, float(ml.get("loss_L", 0.0)), float(mu.get("loss_U", 0.0)))
            summary["ramp"] = float(self._step_ramp if include_u else 0.0)
            step_comp[branch] = summary

        self.last = step_comp
        self._seg_records.append(step_comp)
        if self.trace_path is not None and (self.calls == 1 or self.calls % 50 == 0):
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            if self._stream is None:
                self._stream = self.trace_path.open("a", encoding="utf-8", buffering=1)
            self._stream.write(
                json.dumps(
                    {
                        "step": int(self.calls),
                        "optimizer_step": int(step_idx),
                        "plugin_revision": PLUGIN_REVISION,
                        "components": step_comp,
                    },
                    allow_nan=False,
                )
                + "\n"
            )
        self._step_meta_l.clear()
        self._step_meta_u.clear()
        self._step_ramp = 0.0
        return step_comp

    def consume_segment_summary(self) -> dict[str, Any]:
        recs = list(self._seg_records)
        self._seg_records.clear()
        if not recs:
            return {"plugin_revision": PLUGIN_REVISION, "calls": int(self.calls)}
        vals_l: list[float] = []
        vals_u: list[float] = []
        r_bars: list[float] = []
        scales_l: list[float] = []
        scales_u: list[float] = []
        rel_errs: list[float] = []
        pcgrad_l_steps = 0
        ramps: list[float] = []
        for rec in recs:
            for b in ("A", "B"):
                c = rec.get(b)
                if not isinstance(c, dict):
                    continue
                vals_l.append(float(c.get("L", 0.0)))
                vals_u.append(float(c.get("U", 0.0)))
                r_bars.append(float(c.get("r_bar_U", 0.0)))
                scales_l.append(float(c.get("scale_L", 1.0)))
                scales_u.append(float(c.get("scale_U", 0.0)))
                rel_errs.append(float(c.get("gma_rel_err", 0.0)))
                ramps.append(float(c.get("ramp", 0.0)))
                if c.get("pcgrad_L_applied"):
                    pcgrad_l_steps += 1
        return {
            "plugin_revision": PLUGIN_REVISION,
            "calls": int(self.calls),
            "mean_L": round(float(np.mean(vals_l)), 6) if vals_l else 0.0,
            "mean_U": round(float(np.mean(vals_u)), 6) if vals_u else 0.0,
            "mean_r_bar_U": round(float(np.mean(r_bars)), 6) if r_bars else 0.0,
            "mean_scale_L": round(float(np.mean(scales_l)), 6) if scales_l else 1.0,
            "mean_scale_U": round(float(np.mean(scales_u)), 6) if scales_u else 0.0,
            "max_gma_rel_err": float(np.max(rel_errs)) if rel_errs else 0.0,
            "pcgrad_L_applied_steps": int(pcgrad_l_steps),
            "last_ramp": round(float(ramps[-1]), 6) if ramps else 0.0,
        }

    def checkpoint(self) -> dict[str, Any]:
        return {
            "version": VERSION,
            "method_version": METHOD_VERSION,
            "plugin_revision": PLUGIN_REVISION,
            "method": METHOD_ARM,
            "calls": int(self.calls),
            "total_steps": int(self.total_steps),
            "branches": {k: st["plugin"].state_dict_v2() for k, st in self.branches.items()},
        }

    def load_checkpoint(self, state: dict[str, Any]) -> None:
        self.calls = int(state.get("calls", 0))
        b_states = state.get("branches") or {}
        for k, st in self.branches.items():
            if k in b_states:
                st["plugin"].load_state_dict_v2(b_states[k])
        self._step_meta_l.clear()
        self._step_meta_u.clear()
        self._seg_records.clear()

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()
        for st in self.branches.values():
            st["features"] = None
            st["plugin"].clear_captured()
        if self._stream is not None:
            self._stream.close()
            self._stream = None
