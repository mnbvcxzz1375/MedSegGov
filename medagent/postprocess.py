"""Dev-fitted connected-component postprocessing for 2D/3D segmentation predictions."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import math
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

from medagent.runtime_threads import bounded_window_map, resolve_eval_workers

try:
    from scipy.ndimage import find_objects as _scipy_find_objects
    from scipy.ndimage import label as _scipy_label
    from scipy.spatial import cKDTree as _scipy_cKDTree

    _HAS_SCIPY_LABEL = True
    _HAS_SCIPY_SPATIAL = True
except ImportError:  # pragma: no cover
    _scipy_find_objects = None
    _scipy_label = None
    _scipy_cKDTree = None
    _HAS_SCIPY_LABEL = False
    _HAS_SCIPY_SPATIAL = False


def _label_connected_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label 4/6-connected foreground components in a 2D or 3D boolean mask."""
    if _HAS_SCIPY_LABEL and _scipy_label is not None:
        labeled, num = _scipy_label(mask)
        return np.asarray(labeled, dtype=np.int32), int(num)

    # Pure-NumPy BFS fallback if SciPy is unavailable
    labeled = np.zeros(mask.shape, dtype=np.int32)
    coords = np.argwhere(mask)
    if len(coords) == 0:
        return labeled, 0
    ndim = mask.ndim
    offsets = []
    for ax in range(ndim):
        for delta in (-1, 1):
            step = [0] * ndim
            step[ax] = delta
            offsets.append(tuple(step))

    cur_lbl = 0
    shape = mask.shape
    for pt in coords:
        pt_t = tuple(int(v) for v in pt)
        if labeled[pt_t] != 0:
            continue
        cur_lbl += 1
        stack = [pt_t]
        labeled[pt_t] = cur_lbl
        while stack:
            cur = stack.pop()
            for off in offsets:
                nxt = tuple(cur[d] + off[d] for d in range(ndim))
                if all(0 <= nxt[d] < shape[d] for d in range(ndim)):
                    if mask[nxt] and labeled[nxt] == 0:
                        labeled[nxt] = cur_lbl
                        stack.append(nxt)
    return labeled, cur_lbl


def keep_largest_connected_component(
    pred: np.ndarray,
    class_ids: Sequence[int] | None = None,
    *,
    min_component_voxels: int | dict[int, int] = 1,
) -> np.ndarray:
    """
    Keep only the largest connected component (with optional minimum voxel floor)
    for selected foreground `class_ids` in a 2D `(H, W)` or 3D `(D, H, W)` integer label map.
    """
    arr = np.asarray(pred)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D prediction array, got shape {arr.shape}")

    out = np.array(arr, copy=True)
    if class_ids is None:
        target_ids = sorted(int(c) for c in np.unique(out) if int(c) > 0)
    else:
        target_ids = [int(c) for c in class_ids if int(c) > 0]

    for cid in target_ids:
        mask = out == cid
        if not mask.any():
            continue
        labeled, num_features = _label_connected_components(mask)
        if num_features <= 0:
            continue
        counts = np.bincount(labeled.ravel())[1:]
        if counts.size == 0:
            continue
        largest_idx = int(np.argmax(counts))
        largest_lbl = largest_idx + 1
        largest_sz = int(counts[largest_idx])

        min_vox = (
            int(min_component_voxels.get(cid, 1))
            if isinstance(min_component_voxels, dict)
            else int(min_component_voxels)
        )
        if largest_sz < max(1, min_vox):
            out[mask] = 0
        elif num_features > 1:
            drop_mask = mask & (labeled != largest_lbl)
            out[drop_mask] = 0

    return out


@dataclass
class PostProcessPolicy:
    """Per-class connected-component postprocessing policy fitted strictly on control_dev."""

    per_class_keep_largest_cc: dict[int, bool] = field(default_factory=dict)
    min_component_voxels: dict[int, int] = field(default_factory=dict)
    fitted_on: str = "control_dev"
    dev_gain_by_class: dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fitted_on": self.fitted_on,
            "per_class_keep_largest_cc": {
                str(int(k)): bool(v) for k, v in sorted(self.per_class_keep_largest_cc.items())
            },
            "min_component_voxels": {
                str(int(k)): int(v) for k, v in sorted(self.min_component_voxels.items())
            },
            "dev_gain_by_class": {
                str(int(k)): round(float(v), 6) for k, v in sorted(self.dev_gain_by_class.items())
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PostProcessPolicy":
        return cls(
            per_class_keep_largest_cc={
                int(k): bool(v) for k, v in (data.get("per_class_keep_largest_cc") or {}).items()
            },
            min_component_voxels={
                int(k): int(v) for k, v in (data.get("min_component_voxels") or {}).items()
            },
            fitted_on=str(data.get("fitted_on", "control_dev")),
            dev_gain_by_class={
                int(k): float(v) for k, v in (data.get("dev_gain_by_class") or {}).items()
            },
        )


def _mean_binary_dice_over_cases(
    preds: Sequence[np.ndarray | None],
    gts: Sequence[np.ndarray],
    class_id: int,
) -> float:
    scores: list[float] = []
    for pred, gt in zip(preds, gts):
        if pred is None:
            scores.append(0.0)
            continue
        p_m = pred == class_id
        g_m = gt == class_id
        p_sum = int(np.count_nonzero(p_m))
        g_sum = int(np.count_nonzero(g_m))
        if p_sum == 0 and g_sum == 0:
            continue
        if p_sum == 0 or g_sum == 0:
            scores.append(0.0)
            continue
        tp = int(np.count_nonzero(p_m & g_m))
        scores.append(float((2.0 * tp) / float(p_sum + g_sum)))
    return float(sum(scores) / len(scores)) if scores else 0.0


def fit_postprocessing_on_control_dev(
    cases: Iterable[dict[str, Any]],
    *,
    class_ids: Sequence[int] | None = None,
    min_gain: float = 1e-4,
    min_component_voxels: int = 1,
    max_workers: int | None = None,
) -> PostProcessPolicy:
    """
    Evaluate per-class largest-connected-component filtering strictly on `control_dev` cases
    and enable LCC per class ONLY when mean Dice improves by at least `min_gain`.
    """
    case_list = [dict(c) for c in cases]
    if not case_list:
        return PostProcessPolicy(fitted_on="control_dev")

    preds = [c.get("pred") for c in case_list]
    gts = [c["gt"] for c in case_list]

    if class_ids is None:
        found: set[int] = set()
        for arr in gts:
            found.update(int(v) for v in np.unique(arr) if int(v) > 0)
        for arr in preds:
            if arr is not None:
                found.update(int(v) for v in np.unique(arr) if int(v) > 0)
        target_ids = sorted(found)
    else:
        target_ids = sorted({int(c) for c in class_ids if int(c) > 0})

    def _fit_one_class(cid: int) -> tuple[int, bool, int, float]:
        before = _mean_binary_dice_over_cases(preds, gts, cid)
        filtered_preds = [
            keep_largest_connected_component(
                p, class_ids=[cid], min_component_voxels=min_component_voxels
            )
            if p is not None
            else None
            for p in preds
        ]
        after = _mean_binary_dice_over_cases(filtered_preds, gts, cid)
        gain = float(after - before)
        return (
            cid,
            bool(gain >= float(min_gain)),
            int(max(1, min_component_voxels)),
            round(gain, 6),
        )

    workers = resolve_eval_workers(max_workers, default_enabled=True)
    if workers > 1 and len(target_ids) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(target_ids))) as pool:
            fitted_rows = list(pool.map(_fit_one_class, target_ids))
    else:
        fitted_rows = [_fit_one_class(cid) for cid in target_ids]

    per_class_keep: dict[int, bool] = {}
    min_vox_map: dict[int, int] = {}
    gain_map: dict[int, float] = {}
    for cid, keep_flag, min_v, gain_val in sorted(fitted_rows, key=lambda r: r[0]):
        per_class_keep[cid] = keep_flag
        min_vox_map[cid] = min_v
        gain_map[cid] = gain_val

    return PostProcessPolicy(
        per_class_keep_largest_cc=per_class_keep,
        min_component_voxels=min_vox_map,
        fitted_on="control_dev",
        dev_gain_by_class=gain_map,
    )


def apply_postprocessing_to_pred(pred: np.ndarray, policy: PostProcessPolicy) -> np.ndarray:
    """Apply a fitted `PostProcessPolicy` to a single 2D or 3D prediction mask."""
    active_classes = sorted(
        int(cid) for cid, keep in policy.per_class_keep_largest_cc.items() if keep
    )
    if not active_classes:
        return np.array(pred, copy=True)
    return keep_largest_connected_component(
        pred,
        class_ids=active_classes,
        min_component_voxels=policy.min_component_voxels or 1,
    )


def apply_postprocessing_to_cases(
    cases: Iterable[dict[str, Any]],
    policy: PostProcessPolicy,
    max_workers: int | None = None,
) -> list[dict[str, Any]]:
    """Apply a fitted `PostProcessPolicy` across an iterable of evaluation case dicts."""
    workers = resolve_eval_workers(max_workers, default_enabled=True)
    if isinstance(cases, Sequence) and len(cases) <= 1:
        workers = 1

    def _apply_one(item: dict[str, Any]) -> dict[str, Any]:
        copied = dict(item)
        pred = copied.get("pred")
        if pred is not None:
            copied["pred"] = apply_postprocessing_to_pred(pred, policy)
        return copied

    return list(
        bounded_window_map(
            cases,
            _apply_one,
            max_workers=workers,
            max_in_flight=(workers * 2) if workers > 1 else 1,
        )
    )


# ---------------------------------------------------------------------------
# Pillar G: Zero-Retrain 3D Anatomical Prior + Connected-Component + Empty-GT FP Guard
# ---------------------------------------------------------------------------

_MIN_CENTROID_SIGMA_SCALE = 0.08


@dataclass
class AnatomicalClassPrior:
    """Per-class 3D anatomical centroid/volume prior and Pillar-G filtering rule."""

    class_id: int
    class_name: str
    mean_centroid_norm: tuple[float, float, float]
    std_centroid_norm: tuple[float, float, float]
    min_bbox_norm: tuple[float, float, float]
    max_bbox_norm: tuple[float, float, float]
    p05_voxels: float
    median_voxels: float
    enable_lcc: bool = False
    max_centroid_dist_sigma: float | None = None
    min_component_voxels: int = 1
    empty_gt_min_voxels: int = 0
    dev_dice_before: float = 0.0
    dev_dice_after: float = 0.0
    dev_hd95_before: float = 0.0
    dev_hd95_after: float = 0.0
    rel_anchor_id: int | None = None
    rel_mean_offset: tuple[float, float, float] | None = None
    rel_std_offset: tuple[float, float, float] | None = None

    def is_active(self) -> bool:
        return bool(
            self.enable_lcc
            or self.max_centroid_dist_sigma is not None
            or int(self.min_component_voxels) > 1
            or int(self.empty_gt_min_voxels) > 0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": int(self.class_id),
            "class_name": str(self.class_name),
            "mean_centroid_norm": [round(float(v), 6) for v in self.mean_centroid_norm],
            "std_centroid_norm": [round(float(v), 6) for v in self.std_centroid_norm],
            "min_bbox_norm": [round(float(v), 6) for v in self.min_bbox_norm],
            "max_bbox_norm": [round(float(v), 6) for v in self.max_bbox_norm],
            "p05_voxels": round(float(self.p05_voxels), 3),
            "median_voxels": round(float(self.median_voxels), 3),
            "enable_lcc": bool(self.enable_lcc),
            "max_centroid_dist_sigma": (
                float(self.max_centroid_dist_sigma)
                if self.max_centroid_dist_sigma is not None
                else None
            ),
            "min_component_voxels": int(self.min_component_voxels),
            "empty_gt_min_voxels": int(self.empty_gt_min_voxels),
            "dev_dice_before": round(float(self.dev_dice_before), 6),
            "dev_dice_after": round(float(self.dev_dice_after), 6),
            "dev_hd95_before": round(float(self.dev_hd95_before), 4),
            "dev_hd95_after": round(float(self.dev_hd95_after), 4),
            "rel_anchor_id": int(self.rel_anchor_id) if self.rel_anchor_id is not None else None,
            "rel_mean_offset": (
                [round(float(v), 6) for v in self.rel_mean_offset]
                if self.rel_mean_offset is not None
                else None
            ),
            "rel_std_offset": (
                [round(float(v), 6) for v in self.rel_std_offset]
                if self.rel_std_offset is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AnatomicalClassPrior":
        sigma_raw = data.get("max_centroid_dist_sigma")
        rel_aid_raw = data.get("rel_anchor_id")
        rel_mu_raw = data.get("rel_mean_offset")
        rel_sd_raw = data.get("rel_std_offset")
        return cls(
            class_id=int(data["class_id"]),
            class_name=str(data.get("class_name", f"Class_{data['class_id']}")),
            mean_centroid_norm=tuple(float(v) for v in data["mean_centroid_norm"]),  # type: ignore[arg-type]
            std_centroid_norm=tuple(float(v) for v in data["std_centroid_norm"]),  # type: ignore[arg-type]
            min_bbox_norm=tuple(float(v) for v in data["min_bbox_norm"]),  # type: ignore[arg-type]
            max_bbox_norm=tuple(float(v) for v in data["max_bbox_norm"]),  # type: ignore[arg-type]
            p05_voxels=float(data.get("p05_voxels", 0.0)),
            median_voxels=float(data.get("median_voxels", 0.0)),
            enable_lcc=bool(data.get("enable_lcc", False)),
            max_centroid_dist_sigma=(float(sigma_raw) if sigma_raw is not None else None),
            min_component_voxels=int(data.get("min_component_voxels", 1)),
            empty_gt_min_voxels=int(data.get("empty_gt_min_voxels", 0)),
            dev_dice_before=float(data.get("dev_dice_before", 0.0)),
            dev_dice_after=float(data.get("dev_dice_after", 0.0)),
            dev_hd95_before=float(data.get("dev_hd95_before", 0.0)),
            dev_hd95_after=float(data.get("dev_hd95_after", 0.0)),
            rel_anchor_id=(int(rel_aid_raw) if rel_aid_raw is not None else None),
            rel_mean_offset=(
                tuple(float(v) for v in rel_mu_raw)  # type: ignore[arg-type]
                if rel_mu_raw is not None
                else None
            ),
            rel_std_offset=(
                tuple(float(v) for v in rel_sd_raw)  # type: ignore[arg-type]
                if rel_sd_raw is not None
                else None
            ),
        )


@dataclass
class AnatomicalPostProcessPolicy:
    """Zero-retrain 3D anatomical prior + CC + empty-GT policy fitted strictly on control_dev."""

    fitted_on: str = "control_dev"
    priors: dict[int, AnatomicalClassPrior] = field(default_factory=dict)
    distance_unit: str = "voxels"
    anchor_class_ids: list[int] = field(default_factory=list)
    anchor_mean_centroids_norm: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    anchor_std_centroids_norm: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    anchor_mean_bbox_extent_norm: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    fov_shift_sigma_threshold: float = 2.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "fitted_on": str(self.fitted_on),
            "distance_unit": str(self.distance_unit),
            "anchor_class_ids": [int(cid) for cid in self.anchor_class_ids],
            "anchor_mean_centroids_norm": {
                str(int(cid)): [round(float(v), 6) for v in vals]
                for cid, vals in sorted(self.anchor_mean_centroids_norm.items())
            },
            "anchor_std_centroids_norm": {
                str(int(cid)): [round(float(v), 6) for v in vals]
                for cid, vals in sorted(self.anchor_std_centroids_norm.items())
            },
            "anchor_mean_bbox_extent_norm": {
                str(int(cid)): [round(float(v), 6) for v in vals]
                for cid, vals in sorted(self.anchor_mean_bbox_extent_norm.items())
            },
            "fov_shift_sigma_threshold": round(float(self.fov_shift_sigma_threshold), 6),
            "priors": {
                str(int(cid)): prior.to_dict()
                for cid, prior in sorted(self.priors.items())
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AnatomicalPostProcessPolicy":
        raw_priors = data.get("priors") or {}
        priors: dict[int, AnatomicalClassPrior] = {}
        for cid_str, p_dict in raw_priors.items():
            prior = AnatomicalClassPrior.from_dict(p_dict)
            priors[int(cid_str)] = prior
        return cls(
            fitted_on=str(data.get("fitted_on", "control_dev")),
            priors=priors,
            distance_unit=str(data.get("distance_unit", "voxels")),
            anchor_class_ids=[int(c) for c in (data.get("anchor_class_ids") or [])],
            anchor_mean_centroids_norm={
                int(k): tuple(float(v) for v in vals)  # type: ignore[misc]
                for k, vals in (data.get("anchor_mean_centroids_norm") or {}).items()
            },
            anchor_std_centroids_norm={
                int(k): tuple(float(v) for v in vals)  # type: ignore[misc]
                for k, vals in (data.get("anchor_std_centroids_norm") or {}).items()
            },
            anchor_mean_bbox_extent_norm={
                int(k): tuple(float(v) for v in vals)  # type: ignore[misc]
                for k, vals in (data.get("anchor_mean_bbox_extent_norm") or {}).items()
            },
            fov_shift_sigma_threshold=float(data.get("fov_shift_sigma_threshold", 2.0)),
        )


def _pad_slice_3d(
    sl: tuple[slice, slice, slice],
    shape: tuple[int, int, int],
    pad: int = 1,
) -> tuple[slice, slice, slice]:
    p = max(0, int(pad))
    return (
        slice(max(0, sl[0].start - p), min(shape[0], sl[0].stop + p)),
        slice(max(0, sl[1].start - p), min(shape[1], sl[1].stop + p)),
        slice(max(0, sl[2].start - p), min(shape[2], sl[2].stop + p)),
    )


def _tight_bbox_3d(mask: np.ndarray) -> tuple[slice, slice, slice] | None:
    if not mask.any():
        return None
    zs = np.flatnonzero(mask.any(axis=(1, 2)))
    ys = np.flatnonzero(mask.any(axis=(0, 2)))
    xs = np.flatnonzero(mask.any(axis=(0, 1)))
    return (
        slice(int(zs[0]), int(zs[-1]) + 1),
        slice(int(ys[0]), int(ys[-1]) + 1),
        slice(int(xs[0]), int(xs[-1]) + 1),
    )


def _extract_surface_coords_3d(
    mask: np.ndarray,
    tight_sl: tuple[slice, slice, slice] | None = None,
    offset_zyx: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Return full-volume `(N, 3)` 6-connected boundary coordinates in voxel units."""
    from medagent.metrics import _erode_3d_6conn

    sl = tight_sl if tight_sl is not None else _tight_bbox_3d(mask)
    if sl is None:
        return np.empty((0, 3), dtype=np.float64)
    padded_sl = _pad_slice_3d(sl, mask.shape, pad=1)  # type: ignore[arg-type]
    sub = np.asarray(mask[padded_sl], dtype=bool)
    if not sub.any():
        return np.empty((0, 3), dtype=np.float64)
    surf = sub ^ _erode_3d_6conn(sub)
    pts = np.argwhere(surf).astype(np.float64)
    if pts.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    pts[:, 0] += float(offset_zyx[0] + padded_sl[0].start)
    pts[:, 1] += float(offset_zyx[1] + padded_sl[1].start)
    pts[:, 2] += float(offset_zyx[2] + padded_sl[2].start)
    return pts


def _point_set_nearest_dists(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    dst_tree: Any | None = None,
    workers: int | None = None,
) -> np.ndarray:
    if len(src_pts) == 0 or len(dst_pts) == 0:
        return np.empty(0, dtype=np.float64)
    if _HAS_SCIPY_SPATIAL and _scipy_cKDTree is not None:
        tree = (
            dst_tree
            if dst_tree is not None
            else _scipy_cKDTree(dst_pts, compact_nodes=False, balanced_tree=False)
        )
        if max(len(src_pts), len(dst_pts)) <= 2048:
            query_workers = 1
        elif workers is not None:
            query_workers = max(1, int(workers))
        else:
            query_workers = 4
        dists, _ = tree.query(src_pts, k=1, workers=query_workers)
        return np.asarray(dists, dtype=np.float64)
    from medagent.metrics import _min_pairwise_dists

    return _min_pairwise_dists(src_pts, dst_pts)


def _centroid_sigma_distance(
    centroid_norm: tuple[float, float, float],
    mean_centroid_norm: tuple[float, float, float],
    std_centroid_norm: tuple[float, float, float],
) -> float:
    sq = 0.0
    for c_v, mu_v, sd_v in zip(centroid_norm, mean_centroid_norm, std_centroid_norm):
        scale = max(float(sd_v), _MIN_CENTROID_SIGMA_SCALE)
        z = (float(c_v) - float(mu_v)) / scale
        sq += z * z
    return math.sqrt(sq)


@dataclass
class _PrecomputedComponent:
    label_id: int
    voxels: int
    centroid_norm: tuple[float, float, float]
    tp: int
    dist_sigma: float
    d_p2g: np.ndarray
    d_g2p: np.ndarray


@dataclass
class _PrecomputedClassCase:
    patient_id: str
    gt_cnt: int
    max_diag: float
    components: list[_PrecomputedComponent]
    raw_tp: int


def _evaluate_candidate_on_precomputed(
    precomputed: Sequence[_PrecomputedClassCase],
    *,
    enable_lcc: bool,
    max_sigma: float | None,
    min_comp_vox: int,
    empty_gt_min_vox: int,
    cache: dict[tuple[tuple[int, ...], ...], tuple[float, float, int, bool]],
) -> tuple[float, float, int, bool]:
    """Score one Pillar-G candidate with exact patient-macro Dice/HD95 parity."""
    kept_per_case: list[list[_PrecomputedComponent]] = []
    sig_parts: list[tuple[int, ...]] = []

    for c_rec in precomputed:
        kept = [
            comp
            for comp in c_rec.components
            if comp.voxels >= min_comp_vox
            and (max_sigma is None or comp.dist_sigma <= max_sigma)
        ]
        if enable_lcc and len(kept) > 1:
            best_comp = max(kept, key=lambda item: (item.voxels, -item.label_id))
            kept = [best_comp]
        if empty_gt_min_vox > 0 and sum(item.voxels for item in kept) < empty_gt_min_vox:
            kept = []
        kept_per_case.append(kept)
        sig_parts.append(tuple(item.label_id for item in kept))

    sig_key = tuple(sig_parts)
    if sig_key in cache:
        return cache[sig_key]

    by_patient_dice: dict[str, list[float]] = {}
    by_patient_hd95: dict[str, list[float]] = {}
    empty_fp_count = 0
    harmed_tp = False

    for c_rec, kept in zip(precomputed, kept_per_case):
        pid = c_rec.patient_id
        by_patient_dice.setdefault(pid, [])
        by_patient_hd95.setdefault(pid, [])

        if c_rec.gt_cnt == 0:
            if not kept:
                # both_empty -> ignore_in_macro_with_record
                continue
            empty_fp_count += 1
            by_patient_dice[pid].append(0.0)
            by_patient_hd95[pid].append(c_rec.max_diag)
            continue

        tp_sum = sum(item.tp for item in kept)
        if c_rec.raw_tp > 0 and tp_sum == 0:
            harmed_tp = True

        if not kept:
            by_patient_dice[pid].append(0.0)
            by_patient_hd95[pid].append(c_rec.max_diag)
            continue

        p_cnt = sum(item.voxels for item in kept)
        dice_val = (2.0 * float(tp_sum)) / float(p_cnt + c_rec.gt_cnt)
        by_patient_dice[pid].append(float(dice_val))

        if len(kept) == 1:
            d_p2g = kept[0].d_p2g
            d_g2p = kept[0].d_g2p
        else:
            d_p2g = np.concatenate([item.d_p2g for item in kept])
            d_g2p = np.minimum.reduce([item.d_g2p for item in kept])

        if len(d_p2g) > 0 and len(d_g2p) > 0:
            all_d = np.concatenate([d_p2g, d_g2p])
            hd95_val = float(np.percentile(all_d, 95))
        else:
            hd95_val = c_rec.max_diag
        by_patient_hd95[pid].append(hd95_val)

    pat_dices = [float(np.mean(vals)) for vals in by_patient_dice.values() if vals]
    pat_hd95s = [float(np.mean(vals)) for vals in by_patient_hd95.values() if vals]
    mean_dice = float(np.mean(pat_dices)) if pat_dices else 0.0
    mean_hd95 = float(np.mean(pat_hd95s)) if pat_hd95s else 0.0

    res = (mean_dice, mean_hd95, empty_fp_count, harmed_tp)
    cache[sig_key] = res
    return res


def fit_3d_anatomical_postprocess_on_control_dev(
    cases: Iterable[dict[str, Any]],
    class_ids: Sequence[int] | None = None,
    class_id_to_name: dict[int, str] | None = None,
    *,
    dice_drop_tol: float = 0.001,
    sigma_candidates: Sequence[float] = (2.5, 3.0, 3.5),
    min_vox_quantiles: Sequence[float] = (0.05, 0.15, 0.25),
    max_workers: int | None = None,
) -> AnatomicalPostProcessPolicy:
    """
    Fit zero-retrain 3D anatomical prior + CC + empty-GT FP guard strictly on `control_dev`.
    Distances are computed strictly in voxel units (`spacing=(1.0, 1.0, 1.0)`).
    """
    case_list = [dict(c) for c in cases]
    if not case_list:
        return AnatomicalPostProcessPolicy(fitted_on="control_dev", distance_unit="voxels")

    gts: list[np.ndarray] = []
    preds: list[np.ndarray | None] = []
    patient_ids: list[str] = []

    for idx, item in enumerate(case_list):
        gt_arr = np.asarray(item["gt"])
        if gt_arr.ndim != 3:
            raise ValueError(f"Expected 3D ground-truth volume, got shape {gt_arr.shape}")
        pred_raw = item.get("pred")
        pred_arr: np.ndarray | None = None
        if pred_raw is not None:
            pred_arr = np.asarray(pred_raw)
            if pred_arr.shape != gt_arr.shape:
                raise ValueError(
                    f"Prediction shape {pred_arr.shape} mismatches GT shape {gt_arr.shape}"
                )
        gts.append(gt_arr)
        preds.append(pred_arr)
        patient_ids.append(str(item.get("patient_id") or item.get("case_id") or f"case_{idx}"))

    if class_ids is None:
        found: set[int] = set()
        for arr in gts:
            found.update(int(v) for v in np.unique(arr) if int(v) > 0)
        for arr in preds:
            if arr is not None:
                found.update(int(v) for v in np.unique(arr) if int(v) > 0)
        target_ids = sorted(found)
    else:
        target_ids = sorted({int(c) for c in class_ids if int(c) > 0})

    if not target_ids:
        return AnatomicalPostProcessPolicy(fitted_on="control_dev", distance_unit="voxels")

    name_map = dict(class_id_to_name or {})
    max_cid = max(target_ids)
    min_cid = min(target_ids)
    workers = resolve_eval_workers(max_workers, default_enabled=True)
    inner_kdtree_workers = 1 if workers > 1 else None

    def _find_case_boxes(
        pair: tuple[np.ndarray, np.ndarray | None],
    ) -> tuple[list[tuple[slice, slice, slice] | None] | None, list[tuple[slice, slice, slice] | None] | None]:
        gt_arr, pred_arr = pair
        use_gt_fo = (
            _HAS_SCIPY_LABEL
            and _scipy_find_objects is not None
            and min_cid >= 1
            and gt_arr.size > 0
            and np.issubdtype(gt_arr.dtype, np.integer)
            and int(np.min(gt_arr)) >= 0
        )
        gt_b = _scipy_find_objects(gt_arr, max_label=max_cid) if use_gt_fo else None  # type: ignore[arg-type]
        use_pred_fo = (
            pred_arr is not None
            and _HAS_SCIPY_LABEL
            and _scipy_find_objects is not None
            and min_cid >= 1
            and pred_arr.size > 0
            and np.issubdtype(pred_arr.dtype, np.integer)
            and int(np.min(pred_arr)) >= 0
        )
        pred_b = _scipy_find_objects(pred_arr, max_label=max_cid) if use_pred_fo else None  # type: ignore[arg-type]
        return gt_b, pred_b

    # Single scan per volume with scipy.ndimage.find_objects when labels are positive integers
    if workers > 1 and len(gts) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(gts))) as pool:
            box_pairs = list(pool.map(_find_case_boxes, zip(gts, preds)))
    else:
        box_pairs = [_find_case_boxes(pair) for pair in zip(gts, preds)]
    gt_boxes_by_case = [bp[0] for bp in box_pairs]
    pred_boxes_by_case = [bp[1] for bp in box_pairs]

    # 1. Pass over GT volumes for all classes to collect anatomical stats & select anchors
    gt_centroids_by_case: dict[int, dict[int, tuple[float, float, float]]] = {}
    gt_extents_by_case: dict[int, dict[int, tuple[float, float, float]]] = {}
    gt_summary_by_cid: dict[
        int,
        tuple[
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            float,
            float,
            int,
            int,
        ],
    ] = {}
    case_gt_info_by_cid: dict[
        int, list[tuple[int, np.ndarray, Any | None, tuple[slice, slice, slice] | None]]
    ] = {}

    def _collect_gt_class_stats(
        cid: int,
    ) -> tuple[
        int,
        dict[int, tuple[float, float, float]],
        dict[int, tuple[float, float, float]],
        tuple[
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            float,
            float,
            int,
            int,
        ],
        list[tuple[int, np.ndarray, Any | None, tuple[slice, slice, slice] | None]],
    ]:
        gt_centroids_norm: list[tuple[float, float, float]] = []
        gt_bbox_mins_norm: list[tuple[float, float, float]] = []
        gt_bbox_maxs_norm: list[tuple[float, float, float]] = []
        gt_volumes: list[int] = []
        case_gt_info: list[tuple[int, np.ndarray, Any | None, tuple[slice, slice, slice] | None]] = []
        cid_centroids: dict[int, tuple[float, float, float]] = {}
        cid_extents: dict[int, tuple[float, float, float]] = {}

        for case_idx, gt_arr in enumerate(gts):
            d, h, w = gt_arr.shape
            g_boxes = gt_boxes_by_case[case_idx]
            g_sl = g_boxes[cid - 1] if g_boxes is not None else _tight_bbox_3d(gt_arr == cid)
            if g_sl is None:
                case_gt_info.append((0, np.empty((0, 3), dtype=np.float64), None, None))
                continue

            gt_sub = gt_arr[g_sl] == cid
            zs, ys, xs = np.nonzero(gt_sub)
            g_cnt = int(zs.size)
            if g_cnt == 0:
                case_gt_info.append((0, np.empty((0, 3), dtype=np.float64), None, None))
                continue

            z0, y0, x0 = int(g_sl[0].start), int(g_sl[1].start), int(g_sl[2].start)
            c_norm_gt = (
                (float(z0) + float(zs.mean())) / float(d),
                (float(y0) + float(ys.mean())) / float(h),
                (float(x0) + float(xs.mean())) / float(w),
            )
            bb_min = (
                float(z0 + int(zs.min())) / float(d),
                float(y0 + int(ys.min())) / float(h),
                float(x0 + int(xs.min())) / float(w),
            )
            bb_max = (
                float(z0 + int(zs.max()) + 1) / float(d),
                float(y0 + int(ys.max()) + 1) / float(h),
                float(x0 + int(xs.max()) + 1) / float(w),
            )
            gt_centroids_norm.append(c_norm_gt)
            gt_bbox_mins_norm.append(bb_min)
            gt_bbox_maxs_norm.append(bb_max)
            gt_volumes.append(g_cnt)
            cid_centroids[case_idx] = c_norm_gt
            cid_extents[case_idx] = (
                bb_max[0] - bb_min[0],
                bb_max[1] - bb_min[1],
                bb_max[2] - bb_min[2],
            )

            gt_surf_pts = _extract_surface_coords_3d(gt_arr == cid, tight_sl=g_sl)
            gt_tree = (
                _scipy_cKDTree(gt_surf_pts, compact_nodes=False, balanced_tree=False)
                if (_HAS_SCIPY_SPATIAL and _scipy_cKDTree is not None and len(gt_surf_pts) > 0)
                else None
            )
            case_gt_info.append((g_cnt, gt_surf_pts, gt_tree, g_sl))

        n_gt_present = len(gt_volumes)
        if n_gt_present > 0:
            c_arr = np.asarray(gt_centroids_norm, dtype=np.float64)
            mean_c = tuple(float(v) for v in np.mean(c_arr, axis=0))
            std_c = tuple(float(v) for v in np.std(c_arr, axis=0))
            min_bb = tuple(float(v) for v in np.min(gt_bbox_mins_norm, axis=0))
            max_bb = tuple(float(v) for v in np.max(gt_bbox_maxs_norm, axis=0))
            p05_vox = float(np.percentile(gt_volumes, 5.0))
            med_vox = float(np.median(gt_volumes))
            min_gt_vox = int(min(gt_volumes))
        else:
            mean_c = (0.5, 0.5, 0.5)
            std_c = (0.0, 0.0, 0.0)
            min_bb = (0.0, 0.0, 0.0)
            max_bb = (1.0, 1.0, 1.0)
            p05_vox = 0.0
            med_vox = 0.0
            min_gt_vox = 0

        summary_tuple = (
            mean_c,  # type: ignore[arg-type]
            std_c,  # type: ignore[arg-type]
            min_bb,  # type: ignore[arg-type]
            max_bb,  # type: ignore[arg-type]
            p05_vox,
            med_vox,
            min_gt_vox,
            n_gt_present,
        )
        return cid, cid_centroids, cid_extents, summary_tuple, case_gt_info

    if workers > 1 and len(target_ids) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(target_ids))) as pool:
            gt_stats_rows = list(pool.map(_collect_gt_class_stats, target_ids))
    else:
        gt_stats_rows = [_collect_gt_class_stats(cid) for cid in target_ids]

    for cid, cid_centroids, cid_extents, summary_tuple, case_gt_info in sorted(
        gt_stats_rows, key=lambda row: row[0]
    ):
        gt_centroids_by_case[cid] = cid_centroids
        gt_extents_by_case[cid] = cid_extents
        gt_summary_by_cid[cid] = summary_tuple
        case_gt_info_by_cid[cid] = case_gt_info

    # Select anchor organs (preferring Liver/Spleen/Aorta when >=80% present, else top-3 largest >=80% present)
    n_cases = len(gts)
    eligible_anchors = [
        cid
        for cid in target_ids
        if gt_summary_by_cid[cid][7] > 0
        and float(gt_summary_by_cid[cid][7]) >= 0.8 * float(n_cases) - 1e-9
    ]
    preferred_anchors = [
        cid
        for pname in ("liver", "spleen", "aorta")
        for cid in eligible_anchors
        if str(name_map.get(cid, "")).strip().lower() == pname
    ]
    anchor_class_ids = (
        preferred_anchors
        if preferred_anchors
        else sorted(eligible_anchors, key=lambda c: (-gt_summary_by_cid[c][5], c))[:3]
    )
    anchor_mean_centroids_norm: dict[int, tuple[float, float, float]] = {
        aid: gt_summary_by_cid[aid][0] for aid in anchor_class_ids
    }
    anchor_std_centroids_norm: dict[int, tuple[float, float, float]] = {
        aid: gt_summary_by_cid[aid][1] for aid in anchor_class_ids
    }
    anchor_mean_bbox_extent_norm: dict[int, tuple[float, float, float]] = {}
    for aid in anchor_class_ids:
        ext_vals = list(gt_extents_by_case[aid].values())
        if ext_vals:
            anchor_mean_bbox_extent_norm[aid] = tuple(
                float(v) for v in np.mean(np.asarray(ext_vals, dtype=np.float64), axis=0)
            )  # type: ignore[assignment]

    anchor_id_set = {int(a) for a in anchor_class_ids}

    def _fit_single_class_prior(cid: int) -> tuple[int, AnatomicalClassPrior]:
        cname = str(name_map.get(cid, f"Class_{cid}"))
        mean_c, std_c, min_bb, max_bb, p05_vox, med_vox, min_gt_vox, n_gt_present = (
            gt_summary_by_cid[cid]
        )
        case_gt_info = case_gt_info_by_cid[cid]

        rel_anchor_id: int | None = None
        rel_mean_offset: tuple[float, float, float] | None = None
        rel_std_offset: tuple[float, float, float] | None = None
        # Anchor organs must never be gated relative to another (potentially smaller/cropped) anchor.
        if anchor_id_set and int(cid) not in anchor_id_set and n_gt_present > 0:
            cand_pairs: list[tuple[tuple[int, float, int], int, list[int]]] = []
            for aid in anchor_class_ids:
                if aid == cid:
                    continue
                common = [k for k in gt_centroids_by_case[cid] if k in gt_centroids_by_case[aid]]
                if common:
                    cand_pairs.append(
                        ((len(common), float(gt_summary_by_cid[aid][5]), -aid), aid, common)
                    )
            if cand_pairs:
                cand_pairs.sort(key=lambda item: item[0], reverse=True)
                _, rel_anchor_id, common_cases = cand_pairs[0]
                rel_vecs = [
                    tuple(
                        (gt_centroids_by_case[cid][k][ax] - gt_centroids_by_case[rel_anchor_id][k][ax])
                        / max(
                            float(gt_extents_by_case[rel_anchor_id][k][ax]),
                            _MIN_CENTROID_SIGMA_SCALE,
                        )
                        for ax in range(3)
                    )
                    for k in common_cases
                ]
                rel_arr = np.asarray(rel_vecs, dtype=np.float64)
                rel_mean_offset = tuple(float(v) for v in np.mean(rel_arr, axis=0))  # type: ignore[assignment]
                rel_std_offset = tuple(float(v) for v in np.std(rel_arr, axis=0))  # type: ignore[assignment]

        # 2. Precompute predicted connected components & surface distances once per case
        precomputed: list[_PrecomputedClassCase] = []
        empty_gt_fp_totals: list[int] = []
        empty_gt_fp_comp_sizes: list[int] = []

        for case_idx, (gt_arr, pred_arr, pid) in enumerate(zip(gts, preds, patient_ids)):
            d, h, w = gt_arr.shape
            max_diag = float(math.sqrt(float(d * d + h * h + w * w)))
            g_cnt, gt_surf_pts, gt_tree, _ = case_gt_info[case_idx]

            if pred_arr is None:
                precomputed.append(
                    _PrecomputedClassCase(
                        patient_id=pid,
                        gt_cnt=g_cnt,
                        max_diag=max_diag,
                        components=[],
                        raw_tp=0,
                    )
                )
                continue

            p_boxes = pred_boxes_by_case[case_idx]
            p_sl = p_boxes[cid - 1] if p_boxes is not None else _tight_bbox_3d(pred_arr == cid)
            if p_sl is None:
                precomputed.append(
                    _PrecomputedClassCase(
                        patient_id=pid,
                        gt_cnt=g_cnt,
                        max_diag=max_diag,
                        components=[],
                        raw_tp=0,
                    )
                )
                continue

            p_sub = pred_arr[p_sl] == cid
            if not p_sub.any():
                precomputed.append(
                    _PrecomputedClassCase(
                        patient_id=pid,
                        gt_cnt=g_cnt,
                        max_diag=max_diag,
                        components=[],
                        raw_tp=0,
                    )
                )
                continue

            labeled, num_features = _label_connected_components(p_sub)
            zs, ys, xs = np.nonzero(labeled)
            lbls = labeled[zs, ys, xs]
            counts = np.bincount(lbls, minlength=num_features + 1)
            sum_z = np.bincount(lbls, weights=zs.astype(np.float64), minlength=num_features + 1)
            sum_y = np.bincount(lbls, weights=ys.astype(np.float64), minlength=num_features + 1)
            sum_x = np.bincount(lbls, weights=xs.astype(np.float64), minlength=num_features + 1)

            if g_cnt > 0:
                gt_sub_mask = gt_arr[p_sl] == cid
                gt_hit = gt_sub_mask & (labeled > 0)
                tp_counts = np.bincount(labeled[gt_hit], minlength=num_features + 1)
            else:
                tp_counts = np.zeros(num_features + 1, dtype=np.int64)

            comp_boxes = (
                _scipy_find_objects(labeled, max_label=num_features)
                if (_HAS_SCIPY_LABEL and _scipy_find_objects is not None and num_features > 0)
                else None
            )

            pz0, py0, px0 = int(p_sl[0].start), int(p_sl[1].start), int(p_sl[2].start)
            comps: list[_PrecomputedComponent] = []
            raw_tp = 0

            for k in range(1, num_features + 1):
                vox = int(counts[k])
                if vox <= 0:
                    continue
                cz_n = (float(pz0) + float(sum_z[k]) / float(vox)) / float(d)
                cy_n = (float(py0) + float(sum_y[k]) / float(vox)) / float(h)
                cx_n = (float(px0) + float(sum_x[k]) / float(vox)) / float(w)
                c_norm = (cz_n, cy_n, cx_n)
                dist_sig = _centroid_sigma_distance(c_norm, mean_c, std_c) if n_gt_present > 0 else 0.0
                tp_k = int(tp_counts[k])
                raw_tp += tp_k

                if g_cnt > 0 and len(gt_surf_pts) > 0:
                    c_sl = comp_boxes[k - 1] if comp_boxes is not None else None
                    if c_sl is not None:
                        c_pad_sl = _pad_slice_3d(c_sl, labeled.shape, pad=1)  # type: ignore[arg-type]
                        c_mask_sub = labeled[c_pad_sl] == k
                        c_surf_pts = _extract_surface_coords_3d(
                            c_mask_sub,
                            tight_sl=(
                                slice(0, c_mask_sub.shape[0]),
                                slice(0, c_mask_sub.shape[1]),
                                slice(0, c_mask_sub.shape[2]),
                            ),
                            offset_zyx=(
                                pz0 + int(c_pad_sl[0].start),
                                py0 + int(c_pad_sl[1].start),
                                px0 + int(c_pad_sl[2].start),
                            ),
                        )
                    else:
                        c_surf_pts = _extract_surface_coords_3d(
                            labeled == k,
                            offset_zyx=(pz0, py0, px0),
                        )
                    d_p2g = _point_set_nearest_dists(
                        c_surf_pts, gt_surf_pts, dst_tree=gt_tree, workers=inner_kdtree_workers
                    )
                    d_g2p = _point_set_nearest_dists(
                        gt_surf_pts, c_surf_pts, workers=inner_kdtree_workers
                    )
                else:
                    d_p2g = np.empty(0, dtype=np.float64)
                    d_g2p = np.empty(0, dtype=np.float64)

                comps.append(
                    _PrecomputedComponent(
                        label_id=k,
                        voxels=vox,
                        centroid_norm=c_norm,
                        tp=tp_k,
                        dist_sigma=dist_sig,
                        d_p2g=d_p2g,
                        d_g2p=d_g2p,
                    )
                )

            if g_cnt == 0 and comps:
                empty_gt_fp_totals.append(sum(c.voxels for c in comps))
                empty_gt_fp_comp_sizes.extend(c.voxels for c in comps)

            precomputed.append(
                _PrecomputedClassCase(
                    patient_id=pid,
                    gt_cnt=g_cnt,
                    max_diag=max_diag,
                    components=comps,
                    raw_tp=raw_tp,
                )
            )

        eval_cache: dict[tuple[tuple[int, ...], ...], tuple[float, float, int, bool]] = {}
        raw_dice, raw_hd95, raw_empty_fp, _ = _evaluate_candidate_on_precomputed(
            precomputed,
            enable_lcc=False,
            max_sigma=None,
            min_comp_vox=1,
            empty_gt_min_vox=0,
            cache=eval_cache,
        )

        # 3. Build candidate rules and evaluate on control_dev
        sigma_cands: list[float | None] = [None]
        if n_gt_present > 0:
            for s in sorted({float(v) for v in sigma_candidates if float(v) > 0.0}, reverse=True):
                sigma_cands.append(s)

        comp_vox_set: set[int] = {1}
        if p05_vox > 0.0:
            for q in min_vox_quantiles:
                val = max(2, int(round(float(q) * p05_vox)))
                if min_gt_vox <= 0 or val < min_gt_vox:
                    comp_vox_set.add(val)
        comp_vox_cands = sorted(comp_vox_set)

        empty_vox_quantile_set: set[int] = set()
        if p05_vox > 0.0:
            for q in min_vox_quantiles:
                val = max(2, int(round(float(q) * p05_vox)))
                if min_gt_vox <= 0 or val < int(0.8 * min_gt_vox):
                    empty_vox_quantile_set.add(val)
        if med_vox > 0.0:
            for q in min_vox_quantiles:
                val = max(2, int(round(float(q) * med_vox)))
                if min_gt_vox <= 0 or val < int(0.8 * min_gt_vox):
                    empty_vox_quantile_set.add(val)

        empty_vox_cands: list[int] = [0] + sorted(empty_vox_quantile_set)
        if n_gt_present > 0 and empty_gt_fp_totals:
            max_safe_fp = max(empty_gt_fp_totals) + 1
            if max_safe_fp not in empty_vox_cands and max_safe_fp < int(0.5 * max(1, min_gt_vox)):
                empty_vox_cands.append(max_safe_fp)

        qualifying: list[tuple[tuple[Any, ...], bool, float | None, int, int, float, float]] = []
        if n_gt_present > 0:
            for enable_lcc in (False, True):
                for max_sig in sigma_cands:
                    for min_cv in comp_vox_cands:
                        for empty_mv in empty_vox_cands:
                            if (
                                (not enable_lcc)
                                and (max_sig is None)
                                and (min_cv <= 1)
                                and (empty_mv <= 0)
                            ):
                                continue
                            c_dice, c_hd95, c_empty_fp, harmed_tp = _evaluate_candidate_on_precomputed(
                                precomputed,
                                enable_lcc=enable_lcc,
                                max_sigma=max_sig,
                                min_comp_vox=min_cv,
                                empty_gt_min_vox=empty_mv,
                                cache=eval_cache,
                            )
                            if harmed_tp:
                                continue
                            if c_dice < raw_dice - float(dice_drop_tol):
                                continue
                            hd95_improved = (raw_hd95 - c_hd95) >= 0.5
                            dice_improved = (c_dice - raw_dice) >= 1e-4
                            empty_fp_improved = c_empty_fp < raw_empty_fp
                            if not (hd95_improved or dice_improved or empty_fp_improved):
                                continue

                            # Prioritize quantile thresholds over tiny raw fp+1 fallback when tied,
                            # and prefer wider margins / simpler rules.
                            is_fallback_empty = (
                                1 if (empty_mv > 0 and empty_mv not in empty_vox_quantile_set) else 0
                            )
                            sigma_pref = (
                                (0 if max_sig is not None else 1)
                                if n_gt_present >= 4
                                else (0 if max_sig is None else 1)
                            )
                            rank_key = (
                                round(c_hd95),
                                -round(c_dice, 5),
                                c_hd95,
                                -c_dice,
                                0 if not enable_lcc else 1,
                                sigma_pref,
                                -(float(max_sig) if max_sig is not None else 0.0),
                                is_fallback_empty,
                                int(min_cv),
                                int(empty_mv),
                            )
                            qualifying.append(
                                (rank_key, enable_lcc, max_sig, min_cv, empty_mv, c_dice, c_hd95)
                            )

        if qualifying:
            qualifying.sort(key=lambda item: item[0])
            _, best_lcc, best_sig, best_min_cv, best_empty_mv, best_dice, best_hd95 = qualifying[0]
        else:
            best_lcc = False
            best_sig = None
            best_min_cv = 1
            best_empty_mv = 0
            best_dice = raw_dice
            best_hd95 = raw_hd95

        prior_obj = AnatomicalClassPrior(
            class_id=int(cid),
            class_name=cname,
            mean_centroid_norm=mean_c,  # type: ignore[arg-type]
            std_centroid_norm=std_c,  # type: ignore[arg-type]
            min_bbox_norm=min_bb,  # type: ignore[arg-type]
            max_bbox_norm=max_bb,  # type: ignore[arg-type]
            p05_voxels=p05_vox,
            median_voxels=med_vox,
            enable_lcc=bool(best_lcc),
            max_centroid_dist_sigma=best_sig,
            min_component_voxels=int(best_min_cv),
            empty_gt_min_voxels=int(best_empty_mv),
            dev_dice_before=float(raw_dice),
            dev_dice_after=float(best_dice),
            dev_hd95_before=float(raw_hd95),
            dev_hd95_after=float(best_hd95),
            rel_anchor_id=rel_anchor_id,
            rel_mean_offset=rel_mean_offset,
            rel_std_offset=rel_std_offset,
        )
        return int(cid), prior_obj

    if workers > 1 and len(target_ids) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(target_ids))) as pool:
            fitted_priors = list(pool.map(_fit_single_class_prior, target_ids))
    else:
        fitted_priors = [_fit_single_class_prior(cid) for cid in target_ids]

    priors: dict[int, AnatomicalClassPrior] = {
        cid: prior_obj for cid, prior_obj in sorted(fitted_priors, key=lambda kv: kv[0])
    }

    return AnatomicalPostProcessPolicy(
        fitted_on="control_dev",
        priors=priors,
        distance_unit="voxels",
        anchor_class_ids=anchor_class_ids,
        anchor_mean_centroids_norm=anchor_mean_centroids_norm,
        anchor_std_centroids_norm=anchor_std_centroids_norm,
        anchor_mean_bbox_extent_norm=anchor_mean_bbox_extent_norm,
        fov_shift_sigma_threshold=2.0,
    )


def apply_3d_anatomical_postprocess_to_pred(
    pred: np.ndarray,
    policy: AnatomicalPostProcessPolicy,
) -> np.ndarray:
    """
    Apply a fitted `AnatomicalPostProcessPolicy` to a single 3D `(D, H, W)` integer label map:
    - Label-free FOV shift self-check using largest-CC predicted anchor centroids vs source stats.
    - Step A: Drop components smaller than `min_component_voxels` OR with centroid sigma distance
      exceeding `max_centroid_dist_sigma` (absolute volume centroid when `fov_shifted == False`;
      under `fov_shifted == True`, skip centroid-sigma rejection on anchor organs and use stabilized
      anchor-relative offset for non-anchor organs, with smooth fallback if anchor absent).
    - Step B: If `effective_enable_lcc` (`prior.enable_lcc` or `fov_shifted` with spatial gating),
      keep only the largest valid component.
    - Step C: If `empty_gt_min_voxels > 0` and total surviving voxels < `empty_gt_min_voxels`,
      zero out the class.
    """
    arr = np.asarray(pred)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D prediction array, got shape {arr.shape}")

    out = np.array(arr, copy=True)
    if not policy.priors:
        return out

    active_priors = [
        (int(cid), prior)
        for cid, prior in sorted(policy.priors.items())
        if int(cid) > 0 and prior.is_active()
    ]
    if not active_priors:
        return out

    d, h, w = out.shape
    pred_boxes = None
    scan_cids = [cid for cid, _ in active_priors] + [
        int(aid) for aid in (policy.anchor_class_ids or []) if int(aid) > 0
    ]
    min_cid = min(scan_cids)
    max_cid = max(scan_cids)
    if (
        _HAS_SCIPY_LABEL
        and _scipy_find_objects is not None
        and min_cid >= 1
        and out.size > 0
        and np.issubdtype(out.dtype, np.integer)
        and int(np.min(out)) >= 0
    ):
        pred_boxes = _scipy_find_objects(out, max_label=max_cid)

    # Detect predicted largest-CC anchor centroids/extents and check label-free z-axis FOV shift
    detected_anchors: dict[int, tuple[tuple[float, float, float], tuple[float, float, float]]] = {}
    z_shift_sigs: list[float] = []
    if policy.anchor_class_ids and policy.anchor_mean_centroids_norm:
        for aid_raw in policy.anchor_class_ids:
            aid = int(aid_raw)
            if aid <= 0:
                continue
            a_sl = (
                pred_boxes[aid - 1]
                if (pred_boxes is not None and 1 <= aid <= len(pred_boxes))
                else _tight_bbox_3d(out == aid)
            )
            if a_sl is None:
                continue
            a_mask_sub = out[a_sl] == aid
            if not a_mask_sub.any():
                continue
            a_labeled, a_num = _label_connected_components(a_mask_sub)
            if a_num <= 0:
                continue
            azs, ays, axs = np.nonzero(a_labeled)
            albls = a_labeled[azs, ays, axs]
            acounts = np.bincount(albls, minlength=a_num + 1)
            best_a_lbl = int(np.argmax(acounts[1:]) + 1)
            best_a_vox = int(acounts[best_a_lbl])
            anc_prior = policy.priors.get(aid)
            min_anc_vox = (
                max(1, int(0.05 * float(anc_prior.median_voxels)))
                if (anc_prior is not None and float(anc_prior.median_voxels) > 0.0)
                else 1
            )
            if best_a_vox < min_anc_vox:
                continue
            sel = albls == best_a_lbl
            cz_sub = azs[sel]
            cy_sub = ays[sel]
            cx_sub = axs[sel]
            az0, ay0, ax0 = int(a_sl[0].start), int(a_sl[1].start), int(a_sl[2].start)
            anc_c = (
                (float(az0) + float(cz_sub.mean())) / float(d),
                (float(ay0) + float(cy_sub.mean())) / float(h),
                (float(ax0) + float(cx_sub.mean())) / float(w),
            )
            anc_ext = (
                float(int(cz_sub.max()) - int(cz_sub.min()) + 1) / float(d),
                float(int(cy_sub.max()) - int(cy_sub.min()) + 1) / float(h),
                float(int(cx_sub.max()) - int(cx_sub.min()) + 1) / float(w),
            )
            detected_anchors[aid] = (anc_c, anc_ext)
            if aid in policy.anchor_mean_centroids_norm:
                src_z = float(policy.anchor_mean_centroids_norm[aid][0])
                src_z_std = float((policy.anchor_std_centroids_norm.get(aid) or (0.0, 0.0, 0.0))[0])
                z_shift_sigs.append(
                    abs(float(anc_c[0]) - src_z) / max(src_z_std, _MIN_CENTROID_SIGMA_SCALE)
                )

    fov_shifted = bool(
        z_shift_sigs
        and (sum(z_shift_sigs) / float(len(z_shift_sigs))) > float(policy.fov_shift_sigma_threshold)
    )
    anchor_id_set = {int(a) for a in (policy.anchor_class_ids or ())}

    for cid, prior in active_priors:
        p_sl = pred_boxes[cid - 1] if pred_boxes is not None else _tight_bbox_3d(out == cid)
        if p_sl is None:
            continue

        out_sub = out[p_sl]
        mask_sub = out_sub == cid
        if not mask_sub.any():
            continue

        labeled, num_features = _label_connected_components(mask_sub)
        if num_features <= 0:
            continue

        zs, ys, xs = np.nonzero(labeled)
        lbls = labeled[zs, ys, xs]
        counts = np.bincount(lbls, minlength=num_features + 1)
        sum_z = np.bincount(lbls, weights=zs.astype(np.float64), minlength=num_features + 1)
        sum_y = np.bincount(lbls, weights=ys.astype(np.float64), minlength=num_features + 1)
        sum_x = np.bincount(lbls, weights=xs.astype(np.float64), minlength=num_features + 1)

        pz0, py0, px0 = int(p_sl[0].start), int(p_sl[1].start), int(p_sl[2].start)
        min_comp_vox = max(1, int(prior.min_component_voxels))
        max_sig = prior.max_centroid_dist_sigma

        # Step A: size + anatomical centroid sigma gating (absolute vs stabilized anchor-relative under FOV shift)
        valid_labels: list[tuple[int, int]] = []
        for lbl in range(1, num_features + 1):
            vox = int(counts[lbl])
            if vox < min_comp_vox:
                continue
            if max_sig is not None and not (fov_shifted and cid in anchor_id_set):
                c_norm = (
                    (float(pz0) + float(sum_z[lbl]) / float(vox)) / float(d),
                    (float(py0) + float(sum_y[lbl]) / float(vox)) / float(h),
                    (float(px0) + float(sum_x[lbl]) / float(vox)) / float(w),
                )
                if not fov_shifted:
                    dist_sig = _centroid_sigma_distance(
                        c_norm, prior.mean_centroid_norm, prior.std_centroid_norm
                    )
                    if dist_sig > float(max_sig):
                        continue
                elif (
                    prior.rel_anchor_id is not None
                    and int(prior.rel_anchor_id) in detected_anchors
                    and prior.rel_mean_offset is not None
                    and prior.rel_std_offset is not None
                ):
                    rel_aid = int(prior.rel_anchor_id)
                    anc_c, anc_ext = detected_anchors[rel_aid]
                    src_anc_ext = (
                        policy.anchor_mean_bbox_extent_norm.get(rel_aid)
                        if policy.anchor_mean_bbox_extent_norm
                        else None
                    )
                    rel_offset_vals = [
                        (c_norm[ax] - anc_c[ax])
                        / max(
                            float(anc_ext[ax]),
                            0.5 * float(src_anc_ext[ax]) if src_anc_ext is not None else 0.0,
                            _MIN_CENTROID_SIGMA_SCALE,
                        )
                        for ax in range(3)
                    ]
                    rel_offset = (rel_offset_vals[0], rel_offset_vals[1], rel_offset_vals[2])
                    dist_sig = _centroid_sigma_distance(
                        rel_offset, prior.rel_mean_offset, prior.rel_std_offset
                    )
                    if dist_sig > float(max_sig):
                        continue
            valid_labels.append((lbl, vox))

        if not valid_labels:
            out_sub[mask_sub] = 0
            continue

        # Step B: Keep largest valid component when enable_lcc is True (or FOV-shift fallback for spatially gated classes)
        effective_enable_lcc = bool(prior.enable_lcc) or (
            fov_shifted and prior.max_centroid_dist_sigma is not None
        )
        if effective_enable_lcc and len(valid_labels) > 1:
            best_lbl, best_vox = max(valid_labels, key=lambda item: (item[1], -item[0]))
            valid_labels = [(best_lbl, best_vox)]

        # Step C: Empty-GT total surviving voxel floor
        total_surviving = sum(vox for _, vox in valid_labels)
        if int(prior.empty_gt_min_voxels) > 0 and total_surviving < int(prior.empty_gt_min_voxels):
            out_sub[mask_sub] = 0
            continue

        if len(valid_labels) < num_features:
            keep_set = {lbl for lbl, _ in valid_labels}
            keep_lut = np.zeros(num_features + 1, dtype=bool)
            for lbl in keep_set:
                keep_lut[lbl] = True
            drop_mask = mask_sub & (~keep_lut[labeled])
            out_sub[drop_mask] = 0

    return out


def iter_3d_anatomical_postprocess_cases(
    cases: Iterable[dict[str, Any]],
    policy: AnatomicalPostProcessPolicy,
    max_workers: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Lazily apply `AnatomicalPostProcessPolicy` across cases in strict input order via bounded-window threads."""
    workers = resolve_eval_workers(max_workers, default_enabled=True)
    if isinstance(cases, Sequence) and len(cases) <= 1:
        workers = 1
    if not any(prior.is_active() for prior in policy.priors.values()):
        workers = 1

    def _apply_one(item: dict[str, Any]) -> dict[str, Any]:
        copied = dict(item)
        pred = copied.get("pred")
        if pred is not None:
            copied["pred"] = apply_3d_anatomical_postprocess_to_pred(pred, policy)
        return copied

    return bounded_window_map(
        cases,
        _apply_one,
        max_workers=workers,
        max_in_flight=(workers * 2) if workers > 1 else 1,
    )


def apply_3d_anatomical_postprocess_to_cases(
    cases: Iterable[dict[str, Any]],
    policy: AnatomicalPostProcessPolicy,
    max_workers: int | None = None,
) -> list[dict[str, Any]]:
    """Apply a fitted `AnatomicalPostProcessPolicy` across an iterable of 3D evaluation case dicts."""
    return list(
        iter_3d_anatomical_postprocess_cases(
            cases,
            policy,
            max_workers=max_workers,
        )
    )
