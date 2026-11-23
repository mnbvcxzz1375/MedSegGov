"""Spacing-aware 2D/3D medical segmentation evaluation engine with strict empty-GT handling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from medagent.runtime_threads import bounded_window_map, resolve_eval_workers
from medagent.schemas import EvaluationProtocol

try:
    from scipy.ndimage import find_objects
    from scipy.spatial import cKDTree

    _HAS_SCIPY = True
except ImportError:  # pragma: no cover - pure NumPy fallback verified locally
    _HAS_SCIPY = False


class MissingOrCorruptPredictionError(RuntimeError):
    """Raised when a prediction file or array is missing, mismatched, or unreadable."""


@dataclass(frozen=True)
class CaseClassMetric:
    case_id: str
    patient_id: str
    class_name: str
    status: str  # normal | both_empty | fp_on_empty_gt | fn_empty_pred | all_ignored
    dice: float | None
    hd95_mm: float | None
    nsd_mm: float | None
    fp: int
    fn: int
    tp: int
    precision: float | None
    recall: float | None
    boundary_fp_ratio: float
    boundary_fn_ratio: float


def _resolve_spacing(
    spacing_mm: Sequence[float] | None,
    ndim: int,
) -> tuple[float, ...]:
    """Resolve `spacing_mm` to `ndim` dimensions (2D accepts 2-tuple or last 2 of 3-tuple)."""
    if ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D array, got ndim={ndim}")
    if spacing_mm is None:
        return (1.0,) * ndim
    sp = tuple(float(v) for v in spacing_mm)
    if ndim == 2:
        if len(sp) == 2:
            return sp
        if len(sp) == 3:
            return (sp[-2], sp[-1])
        raise ValueError(f"Expected 2- or 3-element spacing_mm for 2D array, got {sp}")
    if len(sp) != 3:
        raise ValueError(f"Expected 3-element spacing_mm for 3D array, got {sp}")
    return sp


def _erode_2d_4conn(mask: np.ndarray) -> np.ndarray:
    """Fast 4-connected binary 2D erosion with border_value=0 (bit-exact with SciPy)."""
    h, w = mask.shape
    out = np.zeros((h, w), dtype=bool)
    if h < 3 or w < 3:
        return out
    out[1:-1, 1:-1] = (
        mask[1:-1, 1:-1]
        & mask[:-2, 1:-1]
        & mask[2:, 1:-1]
        & mask[1:-1, :-2]
        & mask[1:-1, 2:]
    )
    return out


def _dilate_2d_n_steps(mask: np.ndarray, steps: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(steps):
        padded = np.pad(out, pad_width=1, mode="constant", constant_values=False)
        out = (
            padded[1:-1, 1:-1]
            | padded[:-2, 1:-1]
            | padded[2:, 1:-1]
            | padded[1:-1, :-2]
            | padded[1:-1, 2:]
        )
    return out


def _crop_to_union_bbox_2d(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    pad: int,
) -> tuple[slice, slice]:
    """Compute tight 2D slice around non-empty union of pred_mask and gt_mask with safety padding."""
    union = pred_mask | gt_mask
    ys = np.flatnonzero(union.any(axis=1))
    xs = np.flatnonzero(union.any(axis=0))
    p = max(0, int(pad))
    h, w = union.shape
    return (
        slice(max(0, int(ys[0]) - p), min(h, int(ys[-1]) + 1 + p)),
        slice(max(0, int(xs[0]) - p), min(w, int(xs[-1]) + 1 + p)),
    )


def _pad_union_slices_2d(
    sl_a: tuple[slice, slice],
    sl_b: tuple[slice, slice],
    shape: tuple[int, int],
    pad: int,
) -> tuple[slice, slice]:
    """Compute padded union 2D slice of two object bounding slices, clamped to shape."""
    p = max(0, int(pad))
    return tuple(
        slice(
            max(0, min(sl_a[axis].start, sl_b[axis].start) - p),
            min(shape[axis], max(sl_a[axis].stop, sl_b[axis].stop) + p),
        )
        for axis in range(2)
    )  # type: ignore[return-value]


def _erode_3d_6conn(mask: np.ndarray) -> np.ndarray:
    """Fast 6-connected binary erosion with border_value=0 (bit-exact with SciPy)."""
    d, h, w = mask.shape
    out = np.zeros((d, h, w), dtype=bool)
    if d < 3 or h < 3 or w < 3:
        return out
    out[1:-1, 1:-1, 1:-1] = (
        mask[1:-1, 1:-1, 1:-1]
        & mask[:-2, 1:-1, 1:-1]
        & mask[2:, 1:-1, 1:-1]
        & mask[1:-1, :-2, 1:-1]
        & mask[1:-1, 2:, 1:-1]
        & mask[1:-1, 1:-1, :-2]
        & mask[1:-1, 1:-1, 2:]
    )
    return out


def _dilate_3d_n_steps(mask: np.ndarray, steps: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(steps):
        padded = np.pad(out, pad_width=1, mode="constant", constant_values=False)
        out = (
            padded[1:-1, 1:-1, 1:-1]
            | padded[:-2, 1:-1, 1:-1]
            | padded[2:, 1:-1, 1:-1]
            | padded[1:-1, :-2, 1:-1]
            | padded[1:-1, 2:, 1:-1]
            | padded[1:-1, 1:-1, :-2]
            | padded[1:-1, 1:-1, 2:]
        )
    return out


def _crop_to_union_bbox(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    pad: int,
) -> tuple[slice, slice, slice]:
    """Compute tight 3D slice around non-empty union of pred_mask and gt_mask with safety padding."""
    union = pred_mask | gt_mask
    zs = np.flatnonzero(union.any(axis=(1, 2)))
    ys = np.flatnonzero(union.any(axis=(0, 2)))
    xs = np.flatnonzero(union.any(axis=(0, 1)))
    p = max(0, int(pad))
    d, h, w = union.shape
    return (
        slice(max(0, int(zs[0]) - p), min(d, int(zs[-1]) + 1 + p)),
        slice(max(0, int(ys[0]) - p), min(h, int(ys[-1]) + 1 + p)),
        slice(max(0, int(xs[0]) - p), min(w, int(xs[-1]) + 1 + p)),
    )


def _pad_union_slices(
    sl_a: tuple[slice, slice, slice],
    sl_b: tuple[slice, slice, slice],
    shape: tuple[int, int, int],
    pad: int,
) -> tuple[slice, slice, slice]:
    """Compute padded union 3D slice of two object bounding slices, clamped to shape."""
    p = max(0, int(pad))
    return tuple(
        slice(
            max(0, min(sl_a[axis].start, sl_b[axis].start) - p),
            min(shape[axis], max(sl_a[axis].stop, sl_b[axis].stop) + p),
        )
        for axis in range(3)
    )  # type: ignore[return-value]


def _surface_distances_from_surfs(
    pred_surf: np.ndarray,
    gt_surf: np.ndarray,
    spacing_mm: Sequence[float],
    surface_workers: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute directional surface distances from already-eroded boolean surface masks."""
    if not pred_surf.any() or not gt_surf.any():
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    sp = np.asarray(spacing_mm, dtype=np.float64)
    p_coords = np.argwhere(pred_surf).astype(np.float64) * sp
    g_coords = np.argwhere(gt_surf).astype(np.float64) * sp

    if _HAS_SCIPY:
        if max(len(p_coords), len(g_coords)) <= 2048:
            workers = 1
        elif surface_workers is not None:
            workers = max(1, int(surface_workers))
        else:
            workers = 4
        d_p2g = cKDTree(g_coords, compact_nodes=False, balanced_tree=False).query(
            p_coords, k=1, workers=workers
        )[0]
        d_g2p = cKDTree(p_coords, compact_nodes=False, balanced_tree=False).query(
            g_coords, k=1, workers=workers
        )[0]
        return np.asarray(d_p2g, dtype=np.float64), np.asarray(d_g2p, dtype=np.float64)

    # Chunked Euclidean distance for memory safety in pure NumPy fallback
    d_p2g = _min_pairwise_dists(p_coords, g_coords)
    d_g2p = _min_pairwise_dists(g_coords, p_coords)
    return d_p2g, d_g2p


def _surface_distances(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    spacing_mm: Sequence[float],
    pad_voxels: int = 4,
    surface_workers: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute directional surface distances (pred->gt, gt->pred) using union-bbox crop + cKDTree."""
    if not pred_mask.any() or not gt_mask.any():
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    if pred_mask.ndim != gt_mask.ndim or pred_mask.ndim not in (2, 3):
        raise ValueError(
            f"Expected matching 2D or 3D masks, got pred={pred_mask.shape}, gt={gt_mask.shape}"
        )

    sp = _resolve_spacing(spacing_mm, pred_mask.ndim)
    pad = max(2, int(pad_voxels))
    if pred_mask.ndim == 2:
        sl2 = _crop_to_union_bbox_2d(pred_mask, gt_mask, pad=pad)
        pred_sub = pred_mask[sl2]
        gt_sub = gt_mask[sl2]
        pred_surf = pred_sub ^ _erode_2d_4conn(pred_sub)
        gt_surf = gt_sub ^ _erode_2d_4conn(gt_sub)
    else:
        sl3 = _crop_to_union_bbox(pred_mask, gt_mask, pad=pad)
        pred_sub = pred_mask[sl3]
        gt_sub = gt_mask[sl3]
        pred_surf = pred_sub ^ _erode_3d_6conn(pred_sub)
        gt_surf = gt_sub ^ _erode_3d_6conn(gt_sub)
    return _surface_distances_from_surfs(
        pred_surf, gt_surf, sp, surface_workers=surface_workers
    )


def _min_pairwise_dists(a: np.ndarray, b: np.ndarray, chunk_size: int = 512) -> np.ndarray:
    mins = np.empty(len(a), dtype=np.float64)
    for start in range(0, len(a), chunk_size):
        sub = a[start : start + chunk_size]
        diff = sub[:, None, :] - b[None, :, :]
        mins[start : start + chunk_size] = np.sqrt(np.sum(diff * diff, axis=-1)).min(axis=1)
    return mins


def _validate_case_arrays(case_id: str, pred: np.ndarray | None, gt: np.ndarray) -> np.ndarray:
    if pred is None:
        raise MissingOrCorruptPredictionError(f"Prediction missing for case '{case_id}'")
    if gt.ndim not in (2, 3) or pred.ndim != gt.ndim:
        raise MissingOrCorruptPredictionError(
            f"Unsupported dimensionality for case '{case_id}': pred={pred.shape}, gt={gt.shape}"
        )
    if pred.shape != gt.shape:
        raise MissingOrCorruptPredictionError(
            f"Shape mismatch for case '{case_id}': pred={pred.shape}, gt={gt.shape}"
        )
    if np.issubdtype(pred.dtype, np.floating) and np.isnan(pred).any():
        raise MissingOrCorruptPredictionError(f"NaN detected in prediction for case '{case_id}'")
    return pred


def _score_empty_status(
    case_id: str,
    patient_id: str,
    class_name: str,
    gt_empty: bool,
    pred_empty: bool,
    fp: int,
    fn: int,
    max_diag_mm: float,
    protocol: EvaluationProtocol,
) -> CaseClassMetric:
    if gt_empty and pred_empty:
        dice_val = 1.0 if protocol.empty_gt_rules.both_empty == "perfect_score_1.0" else None
        return CaseClassMetric(
            case_id=case_id,
            patient_id=patient_id,
            class_name=class_name,
            status="both_empty",
            dice=dice_val,
            hd95_mm=0.0 if dice_val == 1.0 else None,
            nsd_mm=1.0 if dice_val == 1.0 else None,
            fp=0,
            fn=0,
            tp=0,
            precision=dice_val,
            recall=dice_val,
            boundary_fp_ratio=0.0,
            boundary_fn_ratio=0.0,
        )
    if gt_empty:
        return CaseClassMetric(
            case_id=case_id,
            patient_id=patient_id,
            class_name=class_name,
            status="fp_on_empty_gt",
            dice=0.0,
            hd95_mm=max_diag_mm,
            nsd_mm=0.0,
            fp=fp,
            fn=0,
            tp=0,
            precision=0.0,
            recall=None,
            boundary_fp_ratio=0.0,
            boundary_fn_ratio=0.0,
        )
    return CaseClassMetric(
        case_id=case_id,
        patient_id=patient_id,
        class_name=class_name,
        status="fn_empty_pred",
        dice=0.0,
        hd95_mm=max_diag_mm,
        nsd_mm=0.0,
        fp=0,
        fn=fn,
        tp=0,
        precision=None,
        recall=0.0,
        boundary_fp_ratio=0.0,
        boundary_fn_ratio=0.0,
    )


def _score_nonempty_cropped(
    case_id: str,
    patient_id: str,
    class_name: str,
    pred_sub: np.ndarray,
    gt_sub: np.ndarray,
    spacing_mm: Sequence[float],
    max_diag_mm: float,
    protocol: EvaluationProtocol,
    include_surface_metrics: bool = True,
    surface_workers: int | None = None,
) -> CaseClassMetric:
    pred_cnt = int(np.count_nonzero(pred_sub))
    gt_cnt = int(np.count_nonzero(gt_sub))
    tp = int(np.count_nonzero(pred_sub & gt_sub))
    fp = pred_cnt - tp
    fn = gt_cnt - tp

    dice = (2.0 * tp) / float(2 * tp + fp + fn)
    precision = tp / float(pred_cnt) if pred_cnt > 0 else 0.0
    recall = tp / float(gt_cnt) if gt_cnt > 0 else 0.0

    if not include_surface_metrics:
        return CaseClassMetric(
            case_id=case_id,
            patient_id=patient_id,
            class_name=class_name,
            status="normal",
            dice=float(dice),
            hd95_mm=0.0,
            nsd_mm=0.0,
            fp=fp,
            fn=fn,
            tp=tp,
            precision=float(precision),
            recall=float(recall),
            boundary_fp_ratio=0.0,
            boundary_fn_ratio=0.0,
        )

    sp = _resolve_spacing(spacing_mm, pred_sub.ndim)
    if pred_sub.ndim == 2:
        pred_surf = pred_sub ^ _erode_2d_4conn(pred_sub)
        gt_surf = gt_sub ^ _erode_2d_4conn(gt_sub)
    else:
        pred_surf = pred_sub ^ _erode_3d_6conn(pred_sub)
        gt_surf = gt_sub ^ _erode_3d_6conn(gt_sub)
    d_p2g, d_g2p = _surface_distances_from_surfs(
        pred_surf, gt_surf, sp, surface_workers=surface_workers
    )
    all_dists = np.concatenate([d_p2g, d_g2p])
    hd95_mm = float(np.percentile(all_dists, 95)) if len(all_dists) > 0 else max_diag_mm
    tol = protocol.nsd_tolerance_mm
    nsd_mm = (
        float((np.sum(d_p2g <= tol) + np.sum(d_g2p <= tol)) / float(len(d_p2g) + len(d_g2p)))
        if (len(d_p2g) + len(d_g2p)) > 0
        else 0.0
    )

    boundary_fp_ratio = 0.0
    boundary_fn_ratio = 0.0
    if fp > 0 or fn > 0:
        boundary_band = (
            _dilate_2d_n_steps(gt_surf, protocol.boundary_band_voxels)
            if pred_sub.ndim == 2
            else _dilate_3d_n_steps(gt_surf, protocol.boundary_band_voxels)
        )
        if fp > 0:
            fp_in_band = int(np.count_nonzero(pred_sub & (~gt_sub) & boundary_band))
            boundary_fp_ratio = float(fp_in_band / fp)
        if fn > 0:
            fn_in_band = int(np.count_nonzero((~pred_sub) & gt_sub & boundary_band))
            boundary_fn_ratio = float(fn_in_band / fn)

    return CaseClassMetric(
        case_id=case_id,
        patient_id=patient_id,
        class_name=class_name,
        status="normal",
        dice=float(dice),
        hd95_mm=hd95_mm,
        nsd_mm=nsd_mm,
        fp=fp,
        fn=fn,
        tp=tp,
        precision=float(precision),
        recall=float(recall),
        boundary_fp_ratio=boundary_fp_ratio,
        boundary_fn_ratio=boundary_fn_ratio,
    )


def compute_case_class_metric(
    case_id: str,
    patient_id: str,
    pred: np.ndarray | None,
    gt: np.ndarray,
    class_id: int,
    class_name: str,
    spacing_mm: Sequence[float],
    protocol: EvaluationProtocol,
    include_surface_metrics: bool = True,
    surface_workers: int | None = None,
) -> CaseClassMetric:
    """Evaluate a single 2D or 3D image/volume for one foreground class under strict protocol rules."""
    pred_arr = _validate_case_arrays(case_id, pred, gt)
    sp = _resolve_spacing(spacing_mm, gt.ndim)

    if protocol.ignore_label is not None:
        valid_mask = gt != protocol.ignore_label
        if not valid_mask.any():
            return CaseClassMetric(
                case_id=case_id,
                patient_id=patient_id,
                class_name=class_name,
                status="all_ignored",
                dice=None,
                hd95_mm=None,
                nsd_mm=None,
                fp=0,
                fn=0,
                tp=0,
                precision=None,
                recall=None,
                boundary_fp_ratio=0.0,
                boundary_fn_ratio=0.0,
            )
        pred_c = (pred_arr == class_id) & valid_mask
        gt_c = (gt == class_id) & valid_mask
    else:
        pred_c = pred_arr == class_id
        gt_c = gt == class_id

    gt_empty = not gt_c.any()
    pred_empty = not pred_c.any()
    max_diag_mm = float(
        np.linalg.norm(np.asarray(gt.shape, dtype=np.float64) * np.asarray(sp))
    )

    if gt_empty or pred_empty:
        return _score_empty_status(
            case_id=case_id,
            patient_id=patient_id,
            class_name=class_name,
            gt_empty=gt_empty,
            pred_empty=pred_empty,
            fp=int(np.count_nonzero(pred_c)) if (gt_empty and not pred_empty) else 0,
            fn=int(np.count_nonzero(gt_c)) if (not gt_empty and pred_empty) else 0,
            max_diag_mm=max_diag_mm,
            protocol=protocol,
        )

    pad = (protocol.boundary_band_voxels + 2) if include_surface_metrics else 0
    sl = (
        _crop_to_union_bbox_2d(pred_c, gt_c, pad=pad)
        if gt.ndim == 2
        else _crop_to_union_bbox(pred_c, gt_c, pad=pad)
    )
    return _score_nonempty_cropped(
        case_id=case_id,
        patient_id=patient_id,
        class_name=class_name,
        pred_sub=pred_c[sl],
        gt_sub=gt_c[sl],
        spacing_mm=sp,
        max_diag_mm=max_diag_mm,
        protocol=protocol,
        include_surface_metrics=include_surface_metrics,
        surface_workers=surface_workers,
    )


def _evaluate_single_case_item(
    item: dict,
    class_entries: Sequence[tuple[int, str]],
    min_cid: int,
    max_cid: int,
    ignore_val: int | None,
    ignore_conflicts: bool,
    protocol: EvaluationProtocol,
    include_surface_metrics: bool,
    surface_workers: int | None = None,
) -> list[CaseClassMetric]:
    """Evaluate all protocol classes for a single case dict using identical numeric math."""
    records: list[CaseClassMetric] = []
    case_id = item["case_id"]
    patient_id = item["patient_id"]
    gt = item["gt"]
    pred = _validate_case_arrays(case_id, item.get("pred"), gt)
    spacing_mm = _resolve_spacing(item.get("spacing_mm"), gt.ndim)

    if ignore_val is not None and not (gt != ignore_val).any():
        for _, cname in class_entries:
            records.append(
                CaseClassMetric(
                    case_id=case_id,
                    patient_id=patient_id,
                    class_name=cname,
                    status="all_ignored",
                    dice=None,
                    hd95_mm=None,
                    nsd_mm=None,
                    fp=0,
                    fn=0,
                    tp=0,
                    precision=None,
                    recall=None,
                    boundary_fp_ratio=0.0,
                    boundary_fn_ratio=0.0,
                )
            )
        return records

    use_find_obj = (
        _HAS_SCIPY
        and bool(class_entries)
        and min_cid >= 1
        and not ignore_conflicts
        and pred.ndim in (2, 3)
        and gt.ndim == pred.ndim
        and np.issubdtype(pred.dtype, np.integer)
        and np.issubdtype(gt.dtype, np.integer)
    )
    if not use_find_obj:
        for cid, cname in class_entries:
            records.append(
                compute_case_class_metric(
                    case_id=case_id,
                    patient_id=patient_id,
                    pred=pred,
                    gt=gt,
                    class_id=cid,
                    class_name=cname,
                    spacing_mm=spacing_mm,
                    protocol=protocol,
                    include_surface_metrics=include_surface_metrics,
                    surface_workers=surface_workers,
                )
            )
        return records

    max_diag_mm = float(
        np.linalg.norm(np.asarray(gt.shape, dtype=np.float64) * np.asarray(spacing_mm))
    )
    pred_boxes = find_objects(pred, max_label=max_cid)
    gt_boxes = find_objects(gt, max_label=max_cid)
    pad = (protocol.boundary_band_voxels + 2) if include_surface_metrics else 0

    for cid, cname in class_entries:
        p_sl = pred_boxes[cid - 1]
        g_sl = gt_boxes[cid - 1]

        if p_sl is None and g_sl is None:
            records.append(
                _score_empty_status(
                    case_id=case_id,
                    patient_id=patient_id,
                    class_name=cname,
                    gt_empty=True,
                    pred_empty=True,
                    fp=0,
                    fn=0,
                    max_diag_mm=max_diag_mm,
                    protocol=protocol,
                )
            )
            continue

        if g_sl is None and p_sl is not None:
            pred_sub = pred[p_sl] == cid
            if ignore_val is not None:
                pred_sub &= gt[p_sl] != ignore_val
            fp = int(np.count_nonzero(pred_sub))
            records.append(
                _score_empty_status(
                    case_id=case_id,
                    patient_id=patient_id,
                    class_name=cname,
                    gt_empty=True,
                    pred_empty=(fp == 0),
                    fp=fp,
                    fn=0,
                    max_diag_mm=max_diag_mm,
                    protocol=protocol,
                )
            )
            continue

        if p_sl is None and g_sl is not None:
            gt_sub = gt[g_sl] == cid
            fn = int(np.count_nonzero(gt_sub))
            records.append(
                _score_empty_status(
                    case_id=case_id,
                    patient_id=patient_id,
                    class_name=cname,
                    gt_empty=(fn == 0),
                    pred_empty=True,
                    fp=0,
                    fn=fn,
                    max_diag_mm=max_diag_mm,
                    protocol=protocol,
                )
            )
            continue

        assert p_sl is not None and g_sl is not None
        sl = (
            _pad_union_slices_2d(p_sl, g_sl, gt.shape, pad=pad)  # type: ignore[arg-type]
            if gt.ndim == 2
            else _pad_union_slices(p_sl, g_sl, gt.shape, pad=pad)  # type: ignore[arg-type]
        )
        pred_sub = pred[sl] == cid
        gt_sub = gt[sl] == cid
        if ignore_val is not None:
            valid_sub = gt[sl] != ignore_val
            pred_sub &= valid_sub
            gt_sub &= valid_sub
            p_any = bool(pred_sub.any())
            g_any = bool(gt_sub.any())
            if not g_any or not p_any:
                records.append(
                    _score_empty_status(
                        case_id=case_id,
                        patient_id=patient_id,
                        class_name=cname,
                        gt_empty=not g_any,
                        pred_empty=not p_any,
                        fp=int(np.count_nonzero(pred_sub)) if (not g_any and p_any) else 0,
                        fn=int(np.count_nonzero(gt_sub)) if (g_any and not p_any) else 0,
                        max_diag_mm=max_diag_mm,
                        protocol=protocol,
                    )
                )
                continue

        records.append(
            _score_nonempty_cropped(
                case_id=case_id,
                patient_id=patient_id,
                class_name=cname,
                pred_sub=pred_sub,
                gt_sub=gt_sub,
                spacing_mm=spacing_mm,
                max_diag_mm=max_diag_mm,
                protocol=protocol,
                include_surface_metrics=include_surface_metrics,
                surface_workers=surface_workers,
            )
        )
    return records


def evaluate_dataset_cases(
    cases: Iterable[dict],
    protocol: EvaluationProtocol,
    include_surface_metrics: bool = True,
    max_workers: int | None = None,
) -> dict:
    """
    Evaluate an iterable (list or generator) of cases: each item has {'case_id', 'patient_id', 'pred', 'gt', 'spacing_mm'}.
    Uses per-volume SciPy find_objects bounding boxes and bounded-window multi-threading
    while preserving strict input case ordering for bit-identical outputs.
    """
    case_records: list[CaseClassMetric] = []
    class_entries = [(int(cid_str), cname) for cid_str, cname in protocol.class_names.items()]
    min_cid = min((cid for cid, _ in class_entries), default=1)
    max_cid = max((cid for cid, _ in class_entries), default=0)
    ignore_val = protocol.ignore_label
    ignore_conflicts = ignore_val is not None and any(cid == ignore_val for cid, _ in class_entries)

    workers = resolve_eval_workers(max_workers, default_enabled=bool(include_surface_metrics))
    if isinstance(cases, Sequence) and len(cases) <= 1:
        workers = 1
    inner_surface_workers = 1 if workers > 1 else 4

    def _eval_one(item: dict) -> list[CaseClassMetric]:
        return _evaluate_single_case_item(
            item=item,
            class_entries=class_entries,
            min_cid=min_cid,
            max_cid=max_cid,
            ignore_val=ignore_val,
            ignore_conflicts=ignore_conflicts,
            protocol=protocol,
            include_surface_metrics=include_surface_metrics,
            surface_workers=inner_surface_workers,
        )

    n_cases = 0
    for recs in bounded_window_map(
        cases,
        _eval_one,
        max_workers=workers,
        max_in_flight=(workers * 2) if workers > 1 else 1,
    ):
        n_cases += 1
        case_records.extend(recs)

    per_class: dict[str, dict[str, float]] = {}
    spatial_breakdown: dict[str, dict[str, float]] = {}
    status_counts: dict[str, dict[str, int]] = {}
    all_patients = sorted({r.patient_id for r in case_records})
    per_patient_classes: dict[str, dict[str, dict[str, float | None]]] = {
        pid: {} for pid in all_patients
    }

    for cname in protocol.class_names.values():
        c_recs = [r for r in case_records if r.class_name == cname]
        counts: dict[str, int] = {}
        for r in c_recs:
            counts[r.status] = counts.get(r.status, 0) + 1
        status_counts[cname] = counts

        # Patient-level aggregation first
        patient_ids = sorted({r.patient_id for r in c_recs})
        p_dices, p_hd95, p_nsd, p_prec, p_rec = [], [], [], [], []
        p_bfp, p_bfn = [], []
        for pid in patient_ids:
            p_recs = [r for r in c_recs if r.patient_id == pid]
            d_vals = [r.dice for r in p_recs if r.dice is not None]
            p_dice = float(np.mean(d_vals)) if d_vals else None
            if p_dice is not None:
                p_dices.append(p_dice)
            h_vals = [r.hd95_mm for r in p_recs if r.hd95_mm is not None]
            p_h = float(np.mean(h_vals)) if h_vals else None
            if p_h is not None:
                p_hd95.append(p_h)
            n_vals = [r.nsd_mm for r in p_recs if r.nsd_mm is not None]
            p_n = float(np.mean(n_vals)) if n_vals else None
            if p_n is not None:
                p_nsd.append(p_n)
            pr_vals = [r.precision for r in p_recs if r.precision is not None]
            if pr_vals:
                p_prec.append(float(np.mean(pr_vals)))
            rc_vals = [r.recall for r in p_recs if r.recall is not None]
            if rc_vals:
                p_rec.append(float(np.mean(rc_vals)))
            p_bfp.append(float(np.mean([r.boundary_fp_ratio for r in p_recs])))
            p_bfn.append(float(np.mean([r.boundary_fn_ratio for r in p_recs])))
            per_patient_classes[pid][cname] = {
                "dice": p_dice,
                "hd95_mm": p_h,
                "nsd_mm": p_n,
            }

        per_class[cname] = {
            "dice": float(np.mean(p_dices)) if p_dices else 0.0,
            "hd95_mm": float(np.mean(p_hd95)) if p_hd95 else 0.0,
            "nsd_mm": float(np.mean(p_nsd)) if p_nsd else 0.0,
            "precision": float(np.mean(p_prec)) if p_prec else 0.0,
            "recall": float(np.mean(p_rec)) if p_rec else 0.0,
            "fp_voxels": float(sum(r.fp for r in c_recs)),
            "fn_voxels": float(sum(r.fn for r in c_recs)),
            "n_patients_scored": float(len(p_dices)),
        }
        spatial_breakdown[cname] = {
            "boundary_fp_ratio": float(np.mean(p_bfp)) if p_bfp else 0.0,
            "boundary_fn_ratio": float(np.mean(p_bfn)) if p_bfn else 0.0,
        }

    per_patient: dict[str, dict] = {}
    for pid in all_patients:
        cls_map = per_patient_classes[pid]
        d_list = [v["dice"] for v in cls_map.values() if v["dice"] is not None]
        h_list = [v["hd95_mm"] for v in cls_map.values() if v["hd95_mm"] is not None]
        n_list = [v["nsd_mm"] for v in cls_map.values() if v["nsd_mm"] is not None]
        per_patient[pid] = {
            "macro_dice": float(np.mean(d_list)) if d_list else 0.0,
            "macro_hd95_mm": float(np.mean(h_list)) if h_list else 0.0,
            "macro_nsd_mm": float(np.mean(n_list)) if n_list else 0.0,
            "per_class": cls_map,
        }

    macro_dice = (
        float(np.mean([v["dice"] for v in per_class.values()])) if per_class else 0.0
    )
    return {
        "protocol_id": protocol.protocol_id,
        "macro_dice": macro_dice,
        "per_class": per_class,
        "per_patient": per_patient,
        "spatial_breakdown": spatial_breakdown,
        "status_counts": status_counts,
        "n_cases": n_cases,
        "n_patients": len(per_patient),
    }


def extract_patient_id(case_id: str) -> str:
    """Extract patient ID (handles ACDC 'patient001_frame01' -> 'patient001' while keeping 'amos_0001')."""
    if "_frame" in case_id:
        return case_id.split("_frame", 1)[0]
    if case_id.startswith("patient") and "_" in case_id:
        return case_id.split("_", 1)[0]
    return case_id
