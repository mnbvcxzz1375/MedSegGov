"""Label-free segmentation quality estimation and rank correlation validation (Innovation C Part 1)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Sequence

import numpy as np

try:
    from scipy.ndimage import label as _scipy_label

    _HAS_SCIPY_LABEL = True
except ImportError:  # pragma: no cover
    _scipy_label = None
    _HAS_SCIPY_LABEL = False


def _clamp01(val: float) -> float:
    if not math.isfinite(val):
        return 0.0
    return float(max(0.0, min(1.0, val)))


def _label_connected_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label 4/6-connected foreground components in a 2D or 3D boolean mask (self-contained)."""
    arr = np.asarray(mask, dtype=bool)
    if not arr.any():
        return np.zeros(arr.shape, dtype=np.int32), 0
    if _HAS_SCIPY_LABEL and _scipy_label is not None:
        labeled, num = _scipy_label(arr)
        return np.asarray(labeled, dtype=np.int32), int(num)

    # Pure-NumPy BFS fallback when SciPy is unavailable
    labeled = np.zeros(arr.shape, dtype=np.int32)
    coords = np.argwhere(arr)
    ndim = arr.ndim
    offsets: list[tuple[int, ...]] = []
    for ax in range(ndim):
        for delta in (-1, 1):
            step = [0] * ndim
            step[ax] = delta
            offsets.append(tuple(step))

    cur_lbl = 0
    shape = arr.shape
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
                    if arr[nxt] and labeled[nxt] == 0:
                        labeled[nxt] = cur_lbl
                        stack.append(nxt)
    return labeled, cur_lbl


def _to_numpy_float(tensor_or_array: Any) -> np.ndarray:
    """Detach PyTorch tensor (if applicable) and convert to float64 NumPy array without touching gradients."""
    if hasattr(tensor_or_array, "detach"):
        arr = tensor_or_array.detach().cpu().float().numpy()
    else:
        arr = np.asarray(tensor_or_array)
    return np.asarray(arr, dtype=np.float64)


def _normalize_probs_batch(
    logits_or_probs: Any,
    *,
    spatial_dims: int | None = None,
    is_batched: bool | None = None,
) -> tuple[np.ndarray, bool]:
    """
    Convert logits or probabilities of shape (C, H, W), (B, C, H, W), (C, D, H, W),
    (B, C, D, H, W), or binary (H, W) into normalized probability array (B, C, *spatial).
    Returns `(probs, had_nonfinite)`.
    """
    arr = _to_numpy_float(logits_or_probs)
    had_nonfinite = not bool(np.isfinite(arr).all())
    if had_nonfinite:
        arr = np.nan_to_num(arr, nan=0.0, posinf=20.0, neginf=-20.0)

    if arr.ndim == 2:
        # Binary 2D probability/logit map (H, W) -> (1, 1, H, W)
        arr = arr[None, None, ...]
    elif arr.ndim == 3:
        # Unbatched 2D (C, H, W) -> (1, C, H, W)
        arr = arr[None, ...]
    elif arr.ndim == 4:
        unbatched_3d = False
        if is_batched is False or (is_batched is None and spatial_dims == 3):
            unbatched_3d = True
        elif is_batched is None and spatial_dims is None:
            if arr.shape[0] > 1 and arr.min() >= -1e-5 and arr.max() <= 1.0 + 1e-5:
                sum0 = float(np.max(np.abs(arr.sum(axis=0) - 1.0)))
                sum1 = float(np.max(np.abs(arr.sum(axis=1) - 1.0)))
                if sum0 < 1e-3 and sum1 > 1e-2:
                    unbatched_3d = True
        if unbatched_3d:
            arr = arr[None, ...]
    elif arr.ndim != 5:
        raise ValueError(
            f"Expected 2D..5D logits/probs tensor or array, got shape {arr.shape}"
        )

    num_classes = arr.shape[1]
    if num_classes == 1:
        if float(arr.min()) >= -1e-6 and float(arr.max()) <= 1.0 + 1e-6:
            p1 = np.clip(arr, 0.0, 1.0)
        else:
            p1 = 1.0 / (1.0 + np.exp(-np.clip(arr, -50.0, 50.0)))
        probs = np.concatenate([1.0 - p1, p1], axis=1)
        return probs, had_nonfinite

    is_already_probs = (
        float(arr.min()) >= -1e-5
        and float(arr.max()) <= 1.0 + 1e-5
        and bool(np.allclose(arr.sum(axis=1), 1.0, atol=1e-3))
    )
    if is_already_probs:
        probs = np.clip(arr, 0.0, 1.0)
        denom = np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
        probs = probs / denom
    else:
        shifted = arr - np.max(arr, axis=1, keepdims=True)
        exps = np.exp(np.clip(shifted, -80.0, 0.0))
        denom = np.clip(exps.sum(axis=1, keepdims=True), 1e-12, None)
        probs = exps / denom

    return probs, had_nonfinite


def _average_ranks(arr: np.ndarray) -> np.ndarray:
    """Compute average tie-aware ranks in O(N log N) using pure NumPy."""
    n = int(arr.size)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)

    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * float(i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2 or x.size != y.size:
        return 0.0
    xc = x - float(np.mean(x))
    yc = y - float(np.mean(y))
    denom = float(np.sqrt(np.sum(xc * xc) * np.sum(yc * yc)))
    if denom <= 1e-15 or not math.isfinite(denom):
        return 0.0
    return float(max(-1.0, min(1.0, float(np.sum(xc * yc)) / denom)))


@dataclass
class LabelFreeQualityMetrics:
    """Zero-label segmentation quality assessment across 4 complementary reliability signals."""

    agreement_score: float
    neg_entropy_score: float
    confidence_margin: float
    topology_compactness: float
    quality_score: float
    fg_ratio: float
    num_components: int
    mean_entropy: float
    has_aux_view: bool
    n_cases: int = 1
    case_scores: list[float] = field(default_factory=list)

    @property
    def overall_score(self) -> float:
        return float(self.quality_score)

    @property
    def score(self) -> float:
        return float(self.quality_score)

    def to_feature_vector(self) -> np.ndarray:
        return np.asarray(
            [
                float(self.agreement_score),
                float(self.neg_entropy_score),
                float(self.confidence_margin),
                float(self.topology_compactness),
            ],
            dtype=np.float64,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LabelFreeQualityEstimator:
    """
    Zero-label quality estimator scoring segmentation logits/probabilities via:
      1) dual-view / flip-TTA agreement (or single-view margin consistency),
      2) negative normalized Shannon entropy,
      3) foreground confidence margin (p_max - p_second),
      4) connected-component topology compactness and collapse detection.
    """

    DEFAULT_WEIGHTS: tuple[float, float, float, float] = (0.35, 0.25, 0.20, 0.20)

    def __init__(
        self,
        weights: Sequence[float] | None = None,
    ) -> None:
        if weights is None:
            w = np.asarray(self.DEFAULT_WEIGHTS, dtype=np.float64)
        else:
            w = np.asarray(list(weights), dtype=np.float64)
            if w.shape != (4,):
                raise ValueError(f"Expected 4 weights, got shape {w.shape}")
            w_sum = float(np.sum(np.maximum(0.0, w)))
            w = np.maximum(0.0, w) / w_sum if w_sum > 1e-12 else np.asarray(self.DEFAULT_WEIGHTS)
        self._default_weights: np.ndarray = w
        self._calibrator_weights: np.ndarray | None = None
        self._calibrator_bias: float = 0.0

    @property
    def is_calibrated(self) -> bool:
        return self._calibrator_weights is not None

    def _combine_signals(
        self,
        agreement: float,
        neg_entropy: float,
        margin: float,
        topology: float,
        fg_ratio: float,
    ) -> float:
        feat = np.asarray([agreement, neg_entropy, margin, topology], dtype=np.float64)
        if self._calibrator_weights is not None:
            raw = float(self._calibrator_bias + float(np.dot(self._calibrator_weights, feat)))
        else:
            raw = float(np.dot(self._default_weights, feat))

        # Strong guardrail against total foreground collapse (empty or >75% flood)
        if fg_ratio <= 0.0 or fg_ratio > 0.75:
            collapse_gate = max(0.0, min(1.0, topology / 0.25))
            raw *= 0.15 + 0.85 * collapse_gate

        return _clamp01(raw)

    def _score_single_case(
        self,
        p1: np.ndarray,
        p2: np.ndarray | None = None,
    ) -> tuple[float, float, float, float, float, float, int, float]:
        num_classes = int(p1.shape[0])
        pred = np.argmax(p1, axis=0)
        fg_mask = pred > 0
        fg_ratio = float(np.mean(fg_mask))
        fg_prob1 = 1.0 - p1[0]

        # 2. Negative normalized Shannon entropy
        p1_clip = np.clip(p1, 1e-12, 1.0)
        ent_map = -np.sum(p1_clip * np.log(p1_clip), axis=0) / math.log(float(max(2, num_classes)))
        ent_all = float(np.mean(ent_map))
        fg_region = fg_mask | (fg_prob1 > 0.1)
        if np.any(fg_region):
            mean_ent = 0.5 * ent_all + 0.5 * float(np.mean(ent_map[fg_region]))
        else:
            mean_ent = ent_all
        mean_ent = _clamp01(mean_ent)
        neg_entropy_score = _clamp01(1.0 - mean_ent)

        # 3. Foreground confidence margin (p_max - p_second)
        p_sorted = np.sort(p1, axis=0)
        margin_map = p_sorted[-1] - p_sorted[-2]
        if np.any(fg_mask):
            confidence_margin = float(np.mean(margin_map[fg_mask]))
        else:
            flat_m = margin_map.ravel()
            k = max(1, int(math.ceil(0.10 * float(flat_m.size))))
            top_idx = np.argpartition(flat_m, -k)[-k:]
            confidence_margin = float(np.mean(flat_m[top_idx]))
        confidence_margin = _clamp01(confidence_margin)

        # 1. Dual-view agreement (or single-view margin consistency fallback)
        if p2 is not None:
            fg_prob2 = 1.0 - p2[0]
            fg_union = float(np.sum(fg_prob1) + np.sum(fg_prob2))
            if fg_union > 1e-6:
                overall_fg_dice = float(
                    (2.0 * float(np.sum(fg_prob1 * fg_prob2))) / (fg_union + 1e-8)
                )
                cls_dices: list[float] = []
                for cid in range(1, num_classes):
                    c1 = p1[cid]
                    c2 = p2[cid]
                    c_sum = float(np.sum(c1) + np.sum(c2))
                    if c_sum > 1e-4:
                        cls_dices.append(
                            float((2.0 * float(np.sum(c1 * c2))) / (c_sum + 1e-8))
                        )
                soft_dice = (
                    0.5 * overall_fg_dice + 0.5 * float(np.mean(cls_dices))
                    if cls_dices
                    else overall_fg_dice
                )
            else:
                soft_dice = 0.0

            p2_clip = np.clip(p2, 1e-12, 1.0)
            mid = 0.5 * (p1_clip + p2_clip)
            js_map = (
                0.5 * np.sum(p1_clip * np.log(p1_clip / mid), axis=0)
                + 0.5 * np.sum(p2_clip * np.log(p2_clip / mid), axis=0)
            ) / math.log(2.0)
            js_map = np.clip(js_map, 0.0, 1.0)
            union_region = (fg_prob1 > 0.1) | (fg_prob2 > 0.1)
            if np.any(union_region):
                js_div = 0.5 * float(np.mean(js_map)) + 0.5 * float(np.mean(js_map[union_region]))
            else:
                js_div = float(np.mean(js_map))
            agreement_score = _clamp01(0.5 * soft_dice + 0.5 * (1.0 - js_div))
        else:
            if np.any(fg_mask):
                fg_m = margin_map[fg_mask]
                margin_consistency = float(np.mean(fg_m)) * (
                    1.0 - 0.5 * min(1.0, float(np.std(fg_m)))
                )
                agreement_score = _clamp01(
                    0.6 * margin_consistency + 0.4 * float(np.mean(margin_map))
                )
            else:
                agreement_score = _clamp01(0.25 * float(np.mean(margin_map)))

        # 4. Connected-component topology compactness (penalize tiny fragments & collapse)
        if fg_ratio <= 0.0:
            topology_compactness = 0.0
            total_components = 0
        else:
            cls_scores: list[float] = []
            cls_weights: list[int] = []
            total_components = 0
            for cid in range(1, num_classes):
                cls_mask = pred == cid
                if not np.any(cls_mask):
                    continue
                labeled, n_comp = _label_connected_components(cls_mask)
                total_components += n_comp
                counts = np.bincount(labeled.ravel())[1:]
                if counts.size == 0:
                    continue
                total_vox = int(counts.sum())
                tiny_thresh = max(4, min(32, int(round(0.02 * float(total_vox)))))
                tiny_count = int(np.sum(counts < tiny_thresh))
                tiny_vox_ratio = float(np.sum(counts[counts < tiny_thresh])) / float(
                    max(1, total_vox)
                )
                comp_penalty = 1.0 / (
                    1.0 + 0.25 * float(tiny_count) + 0.08 * float(max(0, n_comp - 2))
                )
                mass_coherence = 1.0 - 0.5 * tiny_vox_ratio
                cls_scores.append(_clamp01(comp_penalty * mass_coherence))
                cls_weights.append(total_vox)

            if not cls_scores:
                topology_compactness = 0.0
            else:
                topo = 0.5 * float(np.mean(cls_scores)) + 0.5 * float(
                    np.average(cls_scores, weights=cls_weights)
                )
                if fg_ratio < 0.0002:
                    topo *= fg_ratio / 0.0002
                if fg_ratio > 0.75:
                    over_factor = max(0.0, 1.0 - (fg_ratio - 0.75) / 0.25) * 0.25
                    topo *= over_factor
                topology_compactness = _clamp01(topo)

        quality_score = self._combine_signals(
            agreement_score,
            neg_entropy_score,
            confidence_margin,
            topology_compactness,
            fg_ratio,
        )
        return (
            agreement_score,
            neg_entropy_score,
            confidence_margin,
            topology_compactness,
            quality_score,
            fg_ratio,
            total_components,
            mean_ent,
        )

    def score_logits_or_probs(
        self,
        logits_or_probs: Any,
        aux_logits_or_probs: Any | None = None,
        *,
        spatial_dims: int | None = None,
        is_batched: bool | None = None,
    ) -> LabelFreeQualityMetrics:
        """
        Compute label-free quality metrics on logits or probabilities (2D/3D, single or batched).
        Never inspects or requires any ground-truth labels.
        """
        p1_batch, nf1 = _normalize_probs_batch(
            logits_or_probs, spatial_dims=spatial_dims, is_batched=is_batched
        )
        p2_batch: np.ndarray | None = None
        nf2 = False
        if aux_logits_or_probs is not None:
            p2_batch, nf2 = _normalize_probs_batch(
                aux_logits_or_probs, spatial_dims=spatial_dims, is_batched=is_batched
            )
            if p2_batch.shape != p1_batch.shape:
                raise ValueError(
                    f"Shape mismatch between primary {p1_batch.shape} and aux {p2_batch.shape}"
                )

        if nf1 or nf2:
            return LabelFreeQualityMetrics(
                agreement_score=0.0,
                neg_entropy_score=0.0,
                confidence_margin=0.0,
                topology_compactness=0.0,
                quality_score=0.0,
                fg_ratio=0.0,
                num_components=0,
                mean_entropy=1.0,
                has_aux_view=(p2_batch is not None),
                n_cases=int(p1_batch.shape[0]),
                case_scores=[0.0 for _ in range(int(p1_batch.shape[0]))],
            )

        agrees: list[float] = []
        neg_ents: list[float] = []
        margins: list[float] = []
        topos: list[float] = []
        scores: list[float] = []
        fg_ratios: list[float] = []
        n_comps: list[int] = []
        ents: list[float] = []

        bsz = int(p1_batch.shape[0])
        for b in range(bsz):
            p2_i = p2_batch[b] if p2_batch is not None else None
            ag, ne, mg, tp, qs, fgr, nc, ent = self._score_single_case(p1_batch[b], p2_i)
            agrees.append(ag)
            neg_ents.append(ne)
            margins.append(mg)
            topos.append(tp)
            scores.append(qs)
            fg_ratios.append(fgr)
            n_comps.append(nc)
            ents.append(ent)

        return LabelFreeQualityMetrics(
            agreement_score=float(np.mean(agrees)),
            neg_entropy_score=float(np.mean(neg_ents)),
            confidence_margin=float(np.mean(margins)),
            topology_compactness=float(np.mean(topos)),
            quality_score=float(np.mean(scores)),
            fg_ratio=float(np.mean(fg_ratios)),
            num_components=int(round(float(np.mean(n_comps)))),
            mean_entropy=float(np.mean(ents)),
            has_aux_view=(p2_batch is not None),
            n_cases=bsz,
            case_scores=[float(s) for s in scores],
        )

    def fit_calibrator(
        self,
        features_or_metrics: Sequence[LabelFreeQualityMetrics | Sequence[float] | dict[str, float]],
        true_dices: Sequence[float],
        *,
        ridge_alpha: float = 1.0,
    ) -> dict[str, Any]:
        """
        Optional ridge linear calibration fitted strictly on `control_dev` metrics and Dice scores.
        Leaves default zero-shot scoring untouched if never called.
        """
        if len(features_or_metrics) != len(true_dices):
            raise ValueError(
                f"Length mismatch: features={len(features_or_metrics)}, true_dices={len(true_dices)}"
            )
        if len(features_or_metrics) < 2:
            raise ValueError("fit_calibrator requires at least 2 control_dev samples")

        rows: list[list[float]] = []
        for item in features_or_metrics:
            if isinstance(item, LabelFreeQualityMetrics):
                rows.append(item.to_feature_vector().tolist())
            elif isinstance(item, dict):
                rows.append(
                    [
                        float(item["agreement_score"]),
                        float(item["neg_entropy_score"]),
                        float(item["confidence_margin"]),
                        float(item["topology_compactness"]),
                    ]
                )
            else:
                vec = [float(v) for v in item]
                if len(vec) != 4:
                    raise ValueError(f"Expected 4-element feature vector, got {len(vec)}")
                rows.append(vec)

        x = np.asarray(rows, dtype=np.float64)
        y = np.asarray([float(v) for v in true_dices], dtype=np.float64)
        x_aug = np.concatenate([np.ones((x.shape[0], 1), dtype=np.float64), x], axis=1)

        reg = np.diag([0.0, float(ridge_alpha), float(ridge_alpha), float(ridge_alpha), float(ridge_alpha)])
        gram = x_aug.T @ x_aug + reg
        rhs = x_aug.T @ y
        theta = np.linalg.solve(gram, rhs)

        self._calibrator_bias = float(theta[0])
        self._calibrator_weights = np.asarray(theta[1:], dtype=np.float64)

        preds = np.clip(x_aug @ theta, 0.0, 1.0)
        rmse = float(np.sqrt(np.mean((preds - y) ** 2)))
        return {
            "n_samples": int(x.shape[0]),
            "ridge_alpha": float(ridge_alpha),
            "bias": round(self._calibrator_bias, 6),
            "weights": [round(float(w), 6) for w in self._calibrator_weights.tolist()],
            "train_rmse": round(rmse, 6),
        }

    @staticmethod
    def evaluate_rank_correlation(
        pred_scores: Sequence[float],
        true_dices: Sequence[float],
    ) -> dict[str, float]:
        """
        Compute Spearman rank correlation (`spearman_rho`), Pearson correlation (`pearson_r`),
        and `n_cases` in pure NumPy without fragile external dependencies.
        """
        x = np.asarray([float(v) for v in pred_scores], dtype=np.float64)
        y = np.asarray([float(v) for v in true_dices], dtype=np.float64)
        if x.shape != y.shape:
            raise ValueError(f"Shape mismatch: pred_scores={x.shape}, true_dices={y.shape}")
        mask = np.isfinite(x) & np.isfinite(y)
        x = x[mask]
        y = y[mask]
        n = int(x.size)
        if n < 2:
            return {"spearman_rho": 0.0, "pearson_r": 0.0, "n_cases": float(n)}

        pearson_r = _pearson_corr(x, y)
        rx = _average_ranks(x)
        ry = _average_ranks(y)
        spearman_rho = _pearson_corr(rx, ry)
        return {
            "spearman_rho": float(spearman_rho),
            "pearson_r": float(pearson_r),
            "n_cases": float(n),
        }
