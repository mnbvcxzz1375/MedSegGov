"""Safe guardrail-protected Agent Test-Time Adaptation (TTA) engine (Innovation C Part 2)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from medagent.quality_estimator import LabelFreeQualityEstimator, LabelFreeQualityMetrics

_NORM_LAYER_TYPES: tuple[type[nn.Module], ...] = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.SyncBatchNorm,
    nn.GroupNorm,
    nn.LayerNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
)


def _extract_logits(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and len(output) > 0:
        return _extract_logits(output[0])
    if isinstance(output, dict):
        for key in ("logits", "out", "pred", "main_logits"):
            if key in output and isinstance(output[key], torch.Tensor):
                return output[key]
        for val in output.values():
            if isinstance(val, torch.Tensor):
                return val
    raise TypeError(f"Unsupported model output type for TTA: {type(output).__name__}")


@dataclass
class TTAConfig:
    """Hyperparameters and safety guardrails for online label-free Agent-TTA."""

    steps: int = 2
    lr: float = 1e-4
    rollback_margin: float = 0.005
    min_fg_ratio: float = 0.001
    max_fg_ratio: float = 0.65
    adapt_norm_layers: bool = True
    adapt_adapters: bool = False
    consistency_weight: float = 0.5
    episodic_reset: bool = False
    anchor_weight: float = 0.0
    max_fg_ratio_rel_drift: float | None = None
    min_score_gain: float | None = None
    shift_gate_lfqe_threshold: float | None = None
    shift_gate_flip_disagreement: float | None = None

    @classmethod
    def safe_episodic(cls, **overrides: Any) -> "TTAConfig":
        """Return episodic + base-anchored TTA defaults for safe cross-center deployment."""
        params: dict[str, Any] = {
            "steps": 2,
            "lr": 5e-5,
            "rollback_margin": 0.0,
            "min_fg_ratio": 0.001,
            "max_fg_ratio": 0.65,
            "adapt_norm_layers": True,
            "adapt_adapters": False,
            "consistency_weight": 0.5,
            "episodic_reset": True,
            "anchor_weight": 0.05,
            "max_fg_ratio_rel_drift": 0.25,
            "min_score_gain": 0.0,
            "shift_gate_lfqe_threshold": None,
            "shift_gate_flip_disagreement": None,
        }
        params.update(overrides)
        return cls(**params)


@dataclass
class TTACaseResult:
    """Audit record for a single TTA adaptation batch or case."""

    pre_score: float
    post_score: float
    score_delta: float
    pre_fg_ratio: float
    post_fg_ratio: float
    accepted: bool
    rolled_back: bool
    reason: str
    steps_executed: int
    num_adapted_params: int
    mean_loss: float
    pre_metrics: LabelFreeQualityMetrics | None = None
    post_metrics: LabelFreeQualityMetrics | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.pre_metrics is not None:
            data["pre_metrics"] = self.pre_metrics.to_dict()
        if self.post_metrics is not None:
            data["post_metrics"] = self.post_metrics.to_dict()
        return data


class AgentTestTimeAdapter:
    """
    Cross-center / distribution-shift test-time adapter minimizing foreground-aware
    Shannon entropy and horizontal-flip consistency on Norm affine (and optional adapter)
    parameters, guarded by `LabelFreeQualityEstimator` rollback protection.
    """

    def __init__(
        self,
        model: nn.Module,
        estimator: LabelFreeQualityEstimator | None = None,
        config: TTAConfig | None = None,
    ) -> None:
        self.model = model
        self.estimator = estimator if estimator is not None else LabelFreeQualityEstimator()
        self.config = config if config is not None else TTAConfig()
        self._base_weights: dict[str, torch.Tensor] = {}
        self.update_base_weights()

    def get_tta_parameters(self) -> list[tuple[str, nn.Parameter]]:
        """Return ordered `(name, parameter)` list of TTA-eligible parameters."""
        selected: list[tuple[str, nn.Parameter]] = []
        seen_names: set[str] = set()
        seen_ids: set[int] = set()

        if self.config.adapt_norm_layers:
            for mod_name, mod in self.model.named_modules():
                if not isinstance(mod, _NORM_LAYER_TYPES):
                    continue
                for p_name, param in mod.named_parameters(recurse=False):
                    if not param.is_floating_point():
                        continue
                    full_name = f"{mod_name}.{p_name}" if mod_name else p_name
                    if full_name not in seen_names and id(param) not in seen_ids:
                        seen_names.add(full_name)
                        seen_ids.add(id(param))
                        selected.append((full_name, param))

        if self.config.adapt_adapters:
            for name, param in self.model.named_parameters():
                if not param.is_floating_point():
                    continue
                parts = set(name.split("."))
                if "adapters" in parts or "adapter" in parts:
                    if name not in seen_names and id(param) not in seen_ids:
                        seen_names.add(name)
                        seen_ids.add(id(param))
                        selected.append((name, param))

        return selected

    def snapshot_weights(self) -> dict[str, torch.Tensor]:
        """Snapshot ONLY trainable TTA parameter tensors cleanly."""
        return {name: param.detach().clone() for name, param in self.get_tta_parameters()}

    def restore_weights(self, state: dict[str, torch.Tensor]) -> None:
        """Restore TTA parameter tensors from a snapshot in-place under `torch.no_grad()`."""
        param_map = dict(self.model.named_parameters())
        with torch.no_grad():
            for name, saved in state.items():
                param = param_map.get(name)
                if param is not None:
                    param.data.copy_(saved.to(device=param.device, dtype=param.dtype))

    def update_base_weights(self) -> None:
        """Update stored per-cohort reset weights from current TTA parameters."""
        self._base_weights = self.snapshot_weights()

    def reset_to_base_weights(self) -> None:
        """Restore TTA parameters back to stored pre-cohort base weights."""
        if self._base_weights:
            self.restore_weights(self._base_weights)

    def _model_device(self) -> torch.device:
        for param in self.model.parameters():
            return param.device
        return torch.device("cpu")

    def _forward_with_flip(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = _extract_logits(self.model(x))
        x_flip = torch.flip(x, dims=(-1,))
        logits_flip = torch.flip(_extract_logits(self.model(x_flip)), dims=(-1,))
        return logits, logits_flip

    def _compute_anchor_loss(
        self,
        tta_named: list[tuple[str, nn.Parameter]],
    ) -> torch.Tensor | None:
        anchor_w = float(self.config.anchor_weight)
        if anchor_w <= 0.0 or not self._base_weights:
            return None
        sq_sum: torch.Tensor | None = None
        total_elems = 0
        for name, param in tta_named:
            base = self._base_weights.get(name)
            if base is None:
                continue
            diff = param.float() - base.to(device=param.device, dtype=torch.float32)
            term = (diff * diff).sum()
            sq_sum = term if sq_sum is None else (sq_sum + term)
            total_elems += int(param.numel())
        if sq_sum is None or total_elems <= 0:
            return None
        return anchor_w * (sq_sum / float(total_elems))

    def _compute_tta_loss(
        self,
        logits: torch.Tensor,
        logits_flip: torch.Tensor,
        *,
        tta_named: list[tuple[str, nn.Parameter]] | None = None,
    ) -> torch.Tensor:
        num_classes = int(logits.shape[1])
        if num_classes == 1:
            p1 = torch.sigmoid(logits.float())
            probs = torch.cat([1.0 - p1, p1], dim=1)
            p1_f = torch.sigmoid(logits_flip.float())
            probs_flip = torch.cat([1.0 - p1_f, p1_f], dim=1)
            log_probs = torch.log(probs.clamp_min(1e-8))
            log_probs_flip = torch.log(probs_flip.clamp_min(1e-8))
            c_norm = 2
        else:
            logits_f = logits.float()
            logits_flip_f = logits_flip.float()
            probs = F.softmax(logits_f, dim=1)
            log_probs = F.log_softmax(logits_f, dim=1)
            probs_flip = F.softmax(logits_flip_f, dim=1)
            log_probs_flip = F.log_softmax(logits_flip_f, dim=1)
            c_norm = max(2, num_classes)

        ent_map = -(probs * log_probs).sum(dim=1) / math.log(float(c_norm))
        fg_prob = (1.0 - probs[:, 0]).detach()
        fg_weights = 0.15 + 0.85 * fg_prob
        ent_loss = (ent_map * fg_weights).sum() / fg_weights.sum().clamp_min(1e-6)

        sym_kl = 0.5 * (
            (probs * (log_probs - log_probs_flip)).sum(dim=1)
            + (probs_flip * (log_probs_flip - log_probs)).sum(dim=1)
        ).mean()
        cons_loss = sym_kl + F.mse_loss(probs, probs_flip)
        total = ent_loss + float(self.config.consistency_weight) * cons_loss
        if tta_named is not None:
            anchor_loss = self._compute_anchor_loss(tta_named)
            if anchor_loss is not None:
                total = total + anchor_loss
        return total

    def adapt_batch(
        self,
        x: torch.Tensor,
        *,
        reset_after: bool | None = None,
    ) -> tuple[torch.Tensor, TTACaseResult]:
        """
        Adapt on target input batch `x` with pre/post `LabelFreeQualityEstimator` evaluation
        and deterministic weight rollback if score drops, foreground collapses, or loss diverges.
        """
        effective_reset = (
            bool(self.config.episodic_reset) if reset_after is None else bool(reset_after)
        )
        x_in = x.to(device=self._model_device())
        was_training = bool(self.model.training)
        orig_requires_grad = {
            name: bool(param.requires_grad) for name, param in self.model.named_parameters()
        }

        tta_named = self.get_tta_parameters()
        tta_params = [param for _, param in tta_named]
        num_adapted_params = int(sum(int(p.numel()) for p in tta_params))

        try:
            self.model.eval()
            with torch.no_grad():
                pre_logits, pre_logits_flip = self._forward_with_flip(x_in)
                pre_finite = bool(
                    torch.isfinite(pre_logits).all().item()
                    and torch.isfinite(pre_logits_flip).all().item()
                )
                pre_metrics = self.estimator.score_logits_or_probs(pre_logits, pre_logits_flip)
                pre_score = float(pre_metrics.quality_score)
                pre_fg_ratio = float(pre_metrics.fg_ratio)

            if not pre_finite:
                return pre_logits.detach(), TTACaseResult(
                    pre_score=0.0,
                    post_score=0.0,
                    score_delta=0.0,
                    pre_fg_ratio=0.0,
                    post_fg_ratio=0.0,
                    accepted=False,
                    rolled_back=False,
                    reason="non_finite_pre_logits",
                    steps_executed=0,
                    num_adapted_params=num_adapted_params,
                    mean_loss=0.0,
                    pre_metrics=pre_metrics,
                    post_metrics=pre_metrics,
                )

            lfqe_thr = self.config.shift_gate_lfqe_threshold
            flip_thr = self.config.shift_gate_flip_disagreement
            if lfqe_thr is not None or flip_thr is not None:
                pre_flip_disagreement = _compute_flip_disagreement(pre_metrics)
                lfqe_ok = (lfqe_thr is None) or (pre_score >= float(lfqe_thr))
                flip_ok = (flip_thr is None) or (pre_flip_disagreement <= float(flip_thr))
                if lfqe_ok and flip_ok:
                    return pre_logits.detach(), TTACaseResult(
                        pre_score=pre_score,
                        post_score=pre_score,
                        score_delta=0.0,
                        pre_fg_ratio=pre_fg_ratio,
                        post_fg_ratio=pre_fg_ratio,
                        accepted=False,
                        rolled_back=False,
                        reason="shift_gate_bypass",
                        steps_executed=0,
                        num_adapted_params=num_adapted_params,
                        mean_loss=0.0,
                        pre_metrics=pre_metrics,
                        post_metrics=pre_metrics,
                    )

            if not tta_params or int(self.config.steps) <= 0:
                reason = "no_tta_params" if not tta_params else "zero_steps"
                return pre_logits.detach(), TTACaseResult(
                    pre_score=pre_score,
                    post_score=pre_score,
                    score_delta=0.0,
                    pre_fg_ratio=pre_fg_ratio,
                    post_fg_ratio=pre_fg_ratio,
                    accepted=False,
                    rolled_back=False,
                    reason=reason,
                    steps_executed=0,
                    num_adapted_params=num_adapted_params,
                    mean_loss=0.0,
                    pre_metrics=pre_metrics,
                    post_metrics=pre_metrics,
                )

            snapshot = self.snapshot_weights()
            for param in self.model.parameters():
                param.requires_grad_(False)
            for param in tta_params:
                param.requires_grad_(True)

            optimizer = torch.optim.AdamW(
                tta_params,
                lr=float(self.config.lr),
                weight_decay=0.0,
            )

            losses: list[float] = []
            non_finite_occurred = False
            steps_run = 0

            with torch.enable_grad():
                for _ in range(int(self.config.steps)):
                    optimizer.zero_grad(set_to_none=True)
                    logits, logits_flip = self._forward_with_flip(x_in)
                    loss = self._compute_tta_loss(logits, logits_flip, tta_named=tta_named)
                    if not bool(torch.isfinite(loss).all().item()):
                        non_finite_occurred = True
                        break

                    loss.backward()
                    grads_ok = all(
                        (p.grad is None or bool(torch.isfinite(p.grad).all().item()))
                        for p in tta_params
                    )
                    if not grads_ok:
                        non_finite_occurred = True
                        break

                    torch.nn.utils.clip_grad_norm_(tta_params, max_norm=5.0)
                    optimizer.step()
                    params_ok = all(bool(torch.isfinite(p).all().item()) for p in tta_params)
                    if not params_ok:
                        non_finite_occurred = True
                        break

                    losses.append(float(loss.detach().item()))
                    steps_run += 1

            mean_loss = float(sum(losses) / len(losses)) if losses else float("nan")
            if non_finite_occurred:
                self.restore_weights(snapshot)
                return pre_logits.detach(), TTACaseResult(
                    pre_score=pre_score,
                    post_score=pre_score,
                    score_delta=0.0,
                    pre_fg_ratio=pre_fg_ratio,
                    post_fg_ratio=pre_fg_ratio,
                    accepted=False,
                    rolled_back=True,
                    reason="non_finite_loss",
                    steps_executed=steps_run,
                    num_adapted_params=num_adapted_params,
                    mean_loss=mean_loss if math.isfinite(mean_loss) else 0.0,
                    pre_metrics=pre_metrics,
                    post_metrics=pre_metrics,
                )

            with torch.no_grad():
                post_logits, post_logits_flip = self._forward_with_flip(x_in)
                post_finite = bool(
                    torch.isfinite(post_logits).all().item()
                    and torch.isfinite(post_logits_flip).all().item()
                )
                if not post_finite:
                    self.restore_weights(snapshot)
                    return pre_logits.detach(), TTACaseResult(
                        pre_score=pre_score,
                        post_score=pre_score,
                        score_delta=0.0,
                        pre_fg_ratio=pre_fg_ratio,
                        post_fg_ratio=pre_fg_ratio,
                        accepted=False,
                        rolled_back=True,
                        reason="non_finite_post_logits",
                        steps_executed=steps_run,
                        num_adapted_params=num_adapted_params,
                        mean_loss=mean_loss,
                        pre_metrics=pre_metrics,
                        post_metrics=pre_metrics,
                    )
                post_metrics = self.estimator.score_logits_or_probs(
                    post_logits, post_logits_flip
                )
                post_score = float(post_metrics.quality_score)
                post_fg_ratio = float(post_metrics.fg_ratio)

            rollback_reason: str | None = None
            if post_fg_ratio < float(self.config.min_fg_ratio):
                rollback_reason = "fg_collapse_low"
            elif post_fg_ratio > float(self.config.max_fg_ratio):
                rollback_reason = "fg_collapse_high"
            elif self.config.max_fg_ratio_rel_drift is not None:
                rel_limit = max(
                    0.05,
                    float(self.config.max_fg_ratio_rel_drift) * max(pre_fg_ratio, 0.02),
                )
                if (post_fg_ratio - pre_fg_ratio) > rel_limit:
                    rollback_reason = "fg_collapse_high"
                elif (pre_fg_ratio - post_fg_ratio) > rel_limit:
                    rollback_reason = "fg_collapse_low"

            if rollback_reason is None:
                if self.config.min_score_gain is not None:
                    if post_score < pre_score + float(self.config.min_score_gain):
                        rollback_reason = "score_drop"
                elif post_score < pre_score - float(self.config.rollback_margin):
                    rollback_reason = "score_drop"

            if rollback_reason is not None:
                self.restore_weights(snapshot)
                return pre_logits.detach(), TTACaseResult(
                    pre_score=pre_score,
                    post_score=post_score,
                    score_delta=float(post_score - pre_score),
                    pre_fg_ratio=pre_fg_ratio,
                    post_fg_ratio=post_fg_ratio,
                    accepted=False,
                    rolled_back=True,
                    reason=rollback_reason,
                    steps_executed=steps_run,
                    num_adapted_params=num_adapted_params,
                    mean_loss=mean_loss,
                    pre_metrics=pre_metrics,
                    post_metrics=post_metrics,
                )

            out_logits = post_logits.detach()
            if effective_reset:
                self.restore_weights(snapshot)

            return out_logits, TTACaseResult(
                pre_score=pre_score,
                post_score=post_score,
                score_delta=float(post_score - pre_score),
                pre_fg_ratio=pre_fg_ratio,
                post_fg_ratio=post_fg_ratio,
                accepted=True,
                rolled_back=False,
                reason="accepted",
                steps_executed=steps_run,
                num_adapted_params=num_adapted_params,
                mean_loss=mean_loss,
                pre_metrics=pre_metrics,
                post_metrics=post_metrics,
            )
        finally:
            for name, param in self.model.named_parameters():
                if name in orig_requires_grad:
                    param.requires_grad_(orig_requires_grad[name])
            self.model.train(was_training)

    def adapt_and_predict(
        self,
        x: torch.Tensor,
        *,
        reset_after: bool | None = None,
    ) -> tuple[torch.Tensor, TTACaseResult]:
        """Alias for `adapt_batch` returning `(logits, TTACaseResult)`."""
        return self.adapt_batch(x, reset_after=reset_after)

    def adapt_cohort(
        self,
        batches: Iterable[torch.Tensor],
        *,
        reset_before: bool = True,
        reset_after: bool = False,
    ) -> list[TTACaseResult]:
        """Adapt sequentially across a target-center cohort with optional pre/post base reset."""
        if reset_before:
            self.reset_to_base_weights()
        results: list[TTACaseResult] = []
        try:
            for batch in batches:
                _, res = self.adapt_batch(batch, reset_after=self.config.episodic_reset)
                results.append(res)
        finally:
            if reset_after:
                self.reset_to_base_weights()
        return results


def _compute_flip_disagreement(pre_metrics: LabelFreeQualityMetrics) -> float:
    """Bounded [0, 1] horizontal-flip disagreement derived from LFQE dual-view agreement."""
    return float(max(0.0, min(1.0, 1.0 - float(pre_metrics.agreement_score))))


def calibrate_shift_gate_on_dev(
    model: nn.Module,
    dev_images: Iterable[torch.Tensor],
    *,
    quantile: float = 0.15,
    flip_quantile: float = 0.85,
    device: torch.device | str | None = None,
    estimator: LabelFreeQualityEstimator | None = None,
) -> dict[str, float]:
    """
    Calibrate Shift-Gate LFQE and horizontal-flip disagreement thresholds strictly from
    unlabeled source `control_dev` images (zero target-center data or labels).
    """
    est = estimator or LabelFreeQualityEstimator()
    q_lfqe = float(max(0.0, min(1.0, float(quantile))))
    q_flip = float(max(0.0, min(1.0, float(flip_quantile))))

    if device is not None:
        target_device = torch.device(device)
    else:
        target_device = next((p.device for p in model.parameters()), torch.device("cpu"))

    was_training = bool(model.training)
    model.eval()
    scores: list[float] = []
    flip_disagreements: list[float] = []

    try:
        with torch.no_grad():
            for raw in dev_images:
                img = raw if isinstance(raw, torch.Tensor) else torch.as_tensor(raw)
                if img.ndim == 3:
                    img = img.unsqueeze(0)
                x = img.to(device=target_device, dtype=torch.float32)
                logits = _extract_logits(model(x))
                x_flip = torch.flip(x, dims=(-1,))
                logits_flip = torch.flip(_extract_logits(model(x_flip)), dims=(-1,))
                metrics = est.score_logits_or_probs(logits, logits_flip)
                scores.append(float(metrics.quality_score))
                flip_disagreements.append(_compute_flip_disagreement(metrics))
    finally:
        model.train(was_training)

    if not scores:
        raise ValueError("calibrate_shift_gate_on_dev requires at least one source control_dev image.")

    score_arr = np.asarray(scores, dtype=np.float64)
    flip_arr = np.asarray(flip_disagreements, dtype=np.float64)
    return {
        "shift_gate_lfqe_threshold": float(np.quantile(score_arr, q_lfqe)),
        "shift_gate_flip_disagreement": float(np.quantile(flip_arr, q_flip)),
        "dev_lfqe_mean": float(np.mean(score_arr)),
        "dev_flip_disagreement_mean": float(np.mean(flip_arr)),
        "n_dev_cases": float(len(scores)),
        "quantile": q_lfqe,
        "flip_quantile": q_flip,
    }
