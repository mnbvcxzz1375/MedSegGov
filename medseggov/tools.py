"""Ergonomic high-level toolbox helpers for MedSegGov users."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

from medseggov.resources import get_builtin_seed_memory_path, get_skills_dir


def audit_recipe(
    backbone: str,
    training_cfg: dict[str, Any] | None = None,
    *,
    num_labeled_cases: int | None = None,
    labeled_count: int | None = None,
    auto_fix: bool = False,
    **overrides: Any,
) -> Any:
    """
    Validate a training recipe before launching GPU runs.

    Combines `training_cfg` with any keyword `overrides` (e.g. `img_size=352`,
    `freeze_encoder=True`, `encoder_lr_mult=0.05`, `pretrained=True`) and accepts
    `labeled_count` as an alias for `num_labeled_cases`.
    """
    from medagent.recipe_auditor import audit_training_recipe

    cfg: dict[str, Any] = dict(training_cfg or {})
    cfg.update(overrides)
    if "img_size" in cfg and isinstance(cfg["img_size"], int):
        sz = int(cfg["img_size"])
        cfg["img_size"] = [sz, sz]
    n_labeled = num_labeled_cases if num_labeled_cases is not None else labeled_count
    return audit_training_recipe(
        backbone=backbone,
        training_cfg=cfg,
        num_labeled_cases=n_labeled,
        auto_fix=auto_fix,
    )


def fit_pillar_g(
    cases: Iterable[dict[str, Any]],
    class_ids: Sequence[int] | None = None,
    class_id_to_name: dict[int, str] | None = None,
    *,
    dice_drop_tol: float = 0.001,
    sigma_candidates: Sequence[float] = (2.5, 3.0, 3.5),
    min_vox_quantiles: Sequence[float] = (0.05, 0.15, 0.25),
    max_workers: int | None = None,
) -> Any:
    """Fit a zero-retrain Pillar-G v2.1 3D anatomical postprocessing policy on dev cases."""
    from medagent.postprocess import fit_3d_anatomical_postprocess_on_control_dev

    return fit_3d_anatomical_postprocess_on_control_dev(
        cases=cases,
        class_ids=class_ids,
        class_id_to_name=class_id_to_name,
        dice_drop_tol=dice_drop_tol,
        sigma_candidates=sigma_candidates,
        min_vox_quantiles=min_vox_quantiles,
        max_workers=max_workers,
    )


def apply_pillar_g(pred: Any, policy: Any) -> Any:
    """Apply a fitted Pillar-G v2.1 policy to a 3D `(D, H, W)` segmentation mask."""
    from medagent.postprocess import apply_3d_anatomical_postprocess_to_pred

    return apply_3d_anatomical_postprocess_to_pred(pred=pred, policy=policy)


def load_builtin_experience_store(path: str | Path | None = None) -> Any:
    """Load the bundled (or custom) `CausalExperienceStore` JSON for zero-API planning."""
    from medagent.evolution import CausalExperienceStore

    target = Path(path) if path is not None else get_builtin_seed_memory_path()
    return CausalExperienceStore.load(target)


__all__ = [
    "audit_recipe",
    "fit_pillar_g",
    "apply_pillar_g",
    "load_builtin_experience_store",
    "get_skills_dir",
    "get_builtin_seed_memory_path",
]
