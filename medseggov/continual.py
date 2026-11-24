"""Continual new-organ anti-forgetting tools for MedSegGov (`medagent.continual_organ`)."""

from __future__ import annotations

from typing import Any

_TORCH_HINT = (
    "medseggov.continual requires PyTorch. "
    "Install with: pip install 'medseggov[torch]' (or 'medseggov[all]')."
)

_EXPORTS = (
    "ContinualBottleneckAdapter3D",
    "ContinualLabelMaskDataset",
    "ContinualRuleBasedPlanner",
    "apply_continual_adapter_and_heads_scope",
    "attach_continual_bottleneck_adapter",
    "build_ref_anchor_from_state_dict",
    "complete_old_organ_pseudo_labels",
    "compute_mib_unbiased_ce_loss",
    "compute_mib_unbiased_kd_loss",
    "expand_segmentation_head_mib",
    "extract_num_classes_from_state_dict",
    "has_continual_bottleneck_adapter",
)

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        from medagent import continual_organ
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] == "torch":
            raise ImportError(_TORCH_HINT) from exc
        raise
    return getattr(continual_organ, name)


def __dir__() -> list[str]:
    return sorted(__all__)
