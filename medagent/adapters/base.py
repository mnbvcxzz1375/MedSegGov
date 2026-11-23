"""Abstract trainer adapter interface decoupling MedAgent governance from segmentation backbones."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

if TYPE_CHECKING:  # pragma: no cover
    from medagent.nnunet_adapter import PolicyRuntimeConfig


class BaseTrainerAdapter(ABC):
    """Unified runtime interface across nnU-Net, MONAI 3D CNN/Transformer, Prompt-Guided, and Diffusion backbones."""

    @abstractmethod
    def run_segment(self, num_steps: int) -> dict[str, Any]:
        """Execute `num_steps` optimizer updates and return exposure + telemetry stats."""

    @abstractmethod
    def get_eval_cases(self, tier: str) -> Iterable[dict[str, Any]]:
        """Yield or return evaluation dicts ({case_id, patient_id, pred, gt, spacing_mm}) for `tier`."""

    @abstractmethod
    def apply_policy(
        self,
        policy_cfg: "PolicyRuntimeConfig",
        case_hardness: dict[str, float] | None = None,
    ) -> None:
        """Apply updated runtime policy (sampling, loss, SSL, paradigm controls, trainable_scope)."""

    @abstractmethod
    def snapshot_to_file(self, dst_path: Path) -> Path:
        """Atomically persist trainable + EMA + step state to `dst_path`."""

    @abstractmethod
    def restore_from_file(
        self,
        src_path: Path,
        optimizer_steps_executed: int | None = None,
    ) -> None:
        """Restore weights, EMA state, and optimizer step counter from `src_path`."""

    @abstractmethod
    def configure_total_steps(self, max_steps: int) -> Any:
        """Configure learning rate schedule horizon for the full step budget."""

    @abstractmethod
    def shutdown_dataloaders(self) -> None:
        """Cleanly close workers/iterators and release device cache."""

    def set_ref_anchor_checkpoint(self, ckpt_path: str | Path | None) -> None:
        """Optional hook to bind or clear a frozen reference anchor checkpoint for KL retention."""
        del ckpt_path
        return None
