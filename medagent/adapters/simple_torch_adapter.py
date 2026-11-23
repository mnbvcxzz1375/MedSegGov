"""5-minute PyTorch adapter (`SimpleTorchAdapter`) and `MedAgentCallback` for custom segmentation loops."""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import inspect
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn

from medagent.adapters.base import BaseTrainerAdapter
from medagent.nnunet_adapter import PolicyRuntimeConfig
from medagent.semi_supervised import update_ema_parameters

DEFAULT_DECODER_TOKENS: tuple[str, ...] = (
    "decoder",
    "up_layers",
    "up_samples",
    "up",
    "head",
    "seg_head",
    "out_conv",
    "out_head",
    "out",
    "conv_final",
    "seg_layers",
    "mask_decoder",
)

DEFAULT_ENCODER_TAIL_TOKENS: tuple[str, ...] = (
    "encoder.stages.3",
    "encoder.stages.4",
    "encoder.stages.5",
    "encoder4",
    "encoder10",
    "down_layers.3",
    "bottleneck",
    "context_encoder.stages.3",
    "neck",
    "mamba",
    "ssm",
)


def _count_positional_args(fn: Callable[..., Any]) -> tuple[int, bool]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return 4, True
    pos_count = 0
    has_varargs = False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            has_varargs = True
        elif param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            pos_count += 1
    return pos_count, has_varargs


class MedAgentCallback:
    """
    Lightweight callback tracking MedAgent policy transitions, segment steps,
    snapshots, and rollbacks for any PyTorch training loop.
    """

    def __init__(self) -> None:
        self.policy_config: PolicyRuntimeConfig = PolicyRuntimeConfig(policy_version=0)
        self.case_hardness: dict[str, float] = {}
        self.current_step: int = 0
        self.events: list[dict[str, Any]] = []
        self.adapter: "SimpleTorchAdapter | None" = None

    def attach(self, adapter: "SimpleTorchAdapter") -> None:
        self.adapter = adapter

    def on_policy_applied(
        self,
        policy_cfg: PolicyRuntimeConfig,
        case_hardness: dict[str, float] | None = None,
    ) -> None:
        self.policy_config = policy_cfg
        if case_hardness is not None:
            self.case_hardness = dict(case_hardness)
        self.events.append(
            {
                "event": "policy_applied",
                "step": int(self.current_step),
                "policy_version": int(policy_cfg.policy_version),
                "trainable_scope": str(policy_cfg.trainable_scope),
                "lr_scale": float(policy_cfg.lr_scale),
            }
        )

    def on_segment_begin(
        self,
        step: int,
        num_steps: int,
        policy_cfg: PolicyRuntimeConfig,
    ) -> None:
        self.current_step = int(step)
        self.policy_config = policy_cfg
        self.events.append(
            {
                "event": "segment_begin",
                "step": int(step),
                "num_steps": int(num_steps),
                "policy_version": int(policy_cfg.policy_version),
            }
        )

    def on_step_end(self, step: int, metrics: dict[str, Any] | None = None) -> None:
        self.current_step = int(step)
        self.events.append(
            {
                "event": "step_end",
                "step": int(step),
                "metrics": dict(metrics or {}),
            }
        )

    def on_segment_end(self, step: int, summary: dict[str, Any]) -> None:
        self.current_step = int(step)
        self.events.append(
            {
                "event": "segment_end",
                "step": int(step),
                "mean_loss": float(summary.get("mean_loss", 0.0)),
            }
        )

    def on_snapshot(self, dst_path: Path, step: int) -> None:
        self.events.append(
            {
                "event": "snapshot",
                "step": int(step),
                "path": str(dst_path),
            }
        )

    def on_restore(self, src_path: Path, step: int) -> None:
        self.current_step = int(step)
        self.events.append(
            {
                "event": "restore",
                "step": int(step),
                "path": str(src_path),
            }
        )

    def class_loss_weight_vector(
        self,
        num_classes: int,
        class_id_to_name: dict[int, str],
        device: Any = None,
    ) -> torch.Tensor:
        """Build a float32 per-class loss weight tensor reflecting `self.policy_config`."""
        cw = torch.ones((int(num_classes),), device=device, dtype=torch.float32)
        if self.policy_config.policy_version > 0:
            for cid in range(1, int(num_classes)):
                cname = class_id_to_name.get(cid, "")
                cw[cid] = float(self.policy_config.class_loss_weights.get(cname, 1.0))
        return cw


class SimpleTorchAdapter(BaseTrainerAdapter):
    """
    Zero-boilerplate `BaseTrainerAdapter` wrapping any PyTorch `nn.Module`, `Optimizer`,
    `train_step_fn`, and `eval_cases_fn` with atomic rollback (weights, optimizer,
    LR scheduler, EMA model, step counters, and NumPy/PyTorch RNG state).
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_step_fn: Callable[..., Any],
        eval_cases_fn: Callable[..., Iterable[dict[str, Any]]],
        *,
        lr_scheduler: Any | None = None,
        ema_model: nn.Module | None = None,
        base_lr: float | None = None,
        seed: int = 1234,
        decoder_name_tokens: Sequence[str] = DEFAULT_DECODER_TOKENS,
        encoder_tail_name_tokens: Sequence[str] = DEFAULT_ENCODER_TAIL_TOKENS,
        backbone_name: str = "custom_torch",
        device: str | torch.device | None = None,
        callbacks: Sequence[MedAgentCallback] | None = None,
        update_ema_on_step: bool | None = None,
        eval_with_ema: bool = True,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.train_step_fn = train_step_fn
        self.eval_cases_fn = eval_cases_fn
        self.lr_scheduler = lr_scheduler
        self.ema_model = ema_model
        self.backbone_name = str(backbone_name)
        self.decoder_name_tokens = tuple(str(t).lower() for t in decoder_name_tokens)
        self.encoder_tail_name_tokens = tuple(str(t).lower() for t in encoder_tail_name_tokens)
        self.update_ema_on_step = update_ema_on_step
        self.eval_with_ema = bool(eval_with_ema)

        if device is not None:
            self.device = torch.device(device)
            self.model.to(self.device)
            if self.ema_model is not None:
                self.ema_model.to(self.device)
        else:
            first_param = next(self.model.parameters(), None)
            self.device = first_param.device if first_param is not None else torch.device("cpu")

        if self.ema_model is not None:
            self.ema_model.eval()
            for p in self.ema_model.parameters():
                p.requires_grad_(False)

        pg_lrs = [float(pg.get("lr", 1e-3)) for pg in self.optimizer.param_groups]
        self.base_lr = float(base_lr) if base_lr is not None else (pg_lrs[0] if pg_lrs else 1e-3)
        if base_lr is not None and pg_lrs and pg_lrs[0] > 0:
            ratio0 = self.base_lr / pg_lrs[0]
            self._base_lrs = [lr * ratio0 for lr in pg_lrs]
        else:
            self._base_lrs = list(pg_lrs) if pg_lrs else [self.base_lr]

        self._applied_lr_scale: float = 1.0
        self.rng = np.random.RandomState(int(seed))
        torch.manual_seed(int(seed))

        self.total_steps: int = 1000
        self.optimizer_steps_executed: int = 0
        self.ssl_steps_executed: int = 0
        self.policy_config: PolicyRuntimeConfig = PolicyRuntimeConfig(policy_version=0)
        self.case_hardness_scores: dict[str, float] = {}
        self.callbacks: list[MedAgentCallback] = list(callbacks or [])
        for cb in self.callbacks:
            cb.attach(self)

        self._train_arity, self._train_varargs = _count_positional_args(train_step_fn)
        self._eval_arity, self._eval_varargs = _count_positional_args(eval_cases_fn)

    def configure_total_steps(self, max_steps: int) -> int:
        self.total_steps = max(1, int(max_steps))
        return self.total_steps

    def _apply_trainable_scope(self, scope: str) -> None:
        if scope == "all":
            for p in self.model.parameters():
                p.requires_grad_(True)
            return

        if scope == "decoder_and_heads":
            tokens = self.decoder_name_tokens
        else:
            tokens = self.decoder_name_tokens + self.encoder_tail_name_tokens

        matched_any = False
        for name, param in self.model.named_parameters():
            low = name.lower()
            keep = any(tok in low for tok in tokens)
            param.requires_grad_(bool(keep))
            if keep:
                matched_any = True

        # Safety guard: if custom module names match no token, keep parameters trainable
        if not matched_any:
            for p in self.model.parameters():
                p.requires_grad_(True)

    def _sync_lr_scale(self, new_scale: float) -> None:
        target = max(1e-4, float(new_scale))
        prev = self._applied_lr_scale if abs(self._applied_lr_scale) > 1e-12 else 1.0
        if abs(target - prev) <= 1e-9:
            return
        ratio = target / prev
        for pg in self.optimizer.param_groups:
            pg["lr"] = float(pg["lr"]) * ratio
        if self.lr_scheduler is not None and hasattr(self.lr_scheduler, "base_lrs"):
            self.lr_scheduler.base_lrs = [
                float(lr) * ratio for lr in self.lr_scheduler.base_lrs
            ]
        self._applied_lr_scale = target

    def apply_policy(
        self,
        policy_cfg: PolicyRuntimeConfig,
        case_hardness: dict[str, float] | None = None,
    ) -> None:
        self.policy_config = policy_cfg
        if case_hardness is not None:
            self.case_hardness_scores = dict(case_hardness)
        self._apply_trainable_scope(policy_cfg.trainable_scope)
        self._sync_lr_scale(float(policy_cfg.lr_scale))
        for cb in self.callbacks:
            cb.on_policy_applied(policy_cfg, case_hardness)

    def _invoke_train_step(self, step_idx: int) -> Any:
        if self._train_varargs or self._train_arity >= 4:
            return self.train_step_fn(self.model, self.optimizer, self.policy_config, step_idx)
        if self._train_arity == 3:
            return self.train_step_fn(self.model, self.optimizer, self.policy_config)
        if self._train_arity == 2:
            return self.train_step_fn(self.model, self.optimizer)
        if self._train_arity == 1:
            return self.train_step_fn(self.policy_config)
        return self.train_step_fn()

    def run_segment(self, num_steps: int) -> dict[str, Any]:
        self.model.train()
        for cb in self.callbacks:
            cb.on_segment_begin(self.optimizer_steps_executed, int(num_steps), self.policy_config)

        losses: list[float] = []
        unique_patients = 0
        last_ssl_tel: dict[str, Any] = {}

        for _ in range(int(num_steps)):
            prev_epoch = (
                getattr(self.lr_scheduler, "last_epoch", None)
                if self.lr_scheduler is not None
                else None
            )
            step_out = self._invoke_train_step(self.optimizer_steps_executed)
            self.optimizer_steps_executed += 1

            step_info: dict[str, Any] = {}
            if isinstance(step_out, dict):
                step_info = step_out
                raw_loss = step_out.get("loss", step_out.get("mean_loss", 0.0))
                loss_val = float(raw_loss.detach().item() if torch.is_tensor(raw_loss) else raw_loss)
                if "unique_patients_covered" in step_out:
                    unique_patients = max(unique_patients, int(step_out["unique_patients_covered"]))
                if step_out.get("ssl_telemetry"):
                    last_ssl_tel = dict(step_out["ssl_telemetry"])
            elif torch.is_tensor(step_out):
                loss_val = float(step_out.detach().item())
            elif step_out is not None:
                loss_val = float(step_out)
            else:
                loss_val = 0.0
            losses.append(loss_val)

            if self.lr_scheduler is not None and not step_info.get("stepped_scheduler", False):
                curr_epoch = getattr(self.lr_scheduler, "last_epoch", None)
                if prev_epoch is None or curr_epoch == prev_epoch:
                    self.lr_scheduler.step()

            should_ema = (
                self.ema_model is not None
                and not step_info.get("updated_ema", False)
                and (
                    self.update_ema_on_step is True
                    or (self.update_ema_on_step is None and self.policy_config.ssl_enabled)
                )
            )
            if should_ema and self.ema_model is not None:
                if self.policy_config.ssl_enabled:
                    self.ssl_steps_executed += 1
                update_ema_parameters(
                    self.model,
                    self.ema_model,
                    ema_decay=float(self.policy_config.ema_decay),
                )

            for cb in self.callbacks:
                cb.on_step_end(self.optimizer_steps_executed, {"loss": loss_val})

        summary: dict[str, Any] = {
            "backbone": self.backbone_name,
            "steps_executed": int(num_steps),
            "total_optimizer_steps": int(self.optimizer_steps_executed),
            "mean_loss": float(np.mean(losses)) if losses else 0.0,
            "seen_policy_versions": [int(self.policy_config.policy_version)],
            "unique_patients_covered": unique_patients,
            "ssl_telemetry": last_ssl_tel,
        }
        for cb in self.callbacks:
            cb.on_segment_end(self.optimizer_steps_executed, summary)
        return summary

    def get_eval_cases(self, tier: str) -> Iterable[dict[str, Any]]:
        eval_net = (
            self.ema_model
            if (self.eval_with_ema and self.ema_model is not None and self.policy_config.ssl_enabled)
            else self.model
        )
        eval_net.eval()
        if self._eval_varargs or self._eval_arity >= 3:
            return self.eval_cases_fn(eval_net, tier, self.policy_config)
        if self._eval_arity == 2:
            return self.eval_cases_fn(eval_net, tier)
        if self._eval_arity == 1:
            return self.eval_cases_fn(tier)
        return self.eval_cases_fn()

    def snapshot_to_file(self, dst_path: Path) -> Path:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "backbone": self.backbone_name,
            "optimizer_steps_executed": int(self.optimizer_steps_executed),
            "ssl_steps_executed": int(self.ssl_steps_executed),
            "policy_version": int(self.policy_config.policy_version),
            "lr_scale": float(self.policy_config.lr_scale),
            "applied_lr_scale": float(self._applied_lr_scale),
            "base_lrs": list(self._base_lrs),
            "model_state_dict": {
                k: v.detach().cpu() for k, v in self.model.state_dict().items()
            },
            "optimizer_state_dict": self.optimizer.state_dict(),
            "np_rng_state": self.rng.get_state(),
            "torch_rng_state": torch.get_rng_state(),
        }
        if self.lr_scheduler is not None and hasattr(self.lr_scheduler, "state_dict"):
            payload["lr_scheduler_state_dict"] = self.lr_scheduler.state_dict()
        if self.ema_model is not None:
            payload["ema_state_dict"] = {
                k: v.detach().cpu() for k, v in self.ema_model.state_dict().items()
            }
        if self.device.type == "cuda" and torch.cuda.is_available():
            payload["torch_cuda_rng_state"] = torch.cuda.get_rng_state(self.device).detach().cpu()

        tmp = dst_path.with_name(f".tmp_{dst_path.name}")
        torch.save(payload, str(tmp))
        os.replace(tmp, dst_path)
        for cb in self.callbacks:
            cb.on_snapshot(dst_path, self.optimizer_steps_executed)
        return dst_path

    def restore_from_file(
        self,
        src_path: Path,
        optimizer_steps_executed: int | None = None,
    ) -> None:
        ckpt = torch.load(str(src_path), map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if (
            self.lr_scheduler is not None
            and "lr_scheduler_state_dict" in ckpt
            and hasattr(self.lr_scheduler, "load_state_dict")
        ):
            self.lr_scheduler.load_state_dict(ckpt["lr_scheduler_state_dict"])
        if self.ema_model is not None and "ema_state_dict" in ckpt:
            self.ema_model.load_state_dict(ckpt["ema_state_dict"])
            self.ema_model.to(self.device)

        if optimizer_steps_executed is not None:
            self.optimizer_steps_executed = int(optimizer_steps_executed)
        else:
            self.optimizer_steps_executed = int(ckpt.get("optimizer_steps_executed", 0))
        self.ssl_steps_executed = int(ckpt.get("ssl_steps_executed", 0))
        if "lr_scale" in ckpt:
            self.policy_config.lr_scale = float(ckpt["lr_scale"])
        if "applied_lr_scale" in ckpt:
            self._applied_lr_scale = float(ckpt["applied_lr_scale"])
        if "base_lrs" in ckpt:
            self._base_lrs = [float(x) for x in ckpt["base_lrs"]]

        if "np_rng_state" in ckpt and ckpt["np_rng_state"] is not None:
            self.rng.set_state(ckpt["np_rng_state"])
        if "torch_rng_state" in ckpt and ckpt["torch_rng_state"] is not None:
            torch_rng = ckpt["torch_rng_state"]
            if not isinstance(torch_rng, torch.Tensor):
                torch_rng = torch.as_tensor(torch_rng, dtype=torch.uint8)
            else:
                torch_rng = torch_rng.to(device="cpu", dtype=torch.uint8)
            torch.set_rng_state(torch_rng)
        if (
            "torch_cuda_rng_state" in ckpt
            and ckpt["torch_cuda_rng_state"] is not None
            and self.device.type == "cuda"
            and torch.cuda.is_available()
        ):
            cuda_rng = ckpt["torch_cuda_rng_state"]
            if isinstance(cuda_rng, torch.Tensor):
                torch.cuda.set_rng_state(cuda_rng.to(device="cpu", dtype=torch.uint8), self.device)
        for cb in self.callbacks:
            cb.on_restore(src_path, self.optimizer_steps_executed)

    def shutdown_dataloaders(self) -> None:
        if hasattr(torch, "cuda") and callable(getattr(torch.cuda, "empty_cache", None)):
            torch.cuda.empty_cache()
