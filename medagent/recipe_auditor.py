"""Pillar B Static Training Recipe Auditor & Backbone Recipe Registry for MedAgent v6."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class BackboneRecipeSpec:
    """Reference training recipe specification for a MedAgent 2D/3D backbone."""

    backbone: str
    spatial_dims: int
    default_pretrained: bool
    recommended_base_lr: float
    min_base_lr: float | None = None
    max_base_lr: float | None = None
    recommended_encoder_lr_mult: float = 1.0
    max_encoder_lr_mult: float | None = None
    recommended_lr_warmup_steps: int = 0
    min_lr_warmup_steps: int = 0
    recommended_weight_decay: float = 1e-4
    min_weight_decay: float = 0.0
    freeze_encoder_on_few_labels: bool = False
    few_labels_threshold: int = 300
    warn_if_unpretrained_on_few_labels: bool = False
    recommended_img_size: int | tuple[int, ...] = 352
    min_img_size: int | None = None
    recommended_ssl_engine: str = "ad_mt"
    recommended_deep_supervision: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if isinstance(payload.get("recommended_img_size"), tuple):
            payload["recommended_img_size"] = list(payload["recommended_img_size"])
        return payload


@dataclass
class RecipeFinding:
    """Single static-audit finding against a backbone recipe specification."""

    code: str
    severity: Literal["error", "warning", "info"]
    field: str
    message: str
    actual: Any = None
    expected: Any = None
    fix_applied: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "field": self.field,
            "message": self.message,
            "actual": _json_safe(self.actual),
            "expected": _json_safe(self.expected),
            "fix_applied": bool(self.fix_applied),
        }


@dataclass
class RecipeAuditReport:
    """Structured audit report returned by `audit_training_recipe`."""

    backbone: str
    num_labeled_cases: int | None
    passed: bool
    auto_fix_applied: bool
    findings: list[RecipeFinding] = field(default_factory=list)
    recommended_config: dict[str, Any] = field(default_factory=dict)
    patched_config: dict[str, Any] = field(default_factory=dict)

    @property
    def errors(self) -> list[RecipeFinding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[RecipeFinding]:
        return [f for f in self.findings if f.severity == "warning"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "backbone": self.backbone,
            "num_labeled_cases": self.num_labeled_cases,
            "passed": bool(self.passed),
            "auto_fix_applied": bool(self.auto_fix_applied),
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "findings": [f.to_dict() for f in self.findings],
            "recommended_config": _json_safe(self.recommended_config),
            "patched_config": _json_safe(self.patched_config),
        }


def _json_safe(val: Any) -> Any:
    if isinstance(val, dict):
        return {str(k): _json_safe(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_json_safe(v) for v in val]
    if isinstance(val, (str, int, float, bool)) or val is None:
        return val
    return str(val)


BUILT_IN_RECIPES: dict[str, BackboneRecipeSpec] = {
    "sam2_unet": BackboneRecipeSpec(
        backbone="sam2_unet",
        spatial_dims=2,
        default_pretrained=True,
        recommended_base_lr=1e-3,
        min_base_lr=5e-4,
        max_base_lr=5e-3,
        recommended_encoder_lr_mult=0.05,
        max_encoder_lr_mult=0.05,
        recommended_lr_warmup_steps=60,
        min_lr_warmup_steps=0,
        recommended_weight_decay=0.01,
        min_weight_decay=0.0,
        freeze_encoder_on_few_labels=True,
        few_labels_threshold=300,
        warn_if_unpretrained_on_few_labels=True,
        recommended_img_size=(352, 352),
        min_img_size=352,
        recommended_ssl_engine="ad_mt",
        recommended_deep_supervision=True,
        notes=(
            "Pretrained SAM2 Hiera-Tiny on <=300 labeled images requires frozen encoder (or <=0.05x LR), "
            "high adapter/decoder LR (>=5e-4, rec 1e-3), and >=352x352 spatial resolution."
        ),
    ),
    "unimatch_v2_dinov2": BackboneRecipeSpec(
        backbone="unimatch_v2_dinov2",
        spatial_dims=2,
        default_pretrained=True,
        recommended_base_lr=2e-4,
        min_base_lr=5e-5,
        max_base_lr=5e-4,
        recommended_encoder_lr_mult=0.025,
        max_encoder_lr_mult=0.05,
        recommended_lr_warmup_steps=60,
        min_lr_warmup_steps=40,
        recommended_weight_decay=0.01,
        min_weight_decay=0.01,
        freeze_encoder_on_few_labels=False,
        few_labels_threshold=300,
        warn_if_unpretrained_on_few_labels=True,
        recommended_img_size=(352, 352),
        min_img_size=352,
        recommended_ssl_engine="unimatch_v2",
        recommended_deep_supervision=False,
        notes=(
            "Pretrained DINOv2 ViT-S/14 requires differential LR (<=0.05x, rec 0.025x -> 5e-6 vs 2e-4), "
            "linear LR warmup (>=40 steps, rec 60), weight_decay >= 0.01, and >=352x352 input."
        ),
    ),
    "vm_unet_2d": BackboneRecipeSpec(
        backbone="vm_unet_2d",
        spatial_dims=2,
        default_pretrained=False,
        recommended_base_lr=3e-4,
        min_base_lr=5e-5,
        max_base_lr=2e-3,
        recommended_encoder_lr_mult=0.1,
        max_encoder_lr_mult=0.2,
        recommended_lr_warmup_steps=60,
        min_lr_warmup_steps=40,
        recommended_weight_decay=0.01,
        min_weight_decay=0.01,
        freeze_encoder_on_few_labels=False,
        few_labels_threshold=300,
        warn_if_unpretrained_on_few_labels=True,
        recommended_img_size=(352, 352),
        min_img_size=352,
        recommended_ssl_engine="ad_mt",
        recommended_deep_supervision=False,
        notes=(
            "Pretrained MambaOut-Tiny VM-UNet on few labels avoids scratch underfitting; requires "
            "encoder_lr_mult <= 0.2 (rec 0.1), lr_warmup_steps >= 40 (rec 60), weight_decay >= 0.01, >=352x352."
        ),
    ),
    "polyp_pvt": BackboneRecipeSpec(
        backbone="polyp_pvt",
        spatial_dims=2,
        default_pretrained=True,
        recommended_base_lr=3e-4,
        min_base_lr=5e-5,
        max_base_lr=2e-3,
        recommended_encoder_lr_mult=0.2,
        max_encoder_lr_mult=0.3,
        recommended_lr_warmup_steps=60,
        min_lr_warmup_steps=40,
        recommended_weight_decay=0.01,
        min_weight_decay=0.01,
        freeze_encoder_on_few_labels=False,
        few_labels_threshold=300,
        warn_if_unpretrained_on_few_labels=True,
        recommended_img_size=(352, 352),
        min_img_size=352,
        recommended_ssl_engine="ad_mt",
        recommended_deep_supervision=True,
        notes=(
            "Polyp-PVT requires encoder_lr_mult <= 0.3 (rec 0.2), lr_warmup_steps >= 40 (rec 60), "
            "weight_decay >= 0.01, and >=352x352 input resolution."
        ),
    ),
    "att_unet_r34": BackboneRecipeSpec(
        backbone="att_unet_r34",
        spatial_dims=2,
        default_pretrained=True,
        recommended_base_lr=5e-4,
        min_base_lr=1e-4,
        max_base_lr=2e-3,
        recommended_encoder_lr_mult=0.5,
        max_encoder_lr_mult=1.0,
        recommended_lr_warmup_steps=40,
        min_lr_warmup_steps=0,
        recommended_weight_decay=1e-4,
        min_weight_decay=0.0,
        freeze_encoder_on_few_labels=False,
        few_labels_threshold=300,
        warn_if_unpretrained_on_few_labels=True,
        recommended_img_size=(352, 352),
        min_img_size=256,
        recommended_ssl_engine="bcp",
        recommended_deep_supervision=True,
        notes="ResNet34 Attention U-Net with deep supervision; 5e-4 AdamW.",
    ),
    "medsam_2d": BackboneRecipeSpec(
        backbone="medsam_2d",
        spatial_dims=2,
        default_pretrained=False,
        recommended_base_lr=3e-4,
        min_base_lr=1e-4,
        max_base_lr=1e-3,
        recommended_encoder_lr_mult=1.0,
        max_encoder_lr_mult=1.0,
        recommended_lr_warmup_steps=0,
        min_lr_warmup_steps=0,
        recommended_weight_decay=1e-4,
        min_weight_decay=0.0,
        freeze_encoder_on_few_labels=False,
        few_labels_threshold=300,
        warn_if_unpretrained_on_few_labels=False,
        recommended_img_size=(256, 256),
        min_img_size=256,
        recommended_ssl_engine="bcp",
        recommended_deep_supervision=False,
        notes="Prompt-conditioned 2D ViT MedSAM baseline; trained from scratch in v4.",
    ),
    "medsam2_3d": BackboneRecipeSpec(
        backbone="medsam2_3d",
        spatial_dims=3,
        default_pretrained=True,
        recommended_base_lr=3e-4,
        min_base_lr=1e-4,
        max_base_lr=1e-3,
        recommended_encoder_lr_mult=0.1,
        max_encoder_lr_mult=1.0,
        recommended_lr_warmup_steps=0,
        min_lr_warmup_steps=0,
        recommended_weight_decay=1e-4,
        min_weight_decay=0.0,
        freeze_encoder_on_few_labels=False,
        few_labels_threshold=30,
        warn_if_unpretrained_on_few_labels=True,
        recommended_img_size=(96, 96, 64),
        min_img_size=32,
        recommended_ssl_engine="ad_mt",
        recommended_deep_supervision=False,
        notes="MedSAM2-3D slice Hiera-Tiny + cross-slice memory attention; 30k AMOS recipe.",
    ),
    "nnunet_resenc_3d": BackboneRecipeSpec(
        backbone="nnunet_resenc_3d",
        spatial_dims=3,
        default_pretrained=False,
        recommended_base_lr=1e-3,
        min_base_lr=1e-4,
        max_base_lr=1e-2,
        recommended_encoder_lr_mult=1.0,
        max_encoder_lr_mult=1.0,
        recommended_lr_warmup_steps=0,
        min_lr_warmup_steps=0,
        recommended_weight_decay=1e-4,
        min_weight_decay=0.0,
        freeze_encoder_on_few_labels=False,
        few_labels_threshold=30,
        warn_if_unpretrained_on_few_labels=False,
        recommended_img_size=(96, 96, 64),
        min_img_size=32,
        recommended_ssl_engine="ad_mt",
        recommended_deep_supervision=True,
        notes="nnU-Net ResEnc-M 3D scratch baseline with 2x deep supervision.",
    ),
    "primus_3d": BackboneRecipeSpec(
        backbone="primus_3d",
        spatial_dims=3,
        default_pretrained=False,
        recommended_base_lr=3e-4,
        min_base_lr=5e-5,
        max_base_lr=1e-3,
        recommended_encoder_lr_mult=1.0,
        max_encoder_lr_mult=1.0,
        recommended_lr_warmup_steps=0,
        min_lr_warmup_steps=0,
        recommended_weight_decay=1e-4,
        min_weight_decay=0.0,
        freeze_encoder_on_few_labels=False,
        few_labels_threshold=30,
        warn_if_unpretrained_on_few_labels=False,
        recommended_img_size=(96, 96, 64),
        min_img_size=32,
        recommended_ssl_engine="ad_mt",
        recommended_deep_supervision=False,
        notes="Primus-3D pure-ViT 3D architecture; lr=3e-4 on 96x96x64.",
    ),
    "segmamba_3d": BackboneRecipeSpec(
        backbone="segmamba_3d",
        spatial_dims=3,
        default_pretrained=False,
        recommended_base_lr=4e-4,
        min_base_lr=5e-5,
        max_base_lr=1e-3,
        recommended_encoder_lr_mult=1.0,
        max_encoder_lr_mult=1.0,
        recommended_lr_warmup_steps=0,
        min_lr_warmup_steps=0,
        recommended_weight_decay=1e-4,
        min_weight_decay=0.0,
        freeze_encoder_on_few_labels=False,
        few_labels_threshold=30,
        warn_if_unpretrained_on_few_labels=False,
        recommended_img_size=(96, 96, 64),
        min_img_size=32,
        recommended_ssl_engine="ad_mt",
        recommended_deep_supervision=False,
        notes="SegMamba-3D (ToM+GSC) 3D architecture; lr=4e-4 on 96x96x64.",
    ),
}


def _extract_effective_cfg(backbone: str, training_cfg: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Merge top-level training defaults with `backbone_overrides[backbone]` if present."""
    overrides = training_cfg.get("backbone_overrides")
    if isinstance(overrides, dict):
        eff = {k: v for k, v in training_cfg.items() if k != "backbone_overrides"}
        bb_ov = overrides.get(backbone)
        if isinstance(bb_ov, dict):
            eff.update(bb_ov)
        return eff, True
    return dict(training_cfg), False


def _min_spatial_extent(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return int(val)
    if isinstance(val, (list, tuple)) and len(val) > 0:
        nums = [int(v) for v in val if not isinstance(v, bool)]
        return min(nums) if nums else None
    return None


def _format_spatial_target(orig_val: Any, target: int | tuple[int, ...]) -> Any:
    if isinstance(target, int):
        if isinstance(orig_val, int) and not isinstance(orig_val, bool):
            return int(target)
        if isinstance(orig_val, tuple):
            return tuple(max(int(v), target) for v in orig_val)
        if isinstance(orig_val, list) and orig_val:
            return [max(int(v), target) for v in orig_val]
        return [target, target]
    if isinstance(orig_val, tuple):
        return tuple(int(v) for v in target)
    return [int(v) for v in target]


def _apply_patch(
    patched: dict[str, Any],
    backbone: str,
    has_overrides: bool,
    key: str,
    value: Any,
    *,
    prefer_top_level: bool = False,
) -> None:
    if not has_overrides:
        patched[key] = value
        return
    if prefer_top_level and key in patched:
        patched[key] = value
        return
    overrides = patched.setdefault("backbone_overrides", {})
    if isinstance(overrides, dict):
        bb_dict = overrides.setdefault(backbone, {})
        if isinstance(bb_dict, dict):
            bb_dict[key] = value


def _build_recommended_config(spec: BackboneRecipeSpec) -> dict[str, Any]:
    size_key = "img_size" if spec.spatial_dims == 2 else "patch_size"
    rec_size = (
        list(spec.recommended_img_size)
        if isinstance(spec.recommended_img_size, tuple)
        else spec.recommended_img_size
    )
    cfg: dict[str, Any] = {
        "pretrained": True if spec.warn_if_unpretrained_on_few_labels else spec.default_pretrained,
        "base_lr": float(spec.recommended_base_lr),
        "encoder_lr_mult": float(spec.recommended_encoder_lr_mult),
        "lr_warmup_steps": int(spec.recommended_lr_warmup_steps),
        "weight_decay": float(spec.recommended_weight_decay),
        "freeze_encoder": bool(spec.freeze_encoder_on_few_labels),
        "ssl_engine": spec.recommended_ssl_engine,
        "deep_supervision": bool(spec.recommended_deep_supervision),
        size_key: rec_size,
    }
    return cfg


def audit_training_recipe(
    backbone: str,
    training_cfg: dict[str, Any],
    *,
    num_labeled_cases: int | None = None,
    auto_fix: bool = False,
) -> RecipeAuditReport:
    """
    Statically audit a training recipe dict against built-in backbone stability rules.

    When `auto_fix=False`, `patched_config` is left untouched (equal to a deep copy of
    `training_cfg`) while `findings` and `recommended_config` are populated.
    When `auto_fix=True`, `patched_config` returns a clean patched copy of `training_cfg`.
    """
    bb = str(backbone or "").strip().lower()
    patched = copy.deepcopy(training_cfg)
    if bb not in BUILT_IN_RECIPES:
        finding = RecipeFinding(
            code="UNKNOWN_BACKBONE",
            severity="error",
            field="backbone",
            message=f"Backbone '{backbone}' is not in BUILT_IN_RECIPES ({sorted(BUILT_IN_RECIPES.keys())}).",
            actual=backbone,
            expected=sorted(BUILT_IN_RECIPES.keys()),
            fix_applied=False,
        )
        return RecipeAuditReport(
            backbone=bb,
            num_labeled_cases=num_labeled_cases,
            passed=False,
            auto_fix_applied=bool(auto_fix),
            findings=[finding],
            recommended_config={},
            patched_config=patched,
        )

    spec = BUILT_IN_RECIPES[bb]
    eff_cfg, has_overrides = _extract_effective_cfg(bb, training_cfg)
    rec_cfg = _build_recommended_config(spec)
    findings: list[RecipeFinding] = []

    few_labels = (num_labeled_cases is None) or (int(num_labeled_cases) <= spec.few_labels_threshold)
    pretrained_flag = bool(
        eff_cfg["pretrained"]
        if ("pretrained" in eff_cfg and eff_cfg["pretrained"] is not None)
        else spec.default_pretrained
    )

    # 1. Pretrained check on few labels
    if spec.warn_if_unpretrained_on_few_labels and (not pretrained_flag) and few_labels:
        findings.append(
            RecipeFinding(
                code="UNPRETRAINED_ON_FEW_LABELS",
                severity="warning",
                field="pretrained",
                message=(
                    f"{bb} with pretrained=False on few labeled cases (n={num_labeled_cases}) "
                    "risks severe underfitting; enable pretrained=True."
                ),
                actual=pretrained_flag,
                expected=True,
                fix_applied=bool(auto_fix),
            )
        )
        if auto_fix:
            _apply_patch(patched, bb, has_overrides, "pretrained", True)

    # 2. Spatial resolution / patch size check
    spatial_key = "patch_size" if ("patch_size" in eff_cfg and "img_size" not in eff_cfg) else "img_size"
    raw_spatial = eff_cfg.get("img_size", eff_cfg.get("patch_size"))
    min_extent = _min_spatial_extent(raw_spatial)
    if spec.min_img_size is not None and (min_extent is None or min_extent < spec.min_img_size):
        target_sz = (
            spec.min_img_size
            if spec.spatial_dims == 2
            else spec.recommended_img_size
        )
        fixed_val = _format_spatial_target(raw_spatial, target_sz)
        findings.append(
            RecipeFinding(
                code="LOW_IMG_SIZE",
                severity="error",
                field=spatial_key,
                message=(
                    f"{bb} requires {spatial_key} >= {spec.min_img_size} for multi-scale/patch "
                    f"fidelity (got {raw_spatial})."
                ),
                actual=raw_spatial,
                expected=f">= {spec.min_img_size}",
                fix_applied=bool(auto_fix),
            )
        )
        if auto_fix:
            _apply_patch(
                patched,
                bb,
                has_overrides,
                spatial_key,
                fixed_val,
                prefer_top_level=(spatial_key in patched),
            )

    # 3. Backbone-specific freeze / differential LR / base LR checks
    freeze_encoder = bool(eff_cfg.get("freeze_encoder", False))
    enc_lr_mult = float(eff_cfg.get("encoder_lr_mult", 1.0))
    raw_base_lr = eff_cfg.get("base_lr")
    base_lr = float(raw_base_lr) if raw_base_lr is not None else None

    if bb == "sam2_unet":
        if pretrained_flag and few_labels:
            if (not freeze_encoder) and (enc_lr_mult > float(spec.max_encoder_lr_mult or 0.05)):
                findings.append(
                    RecipeFinding(
                        code="SAM2_ENCODER_UNFROZEN_FEW_LABELS",
                        severity="error",
                        field="freeze_encoder",
                        message=(
                            "sam2_unet with pretrained=True on few labeled cases requires "
                            "freeze_encoder=True (or encoder_lr_mult <= 0.05) to prevent backbone collapse."
                        ),
                        actual={"freeze_encoder": freeze_encoder, "encoder_lr_mult": enc_lr_mult},
                        expected={"freeze_encoder": True, "encoder_lr_mult": "<= 0.05"},
                        fix_applied=bool(auto_fix),
                    )
                )
                if auto_fix:
                    _apply_patch(patched, bb, has_overrides, "freeze_encoder", True)
                    _apply_patch(patched, bb, has_overrides, "encoder_lr_mult", spec.recommended_encoder_lr_mult)
            if base_lr is None or base_lr < float(spec.min_base_lr or 5e-4):
                findings.append(
                    RecipeFinding(
                        code="SAM2_LOW_DECODER_LR",
                        severity="error",
                        field="base_lr",
                        message=(
                            f"sam2_unet decoder/adapter base_lr={base_lr} is below 5e-4 "
                            f"(recommended {spec.recommended_base_lr})."
                        ),
                        actual=base_lr,
                        expected=f">= {spec.min_base_lr} (recommended {spec.recommended_base_lr})",
                        fix_applied=bool(auto_fix),
                    )
                )
                if auto_fix:
                    _apply_patch(patched, bb, has_overrides, "base_lr", float(spec.recommended_base_lr))
        elif base_lr is not None and (base_lr <= 0.0 or (spec.max_base_lr is not None and base_lr > spec.max_base_lr)):
            findings.append(
                RecipeFinding(
                    code="OUT_OF_RANGE_BASE_LR",
                    severity="error",
                    field="base_lr",
                    message=f"{bb} base_lr={base_lr} out of safe bounds.",
                    actual=base_lr,
                    expected=f"<= {spec.max_base_lr}",
                    fix_applied=bool(auto_fix),
                )
            )
            if auto_fix:
                _apply_patch(patched, bb, has_overrides, "base_lr", float(spec.recommended_base_lr))

    elif bb == "unimatch_v2_dinov2":
        if pretrained_flag and spec.max_encoder_lr_mult is not None and enc_lr_mult > spec.max_encoder_lr_mult:
            findings.append(
                RecipeFinding(
                    code="MISSING_DIFFERENTIAL_LR",
                    severity="error",
                    field="encoder_lr_mult",
                    message=(
                        f"unimatch_v2_dinov2 (pretrained=True) requires encoder_lr_mult <= "
                        f"{spec.max_encoder_lr_mult} (recommended {spec.recommended_encoder_lr_mult}); "
                        f"got {enc_lr_mult}."
                    ),
                    actual=enc_lr_mult,
                    expected=f"<= {spec.max_encoder_lr_mult} (recommended {spec.recommended_encoder_lr_mult})",
                    fix_applied=bool(auto_fix),
                )
            )
            if auto_fix:
                _apply_patch(patched, bb, has_overrides, "encoder_lr_mult", spec.recommended_encoder_lr_mult)

        if base_lr is not None:
            if base_lr <= 0.0 or (spec.max_base_lr is not None and base_lr > spec.max_base_lr) or (
                spec.min_base_lr is not None and base_lr < spec.min_base_lr
            ):
                findings.append(
                    RecipeFinding(
                        code="DINOV2_UNSAFE_BASE_LR",
                        severity="error",
                        field="base_lr",
                        message=(
                            f"unimatch_v2_dinov2 base_lr={base_lr} out of range "
                            f"[{spec.min_base_lr}, {spec.max_base_lr}] (recommended {spec.recommended_base_lr})."
                        ),
                        actual=base_lr,
                        expected=spec.recommended_base_lr,
                        fix_applied=bool(auto_fix),
                    )
                )
                if auto_fix:
                    _apply_patch(patched, bb, has_overrides, "base_lr", float(spec.recommended_base_lr))
            elif base_lr < 1.5e-4 or base_lr > 3e-4:
                findings.append(
                    RecipeFinding(
                        code="DINOV2_SUBOPTIMAL_BASE_LR",
                        severity="warning",
                        field="base_lr",
                        message=(
                            f"unimatch_v2_dinov2 base_lr={base_lr} differs from recommended "
                            f"{spec.recommended_base_lr} (40x ratio with encoder_lr_mult=0.025)."
                        ),
                        actual=base_lr,
                        expected=spec.recommended_base_lr,
                        fix_applied=bool(auto_fix),
                    )
                )
                if auto_fix:
                    _apply_patch(patched, bb, has_overrides, "base_lr", float(spec.recommended_base_lr))

    else:
        # Generic differential LR & base LR checks for vm_unet_2d, polyp_pvt, att_unet_r34, medsam_2d, 3D
        if spec.max_encoder_lr_mult is not None and enc_lr_mult > spec.max_encoder_lr_mult:
            findings.append(
                RecipeFinding(
                    code="HIGH_ENCODER_LR_MULT",
                    severity="error",
                    field="encoder_lr_mult",
                    message=(
                        f"{bb} requires encoder_lr_mult <= {spec.max_encoder_lr_mult} "
                        f"(recommended {spec.recommended_encoder_lr_mult}); got {enc_lr_mult}."
                    ),
                    actual=enc_lr_mult,
                    expected=f"<= {spec.max_encoder_lr_mult} (recommended {spec.recommended_encoder_lr_mult})",
                    fix_applied=bool(auto_fix),
                )
            )
            if auto_fix:
                _apply_patch(patched, bb, has_overrides, "encoder_lr_mult", spec.recommended_encoder_lr_mult)

        if base_lr is not None:
            too_low = spec.min_base_lr is not None and base_lr < spec.min_base_lr
            too_high = spec.max_base_lr is not None and base_lr > spec.max_base_lr
            if base_lr <= 0.0 or too_low or too_high:
                findings.append(
                    RecipeFinding(
                        code="OUT_OF_RANGE_BASE_LR",
                        severity="error",
                        field="base_lr",
                        message=(
                            f"{bb} base_lr={base_lr} outside [{spec.min_base_lr}, {spec.max_base_lr}] "
                            f"(recommended {spec.recommended_base_lr})."
                        ),
                        actual=base_lr,
                        expected=spec.recommended_base_lr,
                        fix_applied=bool(auto_fix),
                    )
                )
                if auto_fix:
                    _apply_patch(patched, bb, has_overrides, "base_lr", float(spec.recommended_base_lr))

    # 4. LR warmup steps check
    warmup_steps = int(eff_cfg.get("lr_warmup_steps", 0))
    if spec.min_lr_warmup_steps > 0 and warmup_steps < spec.min_lr_warmup_steps:
        findings.append(
            RecipeFinding(
                code="MISSING_LR_WARMUP",
                severity="error",
                field="lr_warmup_steps",
                message=(
                    f"{bb} requires lr_warmup_steps >= {spec.min_lr_warmup_steps} "
                    f"(recommended {spec.recommended_lr_warmup_steps}); got {warmup_steps}."
                ),
                actual=warmup_steps,
                expected=f">= {spec.min_lr_warmup_steps} (recommended {spec.recommended_lr_warmup_steps})",
                fix_applied=bool(auto_fix),
            )
        )
        if auto_fix:
            _apply_patch(patched, bb, has_overrides, "lr_warmup_steps", int(spec.recommended_lr_warmup_steps))

    # 5. Weight decay check
    weight_decay = float(eff_cfg.get("weight_decay", 1e-4))
    if spec.min_weight_decay > 0.0 and weight_decay < spec.min_weight_decay:
        findings.append(
            RecipeFinding(
                code="LOW_WEIGHT_DECAY",
                severity="error",
                field="weight_decay",
                message=(
                    f"{bb} requires weight_decay >= {spec.min_weight_decay} "
                    f"(recommended {spec.recommended_weight_decay}); got {weight_decay}."
                ),
                actual=weight_decay,
                expected=f">= {spec.min_weight_decay} (recommended {spec.recommended_weight_decay})",
                fix_applied=bool(auto_fix),
            )
        )
        if auto_fix:
            _apply_patch(patched, bb, has_overrides, "weight_decay", float(spec.recommended_weight_decay))

    passed = not any(f.severity == "error" for f in findings)
    return RecipeAuditReport(
        backbone=bb,
        num_labeled_cases=num_labeled_cases,
        passed=passed,
        auto_fix_applied=bool(auto_fix),
        findings=findings,
        recommended_config=rec_cfg,
        patched_config=patched,
    )
