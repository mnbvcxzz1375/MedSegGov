"""Trainer adapter implementations bridging MedAgent control plane to segmentation engines."""

from medagent.adapters.base import BaseTrainerAdapter

__all__ = [
    "BaseTrainerAdapter",
    "MedAgentCallback",
    "SimpleTorchAdapter",
    "Monai3DTrainerAdapter",
    "SUPPORTED_BACKBONES",
    "SUPPORTED_3D_SSL_ENGINES",
    "build_3d_backbone",
    "NNUNetResEnc3D",
    "Primus3D",
    "SegMamba3D",
    "MedSAM2_3D",
    "Vision2DTrainerAdapter",
    "SUPPORTED_2D_BACKBONES",
    "SUPPORTED_2D_SSL_ENGINES",
    "build_2d_backbone",
    "SAM2UNet2D",
    "UniMatchV2DINOv2Net",
    "VMUNet2D",
    "BACKBONE_ADAPTER_REGISTRY",
    "MedSegDiff3DAdapter",
    "NNUNetResEncAdapter",
    "SAMMed3DAdapter",
    "UMamba3DAdapter",
    "build_registered_adapter",
    "list_registered_backbones",
    "register_backbone_adapter",
]


def __getattr__(name: str):
    if name in ("SimpleTorchAdapter", "MedAgentCallback"):
        from medagent.adapters import simple_torch_adapter

        return getattr(simple_torch_adapter, name)
    if name in (
        "Monai3DTrainerAdapter",
        "SUPPORTED_BACKBONES",
        "SUPPORTED_3D_SSL_ENGINES",
        "build_3d_backbone",
    ):
        from medagent.adapters import monai_3d_adapter

        return getattr(monai_3d_adapter, name)
    if name in ("NNUNetResEnc3D", "Primus3D", "SegMamba3D", "MedSAM2_3D"):
        from medagent.adapters import sota_3d_2025

        return getattr(sota_3d_2025, name)
    if name in (
        "Vision2DTrainerAdapter",
        "SUPPORTED_2D_BACKBONES",
        "SUPPORTED_2D_SSL_ENGINES",
        "build_2d_backbone",
    ):
        from medagent.adapters import vision_2d_adapter

        return getattr(vision_2d_adapter, name)
    if name in ("SAM2UNet2D", "UniMatchV2DINOv2Net", "VMUNet2D"):
        from medagent.adapters import vision_2d_sota_2025

        return getattr(vision_2d_sota_2025, name)
    if name in (
        "BACKBONE_ADAPTER_REGISTRY",
        "MedSegDiff3DAdapter",
        "NNUNetResEncAdapter",
        "SAMMed3DAdapter",
        "UMamba3DAdapter",
        "build_registered_adapter",
        "list_registered_backbones",
        "register_backbone_adapter",
    ):
        from medagent.adapters import sota_registry

        return getattr(sota_registry, name)
    raise AttributeError(name)
