"""MedSegGov: Exogenous Closed-Loop Governance for 2D/3D Medical Image Segmentation."""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.9.1"

_OPTIONAL_EXTRAS = {
    "torch": "pip install 'medseggov[torch]'",
    "monai": "pip install 'medseggov[monai]'",
    "nnunetv2": "pip install 'medseggov[nnunet]'",
    "timm": "pip install 'medseggov[2d]'",
    "scipy": "pip install 'medseggov[2d]' (or 'medseggov[all]')",
    "nibabel": "pip install 'medseggov[monai]' (or 'medseggov[all]')",
    "PIL": "pip install 'medseggov[2d]'",
    "imageio": "pip install 'medseggov[2d]'",
    "h5py": "pip install 'medseggov[all]'",
}

_LAZY_SUBMODULES = ("continual", "resources", "tools", "cli")

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Schemas & Contracts
    "ActionProposal": ("medagent.schemas", "ActionProposal"),
    "DiagnosisBlock": ("medagent.schemas", "DiagnosisBlock"),
    "EmptyGTRules": ("medagent.schemas", "EmptyGTRules"),
    "EvaluationProtocol": ("medagent.schemas", "EvaluationProtocol"),
    "ObservationPacket": ("medagent.schemas", "ObservationPacket"),
    "ProvenanceManifest": ("medagent.schemas", "ProvenanceManifest"),
    "StageAndBudgetPolicy": ("medagent.schemas", "StageAndBudgetPolicy"),
    "export_all_schemas": ("medagent.schemas", "export_all_schemas"),
    # Closed-Loop Governance & Planners
    "StageAndBudgetController": ("medagent.controller", "StageAndBudgetController"),
    "HistoryStore": ("medagent.controller", "HistoryStore"),
    "RuleBasedPlanner": ("medagent.controller", "RuleBasedPlanner"),
    "SSLRuleBasedPlanner": ("medagent.controller", "SSLRuleBasedPlanner"),
    "BailianAgentClient": ("medagent.llm_agent", "BailianAgentClient"),
    "LLMPlannerClient": ("medagent.llm_agent", "BailianAgentClient"),
    "run_medagent_experiment": ("medagent.runner", "run_medagent_experiment"),
    "run_final_sealed_audit": ("medagent.runner", "run_final_sealed_audit"),
    # Causal Memory, Consolidation, SkeMex & Zero-API Distillation
    "CausalMemoryGraph": ("medagent.causal_memory", "CausalMemoryGraph"),
    "CausalExperienceStore": ("medagent.evolution", "CausalExperienceStore"),
    "DistilledGraphPlanner": ("medagent.evolution", "DistilledGraphPlanner"),
    "SkillReflector": ("medagent.evolution", "SkillReflector"),
    "SkillGatekeeper": ("medagent.evolution", "SkillGatekeeper"),
    "StateVectorizer": ("medagent.evolution", "StateVectorizer"),
    "CardUtilityEntry": ("medagent.evolution", "CardUtilityEntry"),
    "CardUtilityRegistry": ("medagent.evolution", "CardUtilityRegistry"),
    "consolidate_runs_into_causal_graph": ("medagent.self_improve", "consolidate_runs_into_causal_graph"),
    "generate_method_card_proposals": ("medagent.self_improve", "generate_method_card_proposals"),
    # Recipe Audit, Label-Free Estimation, Safe TTA & Pillar-G Postprocessing
    "audit_training_recipe": ("medagent.recipe_auditor", "audit_training_recipe"),
    "audit_recipe": ("medseggov.tools", "audit_recipe"),
    "RecipeAuditReport": ("medagent.recipe_auditor", "RecipeAuditReport"),
    "BackboneRecipeSpec": ("medagent.recipe_auditor", "BackboneRecipeSpec"),
    "LabelFreeQualityEstimator": ("medagent.quality_estimator", "LabelFreeQualityEstimator"),
    "LFQEScorer": ("medagent.quality_estimator", "LabelFreeQualityEstimator"),
    "LabelFreeQualityMetrics": ("medagent.quality_estimator", "LabelFreeQualityMetrics"),
    "TTAConfig": ("medagent.test_time_adapt", "TTAConfig"),
    "TTACaseResult": ("medagent.test_time_adapt", "TTACaseResult"),
    "AgentTestTimeAdapter": ("medagent.test_time_adapt", "AgentTestTimeAdapter"),
    "SafeTTA": ("medagent.test_time_adapt", "AgentTestTimeAdapter"),
    "PostProcessPolicy": ("medagent.postprocess", "PostProcessPolicy"),
    "AnatomicalClassPrior": ("medagent.postprocess", "AnatomicalClassPrior"),
    "AnatomicalPostProcessPolicy": ("medagent.postprocess", "AnatomicalPostProcessPolicy"),
    "fit_3d_anatomical_postprocess_on_control_dev": (
        "medagent.postprocess",
        "fit_3d_anatomical_postprocess_on_control_dev",
    ),
    "apply_3d_anatomical_postprocess_to_pred": (
        "medagent.postprocess",
        "apply_3d_anatomical_postprocess_to_pred",
    ),
    "apply_3d_anatomical_postprocess_to_cases": (
        "medagent.postprocess",
        "apply_3d_anatomical_postprocess_to_cases",
    ),
    "fit_pillar_g": ("medseggov.tools", "fit_pillar_g"),
    "apply_pillar_g": ("medseggov.tools", "apply_pillar_g"),
    # PyTorch Integration & Bundled Assets
    "SimpleTorchAdapter": ("medagent.adapters.simple_torch_adapter", "SimpleTorchAdapter"),
    "MedAgentCallback": ("medagent.adapters.simple_torch_adapter", "MedAgentCallback"),
    "get_skills_dir": ("medseggov.resources", "get_skills_dir"),
    "get_builtin_seed_memory_path": ("medseggov.resources", "get_builtin_seed_memory_path"),
    "load_builtin_experience_store": ("medseggov.tools", "load_builtin_experience_store"),
}

__all__ = ["__version__", *_LAZY_SUBMODULES, *_LAZY_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"medseggov.{name}")
        globals()[name] = mod
        return mod

    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    mod_path, attr_name = target
    try:
        mod = importlib.import_module(mod_path)
    except ModuleNotFoundError as exc:
        top_pkg = (exc.name or "").split(".")[0]
        hint = _OPTIONAL_EXTRAS.get(top_pkg)
        if hint is not None:
            raise ImportError(
                f"medseggov.{name} requires optional package {top_pkg!r}. Install with: {hint}"
            ) from exc
        raise
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(globals().keys()))
