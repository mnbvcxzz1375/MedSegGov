"""MedSegGov: Exogenous Closed-Loop Governance for 2D/3D Medical Image Segmentation."""

from __future__ import annotations

__version__ = "0.9.0.dev0"

from medagent.adapters.simple_torch_adapter import MedAgentCallback, SimpleTorchAdapter
from medagent.causal_memory import CausalMemoryGraph
from medagent.controller import (
    HistoryStore,
    RuleBasedPlanner,
    SSLRuleBasedPlanner,
    StageAndBudgetController,
)
from medagent.evolution import (
    CausalExperienceStore,
    DistilledGraphPlanner,
    SkillGatekeeper,
    SkillReflector,
    StateVectorizer,
)
from medagent.llm_agent import BailianAgentClient
from medagent.postprocess import (
    AnatomicalClassPrior,
    AnatomicalPostProcessPolicy,
    PostProcessPolicy,
    apply_3d_anatomical_postprocess_to_cases,
    apply_3d_anatomical_postprocess_to_pred,
    fit_3d_anatomical_postprocess_on_control_dev,
)
from medagent.quality_estimator import LabelFreeQualityEstimator, LabelFreeQualityMetrics
from medagent.recipe_auditor import BackboneRecipeSpec, RecipeAuditReport, audit_training_recipe
from medagent.runner import run_final_sealed_audit, run_medagent_experiment
from medagent.schemas import (
    ActionProposal,
    DiagnosisBlock,
    EmptyGTRules,
    EvaluationProtocol,
    ObservationPacket,
    ProvenanceManifest,
    StageAndBudgetPolicy,
    export_all_schemas,
)
from medagent.self_improve import (
    consolidate_runs_into_causal_graph,
    generate_method_card_proposals,
)
from medagent.test_time_adapt import AgentTestTimeAdapter, TTACaseResult, TTAConfig

LLMPlannerClient = BailianAgentClient

__all__ = [
    "__version__",
    # Schemas & Contracts
    "ActionProposal",
    "DiagnosisBlock",
    "EmptyGTRules",
    "EvaluationProtocol",
    "ObservationPacket",
    "ProvenanceManifest",
    "StageAndBudgetPolicy",
    "export_all_schemas",
    # Closed-Loop Governance & Planners
    "StageAndBudgetController",
    "HistoryStore",
    "RuleBasedPlanner",
    "SSLRuleBasedPlanner",
    "BailianAgentClient",
    "LLMPlannerClient",
    "run_medagent_experiment",
    "run_final_sealed_audit",
    # Causal Memory, Consolidation & Zero-API Distillation
    "CausalMemoryGraph",
    "CausalExperienceStore",
    "DistilledGraphPlanner",
    "SkillReflector",
    "SkillGatekeeper",
    "StateVectorizer",
    "consolidate_runs_into_causal_graph",
    "generate_method_card_proposals",
    # Recipe Audit, Label-Free Estimation, Safe TTA & Pillar-G Postprocessing
    "audit_training_recipe",
    "RecipeAuditReport",
    "BackboneRecipeSpec",
    "LabelFreeQualityEstimator",
    "LabelFreeQualityMetrics",
    "TTAConfig",
    "TTACaseResult",
    "AgentTestTimeAdapter",
    "PostProcessPolicy",
    "AnatomicalClassPrior",
    "AnatomicalPostProcessPolicy",
    "fit_3d_anatomical_postprocess_on_control_dev",
    "apply_3d_anatomical_postprocess_to_pred",
    "apply_3d_anatomical_postprocess_to_cases",
    # PyTorch Integration
    "SimpleTorchAdapter",
    "MedAgentCallback",
]
