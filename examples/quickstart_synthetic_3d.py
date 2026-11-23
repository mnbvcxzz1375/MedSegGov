"""
MedAgent v4 20-Second Zero-Download, Zero-API Synthetic 3D Multi-Organ Quickstart.

Demonstrates:
  - `SimpleTorchAdapter` + `MedAgentCallback` wrapping a standard PyTorch 3D network
  - `CausalMemoryGraph` online retrieval & edge recording
  - `OrganAdjacencyGraph` anatomical spillover warnings (Liver / Spleen / Pancreas / RightAdrenal)
  - v4 `adaptive_check_schedule`, `enable_two_tier_eval`, `enable_trust_region`, and `convergence_early_stop`
  - Zero-API `RuleBasedPlanner` + `run_final_sealed_audit`
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from medagent.adapters import MedAgentCallback, SimpleTorchAdapter
from medagent.causal_memory import CausalMemoryGraph, InterventionEdge
from medagent.controller import RuleBasedPlanner
from medagent.organ_graph import OrganAdjacencyGraph
from medagent.runner import run_final_sealed_audit, run_medagent_experiment
from medagent.schemas import EvaluationProtocol, ProvenanceManifest, StageAndBudgetPolicy
from medagent.self_improve import consolidate_runs_into_causal_graph, generate_method_card_proposals


class TinyMultiOrganSeg3D(nn.Module):
    """Minimal 3D multi-organ CNN with encoder/decoder/head naming for trainable_scope."""

    def __init__(self, in_channels: int = 2, num_classes: int = 5) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(in_channels, 12, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(12, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Conv3d(16, 12, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv3d(12, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.decoder(self.encoder(x)))


def _make_synthetic_abdomen_cases(
    n_cases: int,
    *,
    seed: int,
    in_channels: int = 2,
    shape: tuple[int, int, int] = (16, 16, 16),
) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.RandomState(seed)
    cases: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(n_cases):
        lbl = np.zeros(shape, dtype=np.int16)
        lbl[1:7, 1:7, 1:7] = 1     # Liver (large)
        lbl[9:14, 1:6, 1:6] = 2    # Spleen (large)
        lbl[4:8, 9:13, 9:13] = 3   # Pancreas (small)
        lbl[1:4, 8:11, 2:5] = 4    # RightAdrenal (small, borders Liver)
        img = rng.randn(in_channels, *shape).astype(np.float32) * 0.25
        for c in range(in_channels):
            img[c][lbl == 1] += 2.0 + 0.2 * c
            img[c][lbl == 2] += 1.5 + 0.15 * c
            img[c][lbl == 3] += 1.1 + 0.25 * c
            img[c][lbl == 4] += 0.9 + 0.3 * c
        cases.append((img, lbl))
    return cases


def run_quickstart(work_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(1234)
    rng = np.random.RandomState(1234)

    class_names = {
        "1": "Liver",
        "2": "Spleen",
        "3": "Pancreas",
        "4": "RightAdrenal",
    }
    class_id_to_name = {int(k): v for k, v in class_names.items()}
    num_classes = 1 + len(class_names)

    train_cases = _make_synthetic_abdomen_cases(6, seed=101, in_channels=2)
    dev_cases = _make_synthetic_abdomen_cases(6, seed=202, in_channels=2)
    test_cases = _make_synthetic_abdomen_cases(4, seed=303, in_channels=2)

    # 1. Inspect anatomical adjacency warnings via OrganAdjacencyGraph
    organ_graph = OrganAdjacencyGraph.for_classes(list(class_names.values()))
    sample_warnings = organ_graph.build_warnings(
        per_class_metrics={
            "Liver": {"dice": 0.85},
            "Spleen": {"dice": 0.80},
            "Pancreas": {"dice": 0.25},
            "RightAdrenal": {"dice": 0.15},
        },
        spatial_breakdown={
            "Liver": {"boundary_fp_ratio": 0.20, "boundary_fn_ratio": 0.30},
            "Spleen": {"boundary_fp_ratio": 0.18, "boundary_fn_ratio": 0.28},
            "Pancreas": {"boundary_fp_ratio": 0.35, "boundary_fn_ratio": 0.72},
            "RightAdrenal": {"boundary_fp_ratio": 0.40, "boundary_fn_ratio": 0.80},
        },
        protected_classes=["Liver", "Spleen"],
        top_k_weak=2,
    )

    # 2. Seed CausalMemoryGraph with a historical precedent
    causal_memory = CausalMemoryGraph()
    causal_memory.add_edge(
        InterventionEdge(
            source_run_id="seed-prior",
            episode_id=1,
            state_signature={
                "stage": "adaptive_training",
                "backbone": "custom_torch",
                "num_classes": 4,
                "progress_bucket": "early",
                "macro_dice": 0.45,
                "weakest_classes": ["RightAdrenal", "Pancreas"],
                "large_small_gap": 0.35,
                "mean_train_dev_gap": 0.04,
                "ssl_entropy": 0.0,
            },
            action_delta={"class_loss_weights": {"RightAdrenal": 1.35, "Pancreas": 1.25}},
            modified_families=["loss_weights"],
            target_classes=["RightAdrenal", "Pancreas"],
            protected_classes=["Liver", "Spleen"],
            delta_macro_dice=0.12,
        )
    )

    # 3. Wrap custom PyTorch model + optimizer + scheduler in 5 minutes via SimpleTorchAdapter
    model = TinyMultiOrganSeg3D(in_channels=2, num_classes=num_classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
    callback = MedAgentCallback()

    def train_step_fn(
        mdl: nn.Module,
        opt: torch.optim.Optimizer,
        _policy: Any,
        _step: int,
    ) -> dict[str, Any]:
        idx = int(rng.randint(0, len(train_cases)))
        img_np, lbl_np = train_cases[idx]
        x = torch.from_numpy(img_np).unsqueeze(0)
        y = torch.from_numpy(lbl_np).unsqueeze(0).long()
        cw = callback.class_loss_weight_vector(num_classes, class_id_to_name, device=x.device)
        opt.zero_grad(set_to_none=True)
        logits = mdl(x)
        loss = F.cross_entropy(logits, y, weight=cw)
        loss.backward()
        opt.step()
        return {"loss": float(loss.detach().item()), "unique_patients_covered": len(train_cases)}

    def eval_cases_fn(mdl: nn.Module, tier: str) -> list[dict[str, Any]]:
        cohort = dev_cases if tier == "control_dev" else (train_cases if tier == "train_monitor" else test_cases)
        out: list[dict[str, Any]] = []
        with torch.no_grad():
            for i, (img_np, lbl_np) in enumerate(cohort):
                logits = mdl(torch.from_numpy(img_np).unsqueeze(0))
                pred = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.int16)
                out.append(
                    {
                        "case_id": f"{tier}_{i:02d}",
                        "patient_id": f"{tier}_p{i:02d}",
                        "pred": pred,
                        "gt": lbl_np,
                        "spacing_mm": (1.0, 1.0, 1.0),
                    }
                )
        return out

    adapter = SimpleTorchAdapter(
        model=model,
        optimizer=optimizer,
        train_step_fn=train_step_fn,
        eval_cases_fn=eval_cases_fn,
        lr_scheduler=scheduler,
        seed=1234,
        backbone_name="custom_torch",
        callbacks=[callback],
    )

    # 4. Configure MedAgent v4 adaptive schedule, two-tier eval, trust region, and convergence early stop
    protocol = EvaluationProtocol(
        protocol_id="quickstart_synthetic_3d_v4",
        dataset_name="SyntheticAbdomen3D",
        class_names=class_names,
    )
    budget = StageAndBudgetPolicy(
        check_interval_steps=3,
        warmup_steps=3,
        max_optimizer_steps=20,
        refinement_reserved_steps=8,
        k_min_coverage_steps=3,
        k_min_response_steps=3,
        k_max_steps=6,
        protected_classes=["Liver", "Spleen"],
        protection_epsilon_dice={"Liver": 0.15, "Spleen": 0.15},
        min_delta_dice=0.002,
        best_selection_min_delta=0.0,
        adaptive_check_schedule=True,
        early_check_interval_steps=5,
        enable_two_tier_eval=True,
        fast_probe_max_cases=3,
        convergence_early_stop=True,
        target_reference_dice=None,
        early_stop_patience_checks=2,
        enable_trust_region=True,
        max_knob_families_per_step=3,
    )
    manifest = ProvenanceManifest(
        run_id="quickstart_demo",
        protocol_id=protocol.protocol_id,
        code_git_hash="v0.4.0",
        skill_version="v4",
        split_sha256="synthetic-quickstart-sha",
        agent_model="rule_based_planner",
        agent_base_url="local://zero-api",
        seed=1234,
        created_utc=datetime.now(timezone.utc).isoformat(),
    )

    run_dir = work_dir / "quickstart_demo"
    adapter.configure_total_steps(budget.max_optimizer_steps)
    planner = RuleBasedPlanner(replay_log_path=run_dir / "decision_replay.jsonl")
    train_res = run_medagent_experiment(
        run_id="quickstart_demo",
        arm="D_agent_two_stage",
        protocol=protocol,
        budget=budget,
        manifest=manifest,
        work_dir=run_dir,
        trainer=adapter,
        planner=planner,
        causal_memory=causal_memory,
        enable_organ_graph=True,
    )
    sealed_res = run_final_sealed_audit(run_dir, protocol, budget, adapter)

    # 5. Offline dual-loop consolidation into CausalMemoryGraph & Method Card proposals
    consolidated = consolidate_runs_into_causal_graph(
        [run_dir], output_path=work_dir / "causal_memory.json", existing_graph=causal_memory
    )
    proposals = generate_method_card_proposals(consolidated, min_evidence=1)
    elapsed = time.perf_counter() - t0

    return {
        "elapsed_sec": round(elapsed, 3),
        "stage": train_res["stage"],
        "total_steps_spent": train_res["total_steps_spent"],
        "sealed_macro_dice": round(float(sealed_res["macro_dice"]), 4),
        "organ_warnings_sample": len(sample_warnings),
        "causal_edges": len(consolidated.edges),
        "method_card_groups": list(proposals["groups"].keys()),
        "callback_events": len(callback.events),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MedAgent v4 zero-API synthetic 3D quickstart.")
    parser.add_argument("--out-dir", default=None, help="Optional directory to keep run artifacts.")
    args = parser.parse_args(argv)

    if args.out_dir:
        out_path = Path(args.out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        summary = run_quickstart(out_path)
    else:
        with tempfile.TemporaryDirectory(prefix="medagent_quickstart_") as tmp:
            summary = run_quickstart(Path(tmp))

    print("MedAgent v4 Synthetic 3D Quickstart Complete:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
