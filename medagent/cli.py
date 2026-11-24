"""MedAgent v4 command-line interface: doctor, run, eval, and consolidate."""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import platform
import sys
import tempfile
from typing import Any, Sequence

import numpy as np

from medagent.adapters.sota_registry import (
    BACKBONE_ADAPTER_REGISTRY,
    build_registered_adapter,
    list_registered_backbones,
)
from medagent.causal_memory import CausalMemoryGraph
from medagent.controller import HistoryStore, RuleBasedPlanner, SSLRuleBasedPlanner
from medagent.evolution import CausalExperienceStore, DistilledGraphPlanner
from medagent.fingerprint import (
    generate_paradigm_aware_plan,
    load_nnunet_raw_as_generic_manifest,
    plan_to_medagent_config,
    scan_dataset_fingerprint,
)
from medagent.generic_dataset import GenericVolumeDataset, load_generic_manifest
from medagent.llm_agent import DEFAULT_BASE_URL, DEFAULT_MODEL, BailianAgentClient, ReplayPlanner
from medagent.metrics import evaluate_dataset_cases
from medagent.postprocess import apply_postprocessing_to_cases, fit_postprocessing_on_control_dev
from medagent.runner import (
    _resolve_role_checkpoint,
    _restore_trainer_checkpoint,
    run_final_sealed_audit,
    run_medagent_experiment,
)
from medagent.schemas import EvaluationProtocol, ProvenanceManifest, StageAndBudgetPolicy
from medagent.self_improve import (
    consolidate_runs_into_causal_graph,
    format_method_card_proposals_markdown,
    generate_method_card_proposals,
    validate_method_card_file,
)
from medagent.toolbox import MedAgentToolbox, RunRuntimeState

REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_skills_root(skills_dir: str | Path | None = None) -> Path:
    if skills_dir is not None:
        return Path(skills_dir)
    cwd_skills = Path.cwd() / "skills"
    if cwd_skills.is_dir():
        return cwd_skills
    repo_skills = REPO_ROOT / "skills"
    if repo_skills.is_dir():
        return repo_skills
    try:
        from medseggov.resources import get_skills_dir

        return get_skills_dir()
    except Exception:
        return repo_skills


def _resolve_config_relative_path(raw_path: str | Path, config_path: Path) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    cand_cfg = (config_path.parent / p).resolve()
    if cand_cfg.exists():
        return cand_cfg
    return (Path.cwd() / p).resolve()


def _probe_packages() -> dict[str, str | None]:
    pkgs = (
        "numpy",
        "scipy",
        "torch",
        "monai",
        "nibabel",
        "SimpleITK",
        "PIL",
        "imageio",
        "pydantic",
        "httpx",
        "nnunetv2",
        "umamba",
        "sam_med3d",
        "medsegdiff",
    )
    out: dict[str, str | None] = {}
    for pkg in pkgs:
        spec = importlib.util.find_spec(pkg)
        if spec is None:
            out[pkg] = None
            continue
        try:
            mod = importlib.import_module(pkg)
            out[pkg] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            out[pkg] = "installed"
    return out


def run_doctor(skills_dir: str | Path | None = None) -> dict[str, Any]:
    """Inspect environment dependencies, GPU/CUDA, backbones, LLM config, and method cards."""
    from medagent.adapters.monai_3d_adapter import SUPPORTED_BACKBONES

    packages = _probe_packages()
    cuda_info: dict[str, Any] = {"available": False, "device_count": 0, "devices": []}
    if packages.get("torch") is not None:
        try:
            import torch

            avail = bool(torch.cuda.is_available())
            cnt = int(torch.cuda.device_count()) if avail else 0
            devs = [str(torch.cuda.get_device_name(i)) for i in range(cnt)] if avail else []
            cuda_info = {"available": avail, "device_count": cnt, "devices": devs}
        except Exception:
            pass

    skills_root = _resolve_skills_root(skills_dir)
    cards_dir = skills_root / "method_cards"
    card_results: dict[str, bool] = {}
    if cards_dir.is_dir():
        for card in sorted(cards_dir.glob("*.md")):
            ok, _ = validate_method_card_file(card)
            card_results[card.name] = bool(ok)

    base_url = os.environ.get("MEDAGENT_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL
    model = os.environ.get("MEDAGENT_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    api_key_set = bool(os.environ.get("MEDAGENT_API_KEY", "").strip())

    return {
        "medagent_version": "0.4.0",
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cuda": cuda_info,
        "packages": packages,
        "backbones": {
            "builtin_monai": list(SUPPORTED_BACKBONES),
            "registered_sota": list_registered_backbones(),
        },
        "llm": {
            "base_url": base_url,
            "model": model,
            "api_key_env": "MEDAGENT_API_KEY",
            "api_key_set": api_key_set,
        },
        "skills": {
            "skills_root": str(skills_root),
            "method_cards_count": len(card_results),
            "method_cards_valid": card_results,
        },
    }


def _run_synthetic_demo(
    out_dir: str | Path,
    *,
    steps: int = 12,
    planner_mode: str = "rule",
    in_channels: int = 2,
    seed: int = 1234,
) -> dict[str, Any]:
    """Execute a fast zero-download, zero-API 3D multi-organ MedAgent v4 demo via SimpleTorchAdapter."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from medagent.adapters.simple_torch_adapter import MedAgentCallback, SimpleTorchAdapter
    from medagent.causal_memory import InterventionEdge
    from medagent.organ_graph import OrganAdjacencyGraph

    torch.manual_seed(int(seed))
    rng = np.random.RandomState(int(seed))
    work_dir = Path(out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Tiny 3D residual segmentation net with decoder/head names compatible with trainable_scope
    class _DemoTinySeg3D(nn.Module):
        def __init__(self, in_ch: int, num_cls: int) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv3d(in_ch, 8, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv3d(8, 12, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
            )
            self.decoder = nn.Sequential(
                nn.Conv3d(12, 8, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
            )
            self.head = nn.Conv3d(8, num_cls, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.decoder(self.encoder(x)))

    shape = (12, 12, 12)
    num_classes = 4  # bg + Spleen, Liver, Pancreas
    class_names = {"1": "Spleen", "2": "Liver", "3": "Pancreas"}
    class_id_to_name = {1: "Spleen", 2: "Liver", 3: "Pancreas"}

    def _make_pair(idx: int) -> tuple[np.ndarray, np.ndarray]:
        lbl = np.zeros(shape, dtype=np.int16)
        lbl[1:5, 1:5, 1:5] = 1
        lbl[6:10, 1:5, 1:5] = 2
        lbl[3:6, 7:10, 7:10] = 3
        img = rng.randn(in_channels, *shape).astype(np.float32) * 0.25
        for c in range(in_channels):
            img[c][lbl == 1] += 1.2 + 0.1 * c
            img[c][lbl == 2] += 2.0 + 0.1 * c
            img[c][lbl == 3] += 0.9 + 0.15 * c
        return img, lbl

    train_data = [_make_pair(i) for i in range(4)]
    dev_data = [_make_pair(10 + i) for i in range(4)]
    test_data = [_make_pair(20 + i) for i in range(2)]

    model = _DemoTinySeg3D(in_ch=in_channels, num_cls=num_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(4, int(steps)))
    cb = MedAgentCallback()

    def train_step_fn(mdl: nn.Module, optim: torch.optim.Optimizer, policy: Any, _step: int) -> dict[str, Any]:
        idx = int(rng.randint(0, len(train_data)))
        img_np, lbl_np = train_data[idx]
        x = torch.from_numpy(img_np).unsqueeze(0)
        y = torch.from_numpy(lbl_np).unsqueeze(0).long()
        cw = cb.class_loss_weight_vector(num_classes, class_id_to_name, device=x.device)
        optim.zero_grad(set_to_none=True)
        logits = mdl(x)
        loss = F.cross_entropy(logits, y, weight=cw)
        loss.backward()
        optim.step()
        return {"loss": float(loss.detach().item()), "unique_patients_covered": len(train_data)}

    def eval_cases_fn(mdl: nn.Module, tier: str) -> list[dict[str, Any]]:
        cohort = dev_data if tier == "control_dev" else (train_data if tier == "train_monitor" else test_data)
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
        optimizer=opt,
        train_step_fn=train_step_fn,
        eval_cases_fn=eval_cases_fn,
        lr_scheduler=sched,
        seed=seed,
        backbone_name="custom_torch",
        callbacks=[cb],
    )

    total_steps = max(6, int(steps))
    warmup = max(2, total_steps // 4)
    interval = max(2, total_steps // 4)
    ref_reserved = max(2, total_steps // 4)

    protocol = EvaluationProtocol(
        protocol_id="synthetic_demo_v4",
        dataset_name="SyntheticAbdomen3D",
        class_names=class_names,
    )
    budget = StageAndBudgetPolicy(
        check_interval_steps=interval,
        warmup_steps=warmup,
        max_optimizer_steps=total_steps,
        refinement_reserved_steps=ref_reserved,
        k_min_coverage_steps=interval,
        k_min_response_steps=interval,
        k_max_steps=interval * 2,
        protected_classes=["Spleen", "Liver"],
        protection_epsilon_dice={"Spleen": 0.15, "Liver": 0.15},
        best_selection_min_delta=0.0,
        adaptive_check_schedule=True,
        early_check_interval_steps=interval,
        enable_two_tier_eval=True,
        fast_probe_max_cases=2,
        convergence_early_stop=True,
        early_stop_patience_checks=2,
        enable_trust_region=True,
    )

    graph = CausalMemoryGraph()
    graph.add_edge(
        InterventionEdge(
            source_run_id="prior-demo",
            episode_id=1,
            state_signature={
                "stage": "adaptive_training",
                "backbone": "custom_torch",
                "num_classes": 3,
                "progress_bucket": "early",
                "macro_dice": 0.45,
                "weakest_classes": ["Pancreas"],
                "large_small_gap": 0.25,
                "mean_train_dev_gap": 0.05,
                "ssl_entropy": 0.0,
            },
            action_delta={"class_loss_weights": {"Pancreas": 1.3}},
            modified_families=["loss_weights"],
            target_classes=["Pancreas"],
            protected_classes=["Spleen", "Liver"],
            delta_macro_dice=0.08,
        )
    )
    _ = OrganAdjacencyGraph.for_classes(list(class_names.values()))

    planner: Any = None
    if planner_mode == "rule":
        planner = RuleBasedPlanner(replay_log_path=work_dir / "decision_replay.jsonl")
    elif planner_mode == "ssl_rule":
        planner = SSLRuleBasedPlanner(
            replay_log_path=work_dir / "decision_replay.jsonl", calibrated=True
        )

    manifest = ProvenanceManifest(
        run_id="synthetic_demo",
        protocol_id=protocol.protocol_id,
        code_git_hash="v0.4.0",
        skill_version="v4",
        split_sha256="synthetic-demo-sha",
        agent_model=planner_mode,
        agent_base_url="local://zero-api",
        seed=seed,
        created_utc=datetime.now(timezone.utc).isoformat(),
    )

    adapter.configure_total_steps(total_steps)
    train_res = run_medagent_experiment(
        run_id="synthetic_demo",
        arm="D_agent_two_stage" if planner is not None else "A_fixed_baseline",
        protocol=protocol,
        budget=budget,
        manifest=manifest,
        work_dir=work_dir,
        trainer=adapter,
        planner=planner,
        causal_memory=graph,
        enable_organ_graph=True,
    )
    sealed_report = None
    if train_res["stage"] == "finalized":
        sealed_report = run_final_sealed_audit(work_dir, protocol, budget, adapter)
    graph_path = work_dir / "causal_memory.json"
    graph.save(graph_path)
    return {
        "mode": "synthetic_demo",
        "work_dir": str(work_dir),
        "train_result": train_res,
        "sealed_macro_dice": float(sealed_report["macro_dice"]) if sealed_report else None,
        "causal_memory_path": str(graph_path),
        "causal_edges": len(graph.edges),
        "callback_events": len(cb.events),
    }


def _load_causal_experience_store(path: str | Path | None) -> CausalExperienceStore:
    if path is None:
        return CausalExperienceStore()
    p = Path(path)
    if not p.is_file():
        return CausalExperienceStore()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "templates" in data:
            return CausalExperienceStore.load(p)
    except Exception:
        pass
    return CausalExperienceStore()


def _build_planner(
    planner_mode: str,
    *,
    work_dir: Path,
    llm_cfg: dict[str, Any],
    skills_root: Path,
    replay_log: str | None = None,
    causal_experience_path: str | Path | None = None,
) -> Any | None:
    mode = str(planner_mode or "rule").lower()
    if mode == "none":
        return None
    if mode == "rule":
        return RuleBasedPlanner(replay_log_path=work_dir / "decision_replay.jsonl")
    if mode == "ssl_rule":
        return SSLRuleBasedPlanner(
            replay_log_path=work_dir / "decision_replay.jsonl", calibrated=True
        )
    if mode == "distilled":
        exp_store = _load_causal_experience_store(causal_experience_path)
        return DistilledGraphPlanner(
            experience_store=exp_store,
            replay_log_path=work_dir / "decision_replay.jsonl",
        )
    if mode == "replay":
        rpath = replay_log or llm_cfg.get("replay_log_path")
        if not rpath:
            raise ValueError("--replay-log is required when --planner replay")
        return ReplayPlanner(rpath)
    if mode == "llm":
        return BailianAgentClient(
            base_url=str(llm_cfg.get("base_url", DEFAULT_BASE_URL)),
            model=str(llm_cfg.get("model", DEFAULT_MODEL)),
            api_key_env=str(llm_cfg.get("api_key_env", "MEDAGENT_API_KEY")),
            skills_root=skills_root,
            replay_log_path=work_dir / "decision_replay.jsonl",
            max_tokens=int(llm_cfg.get("max_tokens", 4096)),
            temperature=float(llm_cfg.get("temperature", 0.2)),
            timeout_seconds=float(llm_cfg.get("timeout_seconds", 90.0)),
            dynamic_card_routing=bool(llm_cfg.get("dynamic_card_routing", False)),
            enable_single_turn_debate=bool(llm_cfg.get("enable_single_turn_debate", False)),
        )
    raise ValueError(
        f"Unsupported planner '{planner_mode}'; expected rule|ssl_rule|replay|llm|distilled|none"
    )


def _build_datasets_and_adapter_from_config(
    cfg: dict[str, Any],
    cfg_path: Path,
    *,
    backbone_override: str | None = None,
    in_channels_override: int | None = None,
    device_override: str | None = None,
    deep_supervision_override: bool | None = None,
    enable_mirror_tta_override: bool | None = None,
) -> tuple[EvaluationProtocol, StageAndBudgetPolicy, dict[str, Any], Any, bool]:
    protocol = EvaluationProtocol.model_validate(cfg["evaluation_protocol"])
    budget = StageAndBudgetPolicy.model_validate(cfg["stage_and_budget_policy"])
    ds_cfg = dict(cfg.get("data_split") or {})
    tr_cfg = dict(cfg.get("training") or {})

    raw_manifest_path = ds_cfg.get("manifest_path")
    if not raw_manifest_path:
        raise ValueError("Config must specify data_split.manifest_path for generic manifest runs")
    manifest_path = _resolve_config_relative_path(raw_manifest_path, cfg_path)
    manifest = load_generic_manifest(manifest_path, verify_files=True)

    norm = str(ds_cfg.get("normalization", manifest.get("normalization", "auto")))
    sp_dims = ds_cfg.get("spatial_dims", manifest.get("spatial_dims"))
    cache_ram = ds_cfg.get("cache_in_memory", None)
    default_sp = ds_cfg.get("spacing_mm", manifest.get("spacing_mm"))

    l_ds = GenericVolumeDataset(
        manifest["labeled"],
        is_unlabeled=False,
        normalization=norm,
        cache_in_memory=cache_ram,
        default_spacing_mm=default_sp,
        spatial_dims=sp_dims,
    )
    u_ds = (
        GenericVolumeDataset(
            manifest["unlabeled"],
            is_unlabeled=True,
            normalization=norm,
            cache_in_memory=False,
            default_spacing_mm=default_sp,
            spatial_dims=l_ds.spatial_dims,
            in_channels=l_ds.in_channels,
        )
        if manifest["unlabeled"]
        else None
    )
    d_ds = GenericVolumeDataset(
        manifest["control_dev"],
        is_unlabeled=False,
        index_foreground=False,
        normalization=norm,
        cache_in_memory=cache_ram,
        default_spacing_mm=default_sp,
        spatial_dims=l_ds.spatial_dims,
        in_channels=l_ds.in_channels,
    )
    t_ds = (
        GenericVolumeDataset(
            manifest["sealed_test"],
            is_unlabeled=False,
            index_foreground=False,
            normalization=norm,
            cache_in_memory=cache_ram,
            default_spacing_mm=default_sp,
            spatial_dims=l_ds.spatial_dims,
            in_channels=l_ds.in_channels,
        )
        if manifest["sealed_test"]
        else None
    )

    backbone = str(backbone_override or tr_cfg.get("backbone", "segresnet"))
    in_ch = int(in_channels_override or tr_cfg.get("in_channels") or l_ds.in_channels or 1)
    class_id_to_name = {int(k): str(v) for k, v in protocol.class_names.items()}
    patch_sz = tuple(int(v) for v in tr_cfg.get("patch_size", (32, 32, 32)))
    if len(patch_sz) == 2:
        patch_sz = (1, patch_sz[0], patch_sz[1])

    adapter_kwargs: dict[str, Any] = {
        "labeled_dataset": l_ds,
        "unlabeled_dataset": u_ds,
        "control_dev_dataset": d_ds,
        "sealed_test_dataset": t_ds,
        "num_classes": 1 + len(class_id_to_name),
        "class_id_to_name": class_id_to_name,
        "patch_size": patch_sz,
        "batch_size": int(tr_cfg.get("batch_size", 2)),
        "base_lr": float(tr_cfg.get("base_lr", 3e-4)),
        "device": device_override or tr_cfg.get("device"),
        "seed": int(ds_cfg.get("seed", 1234)),
        "spacing_mm": l_ds.get_spacing_mm(l_ds.case_ids[0]) if l_ds.case_ids else (1.0, 1.0, 1.0),
        "sw_batch_size": int(tr_cfg.get("sw_batch_size", 4)),
        "sw_overlap": float(tr_cfg.get("sw_overlap", 0.25)),
        "in_channels": in_ch,
    }
    if "use_checkpoint" in tr_cfg:
        adapter_kwargs["use_checkpoint"] = bool(tr_cfg["use_checkpoint"])
    if "pretrained" in tr_cfg:
        adapter_kwargs["pretrained"] = bool(tr_cfg["pretrained"])
    if "ssl_engine" in tr_cfg:
        adapter_kwargs["ssl_engine"] = str(tr_cfg["ssl_engine"])
    if "anatomical_flip_guard" in tr_cfg:
        adapter_kwargs["anatomical_flip_guard"] = str(tr_cfg["anatomical_flip_guard"])
    if deep_supervision_override is not None:
        adapter_kwargs["deep_supervision"] = bool(deep_supervision_override)
    elif "deep_supervision" in tr_cfg:
        adapter_kwargs["deep_supervision"] = bool(tr_cfg["deep_supervision"])
    if enable_mirror_tta_override is not None:
        adapter_kwargs["enable_mirror_tta"] = bool(enable_mirror_tta_override)
    elif "enable_mirror_tta" in tr_cfg:
        adapter_kwargs["enable_mirror_tta"] = bool(tr_cfg["enable_mirror_tta"])

    trainer = build_registered_adapter(backbone, **adapter_kwargs)
    return protocol, budget, manifest, trainer, (u_ds is not None and len(u_ds) > 0)


def _is_causal_experience_file(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and "templates" in data
    except Exception:
        return False


def _execute_training_from_config(
    cfg: dict[str, Any],
    cfg_path: Path,
    args: argparse.Namespace,
    *,
    deep_supervision_override: bool | None = None,
    enable_mirror_tta_override: bool | None = None,
    extra_output: dict[str, Any] | None = None,
) -> int:
    if args.max_steps is not None:
        cfg["stage_and_budget_policy"]["max_optimizer_steps"] = int(args.max_steps)
        cfg["stage_and_budget_policy"]["warmup_steps"] = min(
            int(cfg["stage_and_budget_policy"].get("warmup_steps", 0)),
            int(args.max_steps),
        )

    protocol, budget, manifest_data, trainer, has_unlabeled = _build_datasets_and_adapter_from_config(
        cfg,
        cfg_path,
        backbone_override=args.backbone,
        in_channels_override=args.in_channels,
        device_override=args.device,
        deep_supervision_override=deep_supervision_override,
        enable_mirror_tta_override=enable_mirror_tta_override,
    )
    try:
        work_dir = Path(args.out_dir or f"runs/{args.run_id or protocol.protocol_id}")
        work_dir.mkdir(parents=True, exist_ok=True)
        run_id = str(args.run_id or work_dir.name)
        llm_cfg = dict(cfg.get("llm_agent") or {})
        planner_mode = str(args.planner or cfg.get("planner") or ("ssl_rule" if has_unlabeled else "rule"))
        skills_root = _resolve_skills_root(args.skills_dir)

        planner = _build_planner(
            planner_mode,
            work_dir=work_dir,
            llm_cfg=llm_cfg,
            skills_root=skills_root,
            replay_log=args.replay_log,
            causal_experience_path=args.causal_memory,
        )
        if args.arm:
            arm = str(args.arm)
        elif planner is None:
            arm = "A_fixed_baseline"
        elif has_unlabeled:
            arm = "D_ssl_agent_two_stage"
        else:
            arm = "D_agent_two_stage"

        causal_mem: CausalMemoryGraph | None = None
        if args.causal_memory:
            cm_path = Path(args.causal_memory)
            if not _is_causal_experience_file(cm_path) and planner_mode != "distilled":
                causal_mem = CausalMemoryGraph.load(cm_path) if cm_path.is_file() else CausalMemoryGraph()

        manifest = ProvenanceManifest(
            run_id=run_id,
            protocol_id=protocol.protocol_id,
            code_git_hash="v0.4.1",
            skill_version="v4",
            split_sha256=str(manifest_data["split_sha256"]),
            agent_model=str(llm_cfg.get("model", planner_mode)),
            agent_base_url=str(llm_cfg.get("base_url", "local://cli")),
            seed=int((cfg.get("data_split") or {}).get("seed", 1234)),
            created_utc=datetime.now(timezone.utc).isoformat(),
        )

        trainer.configure_total_steps(budget.max_optimizer_steps)
        res = run_medagent_experiment(
            run_id=run_id,
            arm=arm,  # type: ignore[arg-type]
            protocol=protocol,
            budget=budget,
            manifest=manifest,
            work_dir=work_dir,
            trainer=trainer,
            planner=planner,
            causal_memory=causal_mem,
            enable_organ_graph=bool(args.enable_organ_graph or cfg.get("enable_organ_graph", False)),
        )
        if causal_mem is not None and args.causal_memory:
            causal_mem.save(args.causal_memory)

        sealed_report = None
        if (
            not args.no_sealed_eval
            and res.get("stage") == "finalized"
            and getattr(trainer, "sealed_test_dataset", None) is not None
        ):
            sealed_report = run_final_sealed_audit(
                work_dir,
                protocol,
                budget,
                trainer,
                enable_dev_postprocess=bool(getattr(args, "postprocess", False)),
            )

        out: dict[str, Any] = {
            "run_id": run_id,
            "work_dir": str(work_dir),
            "arm": arm,
            "planner": planner_mode,
            "train_result": res,
            "sealed_macro_dice": float(sealed_report["macro_dice"]) if sealed_report else None,
        }
        if sealed_report and "postprocess_policy" in sealed_report:
            out["postprocess_policy"] = sealed_report["postprocess_policy"]
        if extra_output:
            out.update(extra_output)
        out_path = getattr(args, "output", None)
        if out_path:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            Path(out_path).write_text(
                json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0
    finally:
        trainer.shutdown_dataloaders()


def _cmd_run(args: argparse.Namespace) -> int:
    if args.synthetic_demo:
        out_dir = Path(args.out_dir) if args.out_dir else Path(tempfile.mkdtemp(prefix="medagent_demo_"))
        res = _run_synthetic_demo(
            out_dir,
            steps=int(args.max_steps or 12),
            planner_mode=str(args.planner or "rule"),
            in_channels=int(args.in_channels or 2),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if not args.config:
        raise ValueError("Provide either --synthetic-demo or --config <config.json>")

    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    return _execute_training_from_config(cfg, cfg_path, args)


def _cmd_plan(args: argparse.Namespace) -> int:
    if not args.manifest and not args.nnunet_raw:
        raise ValueError("Provide either --manifest <manifest.json> or --nnunet-raw <DatasetXXX_dir>")
    source: Path = Path(args.nnunet_raw).resolve() if args.nnunet_raw else Path(args.manifest).resolve()
    fp = scan_dataset_fingerprint(source, sample_limit=args.sample_limit)
    plan = generate_paradigm_aware_plan(
        fp,
        backbone=str(args.backbone or "segresnet"),
        gpu_vram_gb=float(args.gpu_vram_gb),
    )
    payload = {"fingerprint": fp, "plan": plan}
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    if args.config:
        cfg_path = Path(args.config).resolve()
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        plan_summary = None
    else:
        if not args.manifest and not args.nnunet_raw:
            raise ValueError("Provide --config, --manifest, or --nnunet-raw for `medagent train`")
        work_dir = Path(args.out_dir or f"runs/{args.run_id or 'medagent_train'}")
        work_dir.mkdir(parents=True, exist_ok=True)
        if args.nnunet_raw:
            raw_manifest = load_nnunet_raw_as_generic_manifest(args.nnunet_raw)
            manifest_path = work_dir / "resolved_manifest.json"
            manifest_path.write_text(
                json.dumps(raw_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            fp = scan_dataset_fingerprint(raw_manifest)
        else:
            manifest_path = Path(args.manifest).resolve()
            fp = scan_dataset_fingerprint(manifest_path)

        bb = str(args.backbone or "segresnet")
        plan = generate_paradigm_aware_plan(
            fp,
            backbone=bb,
            gpu_vram_gb=float(args.gpu_vram_gb),
        )
        cfg = plan_to_medagent_config(
            plan,
            manifest_path=manifest_path,
            max_steps=int(args.max_steps or 12),
        )
        cfg_path = work_dir / "auto_plan_config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        plan_summary = plan

    ds_override = True if getattr(args, "deep_supervision", False) else None
    tta_override = True if getattr(args, "mirror_tta", False) else None
    extra = {"auto_plan": plan_summary} if plan_summary is not None else None
    return _execute_training_from_config(
        cfg,
        cfg_path,
        args,
        deep_supervision_override=ds_override,
        enable_mirror_tta_override=tta_override,
        extra_output=extra,
    )


def _load_pred_array_from_dir(pred_dir: Path, case_id: str) -> np.ndarray | None:
    from medagent.generic_dataset import _read_array_file

    for ext in (".npy", ".npz", ".nii.gz", ".nii", ".png", ".tif", ".tiff", ".mha", ".nrrd"):
        cand = pred_dir / f"{case_id}{ext}"
        if cand.is_file():
            arr, _, _ = _read_array_file(cand, is_label=True, mmap_npy=False)
            if arr.ndim == 4 and arr.shape[0] == 1:
                arr = arr[0]
            elif arr.ndim == 4 and arr.shape[-1] == 1:
                arr = arr[..., 0]
            return np.asarray(arr, dtype=np.int16)
    return None


def _cmd_eval(args: argparse.Namespace) -> int:
    tier = str(args.tier or "sealed_test")
    if args.pred_dir:
        if args.config:
            cfg_path = Path(args.config).resolve()
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            protocol = EvaluationProtocol.model_validate(cfg["evaluation_protocol"])
            raw_m = (cfg.get("data_split") or {}).get("manifest_path")
            manifest_path = _resolve_config_relative_path(raw_m, cfg_path)
            ds_cfg = dict(cfg.get("data_split") or {})
        else:
            if not args.manifest:
                raise ValueError("Provide --config or --manifest with --pred-dir")
            manifest_path = Path(args.manifest).resolve()
            manifest_tmp = load_generic_manifest(manifest_path, verify_files=True)
            cls_names = manifest_tmp.get("class_names")
            if not cls_names:
                raise ValueError("Manifest or --config must provide class_names")
            protocol = EvaluationProtocol(
                protocol_id=f"{manifest_tmp['dataset_name']}_eval",
                dataset_name=str(manifest_tmp["dataset_name"]),
                class_names={str(k): str(v) for k, v in cls_names.items()},
            )
            ds_cfg = {}

        manifest = load_generic_manifest(manifest_path, verify_files=True)
        gt_ds = GenericVolumeDataset(
            manifest[tier],
            is_unlabeled=False,
            index_foreground=False,
            normalization=str(ds_cfg.get("normalization", "none")),
            spatial_dims=ds_cfg.get("spatial_dims", manifest.get("spatial_dims")),
        )
        pred_dir = Path(args.pred_dir)
        cases = []
        for idx in range(len(gt_ds)):
            cid, pid, _, gt_arr = gt_ds.load_full_case(idx)
            assert gt_arr is not None
            pred_arr = _load_pred_array_from_dir(pred_dir, cid)
            cases.append(
                {
                    "case_id": cid,
                    "patient_id": pid,
                    "pred": pred_arr,
                    "gt": gt_arr,
                    "spacing_mm": gt_ds.get_spacing_mm(cid),
                }
            )
        pp_policy = None
        if getattr(args, "postprocess", False):
            cls_ids = [int(k) for k in protocol.class_names.keys()]
            if tier == "control_dev":
                pp_policy = fit_postprocessing_on_control_dev(cases, class_ids=cls_ids)
                cases = apply_postprocessing_to_cases(cases, pp_policy)
            elif manifest.get("control_dev"):
                dev_gt_ds = GenericVolumeDataset(
                    manifest["control_dev"],
                    is_unlabeled=False,
                    index_foreground=False,
                    normalization=str(ds_cfg.get("normalization", "none")),
                    spatial_dims=ds_cfg.get("spatial_dims", manifest.get("spatial_dims")),
                )
                dev_cases = []
                for idx in range(len(dev_gt_ds)):
                    dcid, dpid, _, dgt = dev_gt_ds.load_full_case(idx)
                    dpred = _load_pred_array_from_dir(pred_dir, dcid)
                    if dpred is not None and dgt is not None:
                        dev_cases.append({"case_id": dcid, "patient_id": dpid, "pred": dpred, "gt": dgt})
                if dev_cases:
                    pp_policy = fit_postprocessing_on_control_dev(dev_cases, class_ids=cls_ids)
                    cases = apply_postprocessing_to_cases(cases, pp_policy)
        report = evaluate_dataset_cases(cases, protocol)
        if pp_policy is not None:
            report["postprocess_policy"] = pp_policy.to_dict()
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    if not args.run_dir or not args.config:
        raise ValueError("Provide --run-dir and --config (or --pred-dir with --manifest/--config)")

    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    protocol, budget, _, trainer, _ = _build_datasets_and_adapter_from_config(
        cfg,
        cfg_path,
        backbone_override=args.backbone,
        in_channels_override=args.in_channels,
        device_override=args.device,
    )
    run_dir = Path(args.run_dir)
    try:
        if tier == "sealed_test":
            report = run_final_sealed_audit(
                run_dir,
                protocol,
                budget,
                trainer,
                enable_dev_postprocess=bool(getattr(args, "postprocess", False)),
            )
        else:
            ckpt = _resolve_role_checkpoint(run_dir / "checkpoints", "best") or _resolve_role_checkpoint(
                run_dir / "checkpoints", "prev"
            )
            if ckpt is not None:
                _restore_trainer_checkpoint(trainer, ckpt)
            history = HistoryStore.from_dict(
                json.loads((run_dir / "history_store.json").read_text(encoding="utf-8"))
            )
            saved_state = json.loads((run_dir / "run_state.json").read_text(encoding="utf-8"))
            state = RunRuntimeState(
                run_id=saved_state["run_id"],
                stage=saved_state["stage"],
                episode_id=int(saved_state["episode_id"]),
                state_version=int(saved_state["state_version"]),
                current_checkpoint_id=saved_state["current_checkpoint_id"],
                active_policy=dict(saved_state.get("active_policy", {})),
            )
            toolbox = MedAgentToolbox(protocol, budget, state, history)
            eval_cases = list(trainer.get_eval_cases(tier))
            pp_policy = None
            if getattr(args, "postprocess", False) and tier == "control_dev":
                pp_policy = fit_postprocessing_on_control_dev(
                    eval_cases, class_ids=[int(k) for k in protocol.class_names.keys()]
                )
                eval_cases = apply_postprocessing_to_cases(eval_cases, pp_policy)
            report = toolbox.evaluate_checkpoint(tier, eval_cases)
            if pp_policy is not None:
                report["postprocess_policy"] = pp_policy.to_dict()
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    finally:
        trainer.shutdown_dataloaders()


def _cmd_consolidate(args: argparse.Namespace) -> int:
    existing = CausalMemoryGraph.load(args.existing_graph) if args.existing_graph else None
    out_path = Path(args.output)
    graph = consolidate_runs_into_causal_graph(
        args.run_dirs,
        output_path=out_path,
        existing_graph=existing,
    )
    proposals = generate_method_card_proposals(graph, min_evidence=int(args.min_evidence))
    if args.proposals_json:
        p_json = Path(args.proposals_json)
        p_json.parent.mkdir(parents=True, exist_ok=True)
        p_json.write_text(json.dumps(proposals, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.proposals_md:
        p_md = Path(args.proposals_md)
        p_md.parent.mkdir(parents=True, exist_ok=True)
        p_md.write_text(format_method_card_proposals_markdown(proposals), encoding="utf-8")

    summary = {
        "output_graph": str(out_path),
        "total_edges": len(graph.edges),
        "recommended_strategies_count": len(proposals.get("recommended_strategies", [])),
        "rollback_hazards_count": len(proposals.get("rollback_hazards", [])),
        "proposals_md": str(args.proposals_md) if args.proposals_md else None,
        "proposals_json": str(args.proposals_json) if args.proposals_json else None,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="medagent",
        description="MedAgent v4 CLI: environment diagnostics, adaptive training, evaluation, and causal consolidation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check Python packages, CUDA, backbones, LLM config, and method cards.")
    p_doc.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_doc.add_argument("--skills-dir", default=None, help="Optional path to skills directory.")

    p_run = sub.add_parser("run", help="Run a MedAgent v4 adaptive training experiment or synthetic demo.")
    p_run.add_argument("--synthetic-demo", action="store_true", help="Run a zero-download synthetic 3D multi-organ demo.")
    p_run.add_argument("--config", default=None, help="Path to MedAgent config JSON with data_split.manifest_path.")
    p_run.add_argument("--out-dir", "--runs-root", "--work-dir", dest="out_dir", default=None, help="Output directory for run artifacts.")
    p_run.add_argument("--run-id", default=None, help="Optional run identifier.")
    p_run.add_argument("--planner", choices=["rule", "ssl_rule", "replay", "llm", "distilled", "none"], default=None, help="Outer planner backend.")
    p_run.add_argument("--arm", default=None, help="Optional explicit arm name.")
    p_run.add_argument("--replay-log", default=None, help="Path to decision_replay.jsonl when --planner replay.")
    p_run.add_argument("--causal-memory", default=None, help="Optional CausalMemoryGraph or CausalExperienceStore JSON path.")
    p_run.add_argument("--enable-organ-graph", action="store_true", help="Enable anatomical organ conflict warnings.")
    p_run.add_argument("--backbone", default=None, help="Override training.backbone.")
    p_run.add_argument("--in-channels", type=int, default=None, help="Override training.in_channels.")
    p_run.add_argument("--max-steps", type=int, default=None, help="Override max_optimizer_steps.")
    p_run.add_argument("--device", default=None, help="Override device (cpu, cuda, cuda:0).")
    p_run.add_argument("--skills-dir", default=None, help="Optional skills directory.")
    p_run.add_argument("--postprocess", action="store_true", help="Fit connected-component postprocessing on control_dev for final sealed evaluation.")
    p_run.add_argument("--no-sealed-eval", action="store_true", help="Skip final sealed_test audit after training.")

    p_plan = sub.add_parser("plan", help="Scan dataset fingerprint and generate a 70%%/30%% paradigm-aware nnU-Net v2 plan.")
    p_plan.add_argument("--manifest", default=None, help="Path to generic JSON/CSV dataset manifest.")
    p_plan.add_argument("--nnunet-raw", default=None, help="Path to nnUNet_raw/DatasetXXX_Name directory.")
    p_plan.add_argument("--backbone", default="segresnet", help="Target segmentation backbone.")
    p_plan.add_argument("--gpu-vram-gb", type=float, default=16.0, help="Target GPU VRAM budget in GB.")
    p_plan.add_argument("--sample-limit", type=int, default=None, help="Optional max labeled cases to scan.")
    p_plan.add_argument("--output", "-o", default=None, help="Optional output JSON path.")

    p_train = sub.add_parser("train", help="Auto-plan (if needed) and run MedAgent v4.1 training + optional dev-fitted postprocessing.")
    p_train.add_argument("--config", default=None, help="Optional pre-built MedAgent config JSON.")
    p_train.add_argument("--manifest", default=None, help="Path to generic JSON/CSV dataset manifest.")
    p_train.add_argument("--nnunet-raw", default=None, help="Path to nnUNet_raw/DatasetXXX_Name directory.")
    p_train.add_argument("--out-dir", "--runs-root", "--work-dir", dest="out_dir", default=None, help="Output directory for run artifacts.")
    p_train.add_argument("--run-id", default=None, help="Optional run identifier.")
    p_train.add_argument("--planner", choices=["rule", "ssl_rule", "replay", "llm", "distilled", "none"], default=None, help="Outer planner backend.")
    p_train.add_argument("--arm", default=None, help="Optional explicit arm name.")
    p_train.add_argument("--replay-log", default=None, help="Path to decision_replay.jsonl when --planner replay.")
    p_train.add_argument("--causal-memory", default=None, help="Optional CausalMemoryGraph or CausalExperienceStore JSON path.")
    p_train.add_argument("--enable-organ-graph", action="store_true", help="Enable anatomical organ conflict warnings.")
    p_train.add_argument("--backbone", default=None, help="Target/override backbone.")
    p_train.add_argument("--in-channels", type=int, default=None, help="Override training.in_channels.")
    p_train.add_argument("--gpu-vram-gb", type=float, default=16.0, help="Target GPU VRAM budget in GB for auto-planning.")
    p_train.add_argument("--max-steps", type=int, default=None, help="Total optimizer steps.")
    p_train.add_argument("--device", default=None, help="Override device (cpu, cuda, cuda:0).")
    p_train.add_argument("--skills-dir", default=None, help="Optional skills directory.")
    p_train.add_argument("--deep-supervision", action="store_true", help="Enable auxiliary deep supervision head.")
    p_train.add_argument("--mirror-tta", action="store_true", help="Enable flip-averaged mirror TTA during evaluation.")
    p_train.add_argument("--postprocess", action="store_true", help="Fit connected-component postprocessing on control_dev for sealed evaluation.")
    p_train.add_argument("--no-sealed-eval", action="store_true", help="Skip final sealed_test audit after training.")
    p_train.add_argument("--output", "-o", default=None, help="Optional JSON summary output path.")

    p_eval = sub.add_parser("eval", help="Evaluate a finalized checkpoint or prediction directory.")
    p_eval.add_argument("--run-dir", default=None, help="Run directory containing checkpoints/ and run_state.json.")
    p_eval.add_argument("--config", default=None, help="Path to MedAgent config JSON.")
    p_eval.add_argument("--manifest", default=None, help="Optional generic manifest JSON/CSV (with --pred-dir).")
    p_eval.add_argument("--pred-dir", default=None, help="Optional directory of predicted mask files.")
    p_eval.add_argument("--tier", choices=["sealed_test", "control_dev", "train_monitor"], default="sealed_test")
    p_eval.add_argument("--backbone", default=None, help="Optional backbone override.")
    p_eval.add_argument("--in-channels", type=int, default=None, help="Optional in_channels override.")
    p_eval.add_argument("--device", default=None, help="Optional device override.")
    p_eval.add_argument("--postprocess", action="store_true", help="Fit connected-component postprocessing on control_dev.")
    p_eval.add_argument("--output", default=None, help="Optional JSON file path to save evaluation report.")

    p_cons = sub.add_parser("consolidate", help="Consolidate run logs into CausalMemoryGraph & Method Card proposals.")
    p_cons.add_argument("--run-dirs", nargs="+", required=True, help="One or more run directories (or parent directories).")
    p_cons.add_argument("--output", default="causal_memory.json", help="Output CausalMemoryGraph JSON path.")
    p_cons.add_argument("--existing-graph", default=None, help="Optional existing CausalMemoryGraph JSON to merge into.")
    p_cons.add_argument("--proposals-md", default=None, help="Optional Markdown file for Method Card proposals.")
    p_cons.add_argument("--proposals-json", default=None, help="Optional JSON file for Method Card proposals.")
    p_cons.add_argument("--min-evidence", type=int, default=1, help="Minimum causal edges per strategy/hazard.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "doctor":
        report = run_doctor(skills_dir=args.skills_dir)
        if args.json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            print(f"MedAgent v{report['medagent_version']} | Python {report['python_version']} | {report['platform']}")
            print(f"CUDA available: {report['cuda']['available']} (devices={report['cuda']['devices']})")
            print(f"Built-in backbones: {report['backbones']['builtin_monai']}")
            print(f"Registered SOTA backbones: {report['backbones']['registered_sota']}")
            print(f"LLM endpoint: {report['llm']['base_url']} (model={report['llm']['model']}, api_key_set={report['llm']['api_key_set']})")
            print(f"Method cards: {report['skills']['method_cards_count']} in {report['skills']['skills_root']}")
        return 0
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "plan":
        return _cmd_plan(args)
    if args.command == "train":
        return _cmd_train(args)
    if args.command == "eval":
        return _cmd_eval(args)
    if args.command == "consolidate":
        return _cmd_consolidate(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
