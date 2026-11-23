"""Idempotent, resumable 6-arm shared-trunk DAG orchestrator for Dataset027_ACDC ablation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from medagent.controller import RuleBasedPlanner, SSLRuleBasedPlanner
from medagent.llm_agent import BailianAgentClient, ReplayPlanner
from medagent.runner import run_final_sealed_audit, run_medagent_experiment
from medagent.schemas import EvaluationProtocol, ObservationPacket, ProvenanceManifest, StageAndBudgetPolicy
from medagent.stats import build_ablation_comparison_table

DEFAULT_SKILLS_ROOT = Path(__file__).resolve().parent.parent / "skills"


def _is_trunk_complete(node_dir: Path, end_step: int) -> bool:
    history_path = node_dir / "history_store.json"
    state_path = node_dir / "run_state.json"
    ckpt_dir = node_dir / "checkpoints"
    if not (history_path.is_file() and state_path.is_file() and ckpt_dir.is_dir()):
        return False
    history_data = json.loads(history_path.read_text(encoding="utf-8"))
    if int(history_data.get("total_steps_spent", 0)) < int(end_step):
        return False
    return any(ckpt_dir.iterdir())


def _is_arm_training_complete(arm_dir: Path) -> bool:
    history_path = arm_dir / "history_store.json"
    state_path = arm_dir / "run_state.json"
    if not (history_path.is_file() and state_path.is_file()):
        return False
    saved_state = json.loads(state_path.read_text(encoding="utf-8"))
    return saved_state.get("stage") == "finalized"


def _is_arm_sealed_complete(arm_dir: Path) -> bool:
    return (arm_dir / "final_sealed_test_report.json").is_file() and (
        arm_dir / "final_summary.md"
    ).is_file()


def _make_manifest(
    run_id: str,
    protocol: EvaluationProtocol,
    llm_cfg: dict[str, Any],
    seed: int,
    code_git_hash: str,
    skill_version: str,
    split_sha256: str,
) -> ProvenanceManifest:
    return ProvenanceManifest(
        run_id=run_id,
        protocol_id=protocol.protocol_id,
        code_git_hash=code_git_hash,
        skill_version=skill_version,
        split_sha256=split_sha256,
        agent_model=str(llm_cfg.get("model", "deepseek-v4.1-flash-1017")),
        agent_base_url=str(llm_cfg.get("base_url", "")),
        seed=seed,
        created_utc=datetime.now(timezone.utc).isoformat(),
    )


def _count_replay_decisions(arm_dir: Path) -> dict[str, int]:
    replay_path = arm_dir / "decision_replay.jsonl"
    replay_count = 0
    if replay_path.is_file():
        replay_count = sum(1 for ln in replay_path.read_text(encoding="utf-8").splitlines() if ln.strip())

    fallback_errors = 0
    state_path = arm_dir / "run_state.json"
    if state_path.is_file():
        saved = json.loads(state_path.read_text(encoding="utf-8"))
        for seg in saved.get("segment_logs", []):
            if "planner_fallback_error" in seg:
                fallback_errors += 1
    return {"replay_decisions": replay_count, "planner_fallback_errors": fallback_errors}


def _format_master_summary_markdown(summary: dict[str, Any]) -> str:
    cmp_data = summary["comparison"]
    baseline_arm = cmp_data["baseline_arm"]
    classes: list[str] = list(summary.get("classes") or ["RV", "MLV", "LVC"])
    cls_headers = " | ".join(f"{c} Dice" for c in classes)
    cls_align = " | ".join("---:" for _ in classes)
    lines = [
        "# MedAgent Shared-Trunk Ablation Summary",
        "",
        f"- **Protocol**: `{summary['protocol_id']}` (`{summary['dataset_name']}`)",
        f"- **Step Budget**: `{summary['total_steps']}` optimizer steps "
        f"(warmup `{summary['warmup_steps']}`, main `{summary['warmup_steps']}->{summary['main_end_step']}`, "
        f"refinement `{summary['main_end_step']}->{summary['total_steps']}`)",
        f"- **Sealed Test Cohort**: `{cmp_data['n_patients']}` patients / `{summary['n_cases']}` 3D cases",
        f"- **Paired Bootstrap**: `n_boot={cmp_data['n_boot']}`, `seed={cmp_data['seed']}`, "
        f"`baseline={baseline_arm}`",
        "",
        "## Arm Comparison (vs Baseline)",
        "",
        f"| Arm | Steps | Macro Dice (mean ± std) | Median [IQR] | Δ Macro Dice (95% CI) | W/T/L | Macro HD95 (mm) | Macro NSD | Gov Overhead % | {cls_headers} |",
        f"| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | {cls_align} |",
    ]

    for arm_name, arm_meta in summary["arms"].items():
        arm_cmp = cmp_data["arms"][arm_name]
        md_stats = arm_cmp["macro_dice_vs_baseline"]["arm_stats"]
        md_diff = arm_cmp["macro_dice_vs_baseline"]["paired_diff"]
        wtl = arm_cmp["macro_dice_vs_baseline"]["win_tie_loss"]
        hd_stats = arm_cmp["macro_hd95_vs_baseline"]["arm_stats"]
        nsd_stats = arm_cmp["macro_nsd_vs_baseline"]["arm_stats"]
        t_stats = arm_meta.get("timing_stats") or {}
        gov_pct = float(t_stats.get("governance_overhead_pct", 0.0))
        cls_vals = " | ".join(
            f"{arm_cmp['per_class_dice_vs_baseline'][c]['arm_stats']['mean']:.4f}"
            for c in classes
        )
        wtl_str = f"{wtl['wins']}/{wtl['ties']}/{wtl['losses']}"
        diff_str = (
            "baseline"
            if arm_name == baseline_arm
            else f"{md_diff['mean_diff']:+.4f} [{md_diff['ci_low']:+.4f}, {md_diff['ci_high']:+.4f}]"
        )
        lines.append(
            f"| {arm_name} | {arm_meta['total_steps_spent']} | "
            f"{md_stats['mean']:.4f} ± {md_stats['std']:.4f} | "
            f"{md_stats['median']:.4f} [{md_stats['iqr']:.4f}] | "
            f"{diff_str} | {wtl_str} | "
            f"{hd_stats['mean']:.2f} | {nsd_stats['mean']:.4f} | "
            f"{gov_pct:.2f}% | {cls_vals} |"
        )

    lines.extend(
        [
            "",
            "## Compute & Governance Overhead Accounting",
            "",
            "| Arm | Train (s) | Eval (s) | Agent API (s) | Total (s) | Governance Overhead % | Agent API Overhead % |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for arm_name, arm_meta in summary["arms"].items():
        t_stats = arm_meta.get("timing_stats") or {}
        lines.append(
            f"| {arm_name} | {float(t_stats.get('train_wall_sec', 0.0)):.2f} | "
            f"{float(t_stats.get('eval_wall_sec', 0.0)):.2f} | "
            f"{float(t_stats.get('agent_api_wall_sec', 0.0)):.2f} | "
            f"{float(t_stats.get('total_wall_sec', 0.0)):.2f} | "
            f"{float(t_stats.get('governance_overhead_pct', 0.0)):.2f}% | "
            f"{float(t_stats.get('agent_api_overhead_pct', 0.0)):.2f}% |"
        )

    if cmp_data.get("key_contrasts"):
        lines.extend(
            [
                "",
                f"## Key Pairwise Ablation Contrasts ({cmp_data['n_patients']} Patients)",
                "",
                "| Contrast | Δ Macro Dice (95% CI) | W/T/L (Dice) | Δ Macro HD95 mm (95% CI) | Δ Macro NSD (95% CI) |",
                "| --- | ---: | :---: | ---: | ---: |",
            ]
        )
        for cname, cdata in cmp_data["key_contrasts"].items():
            d_diff = cdata["macro_dice"]["paired_diff"]
            d_wtl = cdata["macro_dice"]["win_tie_loss"]
            h_diff = cdata["macro_hd95_mm"]["paired_diff"]
            n_diff = cdata["macro_nsd_mm"]["paired_diff"]
            lines.append(
                f"| `{cname}` | "
                f"{d_diff['mean_diff']:+.4f} [{d_diff['ci_low']:+.4f}, {d_diff['ci_high']:+.4f}] | "
                f"{d_wtl['wins']}/{d_wtl['ties']}/{d_wtl['losses']} | "
                f"{h_diff['mean_diff']:+.2f} [{h_diff['ci_low']:+.2f}, {h_diff['ci_high']:+.2f}] | "
                f"{n_diff['mean_diff']:+.4f} [{n_diff['ci_low']:+.4f}, {n_diff['ci_high']:+.4f}] |"
            )

    return "\n".join(lines) + "\n"


def write_ablation_master_summary(
    runs_root: str | Path,
    config: dict[str, Any],
    arm_names: Sequence[str],
) -> tuple[Path, Path, dict[str, Any]]:
    """Aggregate all completed arm sealed_test reports into ablation_summary/ablation_master_summary.{json,md}."""
    root = Path(runs_root)
    protocol = EvaluationProtocol.model_validate(config["evaluation_protocol"])
    dag = config["ablation_dag"]
    stats_cfg = config.get("statistics", {})

    arm_reports: dict[str, dict[str, Any]] = {}
    arm_meta: dict[str, Any] = {}
    for arm_name in arm_names:
        arm_dir = root / arm_name
        report = json.loads((arm_dir / "final_sealed_test_report.json").read_text(encoding="utf-8"))
        arm_reports[arm_name] = report
        replay_stats = _count_replay_decisions(arm_dir)
        t_stats = dict(report.get("timing_stats") or {})
        if not t_stats and (arm_dir / "run_state.json").is_file():
            saved_state = json.loads((arm_dir / "run_state.json").read_text(encoding="utf-8"))
            t_stats = dict(saved_state.get("timing_stats") or {})
        arm_meta[arm_name] = {
            "total_steps_spent": int(report.get("total_steps_spent", 0)),
            "best_checkpoint_id": report.get("best_checkpoint_id"),
            "macro_dice": float(report.get("macro_dice", 0.0)),
            "per_class": report.get("per_class", {}),
            "n_patients": int(report.get("n_patients", len(report.get("per_patient", {})))),
            "n_cases": int(report.get("n_cases", 0)),
            "timing_stats": t_stats,
            **replay_stats,
        }

    contrast_pairs_raw = stats_cfg.get("contrast_pairs") or dag.get("contrast_pairs")
    contrast_pairs = (
        [(str(pair[0]), str(pair[1])) for pair in contrast_pairs_raw]
        if contrast_pairs_raw
        else None
    )

    comparison = build_ablation_comparison_table(
        arm_reports=arm_reports,
        baseline_arm=str(stats_cfg.get("baseline_arm", dag.get("baseline_arm", "A_fixed_baseline"))),
        n_boot=int(stats_cfg.get("n_boot", 2000)),
        seed=int(stats_cfg.get("seed", 1234)),
        alpha=float(stats_cfg.get("alpha", 0.05)),
        tie_tol=float(stats_cfg.get("tie_tol", 1e-6)),
        classes=tuple(protocol.class_names.values()),
        contrast_pairs=contrast_pairs,
    )

    sample_arm = next(iter(arm_meta.values()))
    summary = {
        "protocol_id": protocol.protocol_id,
        "dataset_name": protocol.dataset_name,
        "classes": list(protocol.class_names.values()),
        "warmup_steps": int(dag.get("warmup_steps", 500)),
        "main_end_step": int(dag.get("main_end_step", 1750)),
        "refinement_steps": int(dag.get("refinement_steps", 500)),
        "total_steps": int(dag.get("total_steps", 2250)),
        "n_cases": sample_arm["n_cases"],
        "n_patients": sample_arm["n_patients"],
        "arms": arm_meta,
        "comparison": comparison,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }

    summary_dir = root / "ablation_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    json_path = summary_dir / "ablation_master_summary.json"
    md_path = summary_dir / "ablation_master_summary.md"
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(_format_master_summary_markdown(summary), encoding="utf-8")
    return json_path, md_path, summary


def run_acdc_six_arm_suite(
    config_path: str | Path,
    runs_root: str | Path,
    trainer_factory: Callable[[str], Any],
    agent_planner_factory: Callable[[Path], Any] | None = None,
    rule_planner_factory: Callable[[Path], Any] | None = None,
    gpu_model: str = "CPU",
    code_git_hash: str = "unknown",
    skill_version: str = "v1",
    split_sha256: str = "",
    scratch_root: str | Path | None = None,
    on_segment_complete: Callable[[str, Path], None] | None = None,
    on_node_complete: Callable[[str, Path], None] | None = None,
    only_arms: Sequence[str] | None = None,
    skills_root: str | Path | None = None,
) -> dict[str, Any]:
    """
    Execute the step-aligned 6-arm ACDC shared-trunk ablation DAG idempotently & resumably:
      shared_warmup (0->500)
        ├── trunk_fixed_main (500->1750)
        │     ├── A_fixed_baseline (1750->2250)
        │     └── C_fixed_then_agent_refinement (1750->2250)
        ├── R_rule_controller (500->2250)
        └── trunk_agent_main (500->1750)
              ├── B_agent_in_training (1750->2250)
              ├── D_agent_two_stage (1750->2250)
              └── D_no_history (1750->2250)
    Followed by 6-arm sealed_test evaluation and ablation_summary/ablation_master_summary.{json,md}.
    """
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    protocol = EvaluationProtocol.model_validate(cfg["evaluation_protocol"])
    budget = StageAndBudgetPolicy.model_validate(cfg["stage_and_budget_policy"])
    llm_cfg = cfg["llm_agent"]
    dag = cfg["ablation_dag"]
    seed = int(cfg.get("data_split", {}).get("seed", 1234))

    root = Path(runs_root)
    root.mkdir(parents=True, exist_ok=True)
    scratch_base = Path(scratch_root) if scratch_root else root / "_scratch_ckpts"
    resolved_skills = Path(skills_root) if skills_root else DEFAULT_SKILLS_ROOT

    def _default_agent_planner(node_dir: Path) -> BailianAgentClient:
        return BailianAgentClient(
            base_url=str(llm_cfg["base_url"]),
            model=str(llm_cfg["model"]),
            api_key_env=str(llm_cfg.get("api_key_env", "MEDAGENT_API_KEY")),
            skills_root=resolved_skills,
            replay_log_path=node_dir / "decision_replay.jsonl",
            max_tokens=int(llm_cfg.get("max_tokens", 4096)),
            temperature=float(llm_cfg.get("temperature", 0.2)),
            timeout_seconds=float(llm_cfg.get("timeout_seconds", 90.0)),
        )

    trunks_cfg: dict[str, dict[str, Any]] = dag["trunks"]
    arms_list: list[dict[str, Any]] = list(dag["arms"])
    arms_by_name = {a["name"]: a for a in arms_list}
    is_ssl_suite = (
        "ssl" in protocol.protocol_id.lower()
        or bool(cfg.get("data_split", {}).get("label_fraction", 1.0) < 1.0)
        or any(
            a.get("main_planner") == "ssl_rule" or a.get("refinement_planner") == "ssl_rule"
            for a in arms_list
        )
    )

    def _default_rule_planner(node_dir: Path) -> RuleBasedPlanner | SSLRuleBasedPlanner:
        if is_ssl_suite:
            return SSLRuleBasedPlanner(replay_log_path=node_dir / "decision_replay.jsonl")
        return RuleBasedPlanner(replay_log_path=node_dir / "decision_replay.jsonl")

    make_agent_planner = agent_planner_factory or _default_agent_planner
    make_rule_planner = rule_planner_factory or _default_rule_planner

    target_arms = list(only_arms) if only_arms is not None else [a["name"] for a in arms_list]
    for arm_name in target_arms:
        if arm_name not in arms_by_name:
            raise ValueError(f"Unknown arm '{arm_name}' in only_arms")

    # Determine required trunks in topological order
    required_trunks: set[str] = set()
    for arm_name in target_arms:
        parent = arms_by_name[arm_name].get("parent")
        while parent:
            required_trunks.add(parent)
            parent = trunks_cfg.get(parent, {}).get("parent")

    def _run_trunk(trunk_name: str) -> None:
        t_cfg = trunks_cfg[trunk_name]
        parent_name = t_cfg.get("parent")
        if parent_name:
            _run_trunk(parent_name)
        trunk_dir = root / trunk_name
        end_step = int(t_cfg["end_step"])
        if _is_trunk_complete(trunk_dir, end_step):
            return

        trainer = trainer_factory(trunk_name)
        try:
            if hasattr(trainer, "configure_total_steps"):
                trainer.configure_total_steps(budget.max_optimizer_steps)
            planner_kind = t_cfg.get("planner", "none")
            if planner_kind == "agent":
                planner = make_agent_planner(trunk_dir)
            elif planner_kind in ("rule", "ssl_rule"):
                planner = make_rule_planner(trunk_dir)
            else:
                planner = None
            manifest = _make_manifest(
                run_id=trunk_name,
                protocol=protocol,
                llm_cfg=llm_cfg,
                seed=seed,
                code_git_hash=code_git_hash,
                skill_version=skill_version,
                split_sha256=split_sha256,
            )
            run_medagent_experiment(
                run_id=trunk_name,
                arm=t_cfg["arm"],
                protocol=protocol,
                budget=budget,
                manifest=manifest,
                work_dir=trunk_dir,
                trainer=trainer,
                planner=planner,
                gpu_model=gpu_model,
                scratch_ckpt_dir=scratch_base / trunk_name,
                parent_run_dir=(root / parent_name) if parent_name else None,
                stop_at_step=end_step,
                on_segment_complete=on_segment_complete,
            )
        finally:
            if hasattr(trainer, "shutdown_dataloaders"):
                trainer.shutdown_dataloaders()
        if on_node_complete is not None:
            on_node_complete(trunk_name, trunk_dir)

    for t_name in trunks_cfg:
        if t_name in required_trunks:
            _run_trunk(t_name)

    arm_results: dict[str, Any] = {}
    for arm_name in target_arms:
        a_cfg = arms_by_name[arm_name]
        arm_dir = root / arm_name
        parent_name = a_cfg.get("parent")
        train_done = _is_arm_training_complete(arm_dir)
        sealed_done = _is_arm_sealed_complete(arm_dir)

        if train_done and sealed_done:
            arm_results[arm_name] = json.loads(
                (arm_dir / "final_sealed_test_report.json").read_text(encoding="utf-8")
            )
            continue

        trainer = trainer_factory(arm_name)
        try:
            if hasattr(trainer, "configure_total_steps"):
                trainer.configure_total_steps(budget.max_optimizer_steps)
            if not train_done:
                ref_planner = a_cfg.get("refinement_planner", "none")
                main_planner = a_cfg.get("main_planner", "none")
                if ref_planner in ("agent", "agent_no_history") or (
                    main_planner == "agent"
                    and arm_name not in ("B_agent_in_training", "B_ssl_agent_in_training")
                ):
                    planner: Any | None = make_agent_planner(arm_dir)
                elif ref_planner in ("rule", "ssl_rule") or main_planner in ("rule", "ssl_rule"):
                    planner = make_rule_planner(arm_dir)
                else:
                    planner = None

                manifest = _make_manifest(
                    run_id=arm_name,
                    protocol=protocol,
                    llm_cfg=llm_cfg,
                    seed=seed,
                    code_git_hash=code_git_hash,
                    skill_version=skill_version,
                    split_sha256=split_sha256,
                )
                run_medagent_experiment(
                    run_id=arm_name,
                    arm=arm_name,  # type: ignore[arg-type]
                    protocol=protocol,
                    budget=budget,
                    manifest=manifest,
                    work_dir=arm_dir,
                    trainer=trainer,
                    planner=planner,
                    gpu_model=gpu_model,
                    scratch_ckpt_dir=scratch_base / arm_name,
                    parent_run_dir=(root / parent_name) if parent_name else None,
                    on_segment_complete=on_segment_complete,
                    reanchor_dev_on_branch=bool(a_cfg.get("n_dev_patients")),
                )

            if not sealed_done:
                report = run_final_sealed_audit(arm_dir, protocol, budget, trainer)
            else:
                report = json.loads(
                    (arm_dir / "final_sealed_test_report.json").read_text(encoding="utf-8")
                )
            arm_results[arm_name] = report
        finally:
            if hasattr(trainer, "shutdown_dataloaders"):
                trainer.shutdown_dataloaders()

        if on_node_complete is not None:
            on_node_complete(arm_name, arm_dir)

    baseline_arm = str(cfg.get("statistics", {}).get("baseline_arm", dag.get("baseline_arm", "A_fixed_baseline")))
    summary_payload: dict[str, Any] = {"arms": arm_results}
    if baseline_arm in arm_results and all(_is_arm_sealed_complete(root / a) for a in target_arms):
        json_path, md_path, master_summary = write_ablation_master_summary(
            runs_root=root,
            config=cfg,
            arm_names=target_arms,
        )
        summary_payload["master_summary_json"] = str(json_path)
        summary_payload["master_summary_md"] = str(md_path)
        summary_payload["master_summary"] = master_summary
        if on_node_complete is not None:
            on_node_complete("ablation_summary", root / "ablation_summary")

    return summary_payload


def verify_replay_logs(
    runs_root: str | Path,
    arm_names: Sequence[str],
    protocol_id: str,
) -> dict[str, Any]:
    """
    Verify zero-API deterministic ReplayPlanner reproduction against every recorded
    decision_replay.jsonl entry across `arm_names`, writing `ablation_summary/replay_verification.json`.
    """
    root = Path(runs_root)
    results: dict[str, Any] = {}
    all_matched = True
    for arm_name in arm_names:
        replay_path = root / arm_name / "decision_replay.jsonl"
        if not replay_path.is_file():
            continue
        replayer = ReplayPlanner(replay_path)
        episodes_checked = 0
        matched = 0
        for line in replay_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            obs = ObservationPacket.model_validate(item["observation"])
            replayed = replayer.propose(obs, protocol_id)
            episodes_checked += 1
            if replayed.model_dump() == item["action"]:
                matched += 1
            else:
                all_matched = False
        results[arm_name] = {
            "episodes_checked": episodes_checked,
            "exact_matches": matched,
            "ok": episodes_checked == matched and episodes_checked > 0,
        }
        if not results[arm_name]["ok"]:
            all_matched = False

    summary = {"protocol_id": protocol_id, "all_matched": all_matched, "arms": results}
    out_dir = root / "ablation_summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "replay_verification.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary
