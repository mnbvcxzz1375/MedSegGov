"""Dual-loop offline consolidation, Method Card proposal mining, and schema validation for MedAgent v4."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

from medagent.causal_memory import (
    CausalMemoryGraph,
    compute_action_delta,
    extract_state_signature,
)

REQUIRED_METHOD_CARD_SECTIONS: tuple[str, ...] = (
    "目标问题",
    "文献与理论依据",
    "适用前提与调节准则",
    "不适用与风险",
    "执行接口",
)


def _discover_run_dirs(run_dirs: Sequence[str | Path] | str | Path) -> list[Path]:
    raw_list = [run_dirs] if isinstance(run_dirs, (str, Path)) else list(run_dirs)
    resolved: list[Path] = []
    seen_paths: set[Path] = set()
    for item in raw_list:
        p = Path(item)
        if not p.is_dir():
            continue
        if (p / "run_state.json").is_file():
            rp = p.resolve()
            if rp not in seen_paths:
                seen_paths.add(rp)
                resolved.append(p)
        else:
            for sub in sorted(p.iterdir()):
                if sub.is_dir() and (sub / "run_state.json").is_file():
                    rp = sub.resolve()
                    if rp not in seen_paths:
                        seen_paths.add(rp)
                        resolved.append(sub)
    return resolved


def _plateau_streak_at_episode(
    segment_logs: list[dict[str, Any]],
    target_episode_id: int,
    min_delta: float = 0.002,
) -> int:
    streak = 0
    best_so_far: float | None = None
    for seg in segment_logs:
        ep = int(seg.get("episode_id", 0))
        if ep > target_episode_id:
            break
        if seg.get("controller_decision") == "rollback_triggered":
            streak += 1
            continue
        dice = float(seg.get("macro_dice", 0.0))
        if best_so_far is None or dice >= best_so_far + min_delta:
            best_so_far = dice
            streak = 0
        else:
            streak += 1
    return streak


def _obs_from_segment(
    run_id: str,
    seg: dict[str, Any],
    next_seg: dict[str, Any],
    total_steps_budget: int,
    backbone: str,
) -> dict[str, Any]:
    used_steps = int(seg.get("total_steps_spent", 0))
    rem_steps = max(0, total_steps_budget - used_steps)
    per_cls_raw = seg.get("per_class_dice") or {}
    per_cls = {str(c): {"dice": float(v)} for c, v in per_cls_raw.items()}
    exp = dict(seg.get("exposure") or {})
    if backbone and "backbone" not in exp:
        exp["backbone"] = backbone
    return {
        "run_id": run_id,
        "episode_id": int(seg.get("episode_id", 0)),
        "stage": str(next_seg.get("stage") or seg.get("stage") or "adaptive_training"),
        "used_optimizer_steps": used_steps,
        "remaining_optimizer_steps": rem_steps,
        "macro_dice": float(seg.get("macro_dice", 0.0)),
        "per_class_metrics": per_cls,
        "train_audit_vs_dev_gap": dict(seg.get("train_audit_vs_dev_gap") or {}),
        "exposure_stats": exp,
        "ssl_telemetry": dict(seg.get("ssl_telemetry") or {}),
    }


def consolidate_runs_into_causal_graph(
    run_dirs: Sequence[str | Path] | str | Path,
    output_path: str | Path | None = None,
    existing_graph: CausalMemoryGraph | None = None,
) -> CausalMemoryGraph:
    """
    Parse completed MedAgent run directories (`run_state.json`, `history_store.json`,
    optional `decision_replay.jsonl`) into a deduplicated `CausalMemoryGraph`.
    """
    graph = (
        CausalMemoryGraph(list(existing_graph.edges))
        if existing_graph is not None
        else CausalMemoryGraph()
    )

    for rdir in _discover_run_dirs(run_dirs):
        run_state = json.loads((rdir / "run_state.json").read_text(encoding="utf-8"))
        hist_file = rdir / "history_store.json"
        history_store = (
            json.loads(hist_file.read_text(encoding="utf-8")) if hist_file.is_file() else {}
        )
        source_run_id = str(run_state.get("run_id") or rdir.name)
        segment_logs = list(run_state.get("segment_logs") or [])
        seg_by_ep = {
            int(s["episode_id"]): s for s in segment_logs if "episode_id" in s
        }
        hist_entries = list(history_store.get("entries") or [])
        hist_by_ep = {
            int(h["episode_id"]): h for h in hist_entries if "episode_id" in h
        }
        replay_path = rdir / "decision_replay.jsonl"

        if replay_path.is_file():
            last_safe_policy: dict[str, Any] = {}
            replay_records: list[dict[str, Any]] = []
            for ln in replay_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    replay_records.append(json.loads(ln))
            replay_records.sort(key=lambda rec: int(rec.get("episode_id", 0)))

            for rec in replay_records:
                ep = int(rec.get("episode_id", 0))
                obs = dict(rec.get("observation") or {})
                act = dict(rec.get("action") or {})
                next_seg = seg_by_ep.get(ep + 1)
                if next_seg is None:
                    continue

                base_macro = float(obs.get("macro_dice", 0.0))
                base_per_cls = {
                    str(c): float((v or {}).get("dice", 0.0))
                    for c, v in (obs.get("per_class_metrics") or {}).items()
                }
                next_macro = float(next_seg.get("macro_dice", 0.0))
                next_per_cls = {
                    str(c): float(v)
                    for c, v in (next_seg.get("per_class_dice") or {}).items()
                }
                delta_macro = round(next_macro - base_macro, 6)
                per_cls_deltas = {
                    c: round(next_per_cls[c] - base_per_cls[c], 6)
                    for c in next_per_cls
                    if c in base_per_cls
                }
                rollback_triggered = next_seg.get("controller_decision") == "rollback_triggered"
                hist_match = hist_by_ep.get(ep + 1) or {}
                rb_reason = ""
                if rollback_triggered:
                    rb_reason = str(hist_match.get("notes") or next_seg.get("reason") or "")

                curr_seg = seg_by_ep.get(ep) or {}
                post_rb = curr_seg.get("controller_decision") == "rollback_triggered"
                streak = _plateau_streak_at_episode(segment_logs, ep)
                state_sig = extract_state_signature(
                    obs, plateau_streak=streak, post_rollback=post_rb
                )
                action_delta, mod_families = compute_action_delta(last_safe_policy, act)
                diag = act.get("diagnosis") or {}

                graph.add_edge(
                    deduplicate=True,
                    source_run_id=source_run_id,
                    episode_id=ep,
                    state_signature=state_sig,
                    action_delta=action_delta,
                    modified_families=mod_families,
                    action_type=str(act.get("action_type", "update_policy")),
                    target_classes=[str(c) for c in diag.get("target_classes", [])],
                    protected_classes=[str(c) for c in diag.get("protected_classes", [])],
                    delta_macro_dice=delta_macro,
                    per_class_deltas=per_cls_deltas,
                    rollback_triggered=rollback_triggered,
                    rollback_reason=rb_reason,
                    steps_charged=int(next_seg.get("steps_executed", 0)),
                    notes=str(next_seg.get("reason", "")),
                )

                if (not rollback_triggered) and act.get("action_type") in (
                    "update_policy",
                    "enter_refinement",
                ):
                    last_safe_policy = dict(act)
        elif hist_entries and segment_logs:
            # Optional fallback when decision_replay.jsonl is absent (e.g., synthetic or history-only logs)
            total_budget = int(
                history_store.get("total_steps_spent")
                or max((int(s.get("total_steps_spent", 0)) for s in segment_logs), default=0)
            )
            checkpoints = run_state.get("checkpoints") or {}
            policy_by_step: dict[int, dict[str, Any]] = {}
            for snap in checkpoints.values():
                if isinstance(snap, dict) and snap.get("active_policy"):
                    policy_by_step[int(snap.get("total_steps_spent", 0))] = dict(
                        snap["active_policy"]
                    )

            inferred_bb = ""
            for s in segment_logs:
                bb = (s.get("exposure") or {}).get("backbone")
                if bb:
                    inferred_bb = str(bb)
                    break

            last_safe_policy = {}
            for entry in hist_entries:
                act_type = str(entry.get("action_type", ""))
                act_id = str(entry.get("action_id", ""))
                if act_type not in ("update_policy", "enter_refinement") and act_id == "baseline":
                    continue
                ep_end = int(entry.get("episode_id", 0))
                ep_prop = ep_end - 1
                obs_seg = seg_by_ep.get(ep_prop)
                next_seg = seg_by_ep.get(ep_end)
                if obs_seg is None or next_seg is None:
                    continue

                obs_dict = _obs_from_segment(
                    source_run_id, obs_seg, next_seg, total_budget, inferred_bb
                )
                act_dict = dict(
                    policy_by_step.get(int(entry.get("step_end", 0)))
                    or run_state.get("active_policy")
                    or {"action_type": act_type, "action_id": act_id}
                )
                base_macro = float(obs_seg.get("macro_dice", 0.0))
                next_macro = float(next_seg.get("macro_dice", 0.0))
                base_cls = {str(k): float(v) for k, v in (obs_seg.get("per_class_dice") or {}).items()}
                next_cls = {str(k): float(v) for k, v in (next_seg.get("per_class_dice") or {}).items()}
                rollback_triggered = (
                    entry.get("decision") == "rolled_back"
                    or next_seg.get("controller_decision") == "rollback_triggered"
                )
                state_sig = extract_state_signature(
                    obs_dict,
                    plateau_streak=_plateau_streak_at_episode(segment_logs, ep_prop),
                    post_rollback=(obs_seg.get("controller_decision") == "rollback_triggered"),
                )
                action_delta, mod_families = compute_action_delta(last_safe_policy, act_dict)
                graph.add_edge(
                    deduplicate=True,
                    source_run_id=source_run_id,
                    episode_id=ep_prop,
                    state_signature=state_sig,
                    action_delta=action_delta,
                    modified_families=mod_families,
                    action_type=act_type or "update_policy",
                    target_classes=[str(c) for c in entry.get("target_classes", [])],
                    protected_classes=[],
                    delta_macro_dice=round(next_macro - base_macro, 6),
                    per_class_deltas={
                        c: round(next_cls[c] - base_cls[c], 6)
                        for c in next_cls
                        if c in base_cls
                    },
                    rollback_triggered=rollback_triggered,
                    rollback_reason=str(entry.get("notes", "")) if rollback_triggered else "",
                    steps_charged=int(entry.get("steps_charged", next_seg.get("steps_executed", 0))),
                    notes=str(entry.get("notes", "")),
                )
                if not rollback_triggered:
                    last_safe_policy = dict(act_dict)

    if output_path is not None:
        graph.save(output_path)
    return graph


def _summarize_representative_delta(edges: list[Any]) -> dict[str, Any]:
    if not edges:
        return {}
    # Pick representative edge with largest |delta_macro_dice| (or first rollback)
    ranked = sorted(
        edges,
        key=lambda e: (1 if e.rollback_triggered else 0, abs(float(e.delta_macro_dice))),
        reverse=True,
    )
    return dict(ranked[0].action_delta)


def generate_method_card_proposals(
    graph: CausalMemoryGraph,
    min_evidence: int = 1,
) -> dict[str, Any]:
    """
    Mine high-win-rate strategies and high-rollback hazards per `(backbone, stage)`
    from a `CausalMemoryGraph` into actionable Method Card refinement proposals.
    """
    grouped: dict[tuple[str, str], list[Any]] = {}
    for edge in graph.edges:
        bb = str(edge.state_signature.get("backbone", "default") or "default")
        st = str(edge.state_signature.get("stage", "adaptive_training") or "adaptive_training")
        grouped.setdefault((bb, st), []).append(edge)

    groups_out: dict[str, Any] = {}
    all_strategies: list[dict[str, Any]] = []
    all_hazards: list[dict[str, Any]] = []

    for (bb, st), g_edges in sorted(grouped.items()):
        total = len(g_edges)
        pos_edges = [e for e in g_edges if e.outcome_type == "positive_precedent"]
        rb_edges = [e for e in g_edges if e.rollback_triggered]
        neg_edges = [e for e in g_edges if e.outcome_type == "rollback_or_negative_taboo"]
        mean_delta = sum(float(e.delta_macro_dice) for e in g_edges) / float(total)
        win_rate = len(pos_edges) / float(total)

        by_family_sig: dict[tuple[str, ...], list[Any]] = {}
        for e in g_edges:
            key = tuple(sorted(e.modified_families)) or (e.action_type,)
            by_family_sig.setdefault(key, []).append(e)

        rec_strategies: list[dict[str, Any]] = []
        rb_hazards: list[dict[str, Any]] = []

        for fam_key, f_edges in sorted(by_family_sig.items()):
            cnt = len(f_edges)
            if cnt < int(min_evidence):
                continue
            f_pos = [e for e in f_edges if e.outcome_type == "positive_precedent"]
            f_rb = [e for e in f_edges if e.rollback_triggered]
            f_neg = [e for e in f_edges if e.outcome_type == "rollback_or_negative_taboo"]
            f_win = len(f_pos) / float(cnt)
            f_mean_d = sum(float(e.delta_macro_dice) for e in f_edges) / float(cnt)
            fam_label = "+".join(fam_key)

            if len(f_pos) > 0 and f_win >= 0.5 and f_mean_d > 0.0:
                rep_delta = _summarize_representative_delta(f_pos)
                strat = {
                    "backbone": bb,
                    "stage": st,
                    "strategy_key": fam_label,
                    "modified_families": list(fam_key),
                    "evidence_count": cnt,
                    "positive_count": len(f_pos),
                    "win_rate": round(f_win, 4),
                    "mean_delta_macro_dice": round(f_mean_d, 6),
                    "representative_action_delta": rep_delta,
                    "recommendation": (
                        f"For {bb} in {st}, modifying [{fam_label}] achieved "
                        f"{len(f_pos)}/{cnt} wins (win_rate={f_win:.0%}, mean ΔDice={f_mean_d:+.4f})."
                    ),
                }
                rec_strategies.append(strat)
                all_strategies.append(strat)

            if len(f_neg) >= int(min_evidence) or len(f_rb) > 0:
                bad_edges = f_neg if f_neg else f_rb
                reasons = sorted({e.rollback_reason for e in bad_edges if e.rollback_reason})
                rep_bad_delta = _summarize_representative_delta(bad_edges)
                hazard = {
                    "backbone": bb,
                    "stage": st,
                    "hazard_key": fam_label,
                    "modified_families": list(fam_key),
                    "evidence_count": cnt,
                    "rollback_count": len(f_rb),
                    "negative_count": len(f_neg),
                    "mean_delta_macro_dice": round(f_mean_d, 6),
                    "rollback_reasons": reasons,
                    "representative_action_delta": rep_bad_delta,
                    "avoidance_rule": (
                        f"Hazard on {bb} ({st}) when modifying [{fam_label}] "
                        f"(rollbacks={len(f_rb)}/{cnt}): apply trust-region step limits, "
                        "check organ adjacency guardrails, and verify teacher readiness before high SSL/focus."
                    ),
                }
                rb_hazards.append(hazard)
                all_hazards.append(hazard)

        rec_strategies.sort(
            key=lambda s: (s["win_rate"], s["mean_delta_macro_dice"], s["evidence_count"]),
            reverse=True,
        )
        rb_hazards.sort(
            key=lambda h: (h["rollback_count"], h["negative_count"], h["evidence_count"]),
            reverse=True,
        )

        groups_out[f"{bb}::{st}"] = {
            "backbone": bb,
            "stage": st,
            "total_edges": total,
            "positive_count": len(pos_edges),
            "rollback_count": len(rb_edges),
            "negative_count": len(neg_edges),
            "win_rate": round(win_rate, 4),
            "mean_delta_macro_dice": round(mean_delta, 6),
            "recommended_strategies": rec_strategies,
            "rollback_hazards": rb_hazards,
        }

    all_strategies.sort(
        key=lambda s: (s["win_rate"], s["mean_delta_macro_dice"], s["evidence_count"]),
        reverse=True,
    )
    all_hazards.sort(
        key=lambda h: (h["rollback_count"], h["negative_count"], h["evidence_count"]),
        reverse=True,
    )

    return {
        "total_edges_analyzed": len(graph.edges),
        "min_evidence": int(min_evidence),
        "groups": groups_out,
        "recommended_strategies": all_strategies,
        "rollback_hazards": all_hazards,
    }


def format_method_card_proposals_markdown(proposals: dict[str, Any]) -> str:
    """Format `generate_method_card_proposals` output as a concise Markdown review report."""
    lines = [
        "# MedAgent v4 Method Card Refinement Proposals",
        "",
        f"- **Total Causal Edges Analyzed**: `{proposals.get('total_edges_analyzed', 0)}`",
        f"- **Minimum Evidence Threshold**: `{proposals.get('min_evidence', 1)}`",
        "",
    ]

    groups = proposals.get("groups") or {}
    if not groups:
        lines.append("_No causal edges available for Method Card proposal generation._")
        return "\n".join(lines) + "\n"

    for group_key, g in groups.items():
        lines.extend(
            [
                f"## Group `{group_key}`",
                "",
                f"- **Edges**: `{g['total_edges']}` | **Wins**: `{g['positive_count']}` "
                f"(`{g['win_rate']:.1%}`) | **Rollbacks**: `{g['rollback_count']}` | "
                f"**Mean Δ Macro Dice**: `{g['mean_delta_macro_dice']:+.4f}`",
                "",
            ]
        )
        if g.get("recommended_strategies"):
            lines.append("### Recommended Positive Strategies")
            for st in g["recommended_strategies"]:
                lines.append(f"- **{st['strategy_key']}**: {st['recommendation']}")
            lines.append("")
        if g.get("rollback_hazards"):
            lines.append("### Rollback & Negative Taboo Hazards")
            for hz in g["rollback_hazards"]:
                reason_str = "; ".join(hz["rollback_reasons"]) if hz.get("rollback_reasons") else "N/A"
                lines.append(f"- **{hz['hazard_key']}**: {hz['avoidance_rule']} (Reasons: `{reason_str}`)")
            lines.append("")

    return "\n".join(lines) + "\n"


def validate_method_card_file(card_path: str | Path) -> tuple[bool, list[str]]:
    """
    Validate that a Method Card Markdown file exists and contains all five required sections:
    目标问题, 文献与理论依据, 适用前提与调节准则, 不适用与风险, 执行接口.
    """
    path = Path(card_path)
    if not path.is_file():
        return False, ["file_not_found"]

    text = path.read_text(encoding="utf-8")
    missing: list[str] = []
    for sec in REQUIRED_METHOD_CARD_SECTIONS:
        pattern = re.compile(
            rf"(?:^|\n)\s*(?:#+\s*|[-*]\s*\*\*)?{re.escape(sec)}(?:\*\*)?\s*[：:]?\s*(.+)",
        )
        match = pattern.search(text)
        if match is None:
            # Also check heading followed by non-empty body on next line
            hdr_pat = re.compile(
                rf"(?:^|\n)\s*#+\s*{re.escape(sec)}\s*\n+\s*(\S+)"
            )
            if hdr_pat.search(text) is None:
                missing.append(sec)
    return len(missing) == 0, missing
