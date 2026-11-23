"""Patient-level paired statistical comparison and bootstrap CI engine for ablation studies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def compute_descriptive_stats(values: Sequence[float]) -> dict[str, float]:
    """Compute parametric and non-parametric descriptive statistics across patients."""
    arr = np.asarray(list(values), dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        raise ValueError("Cannot compute descriptive statistics on an empty sequence")
    q25, median, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "n": float(n),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "median": float(median),
        "iqr": float(q75 - q25),
        "q25": float(q25),
        "q75": float(q75),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def paired_bootstrap_ci(
    diffs: Sequence[float],
    n_boot: int = 2000,
    seed: int = 1234,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """
    Compute deterministic paired bootstrap confidence interval of the mean difference.
    Default n_boot=2000, seed=1234 yields a two-sided 95% CI when alpha=0.05.
    """
    arr = np.asarray(list(diffs), dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        raise ValueError("Cannot compute paired bootstrap CI on empty differences")
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    rng = np.random.RandomState(seed)
    idx = rng.randint(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)

    low_pct = 100.0 * (alpha / 2.0)
    high_pct = 100.0 * (1.0 - alpha / 2.0)
    ci_low, ci_high = np.percentile(boot_means, [low_pct, high_pct])

    p_le_zero = float(np.mean(boot_means <= 0.0))
    p_ge_zero = float(np.mean(boot_means >= 0.0))
    p_two_sided = float(min(1.0, 2.0 * min(p_le_zero, p_ge_zero)))

    return {
        "n": n,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "alpha": float(alpha),
        "mean_diff": float(np.mean(arr)),
        "median_diff": float(np.median(arr)),
        "std_diff": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_boot_two_sided": p_two_sided,
    }


def compute_win_tie_loss(
    arm_scores: Sequence[float],
    baseline_scores: Sequence[float],
    higher_is_better: bool = True,
    tie_tol: float = 1e-6,
) -> dict[str, int]:
    """Count patient-level wins, ties, and losses of arm relative to baseline."""
    arm_arr = np.asarray(list(arm_scores), dtype=np.float64)
    base_arr = np.asarray(list(baseline_scores), dtype=np.float64)
    if arm_arr.shape != base_arr.shape:
        raise ValueError(f"Shape mismatch: arm={arm_arr.shape}, baseline={base_arr.shape}")
    if arm_arr.size == 0:
        raise ValueError("Cannot compute win/tie/loss on empty arrays")

    signed = (arm_arr - base_arr) if higher_is_better else (base_arr - arm_arr)
    wins = int(np.sum(signed > tie_tol))
    losses = int(np.sum(signed < -tie_tol))
    ties = int(arm_arr.size - wins - losses)
    return {
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "n": int(arm_arr.size),
    }


def compare_arm_vs_baseline(
    arm_patient_scores: dict[str, float],
    baseline_patient_scores: dict[str, float],
    *,
    higher_is_better: bool = True,
    n_boot: int = 2000,
    seed: int = 1234,
    alpha: float = 0.05,
    tie_tol: float = 1e-6,
) -> dict[str, Any]:
    """Run paired patient-level comparison between two arms on aligned patient IDs."""
    arm_keys = sorted(arm_patient_scores.keys())
    base_keys = sorted(baseline_patient_scores.keys())
    if not arm_keys or arm_keys != base_keys:
        raise ValueError(
            f"Patient ID mismatch between arm ({len(arm_keys)}) and baseline ({len(base_keys)})"
        )

    arm_vals = [float(arm_patient_scores[pid]) for pid in arm_keys]
    base_vals = [float(baseline_patient_scores[pid]) for pid in arm_keys]
    diffs = [a - b for a, b in zip(arm_vals, base_vals)]

    return {
        "n_patients": len(arm_keys),
        "patient_ids": arm_keys,
        "higher_is_better": higher_is_better,
        "arm_stats": compute_descriptive_stats(arm_vals),
        "baseline_stats": compute_descriptive_stats(base_vals),
        "paired_diff": paired_bootstrap_ci(diffs, n_boot=n_boot, seed=seed, alpha=alpha),
        "win_tie_loss": compute_win_tie_loss(
            arm_vals, base_vals, higher_is_better=higher_is_better, tie_tol=tie_tol
        ),
    }


def extract_patient_metric_series(
    report: dict[str, Any],
    metric: str = "macro_dice",
    class_name: str | None = None,
) -> dict[str, float]:
    """Extract {patient_id: score} from a sealed_test report containing per_patient metrics."""
    per_patient = report.get("per_patient")
    if not isinstance(per_patient, dict) or not per_patient:
        raise ValueError("Report does not contain non-empty 'per_patient' metrics")

    series: dict[str, float] = {}
    for pid in sorted(per_patient.keys()):
        p_entry = per_patient[pid]
        if class_name is None:
            val = p_entry.get(metric)
        else:
            cls_entry = p_entry.get("per_class", {}).get(class_name, {})
            val = cls_entry.get(metric)
        if val is not None:
            series[pid] = float(val)
    return series


def build_ablation_comparison_table(
    arm_reports: dict[str, dict[str, Any]],
    baseline_arm: str = "A_fixed_baseline",
    n_boot: int = 2000,
    seed: int = 1234,
    alpha: float = 0.05,
    tie_tol: float = 1e-6,
    classes: Sequence[str] = ("RV", "MLV", "LVC"),
    contrast_pairs: Sequence[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """
    Build complete paired statistical comparison table across all arms against baseline_arm,
    plus pre-registered key pairwise contrasts across the 6-arm ablation matrix.
    """
    if baseline_arm not in arm_reports:
        raise KeyError(f"Baseline arm '{baseline_arm}' missing from arm_reports")

    base_report = arm_reports[baseline_arm]
    base_macro_dice = extract_patient_metric_series(base_report, "macro_dice")
    base_macro_hd95 = extract_patient_metric_series(base_report, "macro_hd95_mm")
    base_macro_nsd = extract_patient_metric_series(base_report, "macro_nsd_mm")
    base_cls_dice = {
        cname: extract_patient_metric_series(base_report, "dice", class_name=cname)
        for cname in classes
    }

    arm_summaries: dict[str, Any] = {}
    for arm_name, report in arm_reports.items():
        arm_macro_dice = extract_patient_metric_series(report, "macro_dice")
        arm_macro_hd95 = extract_patient_metric_series(report, "macro_hd95_mm")
        arm_macro_nsd = extract_patient_metric_series(report, "macro_nsd_mm")

        per_class_cmp: dict[str, Any] = {}
        for cname in classes:
            arm_c_dice = extract_patient_metric_series(report, "dice", class_name=cname)
            base_c_dice = base_cls_dice[cname]
            common_pids = sorted(set(arm_c_dice.keys()) & set(base_c_dice.keys()))
            if not common_pids:
                continue
            per_class_cmp[cname] = compare_arm_vs_baseline(
                {pid: arm_c_dice[pid] for pid in common_pids},
                {pid: base_c_dice[pid] for pid in common_pids},
                higher_is_better=True,
                n_boot=n_boot,
                seed=seed,
                alpha=alpha,
                tie_tol=tie_tol,
            )

        arm_summaries[arm_name] = {
            "n_patients": len(arm_macro_dice),
            "n_cases": int(report.get("n_cases", 0)),
            "total_steps_spent": int(report.get("total_steps_spent", 0)),
            "best_checkpoint_id": report.get("best_checkpoint_id"),
            "reported_macro_dice": float(report.get("macro_dice", 0.0)),
            "macro_dice_vs_baseline": compare_arm_vs_baseline(
                arm_macro_dice,
                base_macro_dice,
                higher_is_better=True,
                n_boot=n_boot,
                seed=seed,
                alpha=alpha,
                tie_tol=tie_tol,
            ),
            "macro_hd95_vs_baseline": compare_arm_vs_baseline(
                arm_macro_hd95,
                base_macro_hd95,
                higher_is_better=False,
                n_boot=n_boot,
                seed=seed,
                alpha=alpha,
                tie_tol=tie_tol,
            ),
            "macro_nsd_vs_baseline": compare_arm_vs_baseline(
                arm_macro_nsd,
                base_macro_nsd,
                higher_is_better=True,
                n_boot=n_boot,
                seed=seed,
                alpha=alpha,
                tie_tol=tie_tol,
            ),
            "per_class_dice_vs_baseline": per_class_cmp,
        }

    resolved_contrasts = (
        list(contrast_pairs)
        if contrast_pairs is not None
        else [
            ("D_agent_two_stage", "A_fixed_baseline"),
            ("D_agent_two_stage", "D_no_history"),
            ("D_agent_two_stage", "B_agent_in_training"),
            ("D_agent_two_stage", "C_fixed_then_agent_refinement"),
            ("D_agent_two_stage", "R_rule_controller"),
            ("C_fixed_then_agent_refinement", "A_fixed_baseline"),
            ("B_agent_in_training", "A_fixed_baseline"),
            ("R_rule_controller", "A_fixed_baseline"),
        ]
    )
    key_contrasts: dict[str, Any] = {}
    for left, right in resolved_contrasts:
        if left in arm_reports and right in arm_reports:
            key = f"{left}_vs_{right}"
            key_contrasts[key] = {
                "left_arm": left,
                "right_arm": right,
                "macro_dice": compare_arm_vs_baseline(
                    extract_patient_metric_series(arm_reports[left], "macro_dice"),
                    extract_patient_metric_series(arm_reports[right], "macro_dice"),
                    higher_is_better=True,
                    n_boot=n_boot,
                    seed=seed,
                    alpha=alpha,
                    tie_tol=tie_tol,
                ),
                "macro_hd95_mm": compare_arm_vs_baseline(
                    extract_patient_metric_series(arm_reports[left], "macro_hd95_mm"),
                    extract_patient_metric_series(arm_reports[right], "macro_hd95_mm"),
                    higher_is_better=False,
                    n_boot=n_boot,
                    seed=seed,
                    alpha=alpha,
                    tie_tol=tie_tol,
                ),
                "macro_nsd_mm": compare_arm_vs_baseline(
                    extract_patient_metric_series(arm_reports[left], "macro_nsd_mm"),
                    extract_patient_metric_series(arm_reports[right], "macro_nsd_mm"),
                    higher_is_better=True,
                    n_boot=n_boot,
                    seed=seed,
                    alpha=alpha,
                    tie_tol=tie_tol,
                ),
            }

    return {
        "baseline_arm": baseline_arm,
        "n_patients": len(base_macro_dice),
        "patient_ids": sorted(base_macro_dice.keys()),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "alpha": float(alpha),
        "tie_tol": float(tie_tol),
        "arms": arm_summaries,
        "key_contrasts": key_contrasts,
    }


def _load_run_state_dict(item: dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(item, dict):
        return item
    p = Path(item)
    if p.is_dir():
        p = p / "run_state.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _extract_arm_trajectory(run_state: dict[str, Any]) -> dict[str, Any]:
    segment_logs = list(run_state.get("segment_logs") or [])
    timing_stats = dict(run_state.get("timing_stats") or {})

    steps: list[int] = []
    dices: list[float] = []
    is_rb: list[bool] = []
    seg_tr: list[float] = []
    seg_tot: list[float] = []

    for seg in segment_logs:
        steps.append(int(seg.get("total_steps_spent", 0)))
        dices.append(float(seg.get("macro_dice", 0.0)))
        is_rb.append(seg.get("controller_decision") == "rollback_triggered")
        seg_tr.append(max(0.0, float(seg.get("train_wall_sec", 0.0))))
        seg_tot.append(max(0.0, float(seg.get("total_wall_sec", 0.0))))

    if steps and sum(seg_tr) == 0.0 and float(timing_stats.get("train_wall_sec", 0.0)) > 0.0:
        tot_tr = float(timing_stats["train_wall_sec"])
        last_s = max(1, steps[-1])
        prev_s = 0
        seg_tr = []
        for s in steps:
            seg_tr.append(tot_tr * max(0, s - prev_s) / float(last_s))
            prev_s = s
    if steps and sum(seg_tot) == 0.0 and float(timing_stats.get("total_wall_sec", 0.0)) > 0.0:
        tot_wall = float(timing_stats["total_wall_sec"])
        last_s = max(1, steps[-1])
        prev_s = 0
        seg_tot = []
        for s in steps:
            seg_tot.append(tot_wall * max(0, s - prev_s) / float(last_s))
            prev_s = s

    cum_tr: list[float] = []
    cum_tot: list[float] = []
    acc_tr = 0.0
    acc_tot = 0.0
    for tr_v, tot_v in zip(seg_tr, seg_tot):
        acc_tr += tr_v
        acc_tot += tot_v
        cum_tr.append(round(acc_tr, 6))
        cum_tot.append(round(acc_tot, 6))

    valid_dices = [d for d, rb in zip(dices, is_rb) if not rb]
    peak_dice = max(valid_dices) if valid_dices else (max(dices) if dices else 0.0)
    final_dice = valid_dices[-1] if valid_dices else (dices[-1] if dices else 0.0)
    final_steps = steps[-1] if steps else 0

    net_train_sec = float(timing_stats.get("train_wall_sec", acc_tr))
    gross_total_sec = float(timing_stats.get("total_wall_sec", acc_tot))

    return {
        "steps": steps,
        "dev_macro_dice": dices,
        "is_rolled_back": is_rb,
        "cum_train_sec": cum_tr,
        "cum_total_sec": cum_tot,
        "peak_dev_dice": float(peak_dice),
        "final_dev_dice": float(final_dice),
        "final_steps": int(final_steps),
        "net_train_sec": net_train_sec,
        "gross_total_sec": gross_total_sec,
    }


def _find_target_crossing(
    traj: dict[str, Any],
    target_val: float,
) -> tuple[int | None, float | None, float | None, float | None]:
    valid_pts = [
        (s, d, tr, tot)
        for s, d, rb, tr, tot in zip(
            traj["steps"],
            traj["dev_macro_dice"],
            traj["is_rolled_back"],
            traj["cum_train_sec"],
            traj["cum_total_sec"],
        )
        if not rb
    ]
    for idx, (s, d, tr, tot) in enumerate(valid_pts):
        if d >= target_val - 1e-12:
            if idx == 0:
                return int(s), float(s), float(tr), float(tot)
            s_prev, d_prev, tr_prev, tot_prev = valid_pts[idx - 1]
            denom = d - d_prev
            alpha = (target_val - d_prev) / denom if denom > 1e-12 else 1.0
            alpha = max(0.0, min(1.0, alpha))
            interp_step = s_prev + alpha * (s - s_prev)
            interp_tr = tr_prev + alpha * (tr - tr_prev)
            interp_tot = tot_prev + alpha * (tot - tot_prev)
            return (
                int(s),
                round(float(interp_step), 4),
                round(float(interp_tr), 6),
                round(float(interp_tot), 6),
            )
    return None, None, None, None


def compute_convergence_efficiency_metrics(
    arm_run_states: dict[str, dict[str, Any] | str | Path],
    baseline_arm: str,
    target_dice: float | None = None,
    milestone_fractions: Sequence[float] = (0.95, 1.0),
) -> dict[str, Any]:
    """
    Compute time-to-target, step savings, net/gross GPU hours, net wall-clock speedup,
    and aligned `(steps, dev_macro_dice, cum_train_sec, cum_total_sec)` curves across arms.
    """
    if baseline_arm not in arm_run_states:
        raise KeyError(f"Baseline arm '{baseline_arm}' missing from arm_run_states")

    trajs = {
        arm_name: _extract_arm_trajectory(_load_run_state_dict(raw))
        for arm_name, raw in arm_run_states.items()
    }
    base_traj = trajs[baseline_arm]
    baseline_peak_dice = float(base_traj["peak_dev_dice"])
    baseline_final_steps = int(base_traj["final_steps"])
    resolved_target = float(target_dice) if target_dice is not None else baseline_peak_dice

    _, _, base_t_net, _ = _find_target_crossing(base_traj, resolved_target)
    base_milestone_t_net: dict[float, float | None] = {}
    for frac in milestone_fractions:
        _, _, m_t_net, _ = _find_target_crossing(base_traj, float(frac) * resolved_target)
        base_milestone_t_net[float(frac)] = m_t_net

    def _summarize_target(
        traj: dict[str, Any],
        t_val: float,
        ref_t_net: float | None,
    ) -> dict[str, Any]:
        s_hit, s_interp, t_net, t_tot = _find_target_crossing(traj, t_val)
        step_savings = (
            round((baseline_final_steps - s_hit) / float(baseline_final_steps) * 100.0, 4)
            if s_hit is not None and baseline_final_steps > 0
            else None
        )
        denom_t = ref_t_net if (ref_t_net is not None and ref_t_net > 0.0) else base_traj["net_train_sec"]
        speedup = (
            round(float(denom_t) / float(t_net), 6)
            if t_net is not None and t_net > 0.0 and denom_t > 0.0
            else None
        )
        return {
            "target_dice": round(float(t_val), 6),
            "steps_to_target": s_hit,
            "interpolated_steps_to_target": s_interp,
            "step_savings_pct": step_savings,
            "time_to_target_net_train_sec": t_net,
            "time_to_target_total_sec": t_tot,
            "net_wall_clock_speedup": speedup,
        }

    arms_out: dict[str, Any] = {}
    for arm_name, traj in trajs.items():
        primary = _summarize_target(traj, resolved_target, base_t_net)
        milestones: dict[str, Any] = {}
        for frac in milestone_fractions:
            f_key = f"{float(frac):.2f}"
            milestones[f_key] = _summarize_target(
                traj, float(frac) * resolved_target, base_milestone_t_net[float(frac)]
            )
        arms_out[arm_name] = {
            "final_steps": traj["final_steps"],
            "peak_dev_dice": round(traj["peak_dev_dice"], 6),
            "final_dev_dice": round(traj["final_dev_dice"], 6),
            "net_train_sec": round(traj["net_train_sec"], 6),
            "gross_total_sec": round(traj["gross_total_sec"], 6),
            "net_train_gpu_hours": round(traj["net_train_sec"] / 3600.0, 6),
            "gross_total_gpu_hours": round(traj["gross_total_sec"] / 3600.0, 6),
            **primary,
            "milestones": milestones,
            "curve": {
                "steps": traj["steps"],
                "dev_macro_dice": traj["dev_macro_dice"],
                "cum_train_sec": traj["cum_train_sec"],
                "cum_total_sec": traj["cum_total_sec"],
            },
        }

    return {
        "baseline_arm": baseline_arm,
        "baseline_peak_dice": round(baseline_peak_dice, 6),
        "baseline_final_steps": baseline_final_steps,
        "target_dice": round(resolved_target, 6),
        "milestone_fractions": [float(f) for f in milestone_fractions],
        "arms": arms_out,
    }
