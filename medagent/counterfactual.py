"""True counterfactual micro-branching causal evaluator for MedAgent v6 (Innovation A)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import inspect
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Sequence
import uuid

from medagent.schemas import ActionProposal, DiagnosisBlock, ObservationPacket


def _to_action_proposal(
    item: ActionProposal | dict[str, Any],
    obs: ObservationPacket,
    state_version: int,
) -> ActionProposal:
    if isinstance(item, ActionProposal):
        return item
    if isinstance(item, dict):
        data = dict(item)
        data.setdefault("run_id", obs.run_id)
        data.setdefault("episode_id", obs.episode_id)
        data.setdefault("expected_state_version", int(state_version))
        data.setdefault("parent_checkpoint_id", obs.current_checkpoint_id)
        data.setdefault("evaluation_protocol_id", "default_protocol")
        data.setdefault("action_id", f"cf-{uuid.uuid4().hex[:8]}")
        data.setdefault(
            "diagnosis",
            {
                "facts": ["Counterfactual candidate proposal"],
                "hypothesis": "Evaluate candidate policy intervention over micro_steps.",
            },
        )
        return ActionProposal.model_validate(data)
    raise TypeError(f"Expected ActionProposal or dict, got {type(item).__name__}")


def _build_control_proposal(
    obs: ObservationPacket,
    state_version: int,
    reference_proposals: Sequence[ActionProposal],
) -> ActionProposal:
    protocol_id = (
        reference_proposals[0].evaluation_protocol_id
        if reference_proposals
        else "default_protocol"
    )
    return ActionProposal(
        run_id=obs.run_id,
        episode_id=obs.episode_id,
        expected_state_version=int(state_version),
        parent_checkpoint_id=obs.current_checkpoint_id,
        evaluation_protocol_id=protocol_id,
        action_id=f"cf-ctrl-{uuid.uuid4().hex[:8]}",
        action_type="keep_current",
        diagnosis=DiagnosisBlock(
            facts=[
                f"Control baseline at episode={obs.episode_id}, macro_dice={obs.macro_dice:.4f}"
            ],
            hypothesis="Maintain current policy without intervention as counterfactual control branch.",
        ),
    )


def _restore_trainer_checkpoint(
    trainer: Any,
    ckpt_path: Path,
    optimizer_steps_executed: int | None = None,
) -> None:
    """Restore trainer checkpoint cleanly while passing optimizer_steps_executed when supported."""
    if optimizer_steps_executed is not None:
        try:
            trainer.restore_from_file(
                ckpt_path,
                optimizer_steps_executed=int(optimizer_steps_executed),
            )
            return
        except TypeError:
            pass
    trainer.restore_from_file(ckpt_path)
    if optimizer_steps_executed is not None and hasattr(trainer, "optimizer_steps_executed"):
        trainer.optimizer_steps_executed = int(optimizer_steps_executed)


def _invoke_apply_policy(
    apply_policy_fn: Callable[..., Any] | None,
    trainer: Any,
    proposal: ActionProposal,
    obs: ObservationPacket,
    state_version: int,
) -> None:
    if apply_policy_fn is None:
        return
    try:
        sig = inspect.signature(apply_policy_fn)
        params = list(sig.parameters.values())
        positional = [
            p
            for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        kwargs: dict[str, Any] = {}
        if "state_version" in sig.parameters or has_varkw:
            kwargs["state_version"] = int(state_version)

        if has_varargs or len(positional) == 2:
            apply_policy_fn(trainer, proposal, **kwargs)
        elif len(positional) >= 3:
            apply_policy_fn(trainer, proposal, obs, **kwargs)
        elif len(positional) == 1:
            apply_policy_fn(proposal, **kwargs)
        else:
            apply_policy_fn(**kwargs)
    except (TypeError, ValueError):
        apply_policy_fn(trainer, proposal)


def _json_safe(value: Any) -> Any:
    """Recursively sanitize values into JSON-serializable primitives."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    if hasattr(value, "tolist") and callable(value.tolist):
        try:
            return _json_safe(value.tolist())
        except Exception:
            pass
    return str(value)


@dataclass
class CounterfactualBranchResult:
    """Single paired counterfactual micro-branch execution summary."""

    branch_index: int
    action_id: str
    action_type: str
    is_control: bool
    micro_steps: int
    score: float
    ate: float
    wall_sec: float
    proposal: dict[str, Any]
    segment_stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(asdict(self))


@dataclass
class CounterfactualDecisionRecord:
    """Complete same-state counterfactual evaluation record and GPU-hour audit ledger."""

    run_id: str
    episode_id: int
    state_version: int
    base_checkpoint_path: str
    base_steps_executed: int
    micro_steps: int
    n_branches: int
    extra_branch_steps: int
    wall_sec: float
    extra_wall_sec: float
    keep_winner_weights: bool
    control_action_id: str
    control_score: float
    winner_action_id: str
    winner_action_type: str
    winner_is_control: bool
    winner_score: float
    winner_ate: float
    winner_proposal: dict[str, Any]
    branches: list[CounterfactualBranchResult] = field(default_factory=list)
    ate_by_action_id: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "run_id": str(self.run_id),
            "episode_id": int(self.episode_id),
            "state_version": int(self.state_version),
            "base_checkpoint_path": str(self.base_checkpoint_path),
            "base_steps_executed": int(self.base_steps_executed),
            "micro_steps": int(self.micro_steps),
            "n_branches": int(self.n_branches),
            "extra_branch_steps": int(self.extra_branch_steps),
            "wall_sec": round(float(self.wall_sec), 6),
            "extra_wall_sec": round(float(self.extra_wall_sec), 6),
            "keep_winner_weights": bool(self.keep_winner_weights),
            "control_action_id": str(self.control_action_id),
            "control_score": float(self.control_score),
            "winner_action_id": str(self.winner_action_id),
            "winner_action_type": str(self.winner_action_type),
            "winner_is_control": bool(self.winner_is_control),
            "winner_score": float(self.winner_score),
            "winner_ate": float(self.winner_ate),
            "winner_proposal": _json_safe(self.winner_proposal),
            "branches": [b.to_dict() for b in self.branches],
            "ate_by_action_id": {
                str(k): float(v) for k, v in self.ate_by_action_id.items()
            },
        }
        # Guarantee strict JSON serializability on return
        json.dumps(payload)
        return payload


class CounterfactualBranchExecutor:
    """
    Executes paired same-state counterfactual micro-branches from a single base checkpoint,
    computes exact Average Treatment Effect (ATE = candidate - control), selects the winner
    with strict tie-breaking in favor of the control/first branch, and records GPU-hour cost.
    """

    def __init__(self, *, tie_tol: float = 1e-12) -> None:
        self.tie_tol = max(0.0, float(tie_tol))

    def evaluate_candidates(
        self,
        trainer: Any,
        base_checkpoint_path: str | Path,
        base_steps_executed: int,
        state_version: int,
        proposals: Sequence[ActionProposal | dict[str, Any]],
        obs: ObservationPacket,
        apply_policy_fn: Callable[..., Any] | None,
        score_fn: Callable[[Any, ObservationPacket], float],
        *,
        micro_steps: int = 80,
        scratch_dir: Path | str,
        keep_winner_weights: bool = True,
    ) -> CounterfactualDecisionRecord:
        if int(micro_steps) <= 0:
            raise ValueError(f"micro_steps must be positive, got {micro_steps}")

        t_start = time.perf_counter()
        base_ckpt = Path(base_checkpoint_path)
        scratch_root = Path(scratch_dir)
        scratch_root.mkdir(parents=True, exist_ok=True)
        run_scratch = scratch_root / f"cf_ep{int(obs.episode_id)}_{uuid.uuid4().hex[:8]}"
        run_scratch.mkdir(parents=True, exist_ok=True)

        parsed = [_to_action_proposal(p, obs, state_version) for p in proposals]
        ctrl_indices = [idx for idx, p in enumerate(parsed) if p.action_type == "keep_current"]
        if ctrl_indices:
            ctrl_idx = ctrl_indices[0]
            ordered_proposals: list[ActionProposal] = [parsed[ctrl_idx]] + [
                p for idx, p in enumerate(parsed) if idx != ctrl_idx
            ]
        else:
            ctrl_prop = _build_control_proposal(obs, state_version, parsed)
            ordered_proposals = [ctrl_prop, *parsed]

        branch_results: list[CounterfactualBranchResult] = []
        branch_ckpt_paths: list[Path] = []
        steps_int = int(micro_steps)
        base_steps_int = int(base_steps_executed)

        try:
            for b_idx, prop in enumerate(ordered_proposals):
                is_ctrl = b_idx == 0
                t_b0 = time.perf_counter()

                # Always reset to exact base checkpoint BEFORE every branch
                _restore_trainer_checkpoint(
                    trainer,
                    base_ckpt,
                    optimizer_steps_executed=base_steps_int,
                )
                _invoke_apply_policy(
                    apply_policy_fn,
                    trainer,
                    prop,
                    obs,
                    state_version,
                )

                seg_raw = trainer.run_segment(steps_int)
                seg_stats = dict(seg_raw) if isinstance(seg_raw, dict) else {}

                score = float(score_fn(trainer, obs))
                if not math.isfinite(score):
                    raise ValueError(
                        f"score_fn returned non-finite score {score!r} for action {prop.action_id}"
                    )

                ckpt_dst = run_scratch / f"branch_{b_idx:02d}.pth"
                saved_ckpt = Path(trainer.snapshot_to_file(ckpt_dst))
                branch_ckpt_paths.append(saved_ckpt)
                b_wall = max(0.0, time.perf_counter() - t_b0)

                branch_results.append(
                    CounterfactualBranchResult(
                        branch_index=b_idx,
                        action_id=prop.action_id,
                        action_type=prop.action_type,
                        is_control=is_ctrl,
                        micro_steps=steps_int,
                        score=score,
                        ate=0.0,
                        wall_sec=round(b_wall, 6),
                        proposal=prop.model_dump(),
                        segment_stats=_json_safe(seg_stats),
                    )
                )

            control_branch = branch_results[0]
            control_score = float(control_branch.score)
            ate_by_action: dict[str, float] = {}
            for b in branch_results:
                if b.is_control:
                    b.ate = 0.0
                else:
                    b.ate = float(b.score - control_score)
                    ate_by_action[b.action_id] = b.ate

            # Select highest score; break ties strictly in favor of control / first branch
            winner = control_branch
            winner_idx = 0
            for idx, b in enumerate(branch_results[1:], start=1):
                if b.score > winner.score + self.tie_tol:
                    winner = b
                    winner_idx = idx

            if keep_winner_weights:
                _restore_trainer_checkpoint(
                    trainer,
                    branch_ckpt_paths[winner_idx],
                    optimizer_steps_executed=base_steps_int + steps_int,
                )
            else:
                _restore_trainer_checkpoint(
                    trainer,
                    base_ckpt,
                    optimizer_steps_executed=base_steps_int,
                )
        finally:
            shutil.rmtree(run_scratch, ignore_errors=True)

        total_wall = max(0.0, time.perf_counter() - t_start)
        kept_wall = winner.wall_sec if keep_winner_weights else 0.0
        extra_wall = max(0.0, total_wall - kept_wall)
        n_branches = len(branch_results)
        extra_branch_steps = steps_int * max(0, n_branches - 1)

        return CounterfactualDecisionRecord(
            run_id=obs.run_id,
            episode_id=int(obs.episode_id),
            state_version=int(state_version),
            base_checkpoint_path=str(base_ckpt),
            base_steps_executed=base_steps_int,
            micro_steps=steps_int,
            n_branches=n_branches,
            extra_branch_steps=extra_branch_steps,
            wall_sec=round(total_wall, 6),
            extra_wall_sec=round(extra_wall, 6),
            keep_winner_weights=bool(keep_winner_weights),
            control_action_id=control_branch.action_id,
            control_score=control_score,
            winner_action_id=winner.action_id,
            winner_action_type=winner.action_type,
            winner_is_control=winner.is_control,
            winner_score=float(winner.score),
            winner_ate=float(winner.ate),
            winner_proposal=winner.proposal,
            branches=branch_results,
            ate_by_action_id=ate_by_action,
        )
