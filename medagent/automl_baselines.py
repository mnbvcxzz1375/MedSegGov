"""Equal-GPU-hour AutoML baselines (Random Search, pure-NumPy/SciPy TPE, and PBT) for MedAgent."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Iterable, Literal, Sequence
import uuid
import zlib

import numpy as np
from scipy.special import ndtr, ndtri

from medagent.amos_prep import (
    AMOS_CLASS_ID_TO_NAME,
    AMOS_LARGE6_CLASSES,
    AMOS_SMALL6_CLASSES,
    AMOS_SPACING_VOXELS,
)
from medagent.metrics import evaluate_dataset_cases
from medagent.nnunet_adapter import PolicyRuntimeConfig
from medagent.postprocess import (
    AnatomicalPostProcessPolicy,
    apply_3d_anatomical_postprocess_to_pred,
    fit_3d_anatomical_postprocess_on_control_dev,
)
from medagent.runtime_threads import (
    bounded_window_map,
    configure_multicore_runtime,
    resolve_eval_workers,
)
from medagent.schemas import ActionProposal, DiagnosisBlock, EvaluationProtocol, ObservationPacket

_COMPRESS_BYTES_THRESHOLD = 1_000_000
_SQRT_2PI = math.sqrt(2.0 * math.pi)


@dataclass(frozen=True)
class SearchSpaceParam:
    """Single bounded hyperparameter dimension in the AutoML search space."""

    name: str
    kind: Literal["uniform", "log_uniform", "categorical"]
    low: float | None = None
    high: float | None = None
    choices: tuple[str, ...] = ()
    default: Any = None
    action_low: float | None = None
    action_high: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "low": self.low,
            "high": self.high,
            "choices": list(self.choices),
            "default": self.default,
            "action_low": self.action_low,
            "action_high": self.action_high,
        }


AUTOML_SEARCH_SPACE: dict[str, SearchSpaceParam] = {
    "lr_scale": SearchSpaceParam(
        name="lr_scale",
        kind="log_uniform",
        low=0.25,
        high=2.0,
        default=1.0,
        action_low=0.25,
        action_high=1.5,
    ),
    "focus_ratio": SearchSpaceParam(
        name="focus_ratio",
        kind="uniform",
        low=0.0,
        high=0.5,
        default=0.0,
    ),
    "unlabeled_consistency_weight": SearchSpaceParam(
        name="unlabeled_consistency_weight",
        kind="uniform",
        low=0.1,
        high=0.75,
        default=0.5,
    ),
    "pseudo_label_threshold": SearchSpaceParam(
        name="pseudo_label_threshold",
        kind="uniform",
        low=0.72,
        high=0.96,
        default=0.85,
    ),
    "bcp_prob": SearchSpaceParam(
        name="bcp_prob",
        kind="uniform",
        low=0.2,
        high=0.8,
        default=0.5,
    ),
    "ema_decay": SearchSpaceParam(
        name="ema_decay",
        kind="uniform",
        low=0.95,
        high=0.999,
        default=0.995,
    ),
    "uncertainty_weight": SearchSpaceParam(
        name="uncertainty_weight",
        kind="uniform",
        low=0.5,
        high=2.5,
        default=1.0,
    ),
    "aug_profile": SearchSpaceParam(
        name="aug_profile",
        kind="categorical",
        choices=("default", "mild_intensity"),
        default="default",
    ),
}

DEFAULT_AUTOML_PARAMS: dict[str, Any] = {
    name: spec.default for name, spec in AUTOML_SEARCH_SPACE.items()
}

# Map AutoML categorical augmentation profile strictly onto valid ActionProposal intensity-safe literals
_AUG_PROFILE_TO_ACTION: dict[str, Literal["default", "strong_contrast"]] = {
    "default": "default",
    "mild_intensity": "strong_contrast",
}


def build_search_space(
    overrides: dict[str, Any] | None = None,
) -> dict[str, SearchSpaceParam]:
    """Return a validated copy of `AUTOML_SEARCH_SPACE` with optional range/choice overrides."""
    space = dict(AUTOML_SEARCH_SPACE)
    if not overrides:
        return space
    for name, raw in overrides.items():
        if name not in space:
            continue
        base = space[name]
        if base.kind == "categorical":
            choices = tuple(str(c) for c in raw) if isinstance(raw, (list, tuple)) else base.choices
            space[name] = SearchSpaceParam(
                name=name,
                kind="categorical",
                choices=choices,
                default=base.default if base.default in choices else choices[0],
            )
        elif isinstance(raw, (list, tuple)) and len(raw) == 2:
            lo, hi = float(raw[0]), float(raw[1])
            if lo >= hi:
                raise ValueError(f"Invalid bounds [{lo}, {hi}] for search param '{name}'")
            space[name] = SearchSpaceParam(
                name=name,
                kind=base.kind,
                low=lo,
                high=hi,
                default=min(hi, max(lo, float(base.default))),
                action_low=base.action_low,
                action_high=base.action_high,
            )
    return space


def validate_automl_params(
    params: dict[str, Any],
    search_space: dict[str, SearchSpaceParam] | None = None,
    *,
    for_action_proposal: bool = False,
) -> dict[str, Any]:
    """Clip and validate a hyperparameter dict against the bounded AutoML search space."""
    space = search_space or AUTOML_SEARCH_SPACE
    out: dict[str, Any] = {}
    for name, spec in space.items():
        raw = params.get(name, spec.default)
        if spec.kind == "categorical":
            val_s = str(raw)
            if val_s not in spec.choices:
                raise ValueError(
                    f"Invalid categorical value {val_s!r} for '{name}', expected one of {spec.choices}"
                )
            out[name] = val_s
        else:
            assert spec.low is not None and spec.high is not None
            lo = float(spec.low)
            hi = float(spec.high)
            if for_action_proposal:
                if spec.action_low is not None:
                    lo = max(lo, float(spec.action_low))
                if spec.action_high is not None:
                    hi = min(hi, float(spec.action_high))
            val_f = float(raw)
            if not math.isfinite(val_f):
                val_f = float(spec.default)
            out[name] = round(min(hi, max(lo, val_f)), 6)
    return out


def _param_bounds(
    spec: SearchSpaceParam,
    *,
    for_action_proposal: bool = False,
) -> tuple[float, float]:
    assert spec.low is not None and spec.high is not None
    lo, hi = float(spec.low), float(spec.high)
    if for_action_proposal:
        if spec.action_low is not None:
            lo = max(lo, float(spec.action_low))
        if spec.action_high is not None:
            hi = min(hi, float(spec.action_high))
    return lo, hi


def sample_random_params(
    rng: np.random.RandomState,
    search_space: dict[str, SearchSpaceParam] | None = None,
    *,
    for_action_proposal: bool = False,
) -> dict[str, Any]:
    """Deterministically sample a valid hyperparameter configuration from the search space."""
    space = search_space or AUTOML_SEARCH_SPACE
    sampled: dict[str, Any] = {}
    for name, spec in space.items():
        if spec.kind == "categorical":
            idx = int(rng.randint(0, len(spec.choices)))
            sampled[name] = spec.choices[idx]
        elif spec.kind == "log_uniform":
            lo, hi = _param_bounds(spec, for_action_proposal=for_action_proposal)
            val = math.exp(float(rng.uniform(math.log(lo), math.log(hi))))
            sampled[name] = round(min(hi, max(lo, val)), 6)
        else:
            lo, hi = _param_bounds(spec, for_action_proposal=for_action_proposal)
            val = float(rng.uniform(lo, hi))
            sampled[name] = round(min(hi, max(lo, val)), 6)
    return sampled


def _resolve_class_names(obs: ObservationPacket | Sequence[str] | None) -> list[str]:
    if isinstance(obs, ObservationPacket):
        names = [str(k) for k in (obs.per_class_metrics or {}).keys()]
        if names:
            return names
    elif obs is not None:
        names = [str(k) for k in obs]
        if names:
            return names
    return ["RV", "MLV", "LVC"]


def params_to_action_proposal(
    params: dict[str, Any],
    obs: ObservationPacket,
    protocol_id: str,
    *,
    action_id: str,
    facts: list[str],
    hypothesis: str,
    search_space: dict[str, SearchSpaceParam] | None = None,
) -> ActionProposal:
    """Convert bounded AutoML hyperparameters into a schema-locked 26-field ActionProposal."""
    cleaned = validate_automl_params(params, search_space=search_space, for_action_proposal=True)
    cls_names = _resolve_class_names(obs)
    tau = round(float(cleaned["pseudo_label_threshold"]), 6)
    aug_mapped = _AUG_PROFILE_TO_ACTION[str(cleaned["aug_profile"])]

    proposal = ActionProposal(
        run_id=obs.run_id,
        episode_id=int(obs.episode_id),
        expected_state_version=int(obs.state_version),
        parent_checkpoint_id=obs.current_checkpoint_id,
        evaluation_protocol_id=str(protocol_id),
        action_id=str(action_id),
        action_type="update_policy",
        focus_ratio=float(cleaned["focus_ratio"]),
        class_sampling_weights={c: 1.0 for c in cls_names},
        case_hardness_gamma=0.0,
        min_patient_sampling_floor=0.2,
        augmentation_profile=aug_mapped,
        class_loss_weights={c: 1.0 for c in cls_names},
        boundary_emphasis_weight=0.0,
        retain_kl_weight=0.0,
        trainable_scope="all",
        lr_scale=float(cleaned["lr_scale"]),
        unlabeled_consistency_weight=float(cleaned["unlabeled_consistency_weight"]),
        bcp_prob=float(cleaned["bcp_prob"]),
        pseudo_label_class_thresholds={c: tau for c in cls_names},
        uncertainty_weight=float(cleaned["uncertainty_weight"]),
        ema_decay=float(cleaned["ema_decay"]),
        diffusion_timestep_mode="uniform",
        prompt_bbox_jitter=2,
        prompt_trust_weight=0.5,
        diagnosis=DiagnosisBlock(
            facts=facts or [f"AutoML observation macro_dice={obs.macro_dice:.4f}"],
            hypothesis=hypothesis,
            target_classes=[],
            protected_classes=[],
            evidence_refs=[f"episode:{obs.episode_id}"],
        ),
    )
    return ActionProposal.model_validate(proposal.model_dump())


def params_to_runtime_config(
    params: dict[str, Any],
    class_names: Sequence[str],
    *,
    policy_version: int = 1,
    ssl_enabled: bool = True,
    stage: str = "adaptive_training",
    search_space: dict[str, SearchSpaceParam] | None = None,
) -> PolicyRuntimeConfig:
    """Convert bounded AutoML hyperparameters into an executable `PolicyRuntimeConfig`."""
    cleaned = validate_automl_params(params, search_space=search_space, for_action_proposal=False)
    cls_list = [str(c) for c in class_names] or list(AMOS_CLASS_ID_TO_NAME.values())
    tau = float(cleaned["pseudo_label_threshold"])
    aug_mapped = _AUG_PROFILE_TO_ACTION[str(cleaned["aug_profile"])]
    return PolicyRuntimeConfig(
        policy_version=max(1, int(policy_version)),
        focus_ratio=float(cleaned["focus_ratio"]),
        class_sampling_weights={c: 1.0 for c in cls_list},
        case_hardness_gamma=0.0,
        min_patient_sampling_floor=0.2,
        augmentation_profile=aug_mapped,
        class_loss_weights={c: 1.0 for c in cls_list},
        boundary_emphasis_weight=0.0,
        retain_kl_weight=0.0,
        trainable_scope="all",
        lr_scale=float(cleaned["lr_scale"]),
        ssl_enabled=bool(ssl_enabled),
        unlabeled_consistency_weight=float(cleaned["unlabeled_consistency_weight"]),
        bcp_prob=float(cleaned["bcp_prob"]),
        pseudo_label_class_thresholds={c: tau for c in cls_list},
        uncertainty_weight=float(cleaned["uncertainty_weight"]),
        ema_decay=float(cleaned["ema_decay"]),
        diffusion_timestep_mode="uniform",
        prompt_bbox_jitter=2,
        prompt_trust_weight=0.5,
        protected_classes=[],
        stage=str(stage),
    )


def _write_automl_replay_record(
    replay_log_path: Path | None,
    *,
    model_name: str,
    skill_tag: str,
    obs: ObservationPacket,
    action: ActionProposal,
    extra_metadata: dict[str, Any] | None = None,
) -> None:
    if replay_log_path is None:
        return
    replay_log_path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "skill_sha256": skill_tag,
        "episode_id": int(obs.episode_id),
        "state_version": int(obs.state_version),
        "observation": obs.model_dump(),
        "reasoning_content": "; ".join(action.diagnosis.facts) + " | " + action.diagnosis.hypothesis,
        "raw_content": action.model_dump_json(),
        "action": action.model_dump(),
        "usage": {},
    }
    if extra_metadata:
        record["automl_meta"] = extra_metadata
    with replay_log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_existing_replay_records(replay_log_path: Path | None) -> list[dict[str, Any]]:
    if replay_log_path is None or not replay_log_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in replay_log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        out.append(json.loads(line))
    return out


class RandomSearchPolicyPlanner:
    """Deterministically seeded Random Search AutoML baseline implementing `.propose(obs, protocol_id)`."""

    def __init__(
        self,
        replay_log_path: str | Path | None = None,
        *,
        seed: int = 1234,
        search_space: dict[str, SearchSpaceParam] | None = None,
    ) -> None:
        self.replay_log_path = Path(replay_log_path) if replay_log_path else None
        self.seed = int(seed)
        self.search_space = dict(search_space or AUTOML_SEARCH_SPACE)
        self.rng = np.random.RandomState(self.seed)
        self._trials: list[dict[str, Any]] = []
        self._pending_trial_idx: int | None = None
        self._resumed_by_episode: dict[int, ActionProposal] = {}

        existing = _load_existing_replay_records(self.replay_log_path)
        for idx, item in enumerate(existing):
            ep = int(item["episode_id"])
            action = ActionProposal.model_validate(item["action"])
            self._resumed_by_episode[ep] = action
            meta = dict(item.get("automl_meta") or {})
            params = meta.get("params")
            if not isinstance(params, dict):
                params = sample_random_params(
                    self.rng, self.search_space, for_action_proposal=True
                )
            else:
                sample_random_params(self.rng, self.search_space, for_action_proposal=True)
            obs_dice = float((item.get("observation") or {}).get("macro_dice", 0.0))
            if idx > 0 and self._trials:
                self._trials[-1]["score"] = obs_dice
                self._trials[-1]["status"] = "complete"
            self._trials.append(
                {
                    "trial_id": idx,
                    "episode_id": ep,
                    "params": dict(params),
                    "score": None,
                    "source": "random_search",
                    "status": "pending",
                    "action_id": action.action_id,
                }
            )
            self._pending_trial_idx = len(self._trials) - 1

    @property
    def trials(self) -> list[dict[str, Any]]:
        """Return a copy of all proposed/completed trial summaries."""
        return [copy.deepcopy(t) for t in self._trials]

    def observe(self, score: float) -> None:
        """Finalize the currently pending trial with an observed control_dev macro Dice score."""
        if self._pending_trial_idx is not None and 0 <= self._pending_trial_idx < len(self._trials):
            self._trials[self._pending_trial_idx]["score"] = float(score)
            self._trials[self._pending_trial_idx]["status"] = "complete"
            self._pending_trial_idx = None

    def propose(self, obs: ObservationPacket, protocol_id: str) -> ActionProposal:
        if int(obs.episode_id) in self._resumed_by_episode:
            return self._resumed_by_episode[int(obs.episode_id)]

        self.observe(float(obs.macro_dice))
        trial_id = len(self._trials)
        params = sample_random_params(
            self.rng, self.search_space, for_action_proposal=True
        )
        action_id = f"automl-rand-ep{obs.episode_id}-{uuid.uuid4().hex[:6]}"
        facts = [
            f"RandomSearch trial={trial_id} at episode={obs.episode_id}, used_steps={obs.used_optimizer_steps}",
            f"Observed control_dev macro_dice={obs.macro_dice:.4f}",
        ]
        hypothesis = (
            f"Sample bounded random SSL/LR config (lr_scale={params['lr_scale']:.3f}, "
            f"u_w={params['unlabeled_consistency_weight']:.3f}, tau={params['pseudo_label_threshold']:.3f}, "
            f"aug={params['aug_profile']})."
        )
        action = params_to_action_proposal(
            params,
            obs,
            protocol_id,
            action_id=action_id,
            facts=facts,
            hypothesis=hypothesis,
            search_space=self.search_space,
        )
        self._trials.append(
            {
                "trial_id": trial_id,
                "episode_id": int(obs.episode_id),
                "params": dict(params),
                "score": None,
                "source": "random_search",
                "status": "pending",
                "action_id": action.action_id,
            }
        )
        self._pending_trial_idx = trial_id
        _write_automl_replay_record(
            self.replay_log_path,
            model_name="random_search_planner",
            skill_tag="automl-random-search-v1",
            obs=obs,
            action=action,
            extra_metadata={"trial_id": trial_id, "params": params, "source": "random_search"},
        )
        return action


class TPEHyperparamPlanner:
    """
    Pure NumPy/SciPy Bergstra et al. (2011) 1D Parzen-window KDE Tree-structured Parzen Estimator.
    Uses `gamma=0.25`, `n_startup=3` random warmup observations before KDE `l(x)/g(x)`
    Expected Improvement acquisition over `n_candidates=64` samples (zero external AutoML deps).
    """

    def __init__(
        self,
        replay_log_path: str | Path | None = None,
        *,
        seed: int = 1234,
        gamma: float = 0.25,
        n_startup: int = 3,
        n_candidates: int = 64,
        prior_weight: float = 1.0,
        min_bandwidth: float = 0.08,
        search_space: dict[str, SearchSpaceParam] | None = None,
    ) -> None:
        if not (0.0 < float(gamma) < 1.0):
            raise ValueError(f"gamma must be in (0, 1), got {gamma}")
        if int(n_startup) < 1:
            raise ValueError(f"n_startup must be >= 1, got {n_startup}")
        if int(n_candidates) < 1:
            raise ValueError(f"n_candidates must be >= 1, got {n_candidates}")

        self.replay_log_path = Path(replay_log_path) if replay_log_path else None
        self.seed = int(seed)
        self.gamma = float(gamma)
        self.n_startup = int(n_startup)
        self.n_candidates = int(n_candidates)
        self.prior_weight = max(1e-3, float(prior_weight))
        self.min_bandwidth = max(0.02, min(0.4, float(min_bandwidth)))
        self.search_space = dict(search_space or AUTOML_SEARCH_SPACE)
        self.rng = np.random.RandomState(self.seed)
        self._trials: list[dict[str, Any]] = []
        self._pending_trial_idx: int | None = None
        self._resumed_by_episode: dict[int, ActionProposal] = {}

        existing = _load_existing_replay_records(self.replay_log_path)
        for idx, item in enumerate(existing):
            ep = int(item["episode_id"])
            action = ActionProposal.model_validate(item["action"])
            self._resumed_by_episode[ep] = action
            meta = dict(item.get("automl_meta") or {})
            params = meta.get("params")
            if not isinstance(params, dict):
                params = self._params_from_action(action)
            src = str(meta.get("source", "startup_random" if idx < self.n_startup else "tpe_kde"))
            obs_dice = float((item.get("observation") or {}).get("macro_dice", 0.0))
            if idx > 0 and self._trials:
                self._trials[-1]["score"] = obs_dice
                self._trials[-1]["status"] = "complete"
            self._trials.append(
                {
                    "trial_id": idx,
                    "episode_id": ep,
                    "params": dict(params),
                    "score": None,
                    "source": src,
                    "status": "pending",
                    "action_id": action.action_id,
                }
            )
            self._pending_trial_idx = len(self._trials) - 1
            # Advance RNG deterministically to stay out of stale seed position on resume
            self.rng.rand(4)

    @staticmethod
    def _params_from_action(action: ActionProposal) -> dict[str, Any]:
        thr_vals = list((action.pseudo_label_class_thresholds or {}).values())
        tau = float(np.mean(thr_vals)) if thr_vals else 0.85
        aug = "mild_intensity" if action.augmentation_profile == "strong_contrast" else "default"
        return {
            "lr_scale": float(action.lr_scale),
            "focus_ratio": float(action.focus_ratio),
            "unlabeled_consistency_weight": float(action.unlabeled_consistency_weight),
            "pseudo_label_threshold": tau,
            "bcp_prob": float(action.bcp_prob),
            "ema_decay": float(action.ema_decay),
            "uncertainty_weight": float(action.uncertainty_weight),
            "aug_profile": aug,
        }

    @property
    def trials(self) -> list[dict[str, Any]]:
        """Return a copy of all proposed/completed TPE trials."""
        return [copy.deepcopy(t) for t in self._trials]

    def observe(self, score: float) -> None:
        """Finalize the currently pending trial with an observed control_dev macro Dice score."""
        if self._pending_trial_idx is not None and 0 <= self._pending_trial_idx < len(self._trials):
            self._trials[self._pending_trial_idx]["score"] = float(score)
            self._trials[self._pending_trial_idx]["status"] = "complete"
            self._pending_trial_idx = None

    def _to_unit(self, spec: SearchSpaceParam, val: float) -> float:
        lo, hi = _param_bounds(spec, for_action_proposal=True)
        if hi <= lo:
            return 0.5
        if spec.kind == "log_uniform":
            u = (math.log(max(lo, min(hi, float(val)))) - math.log(lo)) / (math.log(hi) - math.log(lo))
        else:
            u = (float(val) - lo) / (hi - lo)
        return float(max(0.0, min(1.0, u)))

    def _from_unit(self, spec: SearchSpaceParam, u: float) -> float:
        lo, hi = _param_bounds(spec, for_action_proposal=True)
        uc = max(0.0, min(1.0, float(u)))
        if spec.kind == "log_uniform":
            val = math.exp(math.log(lo) + uc * (math.log(hi) - math.log(lo)))
        else:
            val = lo + uc * (hi - lo)
        return round(min(hi, max(lo, val)), 6)

    def _compute_bandwidths(self, mus: np.ndarray) -> np.ndarray:
        """Compute adaptive Parzen bandwidths in unit [0, 1] coordinates (Bergstra et al. 2011)."""
        m = int(mus.size)
        if m == 0:
            return np.empty((0,), dtype=np.float64)
        if m == 1:
            mu0 = float(mus[0])
            bw = min(0.45, max(self.min_bandwidth, 0.5 * max(mu0, 1.0 - mu0, 0.25)))
            return np.array([bw], dtype=np.float64)

        order = np.argsort(mus)
        sorted_mus = mus[order]
        # Augment sorted points with domain boundaries [0.0, 1.0]
        extended = np.concatenate([[0.0], sorted_mus, [1.0]])
        bws_sorted = np.empty((m,), dtype=np.float64)
        for i in range(m):
            left_gap = float(extended[i + 1] - extended[i])
            right_gap = float(extended[i + 2] - extended[i + 1])
            bw = max(left_gap, right_gap)
            bws_sorted[i] = min(0.45, max(self.min_bandwidth, bw))
        bws = np.empty((m,), dtype=np.float64)
        bws[order] = bws_sorted
        return bws

    def _sample_truncated_kde(
        self,
        mus: np.ndarray,
        sigmas: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        """Sample `n_samples` points in [0, 1] from 1D truncated-Gaussian + uniform-prior mixture."""
        m = int(mus.size)
        weights = np.full(m + 1, 1.0, dtype=np.float64)
        weights[0] = self.prior_weight
        probs = weights / weights.sum()

        comp_idx = self.rng.choice(m + 1, size=n_samples, replace=True, p=probs)
        out = np.empty((n_samples,), dtype=np.float64)
        prior_mask = comp_idx == 0
        if np.any(prior_mask):
            out[prior_mask] = self.rng.uniform(0.0, 1.0, size=int(np.sum(prior_mask)))

        kern_mask = ~prior_mask
        if np.any(kern_mask):
            k_ids = comp_idx[kern_mask] - 1
            k_mu = mus[k_ids]
            k_sig = sigmas[k_ids]
            cdf_lo = ndtr((0.0 - k_mu) / k_sig)
            cdf_hi = ndtr((1.0 - k_mu) / k_sig)
            span = np.maximum(cdf_hi - cdf_lo, 1e-12)
            u_draw = self.rng.uniform(0.0, 1.0, size=int(np.sum(kern_mask)))
            p_target = np.clip(cdf_lo + u_draw * span, 1e-12, 1.0 - 1e-12)
            z = ndtri(p_target)
            out[kern_mask] = np.clip(k_mu + k_sig * z, 0.0, 1.0)
        return out

    def _eval_truncated_kde_logpdf(
        self,
        candidates: np.ndarray,
        mus: np.ndarray,
        sigmas: np.ndarray,
    ) -> np.ndarray:
        """Evaluate log density of 1D truncated-Gaussian + uniform-prior Parzen KDE on [0, 1]."""
        m = int(mus.size)
        denom_w = self.prior_weight + float(m)
        if m == 0:
            return np.zeros_like(candidates, dtype=np.float64)

        z_norm = np.maximum(ndtr((1.0 - mus) / sigmas) - ndtr((0.0 - mus) / sigmas), 1e-12)
        diff = (candidates[:, None] - mus[None, :]) / sigmas[None, :]
        kern_pdf = np.exp(-0.5 * diff * diff) / (sigmas[None, :] * _SQRT_2PI * z_norm[None, :])
        mix_pdf = (self.prior_weight * 1.0 + np.sum(kern_pdf, axis=1)) / denom_w
        return np.log(np.maximum(mix_pdf, 1e-15))

    def _suggest_tpe_params(self, completed: list[dict[str, Any]]) -> dict[str, Any]:
        """Select candidate maximizing `log l(x) - log g(x)` across `n_candidates` samples from `l(x)`."""
        sorted_trials = sorted(completed, key=lambda t: float(t["score"]), reverse=True)
        n_total = len(sorted_trials)
        n_good = max(1, min(n_total - 1, int(math.ceil(self.gamma * n_total))))
        good_trials = sorted_trials[:n_good]
        bad_trials = sorted_trials[n_good:]

        n_cand = self.n_candidates
        cand_cols: dict[str, np.ndarray] = {}
        log_ratio_total = np.zeros((n_cand,), dtype=np.float64)

        for name, spec in self.search_space.items():
            if spec.kind == "categorical":
                choices = list(spec.choices)
                k_cat = len(choices)
                alpha = 1.0
                good_counts = np.array(
                    [sum(1 for t in good_trials if str(t["params"][name]) == c) for c in choices],
                    dtype=np.float64,
                )
                bad_counts = np.array(
                    [sum(1 for t in bad_trials if str(t["params"][name]) == c) for c in choices],
                    dtype=np.float64,
                )
                p_good = (good_counts + alpha) / (len(good_trials) + k_cat * alpha)
                p_bad = (bad_counts + alpha) / (len(bad_trials) + k_cat * alpha)
                drawn_idx = self.rng.choice(k_cat, size=n_cand, replace=True, p=p_good)
                cand_cols[name] = drawn_idx
                log_ratio_total += np.log(p_good[drawn_idx]) - np.log(p_bad[drawn_idx])
            else:
                u_good = np.array(
                    [self._to_unit(spec, float(t["params"][name])) for t in good_trials],
                    dtype=np.float64,
                )
                u_bad = np.array(
                    [self._to_unit(spec, float(t["params"][name])) for t in bad_trials],
                    dtype=np.float64,
                )
                sig_good = self._compute_bandwidths(u_good)
                sig_bad = self._compute_bandwidths(u_bad)
                u_cands = self._sample_truncated_kde(u_good, sig_good, n_cand)
                log_l = self._eval_truncated_kde_logpdf(u_cands, u_good, sig_good)
                log_g = self._eval_truncated_kde_logpdf(u_cands, u_bad, sig_bad)
                cand_cols[name] = u_cands
                log_ratio_total += log_l - log_g

        best_idx = int(np.argmax(log_ratio_total))
        best_params: dict[str, Any] = {}
        for name, spec in self.search_space.items():
            if spec.kind == "categorical":
                best_params[name] = spec.choices[int(cand_cols[name][best_idx])]
            else:
                best_params[name] = self._from_unit(spec, float(cand_cols[name][best_idx]))
        return best_params

    def propose(self, obs: ObservationPacket, protocol_id: str) -> ActionProposal:
        if int(obs.episode_id) in self._resumed_by_episode:
            return self._resumed_by_episode[int(obs.episode_id)]

        self.observe(float(obs.macro_dice))
        completed = [
            t for t in self._trials if t["status"] == "complete" and t["score"] is not None
        ]
        trial_id = len(self._trials)
        if len(completed) < self.n_startup:
            params = sample_random_params(
                self.rng, self.search_space, for_action_proposal=True
            )
            source = "startup_random"
        else:
            params = self._suggest_tpe_params(completed)
            source = "tpe_kde"

        action_id = f"automl-tpe-ep{obs.episode_id}-{uuid.uuid4().hex[:6]}"
        facts = [
            f"TPE trial={trial_id} ({source}, completed={len(completed)}/{self.n_startup}) at episode={obs.episode_id}",
            f"Observed control_dev macro_dice={obs.macro_dice:.4f}",
        ]
        hypothesis = (
            f"Maximize 1D Parzen KDE l(x)/g(x) Expected Improvement (lr_scale={params['lr_scale']:.3f}, "
            f"u_w={params['unlabeled_consistency_weight']:.3f}, tau={params['pseudo_label_threshold']:.3f}, "
            f"aug={params['aug_profile']})."
        )
        action = params_to_action_proposal(
            params,
            obs,
            protocol_id,
            action_id=action_id,
            facts=facts,
            hypothesis=hypothesis,
            search_space=self.search_space,
        )
        self._trials.append(
            {
                "trial_id": trial_id,
                "episode_id": int(obs.episode_id),
                "params": dict(params),
                "score": None,
                "source": source,
                "status": "pending",
                "action_id": action.action_id,
            }
        )
        self._pending_trial_idx = trial_id
        _write_automl_replay_record(
            self.replay_log_path,
            model_name="tpe_parzen_planner",
            skill_tag="automl-tpe-parzen-v1",
            obs=obs,
            action=action,
            extra_metadata={
                "trial_id": trial_id,
                "params": params,
                "source": source,
                "n_completed": len(completed),
            },
        )
        return action


# ---------------------------------------------------------------------------
# Packed Mask & Voxels-Only Report Helpers (Zero mm / Zero ASD Export)
# ---------------------------------------------------------------------------


def _pack_mask(arr: np.ndarray | None) -> dict[str, Any] | None:
    if arr is None:
        return None
    np_arr = np.asarray(arr)
    if np_arr.nbytes <= _COMPRESS_BYTES_THRESHOLD:
        return {"raw": np.array(np_arr, copy=True)}
    vmin = int(np_arr.min()) if np_arr.size > 0 else 0
    vmax = int(np_arr.max()) if np_arr.size > 0 else 0
    if np.issubdtype(np_arr.dtype, np.integer) and vmin >= 0 and vmax <= 255:
        store_dtype = np.uint8
    else:
        store_dtype = np_arr.dtype
    cast_arr = np.ascontiguousarray(np_arr, dtype=store_dtype)
    return {
        "zbytes": zlib.compress(cast_arr.tobytes(), level=1),
        "shape": tuple(int(v) for v in np_arr.shape),
        "store_dtype": str(cast_arr.dtype),
        "orig_dtype": str(np_arr.dtype),
    }


def _unpack_mask(packed: dict[str, Any] | None) -> np.ndarray | None:
    if packed is None:
        return None
    if "raw" in packed:
        return packed["raw"]
    raw_bytes = zlib.decompress(packed["zbytes"])
    arr = np.frombuffer(raw_bytes, dtype=np.dtype(packed["store_dtype"])).reshape(packed["shape"])
    return arr.astype(np.dtype(packed["orig_dtype"]), copy=True)


def pack_eval_cases(raw_cases: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compress 3D pred/gt masks in memory so sealed_test inference runs once per cohort."""
    packed_list: list[dict[str, Any]] = []
    for item in raw_cases:
        packed_list.append(
            {
                "case_id": str(item["case_id"]),
                "patient_id": str(item["patient_id"]),
                "pred_packed": _pack_mask(item.get("pred")),
                "gt_packed": _pack_mask(item["gt"]),
                "spacing_voxels": tuple(
                    float(v)
                    for v in (
                        item.get("spacing_voxels") or item.get("spacing_mm") or AMOS_SPACING_VOXELS
                    )
                ),
            }
        )
    return packed_list


def iter_unpacked_cases(
    packed_cases: Sequence[dict[str, Any]],
    policy: AnatomicalPostProcessPolicy | None = None,
    *,
    max_workers: int | None = None,
) -> Iterable[dict[str, Any]]:
    """Stream unpacked 3D evaluation dicts (optionally applying Pillar-G policy in parallel)."""

    def _unpack_one(item: dict[str, Any]) -> dict[str, Any]:
        pred = _unpack_mask(item["pred_packed"])
        if pred is not None and policy is not None:
            pred = apply_3d_anatomical_postprocess_to_pred(pred, policy)
        gt = _unpack_mask(item["gt_packed"])
        return {
            "case_id": item["case_id"],
            "patient_id": item["patient_id"],
            "pred": pred,
            "gt": gt,
            "spacing_mm": item["spacing_voxels"],
        }

    workers = (
        resolve_eval_workers(max_workers, default_enabled=True)
        if (policy is not None and len(packed_cases) > 1)
        else 1
    )
    return bounded_window_map(
        packed_cases,
        _unpack_one,
        max_workers=workers,
        max_in_flight=(workers * 2) if workers > 1 else 1,
    )


def patient_subset_macro_dice(
    report: dict[str, Any],
    class_subset: Sequence[str],
) -> dict[str, float]:
    """Compute per-patient macro Dice across a named organ subset (e.g. Small-6 or Large-6)."""
    per_patient = report.get("per_patient") or {}
    out: dict[str, float] = {}
    for pid in sorted(per_patient.keys()):
        cls_map = per_patient[pid].get("per_class", {})
        vals = [
            float(cls_map[c]["dice"])
            for c in class_subset
            if c in cls_map and cls_map[c].get("dice") is not None
        ]
        if vals:
            out[pid] = float(np.mean(vals))
    return out


def sanitize_report_to_voxels(
    raw_report: dict[str, Any],
    *,
    small6_classes: Sequence[str] = AMOS_SMALL6_CLASSES,
    large6_classes: Sequence[str] = AMOS_LARGE6_CLASSES,
) -> dict[str, Any]:
    """Convert internal metric report keys (`hd95_mm`, `nsd_mm`) strictly to `voxels`."""
    per_class_out: dict[str, dict[str, Any]] = {}
    for cname, cstats in (raw_report.get("per_class") or {}).items():
        per_class_out[cname] = {
            "dice": float(cstats.get("dice", 0.0)),
            "hd95_voxels": float(cstats.get("hd95_voxels", cstats.get("hd95_mm", 0.0))),
            "nsd_voxels": float(cstats.get("nsd_voxels", cstats.get("nsd_mm", 0.0))),
            "precision": float(cstats.get("precision", 0.0)),
            "recall": float(cstats.get("recall", 0.0)),
            "fp_voxels": float(cstats.get("fp_voxels", 0.0)),
            "fn_voxels": float(cstats.get("fn_voxels", 0.0)),
            "n_patients_scored": float(cstats.get("n_patients_scored", 0.0)),
        }

    per_patient_out: dict[str, dict[str, Any]] = {}
    for pid, pentry in (raw_report.get("per_patient") or {}).items():
        p_cls_out: dict[str, dict[str, Any]] = {}
        for cname, cvals in (pentry.get("per_class") or {}).items():
            p_cls_out[cname] = {
                "dice": cvals.get("dice"),
                "hd95_voxels": cvals.get("hd95_voxels", cvals.get("hd95_mm")),
                "nsd_voxels": cvals.get("nsd_voxels", cvals.get("nsd_mm")),
            }
        per_patient_out[pid] = {
            "macro_dice": float(pentry.get("macro_dice", 0.0)),
            "macro_hd95_voxels": float(
                pentry.get("macro_hd95_voxels", pentry.get("macro_hd95_mm", 0.0))
            ),
            "macro_nsd_voxels": float(
                pentry.get("macro_nsd_voxels", pentry.get("macro_nsd_mm", 0.0))
            ),
            "per_class": p_cls_out,
        }

    small6_series = patient_subset_macro_dice(raw_report, small6_classes)
    large6_series = patient_subset_macro_dice(raw_report, large6_classes)
    small6_mean = float(np.mean(list(small6_series.values()))) if small6_series else 0.0
    large6_mean = float(np.mean(list(large6_series.values()))) if large6_series else 0.0
    macro_hd95_vox = (
        float(np.mean([v["hd95_voxels"] for v in per_class_out.values()]))
        if per_class_out
        else 0.0
    )
    macro_nsd_vox = (
        float(np.mean([v["nsd_voxels"] for v in per_class_out.values()]))
        if per_class_out
        else 0.0
    )

    return {
        "protocol_id": raw_report.get("protocol_id"),
        "distance_unit": "voxels",
        "spacing_voxels": list(AMOS_SPACING_VOXELS),
        "macro_dice": float(raw_report.get("macro_dice", 0.0)),
        "macro_dice_15": float(raw_report.get("macro_dice_15", raw_report.get("macro_dice", 0.0))),
        "small6_macro_dice": small6_mean,
        "large6_macro_dice": large6_mean,
        "macro_hd95_voxels": macro_hd95_vox,
        "macro_nsd_voxels": macro_nsd_vox,
        "per_class": per_class_out,
        "per_patient": per_patient_out,
        "spatial_breakdown": raw_report.get("spatial_breakdown", {}),
        "status_counts": raw_report.get("status_counts", {}),
        "n_cases": int(raw_report.get("n_cases", 0)),
        "n_patients": int(raw_report.get("n_patients", len(per_patient_out))),
    }


def _count_empty_gt_fp_cases(report: dict[str, Any]) -> int:
    return int(
        sum(
            int((counts or {}).get("fp_on_empty_gt", 0))
            for counts in (report.get("status_counts") or {}).values()
        )
    )


def compact_voxels_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Return a compact voxels-only summary block excluding heavy per-patient records."""
    return {
        "macro_dice_15": float(report.get("macro_dice_15", report.get("macro_dice", 0.0))),
        "small6_macro_dice": float(report.get("small6_macro_dice", 0.0)),
        "large6_macro_dice": float(report.get("large6_macro_dice", 0.0)),
        "macro_hd95_voxels": float(report.get("macro_hd95_voxels", 0.0)),
        "macro_nsd_voxels": float(report.get("macro_nsd_voxels", 0.0)),
        "per_class": report.get("per_class", {}),
        "status_counts": report.get("status_counts", {}),
        "empty_gt_fp_cases_total": _count_empty_gt_fp_cases(report),
        "n_patients": int(report.get("n_patients", 0)),
        "n_cases": int(report.get("n_cases", 0)),
        "distance_unit": "voxels",
    }


def format_arm_summary_markdown(
    *,
    arm_name: str,
    backbone: str,
    method: str,
    best_checkpoint_id: str | None,
    total_steps: int,
    protocol: EvaluationProtocol,
    before_rep: dict[str, Any],
    after_rep: dict[str, Any],
) -> str:
    """Format a voxels-only per-arm Markdown sealed summary report."""
    md_lines = [
        f"# MedAgent P2 AutoML Sealed Audit: {arm_name}",
        "",
        f"- **Method**: `{method}` (`{backbone}`)",
        f"- **Best Checkpoint**: `{best_checkpoint_id}`",
        f"- **Total Step Equivalents**: `{total_steps}`",
        f"- **Sealed Patients / Cases**: `{after_rep['n_patients']} / {after_rep['n_cases']}`",
        f"- **Before Pillar-G**: `Dice15={before_rep['macro_dice_15']:.4f}`, "
        f"`Small-6={before_rep['small6_macro_dice']:.4f}`, "
        f"`HD95={before_rep['macro_hd95_voxels']:.2f} voxels`, "
        f"`NSD={before_rep['macro_nsd_voxels']:.4f} voxels`",
        f"- **After Pillar-G**: `Dice15={after_rep['macro_dice_15']:.4f}`, "
        f"`Small-6={after_rep['small6_macro_dice']:.4f}`, "
        f"`HD95={after_rep['macro_hd95_voxels']:.2f} voxels`, "
        f"`NSD={after_rep['macro_nsd_voxels']:.4f} voxels`",
        "",
        "| Class | Before Dice | After-G Dice | After-G HD95 (voxels) | After-G NSD (voxels) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for cname in protocol.class_names.values():
        b_c = before_rep["per_class"].get(cname, {})
        a_c = after_rep["per_class"].get(cname, {})
        md_lines.append(
            f"| {cname} | {float(b_c.get('dice', 0.0)):.4f} | "
            f"{float(a_c.get('dice', 0.0)):.4f} | "
            f"{float(a_c.get('hd95_voxels', 0.0)):.2f} | "
            f"{float(a_c.get('nsd_voxels', 0.0)):.4f} |"
        )
    return "\n".join(md_lines) + "\n"


def fit_and_eval_postproc_g(
    trainer: Any,
    protocol: EvaluationProtocol,
    *,
    dice_drop_tol: float = 0.001,
    sigma_candidates: Sequence[float] = (2.5, 3.0, 3.5),
    min_vox_quantiles: Sequence[float] = (0.05, 0.15, 0.25),
    eval_workers: int | None = None,
    cpu_threads: int | None = None,
) -> tuple[AnatomicalPostProcessPolicy, dict[str, Any], dict[str, Any], int, int, float]:
    """Run single-pass `control_dev` Pillar-G fitting and `sealed_test` before/after evaluation."""
    if cpu_threads is not None:
        configure_multicore_runtime(
            cpu_threads=cpu_threads,
            eval_workers=eval_workers,
            apply_torch=True,
        )
    eff_workers = (
        resolve_eval_workers(eval_workers, default_enabled=True)
        if (eval_workers is not None or cpu_threads is not None)
        else eval_workers
    )
    class_id_to_name = {int(k): str(v) for k, v in protocol.class_names.items()}
    class_ids = sorted(class_id_to_name.keys())

    t_ev0 = time.perf_counter()
    packed_dev = pack_eval_cases(trainer.get_eval_cases("control_dev"))
    n_dev_cases = len(packed_dev)
    policy = fit_3d_anatomical_postprocess_on_control_dev(
        iter_unpacked_cases(packed_dev),
        class_ids=class_ids,
        class_id_to_name=class_id_to_name,
        dice_drop_tol=dice_drop_tol,
        sigma_candidates=sigma_candidates,
        min_vox_quantiles=min_vox_quantiles,
        max_workers=eff_workers,
    )
    del packed_dev
    gc.collect()

    packed_sealed = pack_eval_cases(trainer.get_eval_cases("sealed_test"))
    n_sealed_cases = len(packed_sealed)
    raw_before = evaluate_dataset_cases(
        iter_unpacked_cases(packed_sealed),
        protocol,
        include_surface_metrics=True,
        max_workers=eff_workers,
    )
    raw_after = evaluate_dataset_cases(
        iter_unpacked_cases(packed_sealed, policy=policy, max_workers=eff_workers),
        protocol,
        include_surface_metrics=True,
        max_workers=eff_workers,
    )
    del packed_sealed
    gc.collect()
    eval_sec = time.perf_counter() - t_ev0
    return (
        policy,
        sanitize_report_to_voxels(raw_before),
        sanitize_report_to_voxels(raw_after),
        n_dev_cases,
        n_sealed_cases,
        eval_sec,
    )


def _restore_trainer_ckpt(
    trainer: Any,
    ckpt_path: Path,
    *,
    optimizer_steps_executed: int | None = None,
) -> None:
    if optimizer_steps_executed is not None:
        try:
            trainer.restore_from_file(
                ckpt_path, optimizer_steps_executed=int(optimizer_steps_executed)
            )
            return
        except TypeError:
            pass
    trainer.restore_from_file(ckpt_path)
    if optimizer_steps_executed is not None and hasattr(trainer, "optimizer_steps_executed"):
        trainer.optimizer_steps_executed = int(optimizer_steps_executed)


def _trainer_train_steps(trainer: Any, num_steps: int) -> dict[str, Any]:
    if hasattr(trainer, "train_steps") and callable(trainer.train_steps):
        out = trainer.train_steps(int(num_steps))
    else:
        out = trainer.run_segment(int(num_steps))
    return dict(out) if isinstance(out, dict) else {}


def _trainer_snapshot(trainer: Any, dst_path: Path) -> Path:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    res = trainer.snapshot_to_file(dst_path)
    return Path(res) if res is not None else dst_path


class PopulationBasedTrainingRunner:
    """
    Jaderberg et al. (2017) Population Based Training (PBT) runner for equal-GPU-hour AutoML.

    Default configuration (`P=3` workers x `n_generations=4` x `steps_per_gen=2000`) executes
    exact `24,000` post-warmup optimizer steps (`30,000` total step-equivalents from `6k` warmup).
    """

    def __init__(
        self,
        *,
        population_size: int = 3,
        n_generations: int = 4,
        steps_per_gen: int = 2000,
        seed: int = 1234,
        explore_factors: tuple[float, float] = (0.8, 1.2),
        search_space: dict[str, SearchSpaceParam] | None = None,
        dice_drop_tol: float = 0.001,
        sigma_candidates: Sequence[float] = (2.5, 3.0, 3.5),
        min_vox_quantiles: Sequence[float] = (0.05, 0.15, 0.25),
    ) -> None:
        if int(population_size) < 2:
            raise ValueError(f"population_size must be >= 2 for exploit+explore, got {population_size}")
        if int(n_generations) < 1:
            raise ValueError(f"n_generations must be >= 1, got {n_generations}")
        if int(steps_per_gen) < 1:
            raise ValueError(f"steps_per_gen must be >= 1, got {steps_per_gen}")

        self.population_size = int(population_size)
        self.n_generations = int(n_generations)
        self.steps_per_gen = int(steps_per_gen)
        self.seed = int(seed)
        self.explore_factors = (float(explore_factors[0]), float(explore_factors[1]))
        self.search_space = dict(search_space or AUTOML_SEARCH_SPACE)
        self.dice_drop_tol = float(dice_drop_tol)
        self.sigma_candidates = tuple(float(v) for v in sigma_candidates)
        self.min_vox_quantiles = tuple(float(v) for v in min_vox_quantiles)

    @property
    def planned_post_warmup_steps(self) -> int:
        return int(self.population_size * self.n_generations * self.steps_per_gen)

    def _explore_member_params(
        self,
        base_params: dict[str, Any],
        rng: np.random.RandomState,
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        """Multiply bottom member's continuous hyperparams by `{0.8, 1.2}` clipped to search bounds."""
        new_params = copy.deepcopy(base_params)
        perturbed: dict[str, dict[str, Any]] = {}
        f_lo, f_hi = self.explore_factors
        for name, spec in self.search_space.items():
            if spec.kind == "categorical":
                continue
            assert spec.low is not None and spec.high is not None
            old_val = float(base_params[name])
            factor = float(rng.choice([f_lo, f_hi]))
            raw_new = old_val * factor
            clipped = round(min(float(spec.high), max(float(spec.low), raw_new)), 6)
            new_params[name] = clipped
            perturbed[name] = {
                "old": round(old_val, 6),
                "factor": factor,
                "new": clipped,
            }
        return new_params, perturbed

    def run(
        self,
        *,
        protocol: EvaluationProtocol,
        parent_checkpoint_path: str | Path,
        work_dir: str | Path,
        trainer: Any | None = None,
        trainer_factory: Callable[[], Any] | None = None,
        scratch_dir: str | Path | None = None,
        parent_step: int = 6000,
        gpu_model: str = "CPU",
        prune_scratch: bool = True,
        keep_best_checkpoint: bool = False,
        arm_name: str = "nnunet_resenc_3d_p2_pbt_eq",
        backbone: str = "nnunet_resenc_3d",
    ) -> dict[str, Any]:
        """Run full P-member PBT across `n_generations`, apply Pillar-G on best member, and save ledgers."""
        if trainer is None and trainer_factory is None:
            raise ValueError("Either `trainer` or `trainer_factory` must be provided")

        parent_ckpt = Path(parent_checkpoint_path)
        if not parent_ckpt.is_file():
            raise FileNotFoundError(f"Missing parent warmup checkpoint: {parent_ckpt}")

        out_dir = Path(work_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        scratch = Path(scratch_dir) if scratch_dir is not None else (out_dir / "scratch_ckpts")
        scratch.mkdir(parents=True, exist_ok=True)

        class_id_to_name = {int(k): str(v) for k, v in protocol.class_names.items()}
        class_ids = sorted(class_id_to_name.keys())
        class_names = [class_id_to_name[cid] for cid in class_ids]

        state_file = scratch / "pbt_checkpoint_state.json"
        best_ckpt_path = scratch / "pbt_best_member.pth"
        member_ckpts = [scratch / f"member_{m}_ckpt.pth" for m in range(self.population_size)]

        rng = np.random.RandomState(self.seed)
        if state_file.is_file() and best_ckpt_path.is_file() and all(p.is_file() for p in member_ckpts):
            saved = json.loads(state_file.read_text(encoding="utf-8"))
            start_gen = int(saved["completed_generations"])
            member_params: list[dict[str, Any]] = list(saved["member_params"])
            member_steps: list[int] = [int(v) for v in saved["member_steps"]]
            lineage: list[dict[str, Any]] = list(saved["lineage"])
            best_member: dict[str, Any] = dict(saved["best_member"])
            train_steps_spent = int(saved["train_steps_spent"])
            dev_eval_calls = int(saved["dev_eval_calls"])
            train_wall_sec = float(saved["train_wall_sec"])
            eval_wall_sec = float(saved["eval_wall_sec"])
            total_wall_sec = float(saved["total_wall_sec"])
            if saved.get("np_rng_state") is not None:
                st_raw = saved["np_rng_state"]
                rng.set_state((st_raw[0], np.array(st_raw[1], dtype=np.uint32), st_raw[2], st_raw[3], st_raw[4]))
        else:
            start_gen = 0
            member_params = [
                sample_random_params(rng, self.search_space, for_action_proposal=False)
                for _ in range(self.population_size)
            ]
            member_steps = [int(parent_step) for _ in range(self.population_size)]
            for dst in member_ckpts:
                shutil.copy2(parent_ckpt, dst)
            shutil.copy2(parent_ckpt, best_ckpt_path)
            lineage = []
            best_member = {
                "member_id": 0,
                "generation": -1,
                "step_equivalent": int(parent_step),
                "control_dev_macro_dice": -1.0,
                "hyperparams": copy.deepcopy(member_params[0]),
            }
            train_steps_spent = 0
            dev_eval_calls = 0
            train_wall_sec = 0.0
            eval_wall_sec = 0.0
            total_wall_sec = 0.0

        active_trainer = trainer if trainer is not None else trainer_factory()  # type: ignore[misc]
        owned_trainer = trainer is None
        run_t0 = time.perf_counter()

        try:
            if hasattr(active_trainer, "configure_total_steps"):
                # Each individual worker advances parent_step -> parent_step + n_generations * steps_per_gen
                active_trainer.configure_total_steps(
                    max(1, int(parent_step) + self.n_generations * self.steps_per_gen)
                )

            for gen_idx in range(start_gen, self.n_generations):
                gen_t0 = time.perf_counter()
                scores: dict[str, float] = {}
                gen_member_steps: dict[str, int] = {}

                for m in range(self.population_size):
                    _restore_trainer_ckpt(
                        active_trainer,
                        member_ckpts[m],
                        optimizer_steps_executed=member_steps[m],
                    )
                    if hasattr(active_trainer, "apply_policy"):
                        rcfg = params_to_runtime_config(
                            member_params[m],
                            class_names,
                            policy_version=gen_idx * self.population_size + m + 1,
                            ssl_enabled=True,
                            stage="adaptive_training",
                            search_space=self.search_space,
                        )
                        active_trainer.apply_policy(rcfg)

                    t_tr0 = time.perf_counter()
                    _trainer_train_steps(active_trainer, self.steps_per_gen)
                    train_wall_sec += time.perf_counter() - t_tr0
                    train_steps_spent += self.steps_per_gen
                    member_steps[m] += self.steps_per_gen
                    gen_member_steps[str(m)] = int(member_steps[m])
                    _trainer_snapshot(active_trainer, member_ckpts[m])

                    t_ev0 = time.perf_counter()
                    dev_cases = list(active_trainer.get_eval_cases("control_dev"))
                    dev_rep = evaluate_dataset_cases(
                        dev_cases, protocol, include_surface_metrics=False
                    )
                    eval_wall_sec += time.perf_counter() - t_ev0
                    dev_eval_calls += 1

                    score = float(dev_rep["macro_dice"])
                    scores[str(m)] = round(score, 6)
                    if score > float(best_member["control_dev_macro_dice"]):
                        shutil.copy2(member_ckpts[m], best_ckpt_path)
                        best_member = {
                            "member_id": int(m),
                            "generation": int(gen_idx),
                            "step_equivalent": int(member_steps[m]),
                            "control_dev_macro_dice": round(score, 6),
                            "hyperparams": copy.deepcopy(member_params[m]),
                        }

                # Exploit + Explore: copy top member weights + hyperparams onto bottom member,
                # multiply bottom member's continuous hyperparams by {0.8, 1.2} clipped to bounds.
                # Keep top member strictly intact!
                top_idx = max(range(self.population_size), key=lambda i: (scores[str(i)], -i))
                bottom_idx = min(range(self.population_size), key=lambda i: (scores[str(i)], i))
                if bottom_idx == top_idx:
                    bottom_idx = self.population_size - 1 if top_idx != self.population_size - 1 else 0

                pre_gen_params = copy.deepcopy(member_params)
                shutil.copy2(member_ckpts[top_idx], member_ckpts[bottom_idx])
                member_steps[bottom_idx] = member_steps[top_idx]
                explored_params, perturbed_knobs = self._explore_member_params(
                    member_params[top_idx], rng
                )
                member_params[bottom_idx] = explored_params
                exploited_from = {str(bottom_idx): int(top_idx)}

                gen_elapsed = time.perf_counter() - gen_t0
                lineage.append(
                    {
                        "generation": int(gen_idx),
                        "steps_per_gen": int(self.steps_per_gen),
                        "scores": scores,
                        "member_steps": gen_member_steps,
                        "member_params": {str(m): pre_gen_params[m] for m in range(self.population_size)},
                        "top_member": int(top_idx),
                        "bottom_member": int(bottom_idx),
                        "exploited_from": exploited_from,
                        "perturbed_knobs": {str(bottom_idx): perturbed_knobs},
                        "elapsed_sec": round(float(gen_elapsed), 6),
                    }
                )

                # Save incremental crash-safe PBT state
                rng_st = rng.get_state()
                ckpt_payload = {
                    "completed_generations": gen_idx + 1,
                    "member_params": member_params,
                    "member_steps": member_steps,
                    "lineage": lineage,
                    "best_member": best_member,
                    "train_steps_spent": train_steps_spent,
                    "dev_eval_calls": dev_eval_calls,
                    "train_wall_sec": train_wall_sec,
                    "eval_wall_sec": eval_wall_sec,
                    "total_wall_sec": total_wall_sec + (time.perf_counter() - run_t0),
                    "np_rng_state": [rng_st[0], rng_st[1].tolist(), rng_st[2], rng_st[3], rng_st[4]],
                }
                state_file.write_text(
                    json.dumps(ckpt_payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )

            # Final evaluation of best member on control_dev (for Pillar-G) and sealed_test (before & after_g)
            _restore_trainer_ckpt(
                active_trainer,
                best_ckpt_path,
                optimizer_steps_executed=int(best_member["step_equivalent"]),
            )
            if hasattr(active_trainer, "apply_policy"):
                best_rcfg = params_to_runtime_config(
                    best_member["hyperparams"],
                    class_names,
                    policy_version=self.n_generations * self.population_size + 1,
                    ssl_enabled=True,
                    stage="finalized",
                    search_space=self.search_space,
                )
                active_trainer.apply_policy(best_rcfg)

            if keep_best_checkpoint:
                ckpt_dst = out_dir / "checkpoints" / "checkpoint_best.pth"
                ckpt_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(best_ckpt_path, ckpt_dst)

            (
                policy,
                before_rep,
                after_rep,
                n_dev_cases,
                n_sealed_cases,
                post_ev_sec,
            ) = fit_and_eval_postproc_g(
                active_trainer,
                protocol,
                dice_drop_tol=self.dice_drop_tol,
                sigma_candidates=self.sigma_candidates,
                min_vox_quantiles=self.min_vox_quantiles,
            )
            dev_eval_calls += 1
            sealed_eval_calls = 1
            eval_wall_sec += post_ev_sec
        finally:
            if owned_trainer and hasattr(active_trainer, "shutdown_dataloaders"):
                active_trainer.shutdown_dataloaders()

        total_wall_sec += time.perf_counter() - run_t0
        total_wall_sec = max(total_wall_sec, train_wall_sec + eval_wall_sec)
        gpu_hours = total_wall_sec / 3600.0
        eval_calls = int(dev_eval_calls + sealed_eval_calls)

        if prune_scratch:
            for p in list(scratch.rglob("*.pth")):
                p.unlink(missing_ok=True)
            shutil.rmtree(scratch, ignore_errors=True)

        lineage_payload: dict[str, Any] = {
            "arm": arm_name,
            "backbone": backbone,
            "method": "population_based_training",
            "seed": self.seed,
            "parent_step": int(parent_step),
            "population_size": self.population_size,
            "n_generations": self.n_generations,
            "steps_per_gen": self.steps_per_gen,
            "train_steps_spent": int(train_steps_spent),
            "total_step_equivalents": int(parent_step) + int(train_steps_spent),
            "eval_calls": eval_calls,
            "dev_eval_calls": int(dev_eval_calls),
            "sealed_eval_calls": int(sealed_eval_calls),
            "train_wall_sec": round(float(train_wall_sec), 6),
            "eval_wall_sec": round(float(eval_wall_sec), 6),
            "total_wall_sec": round(float(total_wall_sec), 6),
            "gpu_hours": round(float(gpu_hours), 6),
            "gpu_model": gpu_model,
            "distance_unit": "voxels",
            "best_member": best_member,
            "lineage": lineage,
        }
        (out_dir / "pbt_lineage.json").write_text(
            json.dumps(lineage_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        active_classes = [p.class_name for _, p in sorted(policy.priors.items()) if p.is_active()]
        (out_dir / "postproc_g_policy.json").write_text(
            json.dumps(policy.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        sealed_payload: dict[str, Any] = {
            "arm": arm_name,
            "backbone": backbone,
            "method": "population_based_training",
            "protocol_id": protocol.protocol_id,
            "dataset_name": protocol.dataset_name,
            "distance_unit": "voxels",
            "spacing_voxels": list(AMOS_SPACING_VOXELS),
            "n_dev_cases": int(n_dev_cases),
            "n_sealed_cases": int(n_sealed_cases),
            "n_patients": int(after_rep["n_patients"]),
            "small6_classes": list(AMOS_SMALL6_CLASSES),
            "large6_classes": list(AMOS_LARGE6_CLASSES),
            "train_steps_spent": int(train_steps_spent),
            "total_step_equivalents": int(parent_step) + int(train_steps_spent),
            "eval_calls": eval_calls,
            "total_wall_sec": round(float(total_wall_sec), 6),
            "gpu_hours": round(float(gpu_hours), 6),
            "before": before_rep,
            "after_g": after_rep,
            "policy_summary": {
                "fitted_on": policy.fitted_on,
                "distance_unit": policy.distance_unit,
                "active_classes": active_classes,
                "num_active_classes": len(active_classes),
            },
        }
        (out_dir / "postproc_g_sealed_report.json").write_text(
            json.dumps(sealed_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        best_ckpt_id = f"pbt_m{best_member['member_id']}_gen{best_member['generation']}"
        final_sealed = {
            **before_rep,
            "arm": arm_name,
            "backbone": backbone,
            "total_steps_spent": int(parent_step) + int(train_steps_spent),
            "post_warmup_steps_spent": int(train_steps_spent),
            "best_checkpoint_id": best_ckpt_id,
            "timing_stats": {
                "train_wall_sec": round(float(train_wall_sec), 6),
                "eval_wall_sec": round(float(eval_wall_sec), 6),
                "agent_api_wall_sec": 0.0,
                "total_wall_sec": round(float(total_wall_sec), 6),
                "governance_overhead_pct": round(
                    (eval_wall_sec / max(1e-6, total_wall_sec)) * 100.0, 4
                ),
                "agent_api_overhead_pct": 0.0,
            },
        }
        (out_dir / "final_sealed_test_report.json").write_text(
            json.dumps(final_sealed, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (out_dir / "final_summary.md").write_text(
            format_arm_summary_markdown(
                arm_name=arm_name,
                backbone=backbone,
                method="population_based_training",
                best_checkpoint_id=best_ckpt_id,
                total_steps=int(parent_step) + int(train_steps_spent),
                protocol=protocol,
                before_rep=before_rep,
                after_rep=after_rep,
            ),
            encoding="utf-8",
        )
        (out_dir / "run_state.json").write_text(
            json.dumps(
                {
                    "run_id": arm_name,
                    "stage": "finalized",
                    "distance_unit": "voxels",
                    "gpu_model": gpu_model,
                    "total_steps_spent": int(parent_step) + int(train_steps_spent),
                    "post_warmup_steps_spent": int(train_steps_spent),
                    "eval_calls": eval_calls,
                    "timing_stats": final_sealed["timing_stats"],
                    "best_member": best_member,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        return {
            **lineage_payload,
            "before": before_rep,
            "after_g": after_rep,
            "policy_summary": sealed_payload["policy_summary"],
        }
