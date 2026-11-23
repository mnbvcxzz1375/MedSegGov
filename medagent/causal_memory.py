"""Causal intervention memory graph and compact state/action delta extraction for MedAgent v4."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from medagent.amos_prep import AMOS_LARGE6_CLASSES, AMOS_SMALL6_CLASSES

KNOB_FAMILY_ORDER: tuple[str, ...] = (
    "sampling",
    "loss_weights",
    "lr_and_scope",
    "ssl_consistency_bcp",
    "pseudo_thresholds",
    "paradigm_knobs",
)

KNOB_FAMILIES: dict[str, tuple[str, ...]] = {
    "sampling": (
        "focus_ratio",
        "class_sampling_weights",
        "case_hardness_gamma",
        "min_patient_sampling_floor",
        "augmentation_profile",
    ),
    "loss_weights": (
        "class_loss_weights",
        "boundary_emphasis_weight",
    ),
    "lr_and_scope": (
        "trainable_scope",
        "lr_scale",
        "retain_kl_weight",
    ),
    "ssl_consistency_bcp": (
        "unlabeled_consistency_weight",
        "bcp_prob",
        "uncertainty_weight",
        "ema_decay",
    ),
    "pseudo_thresholds": ("pseudo_label_class_thresholds",),
    "paradigm_knobs": (
        "diffusion_timestep_mode",
        "prompt_bbox_jitter",
        "prompt_trust_weight",
    ),
}

SCALAR_FIELD_DEFAULTS: dict[str, Any] = {
    "focus_ratio": 0.0,
    "case_hardness_gamma": 0.0,
    "min_patient_sampling_floor": 0.2,
    "augmentation_profile": "default",
    "boundary_emphasis_weight": 0.0,
    "retain_kl_weight": 0.0,
    "trainable_scope": "all",
    "lr_scale": 1.0,
    "unlabeled_consistency_weight": 0.0,
    "bcp_prob": 0.0,
    "uncertainty_weight": 1.0,
    "ema_decay": 0.995,
    "diffusion_timestep_mode": "uniform",
    "prompt_bbox_jitter": 2,
    "prompt_trust_weight": 0.5,
}

DICT_FIELD_DEFAULTS: dict[str, float] = {
    "class_sampling_weights": 1.0,
    "class_loss_weights": 1.0,
    "pseudo_label_class_thresholds": 0.85,
}

FIELD_TO_FAMILY: dict[str, str] = {
    fname: fam for fam, fields in KNOB_FAMILIES.items() for fname in fields
}


def _to_plain_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    raise TypeError(f"Expected dict or model with model_dump/to_dict, got {type(obj).__name__}")


@dataclass
class StateSignature:
    """Compact structural signature summarizing training state for causal memory retrieval."""

    stage: str
    backbone: str
    num_classes: int
    progress_bucket: str
    macro_dice: float
    weakest_classes: list[str]
    large_small_gap: float
    mean_train_dev_gap: float
    ssl_entropy: float
    plateau_streak: int = 0
    post_rollback: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StateSignature":
        return cls(
            stage=str(data.get("stage", "adaptive_training")),
            backbone=str(data.get("backbone", "default")),
            num_classes=int(data.get("num_classes", 0)),
            progress_bucket=str(data.get("progress_bucket", "early")),
            macro_dice=float(data.get("macro_dice", 0.0)),
            weakest_classes=[str(c) for c in data.get("weakest_classes", [])],
            large_small_gap=float(data.get("large_small_gap", 0.0)),
            mean_train_dev_gap=float(data.get("mean_train_dev_gap", 0.0)),
            ssl_entropy=float(data.get("ssl_entropy", 0.0)),
            plateau_streak=int(data.get("plateau_streak", 0)),
            post_rollback=bool(data.get("post_rollback", False)),
        )


def extract_state_signature(
    obs_or_dict: Any,
    plateau_streak: int = 0,
    post_rollback: bool = False,
) -> dict[str, Any]:
    """Extract a normalized state signature dict from an ObservationPacket or dict."""
    d = _to_plain_dict(obs_or_dict)
    stage = str(d.get("stage", "adaptive_training"))
    exposure = d.get("exposure_stats") or {}
    backbone = str(exposure.get("backbone") or d.get("backbone") or "default")

    per_class = d.get("per_class_metrics") or {}
    num_classes = len(per_class) if per_class else int(d.get("num_classes", 0))

    used = float(d.get("used_optimizer_steps", 0) or 0)
    rem = float(d.get("remaining_optimizer_steps", 0) or 0)
    total = used + rem
    progress = (used / total) if total > 0.0 else 0.0
    if progress < 0.35:
        progress_bucket = "early"
    elif progress < 0.75:
        progress_bucket = "mid"
    else:
        progress_bucket = "late"

    macro_dice = round(float(d.get("macro_dice", 0.0) or 0.0), 6)

    sorted_cls = sorted(
        per_class.items(),
        key=lambda kv: (float((kv[1] or {}).get("dice", 0.0)), str(kv[0])),
    )
    weakest_classes = [str(c) for c, _ in sorted_cls[:3]]

    has_amos_large = any(c in per_class for c in AMOS_LARGE6_CLASSES)
    has_amos_small = any(c in per_class for c in AMOS_SMALL6_CLASSES)
    if has_amos_large and has_amos_small:
        l_vals = [float(per_class[c].get("dice", 0.0)) for c in AMOS_LARGE6_CLASSES if c in per_class]
        s_vals = [float(per_class[c].get("dice", 0.0)) for c in AMOS_SMALL6_CLASSES if c in per_class]
        large_small_gap = round((sum(l_vals) / len(l_vals)) - (sum(s_vals) / len(s_vals)), 6)
    elif len(sorted_cls) >= 2:
        dices = [float((v or {}).get("dice", 0.0)) for _, v in sorted_cls]
        large_small_gap = round(max(dices) - min(dices), 6)
    else:
        large_small_gap = 0.0

    gap_vals = [float(v) for v in (d.get("train_audit_vs_dev_gap") or {}).values()]
    mean_train_dev_gap = round(sum(gap_vals) / len(gap_vals), 6) if gap_vals else 0.0

    ssl_tel = d.get("ssl_telemetry") or {}
    ssl_entropy = round(float(ssl_tel.get("mean_entropy", 0.0) or 0.0), 6)

    sig = StateSignature(
        stage=stage,
        backbone=backbone,
        num_classes=num_classes,
        progress_bucket=progress_bucket,
        macro_dice=macro_dice,
        weakest_classes=weakest_classes,
        large_small_gap=large_small_gap,
        mean_train_dev_gap=mean_train_dev_gap,
        ssl_entropy=ssl_entropy,
        plateau_streak=int(plateau_streak),
        post_rollback=bool(post_rollback),
    )
    return sig.to_dict()


def compute_action_delta(
    prev_policy: dict[str, Any],
    action: dict[str, Any] | Any,
) -> tuple[dict[str, Any], list[str]]:
    """
    Compute compact non-default parameter deltas relative to `prev_policy`
    (or schema defaults when `prev_policy` is empty) and return modified knob families.
    """
    prev = _to_plain_dict(prev_policy) if prev_policy else {}
    act = _to_plain_dict(action)

    action_type = act.get("action_type")
    if action_type in ("keep_current", "stop_training"):
        return {}, []

    deltas: dict[str, Any] = {}
    modified_set: set[str] = set()

    for fname, default_val in SCALAR_FIELD_DEFAULTS.items():
        if fname not in act:
            continue
        prev_val = prev.get(fname, default_val)
        new_val = act[fname]
        changed = False
        if isinstance(default_val, str):
            changed = str(new_val) != str(prev_val)
        elif isinstance(default_val, int) and not isinstance(default_val, bool):
            changed = int(new_val) != int(prev_val)
        else:
            changed = abs(float(new_val) - float(prev_val)) > 1e-6
        if changed:
            deltas[fname] = (
                round(float(new_val), 6)
                if isinstance(default_val, float)
                else new_val
            )
            modified_set.add(FIELD_TO_FAMILY[fname])

    for fname, default_val in DICT_FIELD_DEFAULTS.items():
        if fname not in act or act[fname] is None:
            continue
        prev_map = dict(prev.get(fname) or {})
        new_map = dict(act.get(fname) or {})
        cls_changes: dict[str, float] = {}
        for cname in sorted(set(prev_map.keys()) | set(new_map.keys())):
            pv = float(prev_map.get(cname, default_val))
            nv = float(new_map.get(cname, default_val))
            if abs(nv - pv) > 1e-6:
                cls_changes[str(cname)] = round(nv, 6)
        if cls_changes:
            deltas[fname] = cls_changes
            modified_set.add(FIELD_TO_FAMILY[fname])

    modified_families = [fam for fam in KNOB_FAMILY_ORDER if fam in modified_set]
    return deltas, modified_families


@dataclass
class InterventionEdge:
    """Recorded causal edge linking pre-action state signature + intervention delta to realized outcome."""

    source_run_id: str
    episode_id: int
    state_signature: dict[str, Any]
    action_delta: dict[str, Any]
    modified_families: list[str]
    action_type: str = "update_policy"
    target_classes: list[str] = field(default_factory=list)
    protected_classes: list[str] = field(default_factory=list)
    delta_macro_dice: float = 0.0
    per_class_deltas: dict[str, float] = field(default_factory=dict)
    rollback_triggered: bool = False
    rollback_reason: str = ""
    outcome_type: str = ""
    steps_charged: int = 0
    notes: str = ""
    edge_id: str = ""

    def __post_init__(self) -> None:
        if not self.edge_id:
            if self.source_run_id:
                self.edge_id = f"{self.source_run_id}:ep{self.episode_id}"
            else:
                self.edge_id = f"edge-{uuid.uuid4().hex[:8]}"
        if not self.outcome_type:
            if self.rollback_triggered or float(self.delta_macro_dice) < -0.002:
                self.outcome_type = "rollback_or_negative_taboo"
            elif float(self.delta_macro_dice) > 0.0 and not self.rollback_triggered:
                self.outcome_type = "positive_precedent"
            else:
                self.outcome_type = "neutral"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InterventionEdge":
        return cls(
            edge_id=str(data.get("edge_id", "")),
            source_run_id=str(data.get("source_run_id", "")),
            episode_id=int(data.get("episode_id", 0)),
            state_signature=dict(data.get("state_signature", {})),
            action_delta=dict(data.get("action_delta", {})),
            modified_families=[str(x) for x in data.get("modified_families", [])],
            action_type=str(data.get("action_type", "update_policy")),
            target_classes=[str(x) for x in data.get("target_classes", [])],
            protected_classes=[str(x) for x in data.get("protected_classes", [])],
            delta_macro_dice=float(data.get("delta_macro_dice", 0.0)),
            per_class_deltas={
                str(k): float(v) for k, v in (data.get("per_class_deltas") or {}).items()
            },
            rollback_triggered=bool(data.get("rollback_triggered", False)),
            rollback_reason=str(data.get("rollback_reason", "")),
            outcome_type=str(data.get("outcome_type", "")),
            steps_charged=int(data.get("steps_charged", 0)),
            notes=str(data.get("notes", "")),
        )


class CausalMemoryGraph:
    """In-memory and JSON-serializable causal intervention graph for precedent & taboo retrieval."""

    def __init__(self, edges: list[InterventionEdge] | None = None) -> None:
        self.edges: list[InterventionEdge] = list(edges or [])

    def _has_run_episode(self, source_run_id: str, episode_id: int) -> bool:
        return any(
            e.source_run_id == source_run_id and int(e.episode_id) == int(episode_id)
            for e in self.edges
        )

    def add_edge(
        self,
        edge: InterventionEdge | None = None,
        *,
        deduplicate: bool = False,
        **kwargs: Any,
    ) -> InterventionEdge:
        """Add an InterventionEdge (or construct from kwargs), optionally deduplicating by (run_id, episode_id)."""
        if edge is None:
            item = InterventionEdge(**kwargs)
        elif isinstance(edge, dict):
            item = InterventionEdge.from_dict(edge)
        else:
            item = edge

        if deduplicate and item.source_run_id:
            for existing in self.edges:
                if existing.source_run_id == item.source_run_id and int(existing.episode_id) == int(item.episode_id):
                    return existing

        self.edges.append(item)
        return item

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "medagent_causal_memory_v4",
            "edge_count": len(self.edges),
            "edges": [e.to_dict() for e in self.edges],
        }
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "CausalMemoryGraph":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        edges = [InterventionEdge.from_dict(item) for item in data.get("edges", [])]
        return cls(edges=edges)

    @staticmethod
    def compute_similarity(
        sig_a: dict[str, Any] | StateSignature,
        sig_b: dict[str, Any] | StateSignature,
    ) -> float:
        """Compute bounded [0.0, 1.0] structural similarity between two state signatures."""
        a = _to_plain_dict(sig_a)
        b = _to_plain_dict(sig_b)

        score = 0.0

        # 1. Backbone (0.25)
        bb_a = str(a.get("backbone", "default") or "default").lower()
        bb_b = str(b.get("backbone", "default") or "default").lower()
        if bb_a == bb_b:
            score += 0.25

        # 2. Stage (0.15)
        st_a = str(a.get("stage", ""))
        st_b = str(b.get("stage", ""))
        if st_a == st_b:
            score += 0.15
        elif st_a in ("adaptive_training", "targeted_refinement") and st_b in (
            "adaptive_training",
            "targeted_refinement",
        ):
            score += 0.05

        # 3. Class cardinality compatibility (0.10)
        nc_a = int(a.get("num_classes", 0) or 0)
        nc_b = int(b.get("num_classes", 0) or 0)
        if nc_a > 0 and nc_b > 0:
            if nc_a == nc_b:
                score += 0.10
            elif max(nc_a, nc_b) > 0:
                ratio = min(nc_a, nc_b) / float(max(nc_a, nc_b))
                if ratio >= 0.7:
                    score += 0.05 * ratio
        elif nc_a == nc_b:
            score += 0.10

        # 4. Progress bucket (0.10)
        pb_order = {"early": 0, "mid": 1, "late": 2}
        pb_a = str(a.get("progress_bucket", "early"))
        pb_b = str(b.get("progress_bucket", "early"))
        if pb_a == pb_b:
            score += 0.10
        elif pb_a in pb_order and pb_b in pb_order and abs(pb_order[pb_a] - pb_order[pb_b]) == 1:
            score += 0.04

        # 5. Macro Dice proximity (0.12)
        d_a = float(a.get("macro_dice", 0.0) or 0.0)
        d_b = float(b.get("macro_dice", 0.0) or 0.0)
        score += 0.12 * max(0.0, 1.0 - abs(d_a - d_b) / 0.5)

        # 6. Weakest classes overlap (0.12)
        w_a = set(str(x) for x in (a.get("weakest_classes") or []))
        w_b = set(str(x) for x in (b.get("weakest_classes") or []))
        if w_a or w_b:
            union = w_a | w_b
            score += 0.12 * (len(w_a & w_b) / float(len(union))) if union else 0.0
        else:
            score += 0.06

        # 7. Gaps & SSL entropy proximity (0.08)
        g_a = float(a.get("mean_train_dev_gap", 0.0) or 0.0)
        g_b = float(b.get("mean_train_dev_gap", 0.0) or 0.0)
        ls_a = float(a.get("large_small_gap", 0.0) or 0.0)
        ls_b = float(b.get("large_small_gap", 0.0) or 0.0)
        e_a = float(a.get("ssl_entropy", 0.0) or 0.0)
        e_b = float(b.get("ssl_entropy", 0.0) or 0.0)
        score += 0.03 * max(0.0, 1.0 - abs(g_a - g_b) / 0.3)
        score += 0.03 * max(0.0, 1.0 - abs(ls_a - ls_b) / 0.5)
        score += 0.02 * max(0.0, 1.0 - abs(e_a - e_b) / 0.6)

        # 8. Rollback & plateau context (0.08)
        if bool(a.get("post_rollback", False)) == bool(b.get("post_rollback", False)):
            score += 0.04
        ps_a = int(a.get("plateau_streak", 0) or 0) > 0
        ps_b = int(b.get("plateau_streak", 0) or 0) > 0
        if ps_a == ps_b:
            score += 0.04

        return float(round(max(0.0, min(1.0, score)), 6))

    def retrieve_hits(
        self,
        query_sig: dict[str, Any] | StateSignature,
        top_k_pos: int = 3,
        top_k_neg: int = 3,
        min_similarity: float = 0.0,
    ) -> list[dict[str, Any]]:
        """
        Retrieve top-k positive precedents and top-k rollback/negative taboos
        ranked by state-signature similarity.
        """
        q_dict = _to_plain_dict(query_sig)
        pos_scored: list[tuple[float, float, InterventionEdge]] = []
        neg_scored: list[tuple[float, int, float, InterventionEdge]] = []

        for edge in self.edges:
            sim = self.compute_similarity(q_dict, edge.state_signature)
            if sim < float(min_similarity):
                continue
            if edge.rollback_triggered or float(edge.delta_macro_dice) < -0.002:
                neg_scored.append(
                    (
                        sim,
                        1 if edge.rollback_triggered else 0,
                        -float(edge.delta_macro_dice),
                        edge,
                    )
                )
            elif float(edge.delta_macro_dice) > 0.0 and not edge.rollback_triggered:
                pos_scored.append((sim, float(edge.delta_macro_dice), edge))

        pos_scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        neg_scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)

        hits: list[dict[str, Any]] = []
        for sim, _, edge in pos_scored[: max(0, int(top_k_pos))]:
            hits.append(self._format_hit(edge, sim, "positive_precedent"))
        for sim, _, _, edge in neg_scored[: max(0, int(top_k_neg))]:
            hits.append(self._format_hit(edge, sim, "rollback_or_negative_taboo"))
        return hits

    @staticmethod
    def _format_hit(edge: InterventionEdge, sim: float, outcome_type: str) -> dict[str, Any]:
        return {
            "edge_id": edge.edge_id,
            "outcome_type": outcome_type,
            "similarity": round(float(sim), 4),
            "source_run_id": edge.source_run_id,
            "episode_id": int(edge.episode_id),
            "backbone": str(edge.state_signature.get("backbone", "")),
            "stage": str(edge.state_signature.get("stage", "")),
            "action_type": edge.action_type,
            "modified_families": list(edge.modified_families),
            "action_delta": dict(edge.action_delta),
            "target_classes": list(edge.target_classes),
            "delta_macro_dice": round(float(edge.delta_macro_dice), 6),
            "rollback_triggered": bool(edge.rollback_triggered),
            "rollback_reason": edge.rollback_reason,
        }
