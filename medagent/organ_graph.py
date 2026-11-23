"""Anatomical organ spatial adjacency graph and boundary-spillover conflict guardrails for MedAgent v4."""

from __future__ import annotations

from typing import Any, Sequence


def _build_symmetric_adjacency(pairs: Sequence[tuple[str, str]]) -> dict[str, tuple[str, ...]]:
    adj: dict[str, list[str]] = {}
    for a, b in pairs:
        if a == b:
            continue
        adj.setdefault(a, [])
        adj.setdefault(b, [])
        if b not in adj[a]:
            adj[a].append(b)
        if a not in adj[b]:
            adj[b].append(a)
    return {k: tuple(v) for k, v in adj.items()}


AMOS_ADJACENCY_PAIRS: tuple[tuple[str, str], ...] = (
    # Small/hard abdominal organs <-> Large/vascular neighbors
    ("RightAdrenal", "Liver"),
    ("RightAdrenal", "RightKidney"),
    ("RightAdrenal", "Postcava"),
    ("LeftAdrenal", "LeftKidney"),
    ("LeftAdrenal", "Spleen"),
    ("LeftAdrenal", "Stomach"),
    ("LeftAdrenal", "Aorta"),
    ("Gallbladder", "Liver"),
    ("Gallbladder", "Duodenum"),
    ("Pancreas", "Stomach"),
    ("Pancreas", "Duodenum"),
    ("Pancreas", "Spleen"),
    ("Pancreas", "Aorta"),
    ("Pancreas", "Postcava"),
    ("Esophagus", "Aorta"),
    ("Esophagus", "Stomach"),
    ("Esophagus", "Liver"),
    ("Duodenum", "Stomach"),
    ("Duodenum", "Liver"),
    ("Duodenum", "RightKidney"),
    ("Prostate_Uterus", "Bladder"),
    # Additional adjacent major abdominal structures
    ("Liver", "Stomach"),
    ("Liver", "Postcava"),
    ("Spleen", "LeftKidney"),
    ("Spleen", "Stomach"),
    ("Aorta", "Postcava"),
    ("Aorta", "LeftKidney"),
    ("RightKidney", "Postcava"),
)

WORD16_EXTRA_PAIRS: tuple[tuple[str, str], ...] = (
    ("Colon", "Duodenum"),
    ("Colon", "Stomach"),
    ("Colon", "Liver"),
    ("Colon", "RightKidney"),
    ("Colon", "LeftKidney"),
    ("Colon", "Spleen"),
    ("Intestine", "Duodenum"),
    ("Intestine", "Colon"),
    ("Intestine", "Bladder"),
    ("Rectum", "Bladder"),
    ("Rectum", "Prostate_Uterus"),
    ("Adrenal_R", "Liver"),
    ("Adrenal_R", "RightKidney"),
    ("Adrenal_L", "LeftKidney"),
    ("Adrenal_L", "Spleen"),
)

ACDC_ADJACENCY_PAIRS: tuple[tuple[str, str], ...] = (
    ("RV", "MLV"),
    ("MLV", "LVC"),
)

AMOS_ORGAN_ADJACENCY: dict[str, tuple[str, ...]] = _build_symmetric_adjacency(AMOS_ADJACENCY_PAIRS)
WORD16_ORGAN_ADJACENCY: dict[str, tuple[str, ...]] = _build_symmetric_adjacency(
    AMOS_ADJACENCY_PAIRS + WORD16_EXTRA_PAIRS
)
ACDC_ORGAN_ADJACENCY: dict[str, tuple[str, ...]] = _build_symmetric_adjacency(ACDC_ADJACENCY_PAIRS)


class OrganAdjacencyGraph:
    """Anatomical adjacency graph predicting boundary spillover against protected organs."""

    def __init__(self, adjacency: dict[str, Sequence[str]] | None = None) -> None:
        if adjacency is None:
            merged: dict[str, list[str]] = {}
            for tbl in (WORD16_ORGAN_ADJACENCY, ACDC_ORGAN_ADJACENCY):
                for organ, neighbors in tbl.items():
                    bucket = merged.setdefault(organ, [])
                    for nb in neighbors:
                        if nb not in bucket:
                            bucket.append(nb)
            self.adjacency: dict[str, tuple[str, ...]] = {
                k: tuple(v) for k, v in merged.items()
            }
        else:
            self.adjacency = {str(k): tuple(str(n) for n in v) for k, v in adjacency.items()}

    @classmethod
    def for_classes(cls, class_names: Sequence[str]) -> "OrganAdjacencyGraph":
        cls_set = set(str(c) for c in class_names)
        if cls_set & {"RV", "MLV", "LVC"}:
            return cls(ACDC_ORGAN_ADJACENCY)
        if cls_set & {"Colon", "Intestine", "Rectum"}:
            return cls(WORD16_ORGAN_ADJACENCY)
        return cls(AMOS_ORGAN_ADJACENCY)

    def get_neighbors(self, organ: str) -> list[str]:
        return list(self.adjacency.get(str(organ), ()))

    def get_conflicting_protected(
        self,
        target_organ: str,
        protected_classes: Sequence[str],
    ) -> list[str]:
        prot_set = {str(p) for p in protected_classes}
        return [
            nb
            for nb in self.get_neighbors(target_organ)
            if nb in prot_set and nb != str(target_organ)
        ]

    def build_warnings(
        self,
        per_class_metrics: dict[str, dict[str, float]],
        spatial_breakdown: dict[str, dict[str, float]] | None,
        protected_classes: Sequence[str],
        top_k_weak: int = 4,
    ) -> list[dict[str, Any]]:
        if not per_class_metrics or not protected_classes or top_k_weak <= 0:
            return []

        prot_set = {str(p) for p in protected_classes}
        sorted_all = sorted(
            per_class_metrics.items(),
            key=lambda kv: (float((kv[1] or {}).get("dice", 0.0)), str(kv[0])),
        )
        non_protected = [(c, stats) for c, stats in sorted_all if c not in prot_set]
        candidates = non_protected if non_protected else sorted_all
        candidates = candidates[: int(top_k_weak)]

        sp_map = spatial_breakdown or {}
        warnings: list[dict[str, Any]] = []
        for target_cls, stats in candidates:
            target_dice = float((stats or {}).get("dice", 0.0))
            if target_dice >= 0.98:
                continue
            adj_protected = self.get_conflicting_protected(target_cls, protected_classes)
            if not adj_protected:
                continue

            sp = sp_map.get(target_cls) or {}
            bfp = float(sp.get("boundary_fp_ratio", 0.0))
            bfn = float(sp.get("boundary_fn_ratio", 0.0))
            neighbor_bfp = max(
                (float((sp_map.get(nb) or {}).get("boundary_fp_ratio", 0.0)) for nb in adj_protected),
                default=0.0,
            )
            high_risk = (
                len(adj_protected) >= 2
                or target_dice < 0.40
                or bfp > 0.35
                or neighbor_bfp > 0.30
            )
            conflict_risk = "high" if high_risk else "moderate"

            cap_loss = 1.8 if bfp > 0.30 else 2.0
            advice = (
                f"Boosting weak class {target_cls} (Dice={target_dice:.3f}) risks boundary spillover "
                f"into adjacent protected organ(s) {adj_protected}; cap {target_cls} "
                f"class_loss_weight<={cap_loss:.1f} and class_sampling_weights<=3.0, keep protected "
                f"weights=1.0 & pseudo thresholds>=0.85, and keep boundary_emphasis_weight<=0.35"
                + (" (boundary_fn dominant)." if bfn > bfp else " to limit FP spillover.")
            )
            warnings.append(
                {
                    "target_class": str(target_cls),
                    "target_dice": round(target_dice, 4),
                    "adjacent_protected_classes": adj_protected,
                    "boundary_fp_ratio": round(bfp, 4),
                    "boundary_fn_ratio": round(bfn, 4),
                    "conflict_risk": conflict_risk,
                    "guardrail_advice": advice,
                }
            )
        return warnings


_DEFAULT_ORGAN_GRAPH = OrganAdjacencyGraph()


def build_organ_conflict_warnings(
    per_class_metrics: dict[str, dict[str, float]],
    spatial_breakdown: dict[str, dict[str, float]] | None,
    protected_classes: Sequence[str],
    top_k_weak: int = 4,
    graph: OrganAdjacencyGraph | None = None,
) -> list[dict[str, Any]]:
    """Flag weak candidate target classes bordering `protected_classes` with concrete guardrail advice."""
    active_graph = graph if graph is not None else _DEFAULT_ORGAN_GRAPH
    return active_graph.build_warnings(
        per_class_metrics=per_class_metrics,
        spatial_breakdown=spatial_breakdown,
        protected_classes=protected_classes,
        top_k_weak=top_k_weak,
    )
