"""Bailian Token Plan OpenAI-compatible Agent client and offline decision replay planner."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from medagent.schemas import ActionProposal, ObservationPacket

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "deepseek-v4.1-flash-1017"

STAGE_TO_SKILL_DIR = {
    "prepare": "prepare-experiment",
    "baseline": "baseline-calibration",
    "adaptive_training": "adaptive-training",
    "targeted_refinement": "targeted-refinement",
    "finalized": "finalize-audit",
}


def _parse_card_frontmatter(text: str) -> dict[str, list[str]] | None:
    """Parse optional YAML frontmatter (`--- ... ---`) on a Method Card for backbones/modes/stages."""
    stripped = text.lstrip("\ufeff")
    if not stripped.startswith("---"):
        return None
    lines = stripped.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return None

    meta: dict[str, list[str]] = {}
    cur_key: str | None = None
    for raw_ln in lines[1:end_idx]:
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        if ln.startswith("- ") and cur_key is not None:
            meta.setdefault(cur_key, []).append(ln[2:].strip().strip("\"'"))
            continue
        if ":" not in ln:
            cur_key = None
            continue
        key, val = ln.split(":", 1)
        key = key.strip().lower()
        val = val.strip()
        cur_key = None
        if not val:
            meta[key] = []
            cur_key = key
        elif val.startswith("[") and val.endswith("]"):
            inner = val[1:-1].strip()
            meta[key] = (
                [x.strip().strip("\"'") for x in inner.split(",") if x.strip()]
                if inner
                else []
            )
        else:
            meta[key] = [val.strip("\"'")]
    return meta


def _include_method_card(
    card_stem: str,
    backbone: str,
    is_ssl: bool,
    dynamic_routing: bool,
    *,
    stage: str = "",
    card_text: str | None = None,
    continual_mode: bool = False,
) -> bool:
    if not dynamic_routing:
        return True

    fm = _parse_card_frontmatter(card_text) if card_text is not None else None
    bb = str(backbone or "").lower()

    if fm is not None:
        if fm.get("backbones"):
            allowed_bbs = [b.lower() for b in fm["backbones"]]
            if "all" not in allowed_bbs and "*" not in allowed_bbs:
                if not bb:
                    return False
                matched_bb = any(
                    (b == bb)
                    or (
                        b == "cnn"
                        and bb
                        in (
                            "segresnet",
                            "nnunet_resenc",
                            "nnunet_resenc_3d",
                            "umamba_3d",
                            "att_unet_r34",
                        )
                    )
                    or (b == "diffusion" and "diff" in bb)
                    or (b in ("sam", "prompt", "prompt_sam") and ("prompt" in bb or "sam" in bb))
                    or (
                        b in ("vit", "vit_ssm")
                        and any(
                            t in bb
                            for t in (
                                "swin",
                                "vit",
                                "pvt",
                                "unetr",
                                "dino",
                                "mamba",
                                "vm_unet",
                                "vmunet",
                                "ssm",
                                "primus",
                            )
                        )
                    )
                    for b in allowed_bbs
                )
                if not matched_bb:
                    return False
        if fm.get("modes"):
            allowed_modes = [m.lower() for m in fm["modes"]]
            if "all" not in allowed_modes and "*" not in allowed_modes:
                if "continual" in allowed_modes and len(allowed_modes) == 1:
                    if not continual_mode:
                        return False
                else:
                    if not (continual_mode and "continual" in allowed_modes):
                        if is_ssl and "ssl" not in allowed_modes:
                            return False
                        if (not is_ssl) and not any(m in allowed_modes for m in ("supervised", "sup")):
                            return False
        if fm.get("stages") and stage:
            allowed_stages = [s.lower() for s in fm["stages"]]
            if "all" not in allowed_stages and "*" not in allowed_stages:
                if str(stage).lower() not in allowed_stages:
                    return False
        return True

    stem = card_stem.lower()
    if stem.startswith("continual_"):
        return bool(continual_mode)
    if stem.startswith("sam_prompt"):
        return ("prompt" in bb) or ("sam" in bb)
    if stem.startswith("diffusion_timestep") or stem.startswith("medsegdiff"):
        return "diff" in bb
    if stem.startswith("ssl_") or stem.startswith("dhc_") or stem.startswith("teacher_readiness"):
        return bool(is_ssl)
    return True


def _load_card_utility_entries(extra_dir: Path) -> dict[str, dict[str, Any]]:
    """Load optional `card_utility_registry.json` from an evolved Method Cards directory."""
    reg_path = extra_dir / "card_utility_registry.json"
    if not reg_path.is_file():
        return {}
    try:
        raw = json.loads(reg_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    entries = raw.get("entries") if isinstance(raw.get("entries"), dict) else raw
    return {
        str(k): v
        for k, v in entries.items()
        if isinstance(v, dict)
    }


def _parse_fm_float(fm: dict[str, list[str]], key: str) -> float | None:
    vals = fm.get(key)
    if not vals:
        return None
    try:
        return float(vals[0])
    except (TypeError, ValueError):
        return None


def _score_evolved_card(
    card_path: Path,
    card_txt: str,
    *,
    backbone: str,
    is_ssl: bool,
    stage: str,
    reg_entries: dict[str, dict[str, Any]],
    max_seq_eligible: int,
) -> float:
    """Compute value-aware ranking `0.4 * exact_match + 0.4 * utility + 0.2 * recency`."""
    fm = _parse_card_frontmatter(card_txt) or {}
    bb = str(backbone or "").lower()
    allowed_bbs = [b.lower() for b in (fm.get("backbones") or [])]
    if bb and bb in allowed_bbs:
        bb_score = 1.0
    elif allowed_bbs and "all" not in allowed_bbs and "*" not in allowed_bbs:
        bb_score = 0.6
    else:
        bb_score = 0.3

    allowed_modes = [m.lower() for m in (fm.get("modes") or [])]
    if (is_ssl and "ssl" in allowed_modes) or (
        (not is_ssl) and any(m in allowed_modes for m in ("supervised", "sup"))
    ):
        mode_score = 1.0
    else:
        mode_score = 0.4

    allowed_stages = [s.lower() for s in (fm.get("stages") or [])]
    if stage and stage.lower() in allowed_stages:
        stage_score = 1.0
    else:
        stage_score = 0.4
    exact_match_score = (bb_score + mode_score + stage_score) / 3.0

    entry = reg_entries.get(card_path.stem) or reg_entries.get(card_path.name)
    lcb_val = _parse_fm_float(fm, "utility_lcb")
    lcb_norm = max(0.0, min(1.0, 0.5 + 5.0 * lcb_val)) if lcb_val is not None else None
    reg_util: float | None = None
    reg_adoptions = 0
    if isinstance(entry, dict) and "utility" in entry:
        try:
            reg_util = max(0.0, min(1.0, float(entry["utility"])))
            reg_adoptions = int(entry.get("adoptions", 0) or 0)
        except (TypeError, ValueError):
            reg_util = None

    if reg_util is not None and lcb_norm is not None:
        w_reg = 0.7 if reg_adoptions > 0 else 0.5
        utility_score = w_reg * reg_util + (1.0 - w_reg) * lcb_norm
    elif reg_util is not None:
        utility_score = reg_util
    elif lcb_norm is not None:
        utility_score = lcb_norm
    else:
        utility_score = 0.5

    seq_val = _parse_fm_float(fm, "last_seen_seq")
    seq_int = max(0, int(round(seq_val))) if seq_val is not None else 0
    if max_seq_eligible > 0:
        recency_score = max(0.0, min(1.0, float(seq_int) / float(max_seq_eligible)))
    else:
        recency_score = 0.5

    return 0.4 * exact_match_score + 0.4 * utility_score + 0.2 * recency_score


def _fallback_skills_root(skills_root: str | Path) -> Path:
    """Resolve `skills_root` with automatic fallback to bundled `medseggov.assets.skills`."""
    raw = str(skills_root or "").strip()
    root = Path(raw) if raw else Path("skills")
    if root.is_dir():
        return root
    if not raw or raw == "skills":
        try:
            from medseggov.resources import get_skills_dir

            resolved = get_skills_dir()
            if resolved.is_dir():
                return resolved
        except Exception:
            pass
    return root


def load_skill_context(
    skills_root: str | Path,
    stage: str,
    *,
    backbone: str = "",
    is_ssl: bool = True,
    dynamic_routing: bool = False,
    continual_mode: bool = False,
    extra_method_cards_dir: str | Path | None = None,
    max_evolved_cards: int | None = None,
) -> tuple[str, str]:
    """Load the active stage SKILL.md and (optionally backbone/SSL/stage-routed) method cards, returning (text, sha256)."""
    root = _fallback_skills_root(skills_root)
    parts: list[str] = []
    skill_dir = STAGE_TO_SKILL_DIR.get(stage, "adaptive-training")
    skill_file = root / skill_dir / "SKILL.md"
    if skill_file.exists():
        parts.append(f"=== STAGE SKILL ({skill_dir}) ===\n" + skill_file.read_text(encoding="utf-8"))

    cards_dir = root / "method_cards"
    if cards_dir.exists():
        for card in sorted(cards_dir.glob("*.md")):
            card_txt = card.read_text(encoding="utf-8")
            if _include_method_card(
                card.stem,
                backbone=backbone,
                is_ssl=is_ssl,
                dynamic_routing=dynamic_routing,
                stage=stage,
                card_text=card_txt,
                continual_mode=continual_mode,
            ):
                parts.append(f"=== METHOD CARD ({card.stem}) ===\n" + card_txt)

    if extra_method_cards_dir is not None:
        extra_dir = Path(extra_method_cards_dir)
        if extra_dir.is_dir() and (not cards_dir.exists() or extra_dir.resolve() != cards_dir.resolve()):
            if max_evolved_cards is None:
                for card in sorted(extra_dir.glob("*.md")):
                    card_txt = card.read_text(encoding="utf-8")
                    if _include_method_card(
                        card.stem,
                        backbone=backbone,
                        is_ssl=is_ssl,
                        dynamic_routing=dynamic_routing,
                        stage=stage,
                        card_text=card_txt,
                        continual_mode=continual_mode,
                    ):
                        parts.append(f"=== EVOLVED METHOD CARD ({card.stem}) ===\n" + card_txt)
            else:
                reg_entries = _load_card_utility_entries(extra_dir)
                eligible_cards: list[tuple[Path, str, int]] = []
                for card in sorted(extra_dir.glob("*.md")):
                    card_txt = card.read_text(encoding="utf-8")
                    if not _include_method_card(
                        card.stem,
                        backbone=backbone,
                        is_ssl=is_ssl,
                        dynamic_routing=True,
                        stage=stage,
                        card_text=card_txt,
                        continual_mode=continual_mode,
                    ):
                        continue
                    reg_entry = reg_entries.get(card.stem) or reg_entries.get(card.name)
                    if (
                        isinstance(reg_entry, dict)
                        and str(reg_entry.get("status", "")).upper() == "DEPRECATED"
                    ):
                        continue
                    fm = _parse_card_frontmatter(card_txt) or {}
                    seq_val = _parse_fm_float(fm, "last_seen_seq")
                    seq_int = max(0, int(round(seq_val))) if seq_val is not None else 0
                    eligible_cards.append((card, card_txt, seq_int))

                max_seq_eligible = max((seq for _, _, seq in eligible_cards), default=0)
                scored_cards = [
                    (
                        _score_evolved_card(
                            card,
                            card_txt,
                            backbone=backbone,
                            is_ssl=is_ssl,
                            stage=stage,
                            reg_entries=reg_entries,
                            max_seq_eligible=max_seq_eligible,
                        ),
                        card,
                        card_txt,
                    )
                    for card, card_txt, _ in eligible_cards
                ]
                scored_cards.sort(key=lambda item: (-item[0], item[1].name))
                cap = max(0, int(max_evolved_cards))
                for _, card, card_txt in scored_cards[:cap]:
                    parts.append(f"=== EVOLVED METHOD CARD ({card.stem}) ===\n" + card_txt)

    combined = "\n\n".join(parts)
    digest = hashlib.sha256(combined.encode("utf-8")).hexdigest()
    return combined, digest


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text


def _compact_floats(obj: Any, ndigits: int = 4) -> Any:
    """Recursively round floats to keep 15-class observation prompts compact."""
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, dict):
        return {k: _compact_floats(v, ndigits=ndigits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_compact_floats(v, ndigits=ndigits) for v in obj]
    return obj


class BailianAgentClient:
    """Calls Bailian Token Plan OpenAI-compatible endpoint with strict schema validation and replay logging."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        api_key_env: str = "MEDAGENT_API_KEY",
        skills_root: str | Path = "skills",
        replay_log_path: str | Path | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.2,
        timeout_seconds: float = 90.0,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 3,
        dynamic_card_routing: bool = False,
        enable_single_turn_debate: bool = False,
        reasoning_effort: str | None = None,
        continual_mode: bool = False,
        extra_method_cards_dir: str | Path | None = None,
        max_evolved_cards: int | None = None,
    ) -> None:
        resolved_base_url = base_url
        if resolved_base_url == DEFAULT_BASE_URL:
            env_url = os.environ.get("MEDAGENT_BASE_URL", "").strip()
            if env_url:
                resolved_base_url = env_url
        resolved_model = model
        if resolved_model == DEFAULT_MODEL:
            env_model = os.environ.get("MEDAGENT_MODEL", "").strip()
            if env_model:
                resolved_model = env_model

        self.base_url = resolved_base_url.rstrip("/")
        self.model = resolved_model
        self._api_key = api_key
        self.api_key_env = api_key_env
        self.skills_root = _fallback_skills_root(skills_root)
        self.replay_log_path = Path(replay_log_path) if replay_log_path else None
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.transport = transport
        self.max_retries = max(1, int(max_retries))
        self.dynamic_card_routing = bool(dynamic_card_routing)
        self.enable_single_turn_debate = bool(enable_single_turn_debate)
        self.reasoning_effort = (
            reasoning_effort.strip()
            if isinstance(reasoning_effort, str) and reasoning_effort.strip()
            else None
        )
        self.continual_mode = bool(continual_mode)
        self.extra_method_cards_dir: Path | None = (
            Path(extra_method_cards_dir) if extra_method_cards_dir is not None else None
        )
        self.max_evolved_cards: int | None = (
            max(0, int(max_evolved_cards)) if max_evolved_cards is not None else None
        )

    def _is_local_endpoint(self) -> bool:
        host = (urlparse(self.base_url).hostname or "").lower()
        return host in ("localhost", "127.0.0.1", "::1")

    def _resolve_api_key(self) -> str:
        key = self._api_key or os.environ.get(self.api_key_env, "")
        if not key and self._is_local_endpoint():
            return "EMPTY"
        if not key:
            raise RuntimeError(
                f"Missing API key: set environment variable '{self.api_key_env}' "
                "or Colab Secret before calling BailianAgentClient."
            )
        return key

    def _should_disable_env_proxy(self) -> bool:
        if ".aliyuncs.com" not in self.base_url.lower() and not self._is_local_endpoint():
            return False
        return os.environ.get("MEDAGENT_FORCE_PROXY", "").strip() != "1"

    def build_messages(self, obs: ObservationPacket, protocol_id: str) -> tuple[list[dict[str, str]], str]:
        active_policy = getattr(obs, "active_policy", None)
        active_ssl_enabled = (
            active_policy.get("ssl_enabled")
            if isinstance(active_policy, dict)
            else getattr(active_policy, "ssl_enabled", False)
        )
        exposure = obs.exposure_stats or {}
        is_ssl = (
            bool(obs.ssl_telemetry)
            or ("ssl" in protocol_id.lower())
            or bool(active_ssl_enabled)
            or bool(exposure.get("is_ssl") or exposure.get("ssl_enabled"))
            or any(
                tok in str(obs.run_id or "").lower()
                for tok in ("_ssl", "ssl_", "sota_agent", "fixed_sota", "_counterfactual_v6", "_labelfree_v6")
            )
        )
        is_multiorgan = len(obs.per_class_metrics) > 5
        active_continual = (
            active_policy.get("continual_mode")
            if isinstance(active_policy, dict)
            else getattr(active_policy, "continual_mode", False)
        )
        is_continual = bool(
            self.continual_mode
            or exposure.get("continual_mode")
            or (exposure.get("continual_old_num_classes") is not None)
            or active_continual
            or ("continual" in str(obs.run_id or "").lower())
            or ("continual" in str(protocol_id or "").lower())
            or ("8to15" in str(protocol_id or "").lower())
        )
        backbone = str(exposure.get("backbone", "") or "")
        skill_text, skill_hash = load_skill_context(
            self.skills_root,
            obs.stage,
            backbone=backbone,
            is_ssl=is_ssl,
            dynamic_routing=self.dynamic_card_routing,
            continual_mode=is_continual,
            extra_method_cards_dir=self.extra_method_cards_dir,
            max_evolved_cards=self.max_evolved_cards,
        )
        schema_json = json.dumps(ActionProposal.model_json_schema(), ensure_ascii=False, separators=(",", ":"))
        system_prompt = (
            "You are the MedAgent outer training strategist. "
            "Follow the active Stage Skill and Method Cards strictly. "
            "Never suggest modifying evaluation metrics, data splits, or accessing sealed_test. "
            "If evidence is insufficient, return action_type='keep_current'. "
            "Keep diagnosis.facts to 3-4 concise items (<=140 chars each) and hypothesis <=2 sentences "
            "so the JSON response stays compact within max_tokens. "
            "You MUST output a single valid JSON object matching the ActionProposal schema below.\n\n"
            f"{skill_text}\n\n"
            f"=== ACTION PROPOSAL JSON SCHEMA ===\n{schema_json}"
        )

        ssl_instruction = ""
        if is_ssl:
            post_warmup_ssl_rule = (
                " When observation.ssl_telemetry is empty right after supervised warmup on an SSL-active arm "
                "(active_policy.ssl_enabled=true), keep or initialize SSL immediately "
                "(unlabeled_consistency_weight in [0.40, 0.55], bcp_prob in [0.40, 0.50]) — "
                "NEVER zero out unlabeled_consistency_weight or bcp_prob."
            )
            if is_multiorgan:
                ssl_instruction = (
                    " Multi-organ DHC SSL rules (15 classes): inspect observation.ssl_telemetry "
                    "(pass_rate_by_class, pred_voxel_share_by_class, mean_entropy, mean_sup_loss, mean_ssl_loss) "
                    "and observation.train_audit_vs_dev_gap. "
                    "Prefer action_type='keep_current' whenever control_dev Macro Dice is climbing steadily "
                    "without protected-organ degradation or collapsed classes; intervene with update_policy "
                    "only on plateaus, rollback recovery, or specific starved small-organ bottlenecks. "
                    "Use conservative bounds: unlabeled_consistency_weight in [0.35, 0.75], "
                    "bcp_prob in [0.4, 0.6], uncertainty_weight in [0.5, 2.0] (default 1.0), "
                    "ema_decay in [0.99, 0.999] (default 0.995), "
                    "pseudo_label_class_thresholds >= 0.72 (use 0.72-0.82 for starved weak organs and >= 0.85 "
                    "for strong/protected organs), class_loss_weights in [0.9, 1.5], "
                    "class_sampling_weights in [1.0, 1.8], and boundary_emphasis_weight <= 0.15. "
                    "Do not escalate spatial distortion merely because train_audit_vs_dev_gap > 0.12; "
                    "recommend 'default' or 'light_spatial' augmentation when Macro Dice is climbing. "
                    "Keep high-Dice organs at weight=1.0 and threshold>=0.85; "
                    "for compactness, you may omit unchanged default-1.0/0.85 classes from dicts."
                    + post_warmup_ssl_rule
                )
            else:
                ssl_instruction = (
                    " Semi-supervised (few-label SSL) rules: inspect observation.ssl_telemetry "
                    "(pass_rate_by_class, pred_voxel_share_by_class, mean_entropy, mean_sup_loss, mean_ssl_loss) "
                    "and observation.train_audit_vs_dev_gap (positive gap signals labeled-set overfitting). "
                    "Set unlabeled_consistency_weight in [0.25, 1.5], bcp_prob in [0.3, 0.8] (default 0.5), "
                    "uncertainty_weight in [0.5, 2.0] (default 1.0), ema_decay in [0.99, 0.999] (default 0.995), "
                    "and pseudo_label_class_thresholds per class in [0.60, 0.90] (lower 0.60-0.78 for weak/starved "
                    "classes with low dev Dice or low pass_rate/pred_voxel_share; keep 0.85-0.90 for strong classes to prevent "
                    "confirmation bias). When mean train_audit_vs_dev_gap > 0.12, set case_hardness_gamma=0.0, use "
                    "'strong_spatial' augmentation, and leverage BCP/unlabeled consistency instead of repeating few labeled cases."
                    + post_warmup_ssl_rule
                )
        elif is_multiorgan:
            ssl_instruction = (
                " Multi-organ DHC rule (15 classes): focus sampling/loss weights on the "
                "weakest/starved small organs while keeping high-Dice organs at weight=1.0; "
                "for compactness, you may omit unchanged default-1.0 classes from dicts."
            )
        bb_low = backbone.lower()
        if "diff" in bb_low:
            ssl_instruction += (
                f" Paradigm rule ({backbone}): set diffusion_timestep_mode='high_noise_topology' early when coarse layout "
                "is weak, and switch to 'low_noise_boundary' later or when boundary errors dominate."
            )
        elif "prompt" in bb_low or "sam" in bb_low:
            ssl_instruction += (
                f" Paradigm rule ({backbone}): keep prompt_trust_weight in [0.45, 0.70] "
                "(annealing prompt_trust_weight from 0.70 down to 0.45 and prompt_bbox_jitter from 6 down to 2 "
                "as training progresses) so image features generalize without oracle prompts."
            )

        debate_instruction = ""
        has_causal = bool(obs.causal_memory_hits)
        has_organ = bool(obs.organ_conflict_warnings)
        if self.enable_single_turn_debate or has_causal or has_organ:
            refs: list[str] = []
            if has_causal:
                refs.append(
                    f"observation.causal_memory_hits ({len(obs.causal_memory_hits)} hits: "
                    "reuse positive_precedent strategies and avoid rollback_or_negative_taboo pitfalls)"
                )
            if has_organ:
                refs.append(
                    f"observation.organ_conflict_warnings ({len(obs.organ_conflict_warnings)} warnings: "
                    "protect adjacent organs against boundary spillover)"
                )
            ref_str = "; ".join(refs) if refs else "observation metrics, history_summary, and protected_classes"
            debate_instruction = (
                " Single-turn structured deliberation (Proposer -> Critic -> Integrator): "
                "(1) Proposer: nominate weak target classes and candidate policy adjustments; "
                f"(2) Critic: audit {ref_str} for rollback, confirmation-bias, or spillover risks; "
                "(3) Integrator: output one bounded, trust-region-safe ActionProposal JSON."
            )

        gap_vals = [float(v) for v in (obs.train_audit_vs_dev_gap or {}).values()]
        mean_train_dev_gap = (sum(gap_vals) / len(gap_vals)) if gap_vals else 0.0
        overfit_alert_note = ""
        if (not is_multiorgan) and gap_vals and mean_train_dev_gap >= 0.15:
            overfit_alert_note = (
                " CRITICAL OVERFIT ALERT (mean train_audit_vs_dev_gap >= 0.15): "
                "pretrained encoder overfitting detected; set trainable_scope='decoder_and_heads' "
                "(or 'last_encoder_and_decoder') and lr_scale <= 0.7 to freeze/protect encoder "
                "representations while increasing strong_spatial/SSL consistency."
            )

        if is_continual:
            stage_scope_rule = (
                "Stage rules (CONTINUAL NEW-ORGAN GOVERNANCE): "
                "when stage == 'adaptive_training' (Stage 1 plasticity-stability warm-start), "
                "set trainable_scope to 'adapter_and_heads' (or 'decoder_and_heads'), "
                "keep retain_kl_weight high in [0.50, 0.90] (strictly <= 1.0 schema max), and list all previously learned old organs in diagnosis.protected_classes; "
                "when stage == 'targeted_refinement' (Stage 2 joint adaptation), you may set trainable_scope='all' "
                "(or 'last_encoder_and_decoder') with moderate lr_scale in [0.4, 0.7] and retain_kl_weight in [0.20, 0.50], "
                "and inspect organ_graph_warnings to guard anatomical neighbors of new organs via protected_classes "
                "(if any old organ drops, revert to 'adapter_and_heads' and increase retain_kl_weight up to 0.90). "
            )
            stage2_rule = ""
        else:
            stage_scope_rule = (
                "Stage rules: when stage == 'adaptive_training', retain_kl_weight=0.0 and "
                "trainable_scope defaults to 'all' unless CRITICAL OVERFIT ALERT triggers "
                "('decoder_and_heads' or 'last_encoder_and_decoder'); "
                if overfit_alert_note
                else "Stage rules: when stage == 'adaptive_training', trainable_scope MUST be 'all' and retain_kl_weight=0.0; "
            )
            stage2_rule = (
                "when stage == 'targeted_refinement', do NOT use action_type='enter_refinement' "
                "(use 'update_policy' or 'keep_current'; trainable_scope may be 'last_encoder_and_decoder', "
                "'decoder_and_heads', or 'all'; prefer 'last_encoder_and_decoder' with lr_scale in [0.5, 0.8] "
                "and retain_kl_weight in [0.05, 0.25] when boundary/representation refinement is needed). "
            )

        user_payload = {
            "instruction": (
                "Analyze the ObservationPacket and propose the next bounded training action. "
                f"Must echo run_id='{obs.run_id}', episode_id={obs.episode_id}, "
                f"expected_state_version={obs.state_version}, "
                f"parent_checkpoint_id='{obs.current_checkpoint_id}', "
                f"evaluation_protocol_id='{protocol_id}'. "
                + stage_scope_rule
                + stage2_rule
                + "Step-alignment rules: while observation.remaining_optimizer_steps > 0, NEVER output "
                "action_type='stop_training'; while stage == 'adaptive_training' and "
                "observation.remaining_optimizer_steps > 500, NEVER output action_type='enter_refinement' "
                "(use 'update_policy' or 'keep_current'). Always include at least one fact in diagnosis.facts."
                + ssl_instruction
                + overfit_alert_note
                + debate_instruction
            ),
            "observation": _compact_floats(obs.model_dump(), ndigits=4),
        }
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, separators=(",", ":"))},
        ]
        return messages, skill_hash

    def _post_chat_completions(
        self,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> dict[str, Any]:
        disable_proxy = self._should_disable_env_proxy()
        if self.transport is not None:
            with httpx.Client(
                timeout=self.timeout_seconds,
                transport=self.transport,
                trust_env=not disable_proxy,
            ) as client:
                resp = client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                resp.raise_for_status()
                return resp.json()

        primary_trust_env = not disable_proxy
        try:
            with httpx.Client(timeout=self.timeout_seconds, trust_env=primary_trust_env) as client:
                resp = client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                resp.raise_for_status()
                return resp.json()
        except httpx.RequestError:
            if not primary_trust_env:
                # Direct connection failed (e.g. environment requires proxy): fall back to proxy env once
                with httpx.Client(timeout=self.timeout_seconds, trust_env=True) as client:
                    resp = client.post(
                        f"{self.base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                    resp.raise_for_status()
                    return resp.json()
            raise

    def propose(self, obs: ObservationPacket, protocol_id: str) -> ActionProposal:
        api_key = self._resolve_api_key()
        base_messages, skill_hash = self.build_messages(obs, protocol_id)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        max_attempts = self.max_retries
        attempt_messages = list(base_messages)
        last_exc: Exception | None = None

        for attempt in range(max_attempts):
            payload = {
                "model": self.model,
                "messages": attempt_messages,
                "response_format": {"type": "json_object"},
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
            }
            if self.reasoning_effort is not None:
                payload["reasoning_effort"] = self.reasoning_effort
            raw_content = ""
            reasoning_content = ""
            data: dict[str, Any] = {}
            try:
                data = self._post_chat_completions(payload, headers)
                choice_msg = data["choices"][0]["message"]
                raw_content = choice_msg.get("content") or ""
                reasoning_content = choice_msg.get("reasoning_content") or ""
                parsed = json.loads(_strip_json_fences(raw_content))
                action = ActionProposal.model_validate(parsed)
                if self.replay_log_path is not None:
                    self._append_replay_record(
                        obs=obs,
                        skill_hash=skill_hash,
                        reasoning_content=reasoning_content,
                        raw_content=raw_content,
                        action=action,
                        usage=data.get("usage", {}),
                    )
                return action
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt + 1 >= max_attempts:
                    raise
                if self.transport is None:
                    time.sleep(1.5 * (attempt + 1))
            except Exception as exc:
                # JSON truncation, missing keys, or Pydantic ValidationError: retry with concise reminder
                last_exc = exc
                if attempt + 1 >= max_attempts:
                    raise
                reminder = (
                    f"Previous response failed JSON/ActionProposal validation "
                    f"({type(exc).__name__}: {str(exc)[:220]}). "
                    "Output ONLY a single compact valid JSON object matching ActionProposal; "
                    "keep diagnosis concise (<=3 short facts) so JSON is not truncated."
                )
                attempt_messages = list(base_messages)
                if raw_content:
                    attempt_messages.append({"role": "assistant", "content": raw_content[:400]})
                attempt_messages.append({"role": "user", "content": reminder})

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("BailianAgentClient.propose exhausted retries without result")

    def _append_replay_record(
        self,
        obs: ObservationPacket,
        skill_hash: str,
        reasoning_content: str,
        raw_content: str,
        action: ActionProposal,
        usage: dict[str, Any],
    ) -> None:
        assert self.replay_log_path is not None
        self.replay_log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": self.model,
            "skill_sha256": skill_hash,
            "episode_id": obs.episode_id,
            "state_version": obs.state_version,
            "observation": obs.model_dump(),
            "reasoning_content": reasoning_content,
            "raw_content": raw_content,
            "action": action.model_dump(),
            "usage": usage,
        }
        with self.replay_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


class ReplayPlanner:
    """Offline deterministic planner replaying recorded ActionProposals without network/API calls."""

    def __init__(self, replay_log_path: str | Path) -> None:
        self._by_episode: dict[int, ActionProposal] = {}
        path = Path(replay_log_path)
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            ep = int(item["episode_id"])
            self._by_episode[ep] = ActionProposal.model_validate(item["action"])

    def propose(self, obs: ObservationPacket, protocol_id: str) -> ActionProposal:
        del protocol_id
        if obs.episode_id not in self._by_episode:
            raise KeyError(f"No recorded decision found for episode_id={obs.episode_id}")
        return self._by_episode[obs.episode_id]
