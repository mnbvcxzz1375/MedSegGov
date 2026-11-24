"""Comprehensive unit and integration tests for MedAgent v4.1 Wave 1:
- Mathematical Fast-Medium-Slow Self-Evolution Engine (medagent/evolution.py)
- nnU-Net v2 Static Auto-Planning 70%/30% (medagent/fingerprint.py)
- Dev-Fitted Connected-Component Postprocessing (medagent/postprocess.py + runner.py)
- Surgical nnU-Net Base Enhancements in Monai3DTrainerAdapter
- YAML Frontmatter Routing (llm_agent.py) & CLI (plan, train, --planner distilled, --postprocess)
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
from pathlib import Path
import shutil
from typing import Any

import nibabel as nib
import numpy as np
import pytest
import torch

from medagent.ablation_suite import verify_replay_logs
from medagent.adapters.base import BaseTrainerAdapter
from medagent.adapters.monai_3d_adapter import (
    _GAUSSIAN_WEIGHT_CACHE,
    Monai3DTrainerAdapter,
    _apply_3d_augmentation,
    _gaussian_weight_3d,
    _sliding_window_predict_fallback,
)
from medagent.cli import main as cli_main
from medagent.evolution import (
    CausalExperienceStore,
    DistilledGraphPlanner,
    EvolvingSkillTemplate,
    SkillGatekeeper,
    SkillReflector,
    StateVectorizer,
    abstract_action_to_template,
    compute_detrended_utility,
    estimate_baseline_gain,
    explain_detrended_utility,
    instantiate_template_for_obs,
)
from medagent.fingerprint import (
    generate_paradigm_aware_plan,
    load_nnunet_raw_as_generic_manifest,
    scan_dataset_fingerprint,
)
from medagent.generic_dataset import GenericVolumeDataset, load_generic_manifest
from medagent.llm_agent import load_skill_context
from medagent.nnunet_adapter import PolicyRuntimeConfig
from medagent.postprocess import (
    PostProcessPolicy,
    apply_postprocessing_to_pred,
    fit_postprocessing_on_control_dev,
    keep_largest_connected_component,
)
from medagent.runner import run_final_sealed_audit, run_medagent_experiment
from medagent.schemas import (
    ActionProposal,
    DiagnosisBlock,
    EvaluationProtocol,
    ObservationPacket,
    ProvenanceManifest,
    StageAndBudgetPolicy,
)
from medagent.self_improve import validate_method_card_file

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_obs(
    *,
    run_id: str = "r1",
    episode_id: int = 1,
    stage: str = "adaptive_training",
    backbone: str = "segresnet",
    used_steps: int = 400,
    rem_steps: int = 600,
    macro_dice: float = 0.55,
    per_class: dict[str, float] | None = None,
    trends: dict[str, float] | None = None,
    gaps: dict[str, float] | None = None,
    is_ssl: bool = True,
    mean_entropy: float = 0.35,
    shares: dict[str, float] | None = None,
    history_summary: list[dict[str, Any]] | None = None,
) -> ObservationPacket:
    cls_map = per_class or {"RV": 0.40, "MLV": 0.65, "LVC": 0.88}
    return ObservationPacket(
        run_id=run_id,
        episode_id=episode_id,
        state_version=0,
        stage=stage,  # type: ignore[arg-type]
        used_optimizer_steps=used_steps,
        remaining_optimizer_steps=rem_steps,
        gpu_model="CPU",
        current_checkpoint_id=f"ckpt_{episode_id}",
        ref_checkpoint_id="ckpt_0",
        best_checkpoint_id=f"ckpt_{episode_id}",
        macro_dice=macro_dice,
        per_class_metrics={c: {"dice": v} for c, v in cls_map.items()},
        class_trends=trends or {c: 0.0 for c in cls_map},
        train_audit_vs_dev_gap=gaps or {c: 0.05 for c in cls_map},
        spatial_error_breakdown={
            c: {"boundary_fn_ratio": 0.5, "boundary_fp_ratio": 0.2} for c in cls_map
        },
        exposure_stats={"backbone": backbone},
        ssl_telemetry=(
            {
                "ssl_enabled": True,
                "mean_entropy": mean_entropy,
                "pred_voxel_share_by_class": shares
                or {c: 0.01 * (idx + 1) for idx, c in enumerate(cls_map)},
            }
            if is_ssl
            else {}
        ),
        history_summary=history_summary or [],
    )


def _create_synthetic_nnunet_raw_v2(
    root: Path,
    *,
    num_cases: int = 6,
    in_channels: int = 2,
    shape: tuple[int, int, int] = (16, 24, 24),
    spacing: tuple[float, float, float] = (4.0, 1.0, 1.0),
    ct_mode: bool = True,
) -> Path:
    ds_dir = root / "Dataset901_SynthCT"
    img_tr = ds_dir / "imagesTr"
    lbl_tr = ds_dir / "labelsTr"
    img_tr.mkdir(parents=True, exist_ok=True)
    lbl_tr.mkdir(parents=True, exist_ok=True)

    rng = np.random.RandomState(2026)
    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    for i in range(1, num_cases + 1):
        cid = f"case_{i:03d}"
        lbl = np.zeros(shape, dtype=np.int16)
        lbl[2:12, 3:12, 3:12] = 1  # Large organ
        lbl[4:7, 15:18, 15:18] = 2  # Small organ
        nib.save(nib.Nifti1Image(lbl, affine=affine), str(lbl_tr / f"{cid}.nii.gz"))
        for ch in range(in_channels):
            if ct_mode:
                vol = rng.randn(*shape).astype(np.float32) * 40.0 - 400.0
                vol[lbl == 1] = 60.0 + 10.0 * ch
                vol[lbl == 2] = 110.0 + 15.0 * ch
            else:
                vol = rng.randn(*shape).astype(np.float32) * 0.5 + 10.0
                vol[lbl == 1] += 3.0 + ch
                vol[lbl == 2] += 5.0 + ch
            nib.save(nib.Nifti1Image(vol, affine=affine), str(img_tr / f"{cid}_{ch:04d}.nii.gz"))

    ds_json = {
        "name": "SynthCT",
        "channel_names": {str(c): ("CT" if ct_mode else f"MRI_{c}") for c in range(in_channels)},
        "labels": {"background": 0, "BigOrgan": 1, "TinyOrgan": 2},
        "numTraining": num_cases,
        "file_ending": ".nii.gz",
    }
    (ds_dir / "dataset.json").write_text(json.dumps(ds_json, indent=2), encoding="utf-8")
    return ds_dir


def _create_synthetic_manifest_3d(
    root: Path,
    *,
    shape: tuple[int, int, int] = (16, 16, 16),
    in_channels: int = 1,
    n_l: int = 2,
    n_u: int = 2,
    n_dev: int = 2,
    n_test: int = 2,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(77)
    cases: list[dict[str, Any]] = []
    splits = (
        [("labeled", f"s_{i:03d}") for i in range(1, n_l + 1)]
        + [("unlabeled", f"s_{i:03d}") for i in range(n_l + 1, n_l + n_u + 1)]
        + [("control_dev", f"s_{i:03d}") for i in range(n_l + n_u + 1, n_l + n_u + n_dev + 1)]
        + [
            ("sealed_test", f"s_{i:03d}")
            for i in range(n_l + n_u + n_dev + 1, n_l + n_u + n_dev + n_test + 1)
        ]
    )
    for sp, cid in splits:
        lbl = np.zeros(shape, dtype=np.int16)
        lbl[2:7, 2:7, 2:7] = 1
        lbl[9:14, 9:14, 9:14] = 2
        if in_channels == 1:
            vol = rng.randn(*shape).astype(np.float32) * 0.2
            vol[lbl == 1] += 1.5
            vol[lbl == 2] += 2.2
        else:
            vol = rng.randn(in_channels, *shape).astype(np.float32) * 0.2
            for ch in range(in_channels):
                vol[ch][lbl == 1] += 1.5 + 0.1 * ch
                vol[ch][lbl == 2] += 2.2 + 0.1 * ch
        img_rel = f"{cid}_img.npy"
        np.save(str(root / img_rel), vol)
        rec: dict[str, Any] = {
            "case_id": cid,
            "patient_id": f"pat_{cid}",
            "split": sp,
            "image": img_rel,
            "spacing_mm": [1.0, 1.0, 1.0],
        }
        if sp != "unlabeled":
            lbl_rel = f"{cid}_lbl.npy"
            np.save(str(root / lbl_rel), lbl)
            rec["label"] = lbl_rel
        cases.append(rec)

    m_path = root / "manifest.json"
    m_path.write_text(
        json.dumps(
            {
                "dataset_name": "SynthEvolution3D",
                "in_channels": in_channels,
                "normalization": "zscore",
                "class_names": {"1": "OrganA", "2": "OrganB"},
                "cases": cases,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return m_path


def test_v41_detrended_utility_state_vectorizer_and_cross_task_templates() -> None:
    """Test detrended net utility, StateVectorizer, and task-agnostic role-slot transfer."""
    # 1. Early free climb should NOT receive positive net utility
    early_climb = [0.20, 0.35, 0.50]
    base_gain = estimate_baseline_gain(early_climb, baseline_ema_decay=0.7)
    assert base_gain == pytest.approx(0.15, abs=1e-6)
    u_free_climb = compute_detrended_utility(early_climb, prev_dice=0.50, next_dice=0.65)
    assert u_free_climb == pytest.approx(0.0, abs=1e-6)
    u_decelerating = compute_detrended_utility(early_climb, prev_dice=0.50, next_dice=0.55)
    assert u_decelerating < 0.0

    # 2. Genuine breakthrough after plateau should get strong positive utility
    plateau_hist = [0.70, 0.701, 0.701]
    u_breakthrough = compute_detrended_utility(plateau_hist, prev_dice=0.701, next_dice=0.745)
    assert u_breakthrough > 0.04
    exp = explain_detrended_utility(
        plateau_hist, prev_dice=0.701, next_dice=0.701, was_rolled_back=True, rollback_penalty=0.02
    )
    assert exp["rollback_penalty_applied"] == pytest.approx(0.02)
    assert exp["net_utility"] < -0.019

    # 3. StateVectorizer encodes both ObservationPacket and dict into 12-D normalized vector
    sv = StateVectorizer()
    obs_acdc = _make_obs(
        backbone="swin_unetr",
        per_class={"RV": 0.42, "MLV": 0.68, "LVC": 0.90},
        trends={"RV": 0.001, "MLV": 0.02, "LVC": 0.01},
    )
    vec_a, meta_a = sv.encode(obs_acdc, plateau_streak=3)
    vec_b, meta_b = sv.encode(obs_acdc.model_dump(), plateau_streak=3)
    assert vec_a.shape == (12,)
    assert np.allclose(vec_a, vec_b)
    assert meta_a["paradigm"] == "vit_ssm"
    assert meta_a["feature_dict"]["paradigm_vit_ssm"] == 1.0
    assert meta_a["feature_dict"]["paradigm_cnn"] == 0.0
    assert meta_a["feature_dict"]["plateau_streak_norm"] == pytest.approx(0.5)
    assert meta_a["role_slots"]["weakest_classes"] == ["RV"]
    assert meta_a["role_slots"]["strong_classes"] == ["LVC"]
    assert 0.0 <= meta_a["feature_dict"]["fg_imbalance_gini"] <= 1.0
    assert StateVectorizer.cosine_similarity(vec_a, vec_b) == pytest.approx(1.0)

    # 4. Role-slot abstraction has zero hardcoded organ names and transfers across datasets
    src_delta = {
        "action_type": "update_policy",
        "focus_ratio": 0.95,  # deliberately over schema bound [0, 0.7] to verify clamping on instantiation
        "class_sampling_weights": {"RV": 2.6, "MLV": 1.4, "LVC": 1.0},
        "class_loss_weights": {"RV": 1.8, "LVC": 1.0},
        "pseudo_label_class_thresholds": {"RV": 0.68, "LVC": 0.88},
        "trainable_scope": "decoder_and_heads",
        "retain_kl_weight": 0.2,
    }
    tpl = abstract_action_to_template(src_delta, obs_acdc)
    tpl_serialized = json.dumps(tpl)
    for forbidden in ("RV", "MLV", "LVC"):
        assert forbidden not in tpl_serialized
    assert "weakest_classes" in tpl["slot_knobs"]["class_sampling_weights"]

    # Transfer to 6-class target dataset during adaptive_training (must clamp & force scope='all')
    obs_target = _make_obs(
        run_id="tgt-run",
        episode_id=4,
        stage="adaptive_training",
        backbone="segresnet",
        per_class={
            "TargetAlpha": 0.15,
            "TargetBeta": 0.25,
            "TargetGamma": 0.55,
            "TargetDelta": 0.65,
            "TargetEpsilon": 0.82,
            "TargetZeta": 0.91,
        },
    )
    inst = instantiate_template_for_obs(
        tpl,
        obs_target,
        focus_target_classes=["TargetGamma"],
    )
    act_valid = ActionProposal.model_validate(inst)
    assert act_valid.focus_ratio == pytest.approx(0.7)  # clamped
    assert act_valid.trainable_scope == "all"  # stage-enforced
    assert act_valid.retain_kl_weight == pytest.approx(0.0)
    assert act_valid.class_sampling_weights["TargetAlpha"] == pytest.approx(2.6)
    assert act_valid.class_sampling_weights["TargetGamma"] == pytest.approx(2.6)  # focus_target_classes
    assert act_valid.class_loss_weights["TargetZeta"] == pytest.approx(1.0)
    assert set(act_valid.pseudo_label_class_thresholds.keys()) == set(obs_target.per_class_metrics.keys())


def test_v41_causal_experience_store_lifecycle_consolidation_and_slow_loop(tmp_path: Path) -> None:
    """Test CANDIDATE->PROVEN/BLOCKED rules, UCB retrieval, backup consolidation, Reflector, Gatekeeper & DistilledPlanner."""
    store = CausalExperienceStore(promote_min_evidence=2, promote_min_utility=0.0)
    obs = _make_obs(backbone="segresnet", macro_dice=0.60, per_class={"C1": 0.30, "C2": 0.90})
    good_delta = {
        "action_type": "update_policy",
        "focus_ratio": 0.40,
        "class_sampling_weights": {"C1": 2.2, "C2": 1.0},
        "class_loss_weights": {"C1": 1.6, "C2": 1.0},
        "pseudo_label_class_thresholds": {"C1": 0.72, "C2": 0.88},
        "unlabeled_consistency_weight": 0.6,
        "bcp_prob": 0.5,
    }
    bad_delta = {
        "action_type": "update_policy",
        "focus_ratio": 0.65,
        "lr_scale": 1.45,
        "unlabeled_consistency_weight": 1.8,
    }

    # Candidate-only store must NOT be promoted to Method Cards yet
    n1 = store.record_outcome(
        obs,
        good_delta,
        prev_dice=0.60,
        next_dice=0.65,
        dev_history=[0.59, 0.60, 0.60],
        source_run_id="rA",
        episode_id=1,
    )
    assert n1.status == "CANDIDATE"
    reflector = SkillReflector()
    cand_props = reflector.propose_updates(store, min_evidence=2)
    assert cand_props["proposals"] == []
    assert cand_props["ignored_candidate_count"] == 1

    # Second positive outcome promotes CANDIDATE -> PROVEN
    n2 = store.record_outcome(
        obs,
        good_delta,
        prev_dice=0.61,
        next_dice=0.66,
        dev_history=[0.60, 0.61, 0.61],
        source_run_id="rB",
        episode_id=1,
    )
    assert n2.template_id == n1.template_id
    assert n2.status == "PROVEN"
    assert n2.win_count == 2

    # Rollback + non-rollback resets consecutive_rollbacks -> NOT BLOCKED
    bad_node = store.record_outcome(
        obs,
        bad_delta,
        prev_dice=0.60,
        next_dice=0.55,
        dev_history=[0.60, 0.60],
        was_rolled_back=True,
        rollback_reason="Protected floor violated",
        source_run_id="rC",
        episode_id=1,
    )
    assert bad_node.status != "BLOCKED"
    assert bad_node.consecutive_rollbacks == 1
    store.record_outcome(
        obs,
        bad_delta,
        prev_dice=0.60,
        next_dice=0.605,
        dev_history=[0.60, 0.60],
        was_rolled_back=False,
        source_run_id="rC",
        episode_id=2,
    )
    assert bad_node.consecutive_rollbacks == 0
    assert bad_node.status != "BLOCKED"

    # Two consecutive rollbacks -> MUST set status = BLOCKED
    store.record_outcome(
        obs,
        bad_delta,
        prev_dice=0.60,
        next_dice=0.52,
        dev_history=[0.60, 0.60],
        was_rolled_back=True,
        rollback_reason="Spillover #1",
        source_run_id="rD",
        episode_id=1,
    )
    assert bad_node.consecutive_rollbacks == 1
    assert bad_node.status != "BLOCKED"
    store.record_outcome(
        obs,
        bad_delta,
        prev_dice=0.60,
        next_dice=0.50,
        dev_history=[0.60, 0.60],
        was_rolled_back=True,
        rollback_reason="Spillover #2",
        source_run_id="rD",
        episode_id=2,
    )
    assert bad_node.consecutive_rollbacks == 2
    assert bad_node.status == "BLOCKED"

    # Retrieval must NEVER return BLOCKED, and UCB bonus increases under plateau_streak
    hits_no_plateau = store.retrieve_prior(obs, plateau_streak=0, top_k=5)
    hits_plateau = store.retrieve_prior(obs, plateau_streak=5, top_k=5)
    assert all(h["status"] != "BLOCKED" for h in hits_no_plateau)
    assert all(h["template_id"] != bad_node.template_id for h in hits_no_plateau)
    assert hits_no_plateau[0]["template_id"] == n2.template_id
    assert hits_plateau[0]["ucb_bonus"] > hits_no_plateau[0]["ucb_bonus"]

    # Save / load round-trip
    store_path = tmp_path / "exp_store.json"
    store.save(store_path)
    reloaded = CausalExperienceStore.load(store_path)
    assert len(reloaded.nodes) == len(store.nodes)
    assert any(n.status == "BLOCKED" for n in reloaded.nodes)
    assert any(n.status == "PROVEN" for n in reloaded.nodes)

    # Slow loop Reflector + Gatekeeper static_check & canary_check
    updates = reflector.propose_updates(reloaded, min_evidence=2)
    assert len(updates["proposals"]) == 1
    prop = updates["proposals"][0]
    assert prop["proven_template_ids"] == [n2.template_id]
    assert prop["blocked_template_ids"] == [bad_node.template_id]

    card_path = tmp_path / prop["card_filename"]
    card_path.write_text(prop["markdown"], encoding="utf-8")
    ok_fmt, missing_fmt = validate_method_card_file(card_path)
    assert ok_fmt is True and missing_fmt == []

    ok_static, errs_static = SkillGatekeeper.static_check(prop["markdown"])
    assert ok_static is True, errs_static

    canary_obs = [
        _make_obs(run_id="c1", per_class={"A": 0.3, "B": 0.8}),
        _make_obs(
            run_id="c2",
            stage="targeted_refinement",
            per_class={f"Org_{i}": 0.1 + 0.05 * i for i in range(10)},
        ),
    ]
    ok_canary, errs_canary = SkillGatekeeper.canary_check(prop["markdown"], canary_obs)
    assert ok_canary is True, errs_canary

    # Static check catches secrets, emails, missing sections, and out-of-bounds params
    dummy_secret = "sk-" + "testdummy" * 2
    bad_md_secret = prop["markdown"] + f"\nkey: {dummy_secret}\n"
    ok_s, errs_s = SkillGatekeeper.static_check(bad_md_secret)
    assert ok_s is False and "secret_or_email_detected" in errs_s

    bad_md_oob = prop["markdown"] + "\nfocus_ratio = 0.99\n"
    ok_oob, errs_oob = SkillGatekeeper.static_check(bad_md_oob)
    assert ok_oob is False and any("out_of_bounds" in e for e in errs_oob)

    # Zero-API DistilledGraphPlanner matches PROVEN template, falls back cleanly, and passes verify_replay_logs
    arm_dir = tmp_path / "distilled_arm"
    planner = DistilledGraphPlanner(
        experience_store=reloaded,
        replay_log_path=arm_dir / "decision_replay.jsonl",
        min_similarity=0.50,
    )
    act_matched = planner.propose(obs, "proto_ssl")
    assert "Matched PROVEN template" in act_matched.diagnosis.facts[0]

    obs_diff_paradigm = _make_obs(
        episode_id=2,
        backbone="diff_unet",
        per_class={"X": 0.2, "Y": 0.7},
        is_ssl=False,
    )
    act_fallback = planner.propose(obs_diff_paradigm, "proto_sup")
    assert act_fallback.action_id.startswith("rule-")

    rep_ver = verify_replay_logs(tmp_path, ["distilled_arm"], protocol_id="proto_ssl")
    assert rep_ver["all_matched"] is True
    assert rep_ver["arms"]["distilled_arm"]["episodes_checked"] == 2

    # Consolidate real archived backup runs into CausalExperienceStore (control_dev only)
    backup_store = CausalExperienceStore()
    acdc_backup = REPO_ROOT / "backups" / "ssl_v21_acdc"
    amos_backup = REPO_ROOT / "backups" / "amos_5pct_3080"
    if acdc_backup.is_dir() and amos_backup.is_dir():
        added_acdc = backup_store.consolidate_many([acdc_backup])
        added_amos = backup_store.consolidate_many([amos_backup])
        assert added_acdc > 0
        assert added_amos > 0
        assert len(backup_store.nodes) >= 2
        assert any(n.rollback_count > 0 for n in backup_store.nodes)
    else:
        seed_path = REPO_ROOT / "configs" / "seed_causal_memory_3d.json"
        assert seed_path.is_file()
        loaded_seed = CausalExperienceStore.load(seed_path)
        assert len(loaded_seed.nodes) >= 40
        assert any(n.evidence_count >= 1 for n in loaded_seed.nodes)


def test_v41_nnunet_raw_fingerprint_and_paradigm_aware_planning(tmp_path: Path) -> None:
    """Test nnU-Net v2/v1 manifest loading, zero sealed_test leakage, and 70%/30% plans across all 4 paradigms."""
    ds_dir = _create_synthetic_nnunet_raw_v2(
        tmp_path / "nnUNet_raw",
        num_cases=6,
        in_channels=2,
        shape=(16, 24, 24),
        spacing=(4.0, 1.0, 1.0),
        ct_mode=True,
    )
    manifest = load_nnunet_raw_as_generic_manifest(
        ds_dir, seed=1234, labeled_ratio=0.75, dev_ratio=0.2, test_ratio=0.2
    )
    assert manifest["in_channels"] == 2
    assert manifest["spatial_dims"] == 3
    assert manifest["class_names"] == {"1": "BigOrgan", "2": "TinyOrgan"}
    assert len(manifest["labeled"]) >= 1
    assert len(manifest["control_dev"]) >= 1
    assert len(manifest["sealed_test"]) >= 1
    for rec in manifest["unlabeled"]:
        assert rec["label"] is None

    # Save manifest & verify load_generic_manifest + GenericVolumeDataset compatibility
    m_path = tmp_path / "nnunet_manifest.json"
    m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    loaded = load_generic_manifest(m_path, verify_files=True)
    assert loaded["split_sha256"] == manifest["split_sha256"]
    ds_l = GenericVolumeDataset(loaded["labeled"], is_unlabeled=False, normalization="ct_soft_tissue")
    assert ds_l.in_channels == 2 and ds_l.spatial_dims == 3

    # Corrupt sealed_test image on disk to PROVE scan_dataset_fingerprint NEVER reads sealed_test!
    for s_rec in manifest["sealed_test"]:
        imgs = s_rec["image"] if isinstance(s_rec["image"], list) else [s_rec["image"]]
        for ip in imgs:
            Path(ip).write_bytes(b"CORRUPT_SEALED_DO_NOT_READ")

    fp = scan_dataset_fingerprint(manifest)
    assert fp["source_cohort"] == "labeled"
    assert fp["spatial_dims"] == 3
    assert fp["in_channels"] == 2
    assert fp["num_classes"] == 3
    assert fp["modality_rule"] == "CT"
    assert fp["normalization"] == "ct_soft_tissue"
    assert fp["anisotropy_ratio"] == pytest.approx(4.0, abs=1e-3)
    assert fp["anisotropic_axis"] == 0
    assert fp["smallest_class_names"][0] == "TinyOrgan"
    assert fp["intensity_quantiles"]["min"] < -200.0
    assert fp["intensity_quantiles"]["p005"] >= 50.0

    # Verify nnU-Net v1 format (modality + {id: name} labels + .npy + unlabeled_dir)
    v1_dir = tmp_path / "Dataset902_V1MRI"
    (v1_dir / "imagesTr").mkdir(parents=True)
    (v1_dir / "labelsTr").mkdir(parents=True)
    u_ext_dir = tmp_path / "ext_unlabeled"
    u_ext_dir.mkdir(parents=True)
    for i in range(1, 5):
        arr = np.random.RandomState(i).randn(16, 16, 16).astype(np.float32) + 5.0
        lbl = np.zeros((16, 16, 16), dtype=np.int16)
        lbl[3:9, 3:9, 3:9] = 1
        np.save(str(v1_dir / "imagesTr" / f"mri_{i:03d}_0000.npy"), arr)
        np.save(str(v1_dir / "labelsTr" / f"mri_{i:03d}.npy"), lbl)
    np.save(str(u_ext_dir / "ext_001_0000.npy"), np.zeros((16, 16, 16), dtype=np.float32))
    (v1_dir / "dataset.json").write_text(
        json.dumps(
            {
                "name": "V1MRI",
                "modality": {"0": "MRI"},
                "labels": {"0": "background", "1": "TargetStruct"},
            }
        ),
        encoding="utf-8",
    )
    m_v1 = load_nnunet_raw_as_generic_manifest(v1_dir, unlabeled_dir=u_ext_dir, seed=42)
    assert m_v1["class_names"] == {"1": "TargetStruct"}
    assert "ext_001" in m_v1["unlabeled_cases"]
    fp_v1 = scan_dataset_fingerprint(m_v1)
    assert fp_v1["modality_rule"] == "MRI"
    assert fp_v1["normalization"] == "zscore"

    # Verify 2D RGB generic manifest fingerprinting
    from PIL import Image

    rgb_dir = tmp_path / "rgb_2d"
    rgb_dir.mkdir()
    rgb_cases = []
    for sp, cid in [("labeled", "rgb_1"), ("control_dev", "rgb_2"), ("sealed_test", "rgb_3")]:
        img_rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        img_rgb[6:20, 6:20, 0] = 200
        lbl_2d = np.zeros((32, 32), dtype=np.uint8)
        lbl_2d[6:20, 6:20] = 1
        Image.fromarray(img_rgb).save(rgb_dir / f"{cid}.png")
        Image.fromarray(lbl_2d).save(rgb_dir / f"{cid}_lbl.png")
        rgb_cases.append({"case_id": cid, "patient_id": cid, "split": sp, "image": f"{cid}.png", "label": f"{cid}_lbl.png"})
    rgb_m_path = rgb_dir / "manifest.json"
    rgb_m_path.write_text(
        json.dumps({"dataset_name": "Endo2D", "class_names": {"1": "Polyp"}, "cases": rgb_cases}),
        encoding="utf-8",
    )
    fp_rgb = scan_dataset_fingerprint(rgb_m_path)
    assert fp_rgb["spatial_dims"] == 2
    assert fp_rgb["in_channels"] == 3
    assert fp_rgb["modality_rule"] == "RGB_2D"
    assert fp_rgb["normalization"] == "minmax"

    # Verify 30% paradigm-aware overrides across all 4 families
    plan_cnn = generate_paradigm_aware_plan(fp, backbone="nnunet_resenc", gpu_vram_gb=16.0)
    assert plan_cnn["paradigm"] == "cnn"
    assert all(d % 16 == 0 for d in plan_cnn["patch_size"])
    assert plan_cnn["deep_supervision"] is True
    assert plan_cnn["enable_mirror_tta"] is True
    assert plan_cnn["normalization"] == "ct_soft_tissue"
    assert generate_paradigm_aware_plan(fp, backbone="att_unet_r34")["paradigm"] == "cnn"

    plan_vit = generate_paradigm_aware_plan(fp, backbone="swin_unetr", gpu_vram_gb=16.0)
    assert plan_vit["paradigm"] == "vit_ssm"
    assert all(d % 32 == 0 for d in plan_vit["patch_size"])
    assert plan_vit["optimizer"] == "adamw"
    assert plan_vit["augmentation_profile"] == "strong_spatial"
    assert generate_paradigm_aware_plan(fp_rgb, backbone="polyp_pvt")["paradigm"] == "vit_ssm"

    plan_sam = generate_paradigm_aware_plan(fp, backbone="sam_med3d", gpu_vram_gb=16.0)
    assert plan_sam["paradigm"] == "prompt_sam"
    assert plan_sam["normalization"] == "minmax"
    assert plan_sam["deep_supervision"] is False
    assert plan_sam["allow_elastic_warp"] is False
    assert plan_sam["trainable_scope"] == "adapter_and_decoder"
    assert generate_paradigm_aware_plan(fp_rgb, backbone="medsam_2d")["paradigm"] == "prompt_sam"

    plan_diff = generate_paradigm_aware_plan(fp, backbone="diff_unet", gpu_vram_gb=16.0)
    assert plan_diff["paradigm"] == "diffusion"
    assert plan_diff["normalization"] == "minmax"
    assert plan_diff["intensity_target_range"] == [-1.0, 1.0]
    assert plan_diff["deep_supervision"] is False
    assert plan_diff["enable_mirror_tta"] is False
    assert sum(plan_diff["patch_size"]) <= sum(plan_cnn["patch_size"])
    assert generate_paradigm_aware_plan(fp_rgb, backbone="medsegdiff_2d")["paradigm"] == "diffusion"


def test_v41_postprocess_lcc_and_runner_sealed_audit_hook(tmp_path: Path) -> None:
    """Test 2D/3D LCC postprocessing, dev-only fitting, and run_final_sealed_audit hook."""
    # 1. 2D LCC test with 2 classes: class 1 has spurious island, class 2 should be left alone if not listed
    pred_2d = np.zeros((20, 20), dtype=np.int16)
    pred_2d[2:8, 2:8] = 1  # 36 px
    pred_2d[16:18, 16:18] = 1  # 4 px island
    pred_2d[10:13, 2:5] = 2
    pred_2d[10:13, 14:17] = 2
    out_2d = keep_largest_connected_component(pred_2d, class_ids=[1])
    assert int(np.count_nonzero(out_2d == 1)) == 36
    assert out_2d[16, 16] == 0
    assert int(np.count_nonzero(out_2d == 2)) == 18  # untouched

    # 2. 3D fit_postprocessing_on_control_dev: enables LCC for class 1 (spurious FP), disables for class 2 (multi-component GT)
    gt_3d = np.zeros((12, 12, 12), dtype=np.int16)
    gt_3d[1:5, 1:5, 1:5] = 1
    gt_3d[1:4, 8:11, 1:4] = 2
    gt_3d[7:10, 8:11, 7:10] = 2  # class 2 legitimately has two equal lobes!

    pred_3d = gt_3d.copy()
    pred_3d[9:11, 1:3, 1:3] = 1  # spurious island for class 1
    dev_cases = [{"case_id": "d1", "patient_id": "p1", "pred": pred_3d, "gt": gt_3d}]
    pp = fit_postprocessing_on_control_dev(dev_cases, class_ids=[1, 2], min_gain=1e-4)
    assert pp.per_class_keep_largest_cc[1] is True
    assert pp.per_class_keep_largest_cc[2] is False
    pp_rt = PostProcessPolicy.from_dict(pp.to_dict())
    cleaned = apply_postprocessing_to_pred(pred_3d, pp_rt)
    assert np.array_equal(cleaned, gt_3d)

    # 3. Runner hook: default enable_dev_postprocess=False preserves raw output; True fits on control_dev and improves sealed_test
    class _PostProcMockAdapter(BaseTrainerAdapter):
        def __init__(self) -> None:
            self.gt = gt_3d
            self.pred = pred_3d

        def configure_total_steps(self, max_steps: int) -> int:
            return max_steps

        def apply_policy(self, policy_cfg: PolicyRuntimeConfig, case_hardness: Any = None) -> None:
            del policy_cfg, case_hardness

        def run_segment(self, num_steps: int) -> dict[str, Any]:
            return {"steps_executed": num_steps, "unique_patients_covered": 1}

        def get_eval_cases(self, tier: str):
            return [
                {
                    "case_id": f"{tier}_0",
                    "patient_id": f"{tier}_p0",
                    "pred": self.pred.copy(),
                    "gt": self.gt.copy(),
                    "spacing_mm": (1.0, 1.0, 1.0),
                }
            ]

        def snapshot_to_file(self, dst_path: Path) -> Path:
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            dst_path.write_text("{}", encoding="utf-8")
            return dst_path

        def restore_from_file(self, src_path: Path, optimizer_steps_executed: int | None = None) -> None:
            del src_path, optimizer_steps_executed

        def shutdown_dataloaders(self) -> None:
            pass

    proto = EvaluationProtocol(
        protocol_id="pp_test",
        class_names={"1": "SingleOrgan", "2": "DualOrgan"},
        empty_gt_rules={"both_empty": "ignore_in_macro_with_record"},
    )
    budget = StageAndBudgetPolicy(
        check_interval_steps=2,
        warmup_steps=2,
        max_optimizer_steps=4,
        refinement_reserved_steps=2,
        k_min_coverage_steps=2,
        k_min_response_steps=2,
        k_max_steps=4,
        protected_classes=["SingleOrgan"],
        protection_epsilon_dice={"SingleOrgan": 0.2},
    )
    manifest = ProvenanceManifest(
        run_id="pp-run",
        protocol_id="pp_test",
        code_git_hash="v41",
        skill_version="v4",
        split_sha256="pp-sha",
        agent_model="none",
        agent_base_url="local://test",
        created_utc="2026-11-18T00:00:00Z",
    )
    run_dir = tmp_path / "pp_run"
    adapter = _PostProcMockAdapter()
    run_medagent_experiment(
        run_id="pp-run",
        arm="A_fixed_baseline",
        protocol=proto,
        budget=budget,
        manifest=manifest,
        work_dir=run_dir,
        trainer=adapter,
        planner=None,
    )
    raw_report = run_final_sealed_audit(run_dir, proto, budget, adapter, enable_dev_postprocess=False)
    assert "postprocess_policy" not in raw_report
    assert raw_report["macro_dice"] < 0.999

    pp_report = run_final_sealed_audit(run_dir, proto, budget, adapter, enable_dev_postprocess=True)
    assert "postprocess_policy" in pp_report
    assert pp_report["postprocess_policy"]["per_class_keep_largest_cc"]["1"] is True
    assert pp_report["postprocess_policy"]["per_class_keep_largest_cc"]["2"] is False
    assert pp_report["macro_dice"] == pytest.approx(1.0, abs=1e-6)


def test_v41_monai_adapter_gaussian_aug_deep_supervision_and_mirror_tta(tmp_path: Path) -> None:
    """Test 3D Gaussian importance window cache, new augs with prompt/diff warp guard, deep_supervision, and mirror TTA."""
    # 1. Cached Gaussian window + fallback sliding window
    _GAUSSIAN_WEIGHT_CACHE.clear()
    w1 = _gaussian_weight_3d((8, 8, 8))
    w2 = _gaussian_weight_3d((8, 8, 8))
    assert w1 is w2
    assert w1.shape == (1, 1, 8, 8, 8)
    assert float(w1.min()) > 0.0
    assert float(w1[0, 0, 4, 4, 4]) > float(w1[0, 0, 0, 0, 0])

    vol = torch.randn(1, 1, 12, 12, 12)
    dummy_net = torch.nn.Conv3d(1, 3, kernel_size=3, padding=1)
    sw_out = _sliding_window_predict_fallback(vol, (8, 8, 8), 1, dummy_net, overlap=0.5)
    assert sw_out.shape == (1, 3, 12, 12, 12)
    assert torch.isfinite(sw_out).all()

    # 2. _apply_3d_augmentation across anisotropic multi-channel & prompt/diff guard
    rng = np.random.RandomState(99)
    x_mc = torch.randn(2, 12, 16, 20)
    y_mc = torch.zeros(12, 16, 20, dtype=torch.long)
    y_mc[2:8, 3:10, 4:12] = 1
    for prof in ("default", "light_spatial", "strong_contrast", "strong_spatial"):
        for bb in ("segresnet", "prompt_seg3d", "diff_unet"):
            ax, ay = _apply_3d_augmentation(x_mc, y_mc, prof, rng, backbone=bb)
            assert ax.shape == x_mc.shape
            assert ay is not None and ay.shape == y_mc.shape
            assert torch.isfinite(ax).all()

    # 3. Monai3DTrainerAdapter deep_supervision & mirror_tta behavior vs default False parity
    m_path = _create_synthetic_manifest_3d(tmp_path / "ds_data", shape=(16, 16, 16), in_channels=1)
    man = load_generic_manifest(m_path, verify_files=True)
    l_ds = GenericVolumeDataset(man["labeled"], is_unlabeled=False, normalization="zscore")
    d_ds = GenericVolumeDataset(man["control_dev"], is_unlabeled=False, index_foreground=False, normalization="zscore")

    ad_base = Monai3DTrainerAdapter(
        backbone="segresnet",
        labeled_dataset=l_ds,
        unlabeled_dataset=None,
        control_dev_dataset=d_ds,
        num_classes=3,
        class_id_to_name={1: "OrganA", 2: "OrganB"},
        patch_size=(16, 16, 16),
        batch_size=1,
        device="cpu",
        seed=42,
    )
    assert ad_base.deep_supervision is False
    assert ad_base.enable_mirror_tta is False
    assert ad_base.ds_aux_head is None
    base_keys = set(ad_base.network.state_dict().keys())

    ad_ds = Monai3DTrainerAdapter(
        backbone="segresnet",
        labeled_dataset=l_ds,
        unlabeled_dataset=None,
        control_dev_dataset=d_ds,
        num_classes=3,
        class_id_to_name={1: "OrganA", 2: "OrganB"},
        patch_size=(16, 16, 16),
        batch_size=1,
        device="cpu",
        seed=42,
        deep_supervision=True,
        enable_mirror_tta=True,
    )
    assert ad_ds.deep_supervision is True
    assert ad_ds.enable_mirror_tta is True
    assert ad_ds.ds_aux_head is not None
    assert set(ad_ds.network.state_dict().keys()) == base_keys

    ad_ds.configure_total_steps(10)
    seg1 = ad_ds.run_segment(1)
    assert np.isfinite(seg1["mean_loss"])

    # Stage propagation into PolicyRuntimeConfig for DS aux weight decay (0.5 -> 0.25)
    ad_ds.apply_policy(
        PolicyRuntimeConfig(policy_version=1, trainable_scope="last_encoder_and_decoder", stage="targeted_refinement")
    )
    assert ad_ds.policy_config.stage == "targeted_refinement"
    seg2 = ad_ds.run_segment(1)
    assert np.isfinite(seg2["mean_loss"])

    # Snapshot/restore preserves ds_aux_head weights cleanly
    ckpt_ds = tmp_path / "ds_ckpt.pth"
    ad_ds.snapshot_to_file(ckpt_ds)
    before_aux = {k: v.clone() for k, v in ad_ds.ds_aux_head.state_dict().items()}
    with torch.no_grad():
        ad_ds.ds_aux_head.weight.zero_()
    ad_ds.restore_from_file(ckpt_ds)
    for k, v in before_aux.items():
        assert torch.equal(ad_ds.ds_aux_head.state_dict()[k], v)

    ev_tta = list(ad_ds.get_eval_cases("control_dev"))
    assert len(ev_tta) == 2 and ev_tta[0]["pred"].shape == (16, 16, 16)

    # Diffusion disables mirror TTA automatically
    ad_diff = Monai3DTrainerAdapter(
        backbone="diff_unet",
        labeled_dataset=l_ds,
        unlabeled_dataset=None,
        control_dev_dataset=d_ds,
        num_classes=3,
        class_id_to_name={1: "OrganA", 2: "OrganB"},
        patch_size=(16, 16, 16),
        batch_size=1,
        device="cpu",
        enable_mirror_tta=True,
    )
    assert ad_diff.enable_mirror_tta is False


def test_v41_yaml_frontmatter_routing_and_cli_plan_train_distilled(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Test YAML frontmatter method-card routing and CLI plan / train / distilled / --postprocess."""
    # 1. YAML frontmatter routing while keeping existing 11 method cards untouched
    skills_copy = tmp_path / "skills"
    shutil.copytree(REPO_ROOT / "skills", skills_copy)
    (skills_copy / "method_cards" / "custom_vit_refine.md").write_text(
        "---\n"
        "backbones: [swin_unetr]\n"
        "modes: [ssl]\n"
        "stages: [targeted_refinement]\n"
        "---\n\n"
        "# 方法卡：SwinUNETR 精修专属\n\n"
        "- **目标问题**：测试\n"
        "- **文献与理论依据**：测试\n"
        "- **适用前提与调节准则**：测试\n"
        "- **不适用与风险**：测试\n"
        "- **执行接口**：测试\n",
        encoding="utf-8",
    )
    txt_match, _ = load_skill_context(
        skills_copy, "targeted_refinement", backbone="swin_unetr", is_ssl=True, dynamic_routing=True
    )
    txt_wrong_stage, _ = load_skill_context(
        skills_copy, "adaptive_training", backbone="swin_unetr", is_ssl=True, dynamic_routing=True
    )
    txt_wrong_bb, _ = load_skill_context(
        skills_copy, "targeted_refinement", backbone="segresnet", is_ssl=True, dynamic_routing=True
    )
    assert "custom_vit_refine" in txt_match
    assert "custom_vit_refine" not in txt_wrong_stage
    assert "custom_vit_refine" not in txt_wrong_bb

    # 2. medagent plan --nnunet-raw
    ds_dir = _create_synthetic_nnunet_raw_v2(tmp_path / "nnunet_raw_cli", num_cases=5, in_channels=1, shape=(16, 16, 16))
    plan_out = tmp_path / "plan.json"
    assert (
        cli_main(
            [
                "plan",
                "--nnunet-raw",
                str(ds_dir),
                "--backbone",
                "segresnet",
                "--gpu-vram-gb",
                "16",
                "--output",
                str(plan_out),
            ]
        )
        == 0
    )
    plan_payload = json.loads(capsys.readouterr().out)
    assert plan_out.is_file()
    assert plan_payload["plan"]["paradigm"] == "cnn"
    assert plan_payload["plan"]["deep_supervision"] is True

    # 3. Build a CausalExperienceStore JSON and run `medagent train --nnunet-raw ... --planner distilled --postprocess`
    store = CausalExperienceStore(promote_min_evidence=2, promote_min_utility=0.0)
    obs = _make_obs(backbone="segresnet", per_class={"BigOrgan": 0.4, "TinyOrgan": 0.2})
    tpl_delta = {
        "action_type": "update_policy",
        "focus_ratio": 0.35,
        "class_sampling_weights": {"TinyOrgan": 2.0, "BigOrgan": 1.0},
        "class_loss_weights": {"TinyOrgan": 1.5, "BigOrgan": 1.0},
    }
    store.record_outcome(obs, tpl_delta, 0.30, 0.36, [0.30, 0.30], source_run_id="s1", episode_id=1)
    store.record_outcome(obs, tpl_delta, 0.31, 0.38, [0.31, 0.31], source_run_id="s2", episode_id=1)
    store_path = tmp_path / "distilled_store.json"
    store.save(store_path)

    train_dir = tmp_path / "cli_train_distilled"
    train_summary = tmp_path / "train_summary.json"
    assert (
        cli_main(
            [
                "train",
                "--nnunet-raw",
                str(ds_dir),
                "--out-dir",
                str(train_dir),
                "--backbone",
                "segresnet",
                "--max-steps",
                "4",
                "--planner",
                "distilled",
                "--causal-memory",
                str(store_path),
                "--postprocess",
                "--device",
                "cpu",
                "--output",
                str(train_summary),
            ]
        )
        == 0
    )
    train_json = json.loads(capsys.readouterr().out)
    assert train_summary.is_file()
    assert train_json["planner"] == "distilled"
    assert train_json["train_result"]["stage"] == "finalized"
    assert (train_dir / "decision_replay.jsonl").is_file()
    assert (train_dir / "final_sealed_test_report.json").is_file()
    assert "postprocess_policy" in train_json

    # Replay verification must pass on distilled planner's decision_replay.jsonl
    cfg_auto = json.loads((train_dir / "auto_plan_config.json").read_text(encoding="utf-8"))
    proto_id = cfg_auto["evaluation_protocol"]["protocol_id"]
    rep_check = verify_replay_logs(tmp_path, ["cli_train_distilled"], protocol_id=proto_id)
    assert rep_check["all_matched"] is True

    # 4. medagent eval --run-dir ... --config ... --tier sealed_test --postprocess
    eval_pp_out = tmp_path / "eval_pp.json"
    assert (
        cli_main(
            [
                "eval",
                "--run-dir",
                str(train_dir),
                "--config",
                str(train_dir / "auto_plan_config.json"),
                "--tier",
                "sealed_test",
                "--postprocess",
                "--device",
                "cpu",
                "--output",
                str(eval_pp_out),
            ]
        )
        == 0
    )
    eval_pp_json = json.loads(capsys.readouterr().out)
    assert eval_pp_out.is_file()
    assert "postprocess_policy" in eval_pp_json

    # 5. medagent run --config ... --planner distilled --causal-memory ... --postprocess
    run_dist_dir = tmp_path / "cli_run_distilled"
    assert (
        cli_main(
            [
                "run",
                "--config",
                str(train_dir / "auto_plan_config.json"),
                "--out-dir",
                str(run_dist_dir),
                "--planner",
                "distilled",
                "--causal-memory",
                str(store_path),
                "--postprocess",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    run_dist_json = json.loads(capsys.readouterr().out)
    assert run_dist_json["planner"] == "distilled"
    assert "postprocess_policy" in run_dist_json
    assert (run_dist_dir / "decision_replay.jsonl").is_file()
