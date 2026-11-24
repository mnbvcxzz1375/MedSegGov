"""Package-level, CLI, lazy-import, asset-resolution, Pillar-G, continual & SkeMex tests for MedSegGov."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_lazy_import_without_torch_and_actionable_error() -> None:
    """`import medseggov` must succeed cleanly even when torch/monai/scipy/timm/nibabel are absent."""
    code = r"""
import sys
sys.path.insert(0, %r)
for mod in ("torch", "monai", "scipy", "nibabel", "timm", "h5py"):
    sys.modules[mod] = None

import medseggov
assert medseggov.__version__ == "0.9.1"

# Lightweight tools & planners load without heavy backends
rep = medseggov.audit_recipe(
    "sam2_unet",
    img_size=352,
    labeled_count=65,
    freeze_encoder=True,
    encoder_lr_mult=0.05,
    base_lr=0.001,
    pretrained=True,
)
assert rep.passed, rep.to_dict()
store = medseggov.load_builtin_experience_store()
assert len(store.nodes) >= 1

# Torch-dependent exports fail with actionable install hint
try:
    _ = medseggov.SimpleTorchAdapter
    raise AssertionError("Expected ImportError when torch is blocked")
except ImportError as exc:
    assert "medseggov[torch]" in str(exc) or "medseggov[all]" in str(exc), str(exc)

try:
    _ = medseggov.continual.expand_segmentation_head_mib
    raise AssertionError("Expected ImportError when torch is blocked")
except ImportError as exc:
    assert "medseggov[torch]" in str(exc), str(exc)
print("LAZY_TORCHLESS_OK")
""" % str(REPO_ROOT)

    env = dict(os.environ)
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "LAZY_TORCHLESS_OK" in proc.stdout


def test_bundled_assets_resolved_outside_repo_cwd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Resources resolve bundled skills & seed causal memory even when CWD has no `skills/` folder."""
    monkeypatch.chdir(tmp_path)
    import medseggov
    from medagent.llm_agent import load_skill_context

    skills_dir = medseggov.get_skills_dir()
    assert skills_dir.is_dir()
    assert (skills_dir / "adaptive-training" / "SKILL.md").is_file()
    assert (skills_dir / "method_cards" / "continual_new_organ.md").is_file()

    # Default relative "skills" argument falls back cleanly when CWD is outside the repo
    text, sha = load_skill_context("skills", "adaptive_training", backbone="sam2_unet", is_ssl=True)
    assert "STAGE SKILL" in text and len(sha) == 64

    seed_path = medseggov.get_builtin_seed_memory_path()
    assert seed_path.is_file()
    store = medseggov.load_builtin_experience_store()
    assert len(store.nodes) >= 40


def test_audit_recipe_and_cli_subcommand(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """`audit_recipe` and `medseggov audit` detect bad recipes and accept valid ones."""
    import medseggov
    from medseggov.cli import main

    bad = medseggov.audit_recipe(
        "sam2_unet",
        img_size=256,
        labeled_count=65,
        freeze_encoder=False,
        encoder_lr_mult=1.0,
        base_lr=1e-4,
        pretrained=True,
    )
    assert not bad.passed
    codes = {f.code for f in bad.findings}
    assert {"LOW_IMG_SIZE", "SAM2_ENCODER_UNFROZEN_FEW_LABELS", "SAM2_LOW_DECODER_LR"} <= codes

    rc_fail = main(
        [
            "audit",
            "--backbone",
            "sam2_unet",
            "--img-size",
            "256",
            "--labeled-count",
            "65",
            "--no-freeze-encoder",
        ]
    )
    assert rc_fail == 2

    out_json = tmp_path / "audit_out.json"
    rc_ok = main(
        [
            "audit",
            "--backbone",
            "sam2_unet",
            "--img-size",
            "352",
            "--labeled-count",
            "65",
            "--freeze-encoder",
            "--encoder-lr-mult",
            "0.05",
            "--base-lr",
            "0.001",
            "--pretrained",
            "--output",
            str(out_json),
            "--json",
        ]
    )
    assert rc_ok == 0
    captured = capsys.readouterr().out
    assert '"all_passed": true' in captured
    assert out_json.is_file()


def test_postproc_fit_and_apply_cli_roundtrip(tmp_path: Path) -> None:
    """`medseggov postproc fit` and `apply` fit Pillar-G v2.1 policy on .npy volumes and remove empty-GT FPs."""
    from medseggov.cli import main

    dev_pred_dir = tmp_path / "dev_preds"
    dev_gt_dir = tmp_path / "dev_gts"
    test_pred_dir = tmp_path / "test_preds"
    test_out_dir = tmp_path / "test_post"
    for d in (dev_pred_dir, dev_gt_dir, test_pred_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Create 6 synthetic 3D dev volumes where class 1 is valid organ and class 2 has empty-GT false positives
    for idx in range(6):
        gt = np.zeros((24, 24, 24), dtype=np.int16)
        pred = np.zeros((24, 24, 24), dtype=np.int16)
        gt[6:14, 6:14, 6:14] = 1
        pred[6:14, 6:14, 6:14] = 1
        pred[0:2, 0:2, 0:2] = 1  # small distant island of class 1
        if idx < 4:
            gt[14:19, 14:19, 14:19] = 2
            pred[14:19, 14:19, 14:19] = 2
        else:
            pred[1:3, 18:20, 18:20] = 2  # empty-GT tiny FP of class 2
        np.save(dev_gt_dir / f"case_{idx:02d}.npy", gt)
        np.save(dev_pred_dir / f"case_{idx:02d}.npy", pred)

    test_pred = np.zeros((24, 24, 24), dtype=np.int16)
    test_pred[6:14, 6:14, 6:14] = 1
    test_pred[1:3, 18:20, 18:20] = 2
    np.save(test_pred_dir / "test_00.npy", test_pred)

    policy_path = tmp_path / "pillar_g_policy.json"
    rc_fit = main(
        [
            "postproc",
            "fit",
            "--pred-dir",
            str(dev_pred_dir),
            "--gt-dir",
            str(dev_gt_dir),
            "--class-names",
            '{"1": "Liver", "2": "Gallbladder"}',
            "--output",
            str(policy_path),
            "--workers",
            "1",
        ]
    )
    assert rc_fit == 0
    assert policy_path.is_file()

    rc_apply = main(
        [
            "postproc",
            "apply",
            "--pred-dir",
            str(test_pred_dir),
            "--policy",
            str(policy_path),
            "--output-dir",
            str(test_out_dir),
        ]
    )
    assert rc_apply == 0
    cleaned = np.load(test_out_dir / "test_00.npy")
    assert np.count_nonzero(cleaned == 1) > 0
    assert np.count_nonzero(cleaned == 2) == 0


def test_continual_head_expansion_and_mib_kd_smoke() -> None:
    """Verify `medseggov.continual` MiB head expansion and unbiased KD loss when PyTorch is available."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import medseggov

    net = nn.Sequential(
        nn.Conv3d(1, 4, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv3d(4, 3, kernel_size=1),
    )
    expanded = medseggov.continual.expand_segmentation_head_mib(net, old_num_classes=3, new_num_classes=5)
    x = torch.randn(1, 1, 8, 8, 8)
    with torch.no_grad():
        ref_logits = net(x)
    s_logits = expanded(x)
    assert tuple(s_logits.shape) == (1, 5, 8, 8, 8)

    loss_kd = medseggov.continual.compute_mib_unbiased_kd_loss(
        s_logits, ref_logits, old_num_classes=3, protected_class_ids=[1, 2]
    )
    assert float(loss_kd.item()) >= 0.0 and torch.isfinite(loss_kd)


def test_distilled_abstention_and_skemex_card_utility(tmp_path: Path) -> None:
    """Verify DistilledGraphPlanner paradigm abstention (`PROVEN == 0`) & SkeMex CardUtilityRegistry."""
    from medseggov import (
        CausalExperienceStore,
        CardUtilityRegistry,
        DistilledGraphPlanner,
        ObservationPacket,
        RuleBasedPlanner,
    )

    store = CausalExperienceStore()
    planner = DistilledGraphPlanner(
        experience_store=store,
        replay_log_path=tmp_path / "replay.jsonl",
        require_proven_paradigm=True,
        live_fallback_planner=RuleBasedPlanner(replay_log_path=None),
    )
    obs = ObservationPacket(
        run_id="segmamba_3d_abstain_smoke",
        episode_id=1,
        state_version=1,
        stage="adaptive_training",
        used_optimizer_steps=2000,
        remaining_optimizer_steps=8000,
        gpu_model="cpu",
        current_checkpoint_id="ckpt_1",
        ref_checkpoint_id="ckpt_0",
        best_checkpoint_id="ckpt_1",
        macro_dice=0.58,
        per_class_metrics={"Liver": {"dice": 0.72}, "Pancreas": {"dice": 0.44}},
        class_trends={"Liver": 0.01, "Pancreas": 0.02},
        train_audit_vs_dev_gap={"macro_dice_gap": 0.04},
        spatial_error_breakdown={"Liver": {"boundary_fp_ratio": 0.1}, "Pancreas": {"boundary_fn_ratio": 0.2}},
        exposure_stats={"backbone": "segmamba_3d", "is_ssl": True},
    )
    action = planner.propose(obs, "amos_3d_ssl_smoke")
    assert any("routing_decision=abstain_no_proven_paradigm" in f for f in action.diagnosis.facts)
    assert (tmp_path / "replay.jsonl").is_file()

    reg = CardUtilityRegistry()
    entry = reg.register_card("ssl_bcp_and_adaptive_thresholding.md")
    assert entry.utility == pytest.approx(0.5)
    reg_path = reg.save(tmp_path / "card_registry.json")
    loaded = CardUtilityRegistry.load(reg_path)
    assert loaded.get_utility("ssl_bcp_and_adaptive_thresholding") == pytest.approx(0.5)


def test_sanitized_configs_valid_and_private_path_free() -> None:
    """All shipped configs must be valid JSON free of hardcoded developer/server paths."""
    cfg_dir = REPO_ROOT / "configs"
    cfg_files = sorted(cfg_dir.glob("*.json"))
    assert len(cfg_files) == 12
    priv_pat = re.compile(
        r'(?:^|["\'\s=])(?:/data/|/home/|/root/|[A-Z]:\\Users\\|[A-Z]:\\)|backups/|token-plan\.cn-beijing',
        re.I,
    )
    for cfg_file in cfg_files:
        text = cfg_file.read_text(encoding="utf-8")
        json.loads(text)
        hits = priv_pat.findall(text)
        assert not hits, f"{cfg_file.name} contains private path pattern: {hits}"
