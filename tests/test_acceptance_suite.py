"""Six engineering acceptance gates plus ACDC split and Bailian Agent replay tests."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from pydantic import ValidationError

from medagent.acdc_prep import assert_patient_disjointness, create_patient_level_splits
from medagent.controller import HistoryStore, RuleBasedPlanner, StageAndBudgetController
from medagent.llm_agent import BailianAgentClient, ReplayPlanner, load_skill_context
from medagent.metrics import (
    MissingOrCorruptPredictionError,
    compute_case_class_metric,
    evaluate_dataset_cases,
)
from medagent.nnunet_adapter import (
    PolicyControlledSampler,
    PolicyRuntimeConfig,
    RollingCheckpointManager,
    compute_weighted_loss_numpy,
)
from medagent.schemas import (
    ActionProposal,
    DiagnosisBlock,
    EvaluationProtocol,
    StageAndBudgetPolicy,
    export_all_schemas,
)
from medagent.toolbox import (
    MedAgentToolbox,
    PermissionDeniedError,
    RunRuntimeState,
    StateVersionConflictError,
)


def _make_sphere(shape: tuple[int, int, int], center: tuple[int, int, int], radius: float) -> np.ndarray:
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    dist2 = (zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2
    return dist2 <= radius**2


def test_01_no_intervention_equivalence() -> None:
    """Gate 1: policy_version == 0 matches baseline RNG sampling and loss bit-for-bit."""
    case_keys = [f"patient{i:03d}_frame01" for i in range(1, 21)]
    id_map = {1: "RV", 2: "MLV", 3: "LVC"}
    hardness = {k: float(idx + 1) for idx, k in enumerate(case_keys)}

    baseline_sampler = PolicyControlledSampler(
        case_keys=case_keys,
        class_id_to_name=id_map,
        policy=PolicyRuntimeConfig(policy_version=0),
        case_hardness_scores=hardness,
    )
    control_sampler = PolicyControlledSampler(
        case_keys=case_keys,
        class_id_to_name=id_map,
        policy=PolicyRuntimeConfig(policy_version=0, focus_ratio=0.0),
        case_hardness_scores=hardness,
    )

    rng_a = np.random.RandomState(2026)
    rng_b = np.random.RandomState(2026)
    for _ in range(10):
        out_a = baseline_sampler.sample_batch_indices(batch_size=4, rng=rng_a)
        out_b = control_sampler.sample_batch_indices(batch_size=4, rng=rng_b)
        assert out_a == out_b
        assert out_a["policy_version"] == 0

    probs = np.full((2, 4, 4, 4, 4), 0.25, dtype=np.float64)
    tgt = np.zeros_like(probs)
    tgt[:, 1] = 1.0
    l0 = compute_weighted_loss_numpy(probs, tgt, PolicyRuntimeConfig(policy_version=0), id_map)
    l1 = compute_weighted_loss_numpy(
        probs,
        tgt,
        PolicyRuntimeConfig(policy_version=0, class_loss_weights={"RV": 2.5, "MLV": 0.5, "LVC": 1.0}),
        id_map,
    )
    assert l0 == pytest.approx(l1, rel=0.0, abs=1e-12)


def test_02_metrics_standard_cases_and_empty_gt() -> None:
    """Gate 2: Exact match, empty-GT 5 states, missing-file error, and patient-level aggregation."""
    protocol = EvaluationProtocol()
    shape = (12, 12, 12)
    sphere = _make_sphere(shape, (6, 6, 6), 3.0)
    gt = np.zeros(shape, dtype=np.int16)
    gt[sphere] = 1

    perfect = compute_case_class_metric(
        "p001_f01", "p001", gt.copy(), gt, 1, "RV", (1.0, 1.0, 1.5), protocol
    )
    assert perfect.status == "normal"
    assert perfect.dice == pytest.approx(1.0)
    assert perfect.hd95_mm == pytest.approx(0.0)
    assert perfect.nsd_mm == pytest.approx(1.0)

    empty_pred = np.zeros(shape, dtype=np.int16)
    fn_only = compute_case_class_metric(
        "p001_f01", "p001", empty_pred, gt, 1, "RV", (1.0, 1.0, 1.5), protocol
    )
    assert fn_only.status == "fn_empty_pred"
    assert fn_only.dice == 0.0
    assert fn_only.recall == 0.0
    assert fn_only.hd95_mm is not None and fn_only.hd95_mm > 0.0

    empty_gt = np.zeros(shape, dtype=np.int16)
    fp_on_empty = compute_case_class_metric(
        "p002_f01", "p002", gt, empty_gt, 1, "RV", (1.0, 1.0, 1.0), protocol
    )
    assert fp_on_empty.status == "fp_on_empty_gt"
    assert fp_on_empty.dice == 0.0
    assert fp_on_empty.fp > 0

    both_empty = compute_case_class_metric(
        "p003_f01", "p003", empty_pred, empty_gt, 1, "RV", (1.0, 1.0, 1.0), protocol
    )
    assert both_empty.status == "both_empty"
    assert both_empty.dice is None

    # Ignore label masking
    prot_ignore = EvaluationProtocol(ignore_label=255)
    gt_ign = empty_gt.copy()
    gt_ign[sphere] = 1
    gt_ign[0, 0, 0] = 255
    pred_ign = gt_ign.copy()
    pred_ign[0, 0, 0] = 1  # Error inside ignored voxel must be ignored
    res_ign = compute_case_class_metric(
        "p004_f01", "p004", pred_ign, gt_ign, 1, "RV", (1.0, 1.0, 1.0), prot_ignore
    )
    assert res_ign.fp == 0
    assert res_ign.dice == pytest.approx(1.0)

    # Missing prediction raises immediately
    with pytest.raises(MissingOrCorruptPredictionError):
        compute_case_class_metric("p005_f01", "p005", None, gt, 1, "RV", (1.0, 1.0, 1.0), protocol)

    # Patient-level aggregation: p001 has 2 frames (perfect + empty_pred -> 0.5), p002 has 1 frame (perfect -> 1.0) -> patient mean 0.75
    cases = [
        {"case_id": "p001_f01", "patient_id": "p001", "pred": gt, "gt": gt, "spacing_mm": (1.0, 1.0, 1.0)},
        {"case_id": "p001_f02", "patient_id": "p001", "pred": empty_pred, "gt": gt, "spacing_mm": (1.0, 1.0, 1.0)},
        {"case_id": "p002_f01", "patient_id": "p002", "pred": gt, "gt": gt, "spacing_mm": (1.0, 1.0, 1.0)},
    ]
    agg = evaluate_dataset_cases(cases, protocol)
    assert agg["per_class"]["RV"]["dice"] == pytest.approx(0.75)


def test_03_action_effectiveness_and_policy_version() -> None:
    """Gate 3: Applying an ActionProposal tags policy_version and shifts sampling & loss."""
    protocol = EvaluationProtocol()
    policy = StageAndBudgetPolicy()
    state = RunRuntimeState(run_id="run-t3", stage="adaptive_training", episode_id=1, state_version=1)
    history = HistoryStore()
    toolbox = MedAgentToolbox(protocol, policy, state, history)

    action = ActionProposal(
        run_id="run-t3",
        episode_id=1,
        expected_state_version=1,
        parent_checkpoint_id="ckpt_init",
        evaluation_protocol_id="acdc_mvp_v1",
        action_id="act-rv-boost",
        action_type="update_policy",
        focus_ratio=0.65,
        class_sampling_weights={"RV": 4.5, "MLV": 0.5, "LVC": 0.5},
        class_loss_weights={"RV": 2.2, "MLV": 0.8, "LVC": 0.8},
        diagnosis=DiagnosisBlock(
            facts=["RV Dice lagged at 0.61"],
            hypothesis="Boosting RV sampling and loss weight improves recall",
            target_classes=["RV"],
            protected_classes=["MLV", "LVC"],
        ),
    )
    res = toolbox.apply_action(action)
    assert res["policy_version"] == 2
    runtime_cfg = PolicyRuntimeConfig.from_action_dict(state.active_policy, res["policy_version"])

    sampler = PolicyControlledSampler(
        case_keys=["patient001_frame01", "patient002_frame01"],
        class_id_to_name={1: "RV", 2: "MLV", 3: "LVC"},
        policy=runtime_cfg,
    )
    rng = np.random.RandomState(7)
    counts = {1: 0, 2: 0, 3: 0}
    for _ in range(200):
        batch = sampler.sample_batch_indices(batch_size=4, rng=rng)
        assert batch["policy_version"] == 2
        for cid in batch["chosen_classes"]:
            counts[cid] += 1
    assert counts[1] > counts[2] * 2 and counts[1] > counts[3] * 2


def test_04_rollback_restores_state_without_refunding_budget() -> None:
    """Gate 4: Protected degradation triggers rollback while preserving spent steps and failure ledger."""
    protocol = EvaluationProtocol()
    budget = StageAndBudgetPolicy(
        check_interval_steps=250,
        k_min_coverage_steps=250,
        k_min_response_steps=500,
        protection_epsilon_dice={"RV": 0.02, "MLV": 0.02, "LVC": 0.02},
    )
    restored_payloads: list[dict] = []
    state = RunRuntimeState(run_id="run-t4", stage="adaptive_training", episode_id=1, state_version=0)
    history = HistoryStore()
    toolbox = MedAgentToolbox(
        protocol, budget, state, history, restore_callback=lambda d: restored_payloads.append(d)
    )
    controller = StageAndBudgetController(budget)

    # Save safe baseline checkpoint
    toolbox.snapshot_state("ckpt_safe", {"weights": "safe_v1", "rng": 123})
    out0 = controller.evaluate_check(
        store=history,
        stage=state.stage,
        episode_id=0,
        step_delta=500,
        macro_dice=0.82,
        per_class_dice={"RV": 0.80, "MLV": 0.81, "LVC": 0.85},
        checkpoint_id="ckpt_safe",
        checkpoint_path="/tmp/safe",
        gpu_model="L4",
    )
    assert out0.decision == "segment_complete_ready_for_agent"

    # Apply risky action
    act = ActionProposal(
        run_id="run-t4",
        episode_id=1,
        expected_state_version=0,
        parent_checkpoint_id="ckpt_safe",
        evaluation_protocol_id="acdc_mvp_v1",
        action_id="act-risky",
        action_type="update_policy",
        focus_ratio=0.7,
        class_sampling_weights={"RV": 5.0, "MLV": 0.2, "LVC": 0.2},
        diagnosis=DiagnosisBlock(
            facts=["RV lowest"],
            hypothesis="Extreme RV focus",
            target_classes=["RV"],
            protected_classes=["MLV", "LVC"],
        ),
    )
    toolbox.apply_action(act)

    # Protected class MLV drops by 0.05 (> epsilon 0.02) relative to fixed ref_checkpoint
    out1 = controller.evaluate_check(
        store=history,
        stage=state.stage,
        episode_id=1,
        step_delta=250,
        macro_dice=0.80,
        per_class_dice={"RV": 0.84, "MLV": 0.76, "LVC": 0.80},
        checkpoint_id="ckpt_degraded",
        checkpoint_path="/tmp/degraded",
        gpu_model="L4",
    )
    assert out1.decision == "rollback_triggered"
    assert out1.rollback_to_checkpoint == "ckpt_safe"

    toolbox.restore_state(out1.rollback_to_checkpoint)
    assert restored_payloads[-1]["weights"] == "safe_v1"
    # Budget spent (500 + 250 = 750) and failure history MUST NOT be refunded or erased!
    assert history.total_steps_spent == 750
    assert history.entries[-1].decision == "rolled_back"
    assert history.entries[-1].steps_charged == 250
    assert history.global_no_progress_checks >= 1


def test_05_permission_guards_and_version_lock(tmp_path: Path) -> None:
    """Gate 5: Sealed test isolation, stage-restricted scopes, schema bounds, and version conflict."""
    protocol = EvaluationProtocol()
    budget = StageAndBudgetPolicy()
    state = RunRuntimeState(run_id="run-t5", stage="adaptive_training", episode_id=1, state_version=3)
    history = HistoryStore()
    toolbox = MedAgentToolbox(protocol, budget, state, history)

    shape = (8, 8, 8)
    gt = np.ones(shape, dtype=np.int16)
    dummy_cases = [{"case_id": "p101_f01", "patient_id": "p101", "pred": gt, "gt": gt, "spacing_mm": (1.0, 1.0, 1.0)}]

    with pytest.raises(PermissionDeniedError):
        toolbox.evaluate_checkpoint("sealed_test", dummy_cases)
    with pytest.raises(PermissionDeniedError):
        toolbox.analyze_errors("sealed_test")

    # decoder_and_heads forbidden in adaptive_training
    illegal_scope = ActionProposal(
        run_id="run-t5",
        episode_id=1,
        expected_state_version=3,
        parent_checkpoint_id="ckpt_3",
        evaluation_protocol_id="acdc_mvp_v1",
        action_id="act-bad-scope",
        action_type="update_policy",
        trainable_scope="decoder_and_heads",
        diagnosis=DiagnosisBlock(facts=["f"], hypothesis="h", target_classes=["RV"]),
    )
    with pytest.raises(PermissionDeniedError):
        toolbox.apply_action(illegal_scope)

    # Stale state_version rejected
    stale = illegal_scope.model_copy(update={"trainable_scope": "all", "expected_state_version": 2})
    with pytest.raises(StateVersionConflictError):
        toolbox.apply_action(stale)

    # Schema bounds reject out-of-range focus_ratio
    with pytest.raises(ValidationError):
        ActionProposal(
            run_id="run-t5",
            episode_id=1,
            expected_state_version=3,
            parent_checkpoint_id="ckpt_3",
            evaluation_protocol_id="acdc_mvp_v1",
            action_id="act-oob",
            action_type="update_policy",
            focus_ratio=0.95,
            diagnosis=DiagnosisBlock(facts=["f"], hypothesis="h"),
        )

    # Finalized stage unlocks sealed_test once
    state.stage = "finalized"
    res = toolbox.evaluate_checkpoint("sealed_test", dummy_cases)
    assert res["tier"] == "sealed_test"

    # Rolling checkpoint retention keeps at most 3 files (ref, best, prev)
    mgr = RollingCheckpointManager(tmp_path / "ckpts")
    for idx, role in enumerate(["ref", "best", "prev", "best", "prev"]):
        f = tmp_path / f"cand_{idx}.safetensors"
        f.write_bytes(b"ckpt")
        mgr.save_role(role, f)
    assert len(mgr.list_retained_files()) == 3


def test_06_skill_context_bailian_parsing_replay_and_acdc_split(tmp_path: Path) -> None:
    """Gate 6: Skill loading, Bailian JSON+reasoning parsing, zero-API replay, rule planner, and ACDC split."""
    skill_text, skill_hash = load_skill_context("skills", "adaptive_training")
    assert "adaptive-training" in skill_text
    assert len(skill_hash) == 64

    schemas_dir = tmp_path / "schemas"
    written = export_all_schemas(schemas_dir)
    assert len(written) == 5

    # Verify ACDC patient-level split has 80 train / 20 control_dev / 50 sealed_test with 0 overlap
    tr_cases = [f"patient{i:03d}_frame{f:02d}" for i in range(1, 101) for f in (1, 12)]
    ts_cases = [f"patient{i:03d}_frame{f:02d}" for i in range(101, 151) for f in (1, 14)]
    manifest = create_patient_level_splits(tr_cases, ts_cases, seed=1234, fold=0)
    assert_patient_disjointness(manifest)
    assert len(manifest["train_patients"]) == 80
    assert len(manifest["control_dev_patients"]) == 20
    assert len(manifest["sealed_test_patients"]) == 50

    # Build observation packet and test RuleBasedPlanner
    protocol = EvaluationProtocol()
    budget = StageAndBudgetPolicy()
    state = RunRuntimeState(run_id="run-t6", stage="adaptive_training", episode_id=2, state_version=4)
    history = HistoryStore()
    toolbox = MedAgentToolbox(protocol, budget, state, history)

    gt = np.zeros((10, 10, 10), dtype=np.int16)
    pred = np.zeros((10, 10, 10), dtype=np.int16)
    s1 = _make_sphere((10, 10, 10), (3, 3, 3), 2.0)
    s2 = _make_sphere((10, 10, 10), (7, 7, 7), 2.0)
    gt[s1] = 1
    gt[s2] = 2
    pred[s1] = 1  # RV ok, MLV completely missed
    toolbox.evaluate_checkpoint(
        "control_dev",
        [{"case_id": "patient002_frame01", "patient_id": "patient002", "pred": pred, "gt": gt, "spacing_mm": (1.0, 1.0, 1.0)}],
    )
    obs = toolbox.build_observation_packet()
    rule_action = RuleBasedPlanner().propose(obs, protocol.protocol_id)
    assert rule_action.diagnosis.target_classes[0] in ("MLV", "LVC")

    # Mock Bailian OpenAI-compatible HTTP response with reasoning_content + fenced JSON
    mock_action = rule_action.model_copy(update={"action_id": "bailian-mock-01"})

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "deepseek-v4.1-flash-1017"
        assert body["response_format"] == {"type": "json_object"}
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "model": "deepseek-v4.1-flash-1017",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "MLV Dice is 0.0 while RV is 1.0; increase MLV focus.",
                            "content": f"```json\n{mock_action.model_dump_json()}\n```",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 80, "total_tokens": 180},
            },
        )

    replay_file = tmp_path / "decision_replay.jsonl"
    client = BailianAgentClient(
        api_key="dummy-test-key",
        skills_root="skills",
        replay_log_path=replay_file,
        transport=httpx.MockTransport(handler),
    )
    proposed = client.propose(obs, protocol.protocol_id)
    assert proposed.action_id == "bailian-mock-01"
    assert replay_file.exists()

    # Zero-API deterministic replay
    replayer = ReplayPlanner(replay_file)
    replayed = replayer.propose(obs, protocol.protocol_id)
    assert replayed == proposed


def test_07_end_to_end_runner_loop_and_sealed_audit(tmp_path: Path) -> None:
    """Gate 7: End-to-end segmented runner (warmup -> adaptive -> rollback -> refinement -> resume -> sealed audit)."""
    from medagent.runner import run_final_sealed_audit, run_medagent_experiment
    from medagent.schemas import ProvenanceManifest

    class _FakeTrainerBackend:
        """Simulates multi-class segmentation quality across segments and triggers one degradation rollback."""

        def __init__(self) -> None:
            self.step = 0
            self.policy = PolicyRuntimeConfig(policy_version=0)
            self.restored_count = 0
            self._gt = np.zeros((10, 10, 10), dtype=np.int16)
            self._gt[1:4, 1:4, 1:4] = 1
            self._gt[5:8, 1:4, 1:4] = 2
            self._gt[1:4, 5:8, 5:8] = 3

        def run_segment(self, num_steps: int) -> dict:
            self.step += num_steps
            return {
                "steps_executed": num_steps,
                "total_optimizer_steps": self.step,
                "mean_loss": 0.25,
                "seen_policy_versions": [self.policy.policy_version],
                "unique_patients_covered": 12,
            }

        def get_eval_cases(self, tier: str) -> list[dict]:
            pred = self._gt.copy()
            # Simulate controlled weakness/degradation on dev unless rolled back or refined
            if tier == "control_dev":
                if self.policy.policy_version == 0 and self.step <= 100:
                    pred[1:4, 1:4, 1:4] = 0  # RV initially weak
                elif self.policy.policy_version > 0 and self.policy.class_sampling_weights.get("RV", 1.0) >= 4.0:
                    # Extreme RV sampling causes protected LVC degradation -> triggers rollback!
                    pred[1:4, 5:8, 5:8] = 0
                    pred[5:8, 1:4, 1:4] = 0
            return [
                {
                    "case_id": f"{tier}_p001_f01",
                    "patient_id": f"{tier}_p001",
                    "pred": pred,
                    "gt": self._gt,
                    "spacing_mm": (1.0, 1.0, 1.0),
                }
            ]

        def apply_policy(self, policy_cfg: PolicyRuntimeConfig, case_hardness=None) -> None:
            del case_hardness
            self.policy = policy_cfg

        def snapshot_to_file(self, dst_path: Path) -> Path:
            dst_path.write_text(json.dumps({"step": self.step, "pv": self.policy.policy_version}), encoding="utf-8")
            return dst_path

        def restore_from_file(self, src_path: Path) -> None:
            data = json.loads(src_path.read_text(encoding="utf-8"))
            self.step = int(data["step"])
            self.restored_count += 1

    class _ScriptedDegradingPlanner:
        def __init__(self) -> None:
            self.calls = 0

        def propose(self, obs, protocol_id: str) -> ActionProposal:
            self.calls += 1
            if self.calls == 1:
                # Episode 1 triggers rollback via extreme weights
                return ActionProposal(
                    run_id=obs.run_id,
                    episode_id=obs.episode_id,
                    expected_state_version=obs.state_version,
                    parent_checkpoint_id=obs.current_checkpoint_id,
                    evaluation_protocol_id=protocol_id,
                    action_id="scripted-extreme-rv",
                    action_type="update_policy",
                    focus_ratio=0.65,
                    class_sampling_weights={"RV": 4.5, "MLV": 0.2, "LVC": 0.2},
                    diagnosis=DiagnosisBlock(
                        facts=["RV initially 0"],
                        hypothesis="Extreme RV focus",
                        target_classes=["RV"],
                        protected_classes=["MLV", "LVC"],
                    ),
                )
            return RuleBasedPlanner().propose(obs, protocol_id)

    protocol = EvaluationProtocol()
    budget = StageAndBudgetPolicy(
        check_interval_steps=50,
        warmup_steps=100,
        max_optimizer_steps=300,
        refinement_reserved_steps=100,
        k_min_coverage_steps=50,
        k_min_response_steps=50,
        k_max_steps=150,
        local_patience=1,
        global_no_progress_limit=2,
        max_interventions_without_gain=1,
    )
    manifest = ProvenanceManifest(
        run_id="e2e-acdc-test",
        protocol_id=protocol.protocol_id,
        code_git_hash="test",
        skill_version="v1",
        split_sha256="abc",
        agent_model="deepseek-v4.1-flash-1017",
        agent_base_url="https://api.openai.com/v1",
        created_utc="2026-11-16T00:00:00Z",
    )
    run_dir = tmp_path / "run_e2e"
    trainer = _FakeTrainerBackend()
    planner = _ScriptedDegradingPlanner()

    # Run first 2 segments, then test resume + sealed_test denial prior to finalization
    mid = run_medagent_experiment(
        run_id="e2e-acdc-test",
        arm="D_agent_two_stage",
        protocol=protocol,
        budget=budget,
        manifest=manifest,
        work_dir=run_dir,
        trainer=trainer,
        planner=planner,
        gpu_model="L4-sim",
        max_segments_per_call=2,
    )
    assert mid["stage"] != "finalized"
    assert trainer.restored_count >= 1  # Rollback fired on extreme RV proposal

    with pytest.raises(PermissionDeniedError):
        run_final_sealed_audit(run_dir, protocol, budget, trainer)

    # Resume to completion
    final = run_medagent_experiment(
        run_id="e2e-acdc-test",
        arm="D_agent_two_stage",
        protocol=protocol,
        budget=budget,
        manifest=manifest,
        work_dir=run_dir,
        trainer=trainer,
        planner=planner,
        gpu_model="L4-sim",
    )
    assert final["stage"] == "finalized"
    assert final["total_steps_spent"] == 300

    history_data = json.loads((run_dir / "history_store.json").read_text(encoding="utf-8"))
    assert any(e["decision"] == "rolled_back" for e in history_data["entries"])

    sealed_report = run_final_sealed_audit(run_dir, protocol, budget, trainer)
    assert sealed_report["tier"] == "sealed_test"
    assert (run_dir / "final_sealed_test_report.json").is_file()
    assert (run_dir / "final_summary.md").is_file()
