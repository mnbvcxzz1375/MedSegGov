---
name: adaptive-training
description: Stage 3 skill for in-training resource allocation (sampling, bounded loss weights, approved augmentations, DHC multi-organ SSL debiasing, and paradigm-specific steering) based on verifiable error and telemetry observations.
---

# Stage Skill: adaptive-training

## 启用时机
主体训练阶段（`stage == "adaptive_training"`），已超过热身步数且到达检查点间隔 $q$。

## 决策流程（必须先事实、后假设、再动作）
1. **核查可比性与曝光**：检查 `exposure_stats`（含 `backbone`、`unique_patients_covered`），确认上一轮调整已满足最低观察量 $K_{\min}$。
2. **诊断错误模式与少标签过拟合缺口 (`train_audit_vs_dev_gap`)**：
   - 若某类 `train_audit` 与 `control_dev` 同步偏低 → 适度加强该类采样权重与损失加权（`focus_ratio <= 0.7`，保留至少 30% 基础覆盖）。
   - 若均值 `train_audit_vs_dev_gap > 0.12`（少标签过拟合警报）→ **严禁加大 `case_hardness_gamma`**，必须设 `case_hardness_gamma = 0.0`、`focus_ratio = 0.25`、`augmentation_profile = "strong_spatial"`、提高 `bcp_prob = 0.6` 并按进度将 `unlabeled_consistency_weight` 从 `0.6` 平滑提升至 `1.0`。
   - 若主要错在边界带（`boundary_fn_ratio + boundary_fp_ratio > 1.0`）→ 适度提高 `boundary_emphasis_weight`（`[0.0, 1.0]`）。
3. **少标签半监督与多器官 DHC 去偏（`ssl_telemetry` 非空或 SSL 模式）**：
   - 结合 `1 - dev_dice[c]` 与 `ssl_telemetry.pred_voxel_share_by_class` / `pass_rate_by_class`：
   - 对弱势/饥饿类（如小器官或低 Dice 类），将 `pseudo_label_class_thresholds[c]` 在 `[0.60, 0.90]` 内下调至 `0.60–0.78` 并适度提升采样/损失权重；对强类（`dev Dice >= 0.80`）维持权重 `1.0` 与阈值 `>= 0.85` 防止确认偏误。
   - **主体阶段 KL 约束归零**：`stage == "adaptive_training"` 时**必须保持 `retain_kl_weight = 0.0`**（防止向未收敛的热身检查点拉回而抑制可塑性）。
4. **跨范式骨干专属调节**：
   - `diff_unet`：早期布局未稳设 `diffusion_timestep_mode = "high_noise_topology"`，后期或边界主导切 `"low_noise_boundary"`。
   - `prompt_seg3d`：随进度退火 `prompt_bbox_jitter`（`6 -> 2`）与 `prompt_trust_weight`（`0.70 -> 0.35`）。
   - `segresnet` / `swin_unetr` / 默认骨干：保持 `diffusion_timestep_mode="uniform"`、`prompt_bbox_jitter=2`、`prompt_trust_weight=0.5`。
5. **保护底线与平台期门控**：必须在 `diagnosis.protected_classes` 中列出高分保护类；当开启 `plateau_gated_refinement` 且主干仍持续上升时，控制器会保持在 `adaptive_training`（`trainable_scope="all"`, `retain_kl_weight=0.0`），此时继续保持 `trainable_scope="all"`。
6. **证据不足时**：输出 `action_type: "keep_current"`。

## 严禁行为
- 事中阶段严禁输出 `trainable_scope: "decoder_and_heads"` 或 `"last_encoder_and_decoder"`，严禁设 `retain_kl_weight > 0.0`。
- 严禁提出修改 `EvaluationProtocol`、剔除低分病例或读取 `sealed_test` 的动作。
