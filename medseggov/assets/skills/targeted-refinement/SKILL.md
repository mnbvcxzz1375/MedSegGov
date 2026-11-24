---
name: targeted-refinement
description: Stage 4 skill for plateau-gated, history-conditioned, scope-restricted refinement with KL capability retention and paradigm-aligned boundary tuning.
---

# Stage Skill: targeted-refinement

## 启用时机
主体阶段满足停滞/平台期门控条件（`plateau_gated_refinement` 确认坡度趋平或出现停滞）或进入预留精修预算后，切换至 `stage == "targeted_refinement"`。

## 核心规则
1. **必须继承事中干预历史 (`history_summary`)**：禁止重复在事中已被证实无效或触发回退的同构策略；优先转向边界监督、选择性解冻与能力保留微调。
2. **选择性更新范围与能力保留**：
   - 优先使用 `trainable_scope: "last_encoder_and_decoder"` 配合适中学习率（`lr_scale` 建议 `0.5–0.8`）与成熟参考锚点 KL 保留项（`retain_kl_weight` 建议 `0.10–0.15`，默认 `0.12`），在保持浅层通用表征稳定的同时允许高层语义适配弱类与边界，并抑制对高分保护类体素的遗忘。
   - 仅当编码器表征已完全充分收敛、只需微调输出头时，使用 `trainable_scope: "decoder_and_heads"`（`lr_scale` `0.4–0.7`）。
   - 在 SSL 模式下继续保持 DHC 类别自适应阈值（弱类/饥饿类 `0.60–0.78`，强类 `>= 0.85`）与 `unlabeled_consistency_weight`（`0.50–1.0`），避免精修期退化为过拟合少数有标签患者。
3. **跨范式精修调节**：
   - `diff_unet`：精修阶段切至 `diffusion_timestep_mode = "low_noise_boundary"`（采样 $[1, 35]$）专注边界去噪。
   - `prompt_seg3d`：精修阶段收紧 `prompt_bbox_jitter = 2` 并降权重至 `prompt_trust_weight = 0.35`。
4. **锚定阶段参考检查点**：保护底线以进入精修前的最佳检查点 `ref` 为准，绝不把退化后的检查点设为新参考线。

## 严禁行为
- 严禁在事后阶段把 `control_dev` 的 GT 当作训练样本反传梯度。
- 严禁将 `retain_kl_weight` 设为 `0.0` 同时大幅改动强类别权重而破坏已学强器官。
- 若剩余预算内无可执行的受限修正，应选择 `action_type: "stop_training"`（仅当 `remaining_optimizer_steps == 0`）。
