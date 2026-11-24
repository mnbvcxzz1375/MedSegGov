---
backbones: [all]
modes: [continual]
stages: [adaptive_training, targeted_refinement]
---
# 方法卡：增量/持续学习新器官扩展与抗遗忘治理（Continual New-Organ Governance）

- **目标问题**：在多器官 3D 医学分割增量扩展场景（如 AMOS22 由基础 8 器官 Step 0 `1..8` 扩展至增量新 7 器官 Step 1 `9..15`，共 15 器官）中，新阶段数据仅标注新增器官而将已学旧器官体素置为背景 `0`，直接全量微调（`naive_finetune`）会造成严重灾难性遗忘（Old-8 Dice 急剧崩塌）；而静态单一超参蒸馏（`fixed_mib_kd`）缺乏自适应可塑性-稳定性分期调控与解冻风险回滚机制。
- **文献与理论依据**：
  - **MiB 背景漂移无偏初始化与边缘化损失** (Cermelli et al., CVPR 2020, *Modeling the Background for Incremental Learning in Semantic Segmentation*): 增量分割中 `target == 0` 语义实为 `bg ∪ old_organs`（新任务）而锚点背景实为 `bg ∪ new_organs`（蒸馏任务）。通过 `expand_segmentation_head_mib` 设置 $w_{\text{new}} = w_{\text{bg}}$ 与 $b_{\text{bg}}' = b_{\text{new}} = b_{\text{bg}} - \log(1 + K_{\text{new\_added}})$ 保证 Step-0 旧器官 Softmax 概率无损恒等，并结合 `compute_mib_unbiased_ce_loss` 与 `logsumexp` 边缘化无偏 KL 蒸馏 `compute_mib_unbiased_kd_loss` 消除背景语义冲突与通道维度不匹配报错。
  - **PLOP / REMINDER 旧器官伪标签补全** (Douillard et al., CVPR 2021): 使用冻结的 `K_old` 参考锚点 `ref_anchor` 对 `targets == 0` 且预测置信度 $\ge 0.75$ 的体素补全旧器官伪标签（`complete_old_organ_pseudo_labels`），且严格遵守绝不覆盖任何非零新器官真实标注（`targets > 0`）的安全不变式。
  - **瓶颈 PEFT 适配器隔离与双阶段塑稳权衡治理**: 借鉴 `BottleneckPEFTAdapter`（`ContinualBottleneckAdapter3D`，零初始化残差保证 Step-0 严格恒等）在 Stage 1 隔离骨干特征偏移；Stage 2 结合解剖器官邻接图谱（`OrganAdjacencyGraph`）抑制新生器官（如 `Postcava`/`Duodenum`/`Pancreas_tail`）对空间紧邻旧器官（如 `Liver`/`Pancreas`/`Stomach`/`Aorta`）的边界溢出干扰，并以 Step-0 旧器官控制集指标作为硬回滚基线。
- **适用前提与调节准则**：
  - **Stage 1（`stage == "adaptive_training"`，抗遗忘塑稳冷启动）**：
    - `trainable_scope` 优先选择 `"adapter_and_heads"`（零初始化瓶颈适配器 + 分割头，最优隔离编码器漂移）或 `"decoder_and_heads"`；避免首步即无约束全量微调骨干。
    - 保持高参考锚点蒸馏权重 `retain_kl_weight ∈ [0.50, 0.90]`（推荐 `0.75`，严格满足 Schema `[0.0, 1.0]` 上界），并在 `diagnosis.protected_classes` 中显式锁定全部已学旧器官名称。
    - 启用旧器官伪标签补全（`continual_pseudo_threshold ≈ 0.75`）与 MiB 无偏交叉熵（`continual_unbiased_ce=True`），同时适当温和提升新器官 `class_loss_weights`（如 `1.2..1.6`）促进新类可塑性。
  - **Stage 2（`stage == "targeted_refinement"`，关节协同微调与邻接图谱保护）**：
    - 若 Stage 1 旧器官未出现超阈值衰减，可切换 `trainable_scope="all"`（或 `"last_encoder_and_decoder"`）配合较温和学习率缩放 `lr_scale ∈ [0.4, 0.7]`，执行跨旧/新器官表征联合协同适配。
    - 维持中等抗遗忘蒸馏权重 `retain_kl_weight ∈ [0.20, 0.50]`（如旧器官出现轻微下降警报则及时上调至 `0.85..1.00` 并收缩为 `"adapter_and_heads"`）。
    - 结合 `organ_graph_warnings` 识别与新器官紧邻的旧器官（如 `Postcava` 邻接 `Liver`/`Right_Kidney`/`Duodenum`/`Pancreas`），在 `protected_classes` 与 `protection_epsilon_dice` 中重点防护并由控制器执行硬回滚（一旦任一保护旧器官掉分超过容忍阈值即回滚至安全检查点）。
- **不适用与风险**：
  - 严禁在 `naive_finetune` 外将旧器官从 `protected_classes` 中全部移除或关闭 `retain_kl_weight=0.0` 做无约束全量更新。
  - 严禁在未保留完整 `K_old` 冻结 `ref_anchor` 前重置或覆盖 `history.ref_checkpoint` 的 Step-0 旧器官控制集基准。
  - 严禁伪标签补全覆盖任何 `targets > 0` 的新器官真实标注；所有 3D 评测与门控仅使用 `voxels` 单位（`spacing_mm=[1.0,1.0,1.0]`，禁止 ASD）。
- **执行接口**：`medagent/continual_organ.py`（`expand_segmentation_head_mib`, `complete_old_organ_pseudo_labels`, `compute_mib_unbiased_ce_loss`, `compute_mib_unbiased_kd_loss`, `ContinualBottleneckAdapter3D`, `ContinualRuleBasedPlanner`）、`ActionProposal.trainable_scope="adapter_and_heads"`、`ActionProposal.retain_kl_weight`、`ActionProposal.diagnosis.protected_classes`、`StageAndBudgetPolicy.continual_mode` / `continual_old_num_classes` / `continual_pseudo_threshold` / `continual_unbiased_ce`、`OrganAdjacencyGraph`。
