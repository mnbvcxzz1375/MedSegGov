# 方法卡：类别与难例混合采样（Class & Case Hardness Sampling）

- **目标问题**：部分类别（如右心室 RV 或心肌壁 MLV）存在明显漏检（FN），或少数困难病例反复低分。
- **适用前提**：
  - 训练与开发表现同步偏低（非单纯过拟合），且经 `exposure_stats` 核实并非因样本未曝光引起。
  - 当前阶段处于 `adaptive_training` 或 `targeted_refinement`。
- **不适用与风险**：
  - **训练高分但开发集低分（过拟合）时禁用高 `case_hardness_gamma`**：会反复过拟合少数难例，导致泛化进一步下降。
  - 多器官场景下严禁 `focus_ratio > 0.7`，必须保留至少 30% 基础均匀覆盖与单患者下限 `min_patient_sampling_floor`。
- **执行接口**：`ActionProposal.focus_ratio` (`[0.0, 0.7]`), `class_sampling_weights` (`[0.1, 5.0]`), `case_hardness_gamma` (`[0.0, 2.0]`)，由 `AgentControlledDataLoader` 在分段边界重建生效。
- **nnU-Net 兼容性**：已通过 `sampling_probabilities` 与前景 `overwrite_class` 适配 `nnUNetDataLoader`（`policy_version == 0` 时完全退回原生均匀路径）。
- **证据状态**：已通过适配器单元测试与无干预等价验证；在 ACDC 上的实证增益待实验验证。
