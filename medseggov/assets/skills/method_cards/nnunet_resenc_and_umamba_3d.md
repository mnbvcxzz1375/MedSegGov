# 方法卡：nnU-Net ResEnc 与 3D U-Mamba 混合状态空间主干调控（nnUNet-ResEnc & U-Mamba 3D）

- **目标问题**：在高分辨多器官 3D 医学分割中，传统纯卷积 UNet 受限于局部感受野而对长程器官空间拓扑（如胰腺/十二指肠与邻近大血管相对位置）建模不足；而在引入深层残差编码器（`nnunet_resenc`）或状态空间瓶颈（`umamba_3d`）后，若直接沿用常规 UNet 的学习率与粗暴冻结策略，容易在 `targeted_refinement` 阶段破坏深层长程上下文表征或引发大/小器官边界跷跷板效应。
- **文献与理论依据**：
  - **nnU-Net ResEnc Plans** (Isensee et al., *arXiv:2404.09556* 2024, "nnU-Net Revisited")：在编码器中引入残差块与更强特征容量（`ResidualEncoderUNet`）相比普通 Conv-UNet 在 CT/MRI 多器官分割中显著提升复杂结构 Dice，但在小样本精修时编码器浅层特征极易因大幅更新而遗忘。
  - **U-Mamba: Enhancing Long-range Dependency for Biomedical Image Segmentation** (Ma et al., *arXiv:2401.04722* 2024)：将 CNN 局部空间提取与 Mamba 选择性状态空间序列块（`mamba_bottleneck` / `ssm`）结合于编码器-瓶颈层，全局上下文由 SSM 瓶颈与深层编码器联合承载，精修阶段需协调解冻策略。
- **适用前提与调节准则**：
  - 当 `exposure_stats.backbone` 为 `nnunet_resenc` 或 `umamba_3d`（经由 `NNUNetResEncAdapter` / `UMamba3DAdapter`）时启用。
  - **主训练期（`adaptive_training`）**：保持 `trainable_scope = "all"` 与 `retain_kl_weight = 0.0`；若观察到 `train_audit_vs_dev_gap > 0.12`，对 `nnunet_resenc` / `umamba_3d` 采用 `augmentation_profile = "strong_spatial"` 与适度 `case_hardness_gamma = 0.0`，利用空间增强正则化高容量残差/SSM 编码器。
  - **定向精修期（`targeted_refinement`）**：
    - 对 **`umamba_3d`** 优先使用 `trainable_scope = "last_encoder_and_decoder"`（自动同时解冻 `decoder`/`seg_layers` 与 `mamba`/`ssm`/`bottleneck` 层，冻结浅层卷积），并配以 `lr_scale in [0.55, 0.80]` 与 `retain_kl_weight in [0.08, 0.20]`；避免过早锁死 `mamba_bottleneck` 导致全局拓扑无法随边界微调同步修正。
    - 对 **`nnunet_resenc`** 在高边界误差（`boundary_fn_ratio > 0.70`）且 `control_dev` 主器官已稳定时，可用 `trainable_scope = "decoder_and_heads"` 或 `"last_encoder_and_decoder"` 并保持 `boundary_emphasis_weight <= 0.35`，配合 `OrganAdjacencyGraph` 冲突警告控制邻接小器官权重上限。
- **不适用与风险**：
  - 严禁在 `adaptive_training` 期对 `umamba_3d` 或 `nnunet_resenc` 使用非 `"all"` 的 `trainable_scope`（会被控制器拦截）。
  - 切勿在刚发生 `rollback_triggered` 后立刻对 `mamba_bottleneck` 施加激进学习率（`lr_scale > 1.1`）或大幅上调多个相邻小器官损失权重，应结合 `causal_memory_hits` 规避高风险参数组合。
- **执行接口**：`NNUNetResEncAdapter` / `UMamba3DAdapter`（`medagent/adapters/sota_registry.py`、`apply_family_trainable_scope`）与 `ActionProposal.trainable_scope`、`lr_scale`、`retain_kl_weight`、`augmentation_profile`、`boundary_emphasis_weight`。
