# 方法卡：解码器受限精修与能力保留（Decoder Selective Refinement）

- **目标问题**：主体训练已进入平台期，大多数器官结构已稳定掌握，但局部边界或单一弱类别仍存在残留错误。
- **适用前提**：
  - 必须已进入 `stage == "targeted_refinement"`，且已建立主体阶段最佳参考检查点 `ref`。
  - 必须参考 `history_summary`，避免重复在事中阶段已饱和或失败的同构动作。
- **不适用与风险**：
  - **严禁在 `adaptive_training` 主体阶段过早启用 `decoder_and_heads`**，以免编码器特征尚未充分收敛时锁死表征。
  - 需配合较保守学习率（`lr_scale` 建议 `0.25–0.8`）与保护类底线监控，防止修复局部时伤害已学强类别。
- **执行接口**：`ActionProposal.trainable_scope="decoder_and_heads"`, `lr_scale`, `retain_kl_weight`。
- **nnU-Net 兼容性**：通过冻结非 `decoder`/`seg_layers` 参数实现；退出精修或回退时由状态恢复机制还原。
- **证据状态**：框架接口已锁定；相对无历史精修与全网微调的净收益待 2×2 消融实验验证。
