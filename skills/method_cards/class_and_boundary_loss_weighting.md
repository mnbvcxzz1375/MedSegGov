# 方法卡：有界类别与边界带损失加权（Class & Boundary Loss Weighting）

- **目标问题**：边界带漏分/误分比例（`boundary_fn_ratio` / `boundary_fp_ratio`）过高，或弱势类别梯度被主导前景淹没。
- **适用前提**：
  - 空间误差分解表明误差主要集中在目标表面邻域（而非整例错位、空预测或标注错位）。
  - 保留原生 `DC_and_CE_loss` 与深监督主干作为基础尺度，辅助项仅作有界增量。
- **不适用与风险**：
  - 禁止在怀疑标注错位或存在严重体素空洞时大幅提高 `boundary_emphasis_weight`，否则会放大标签噪声惩罚。
  - 修改损失权重后训练 loss 数值不可直接跨轮对比，**必须以固定 `control_dev` 指标选模**。
- **执行接口**：`ActionProposal.class_loss_weights` (`[0.5, 2.5]`), `boundary_emphasis_weight` (`[0.0, 1.0]`)，由 `AgentCompoundLoss` 执行。
- **nnU-Net 兼容性**：兼容深监督输出列表（提取最高分辨率分支计算形态学边界带惩罚并叠加至基础损失）。
- **证据状态**：工程实现与梯度界限已就绪；ACDC 上相对固定基线的净收益待对照实验验证。
