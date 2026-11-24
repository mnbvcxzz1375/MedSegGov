# 方法卡：3D 提示课程与提示信任度退火（Prompt Curriculum & Trust Annealing）

- **目标问题**：在基于视觉提示的 3D 分割范式（`prompt_seg3d` / `PromptConditioned3DSegNet`，含粗分割专家分支 + 3D 框/正负点击提示条件分支）中，若训练全程依赖紧致真值提示且给予过高融合权重，推理期无真值、只能使用粗预测自生提示时会出现严重分布偏移（Prompt Exposure Bias）。
- **文献与理论依据**：
  - **SAM / MedSAM / SAM-Med3D 提示扰动与课程退火** (Kirillov et al., ICCV 2023; Ma et al., *Nature Communications* 2024; Wang et al., 2024)：训练期对 3D 边界框施加有界随机抖动（`prompt_bbox_jitter`）以增强对粗略定位的鲁棒性，并随训练收敛逐步降低推理时对外部提示分支的依赖权重（`prompt_trust_weight`）。
- **适用前提与调节准则**：
  - 仅当 `exposure_stats.backbone == "prompt_seg3d"` 时启用。
  - **早期（粗定位不稳定期）**：设较宽容 3D 框抖动 `prompt_bbox_jitter = 5..6` 与较高提示分支融合权重 `prompt_trust_weight = 0.65..0.70`，借有界抖动提示快速引导高层空间定位。
  - **中后期及精修期**：随 `coarse_net` 收敛，线性退火 `prompt_bbox_jitter: 6 -> 2` 并同步退火 `prompt_trust_weight: 0.70 -> 0.35`，迫使图像编码主干与粗分支独立承担精细边界表征，缩小训练-推理自提示落差。
  - 无标签 SSL 批次严格由 `coarse_net` 自生提示，严禁接触任何无标签真值。
- **不适用与风险**：
  - 非 `prompt_seg3d` 骨干无需修改默认值（`prompt_bbox_jitter=2`, `prompt_trust_weight=0.5`）。
  - 严禁在未收敛前期将 `prompt_trust_weight` 直接设为 `0.0`（导致提示分支零梯度退化）。
- **执行接口**：`ActionProposal.prompt_bbox_jitter` (`[0, 12]`), `ActionProposal.prompt_trust_weight` (`[0.0, 1.0]`)，由 `PromptConditioned3DSegNet` 执行。
