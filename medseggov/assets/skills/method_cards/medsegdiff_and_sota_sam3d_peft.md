# 方法卡：MedSegDiff-3D 条件扩散与 SAM-Med3D PEFT 参数高效精修（MedSegDiff-3D & SAM-Med3D PEFT）

- **目标问题**：在 3D 扩散分割（`medsegdiff_3d` / `diff_unet`）与 3D 交互/自提示基础模型（`sam_med3d` / `prompt_seg3d`）两类非传统编码器-解码器范式上，若直接采用普通 UNet 调度策略，会导致（1）扩散模型高频边界去噪步与低频拓扑生成步梯度失衡、DDIM 推理耗时过长；（2）SAM-Med3D 图像编码器参数量庞大，全量微调易在小数据上灾难性遗忘且显存/计算开销陡增。
- **文献与理论依据**：
  - **MedSegDiff / MedSegDiff-V2** (Wu et al., *MIDL 2024* / *AAAI 2024*, `arXiv:2211.00611`, `arXiv:2301.11798`)：条件医学扩散分割依赖条件编码器（`context_encoder`）提供解剖多尺度跳跃特征，去噪主干（`denoiser` / `ff_parser`）在不同时间步 $t$ 分别主导全局连通性与精细边界细节；早期高噪声步建立拓扑，后期低噪声步精修边缘。
  - **SAM-Med3D / LoRA PEFT** (Wang et al., 2024, `arXiv:2310.15161`; Hu et al., ICLR 2022)：冻结大参数量 3D ViT `image_encoder` 主干，仅微调 `mask_decoder`、`prompt_encoder`、`neck` 以及低秩适配器（`lora` / `adapter` / `peft`）参数，既保留预训练通用 3D 表征又能在极少样本上安全适应下游器官边界。
- **适用前提与调节准则**：
  - **当 `exposure_stats.backbone` 包含 `"diff"`（`medsegdiff_3d` / `diff_unet`）时**：
    - 早期或整体拓扑弱（`macro_dice < 0.20`）时，设 `diffusion_timestep_mode = "high_noise_topology"` 强化低频全局结构；当拓扑已成型、边界误差占优（`boundary_fn_ratio > 0.70`）或进入 `targeted_refinement` 时，切换至 `"low_noise_boundary"`。
    - 精修阶段 `MedSegDiff3DAdapter` 的 `trainable_scope = "decoder_and_heads"` 保持 `context_encoder` 冻结、微调 `denoiser` 与 `out_head`；`last_encoder_and_decoder` 额外解冻 `time_mlp` 与最深层条件编码器 `context_encoder.stages.3`。
  - **当 `exposure_stats.backbone` 为 `sam_med3d`（或 `prompt_seg3d`）时**：
    - 结合提示课程：早期设置 `prompt_bbox_jitter = 5..6`、`prompt_trust_weight = 0.60..0.70` 缓解自生粗框误差；中后期退火至 `prompt_bbox_jitter = 2`、`prompt_trust_weight = 0.40..0.50` 强化无真值自主泛化。
    - PEFT 作用域策略：`SAMMed3DAdapter` 在 `targeted_refinement` 中设 `trainable_scope = "decoder_and_heads"` 冻结 `image_encoder` 主干并保持 `mask_decoder`、`prompt_encoder` 与所有 `lora`/`adapter`/`peft` 模块可训；仅当主干浅深层表征明显错位时使用 `last_encoder_and_decoder` 额外解冻 `neck` 与末层 ViT 块，并叠加 `retain_kl_weight in [0.10, 0.25]` 抑制遗忘。
- **不适用与风险**：
  - 严禁在 `medsegdiff_3d` 训练未收敛时启用高 `unlabeled_consistency_weight`（建议配合 `teacher_readiness_gate` 与 `enable_two_tier_eval` 降低 DDIM 验证开销）。
  - 对 `sam_med3d` 切忌在无正则化（`retain_kl_weight = 0`）下用极高 `lr_scale > 1.2` 全量微调极少样本（`< 10` 例），且在 `adaptive_training` 阶段不可违反控制器规定提前设置非 `"all"` 的 `trainable_scope`。
- **执行接口**：`MedSegDiff3DAdapter`、`SAMMed3DAdapter`（`medagent/adapters/sota_registry.py`、`apply_family_trainable_scope`）与 `ActionProposal.diffusion_timestep_mode`、`prompt_bbox_jitter`、`prompt_trust_weight`、`trainable_scope`、`retain_kl_weight`。
