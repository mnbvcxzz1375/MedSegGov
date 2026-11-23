# 方法卡：参考锚点 KL 保留与选择性解冻（KL Retention & Selective Unfreeze）

- **目标问题**：解决 Round 1（`#31`）诊断出的两项精修瓶颈——(1) 仅解冻 `decoder_and_heads` 且使用低学习率在短步数预算（`2250` steps）下限制了高层语义与边界特征继续演化；(2) `retain_kl_weight` 在旧版中仅存在于 Schema/日志而未接入真实参考网络 KL 损失，导致缺乏显式抗遗忘约束。
- **文献与理论依据**：
  - **温度缩放参考锚点 KL 保留（LwF / MiB / TED）**：基于 LwF (Li & Hoiem, *IEEE TPAMI* 2017, `10.1109/TPAMI.2017.2773081`)、MiB (Cermelli et al., CVPR 2020, `arXiv:2002.00718`) 与 TED (MedIA 2024, `10.1016/j.media.2024.103112`) 的知识保留机制，以进入精修前的最佳参考检查点 `ref_checkpoint` 为冻结锚点网络计算 float32 安全温度缩放（$T = 2.0$）KL 散度，并对参考模型预测为 `protected_classes` 的体素赋予 `2.0x` 权重（其余体素 `1.0x`），防止弱类或边界精修损害高分器官（如 `LVC`）。
  - **选择性末层编码器+解码器解冻（`last_encoder_and_decoder`）**：结合 *Beyond Forgetting* (`arXiv:2605.06160`) 与 CA-SAM (`arXiv:2511.17201`) 关于表征可塑性-稳定性权衡及 Round 1（`#31`）实证结论，在保持浅层通用编码器纹理特征冻结的前提下解冻最高层编码器阶段（`encoder.stages.<max>` / `bottleneck`）与全部解码器/分割头，使精修阶段能继续优化上下文语义同时控制过拟合风险。
  - **最佳检查点选择与停滞判定解耦**：将 `best_selection_min_delta=0.0`（严格正增益 `macro_dice > best` 即更新 `best_checkpoint`）与 `min_delta_dice=0.002`（用于平台期停滞检测与租约续期重设）分离，避免 Round 1 中 `s2250` 真实小幅提升被 `0.003` 选模门槛丢弃。
- **适用前提与调节准则**：
  - 仅在 `stage == "targeted_refinement"` 允许启用 `trainable_scope="last_encoder_and_decoder"` 或 `"decoder_and_heads"`。
  - 推荐配合 `lr_scale ∈ [0.5, 0.8]`（规则基线默认 `0.7`）与 `retain_kl_weight ∈ [0.05, 0.25]`（规则基线默认 `0.15`）。
  - 若 `history_summary` 表明主体阶段某些动作已饱和，精修期应避免简单重复加大过采样，转向边界加权 + KL 保留 + 选择性解冻微调。
- **不适用与风险**：
  - 严禁在 `adaptive_training` 过早冻结编码器。
  - 若未配置或未加载有效 `ref_checkpoint`，需避免误以为 `retain_kl_weight > 0` 已生效（当前 `runner.py` 会在 `retain_kl_weight > 0` 时自动绑定 `history.ref_checkpoint.path`）。
- **执行接口**：`ActionProposal.trainable_scope` (`"all" | "last_encoder_and_decoder" | "decoder_and_heads"`), `retain_kl_weight` (`[0.0, 1.0]`), `lr_scale` (`[0.25, 1.5]`)；`StageAndBudgetPolicy.best_selection_min_delta`, `enable_train_monitor_gap`。
