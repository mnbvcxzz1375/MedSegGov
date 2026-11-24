# 方法卡：教师就绪门控与安全伪标签启动（Teacher Readiness Gate）

- **目标问题**：在极少有标签半监督分割（如 AMOS 5% 仅 10 例有标签体积）热身刚结束时，若教师网络在 `control_dev` 上的 `macro_dice` 仍处于未收敛区（如 `< 0.25`）或无标签预测归一化熵 `ssl_telemetry.mean_entropy` 过高（如 `> 0.65`），直接施加高权重 `unlabeled_consistency_weight` 或 `bcp_prob` 会把早期错误与大器官主导偏置固化为确认偏误（Confirmation Bias），甚至导致比纯监督更差（如 `segresnet_fixed_ssl_bcp` 相对 `segresnet_sup_only` 的早期塌缩）。
- **文献与理论依据**：
  - **Mean Teacher 早期斜坡与置信门控** (Tarvainen & Valpola, NeurIPS 2017; Laine & Aila, ICLR 2017)：教师网络在参数 EMA 积累不足且预测熵高时，无监督一致性目标方差极高，应当先抑制无监督损失权重直至监督特征形成稳定决策边界。
  - **MedAgent v4 门控实证与渐进式教师激活**：当教师尚未跨过 `teacher_min_macro_dice`（默认 `0.25`）且 `mean_entropy <= teacher_max_mean_entropy`（默认 `0.65`）时，控制器强制压低 `unlabeled_consistency_weight <= 0.05` 并关闭 `bcp_prob = 0.0`，让监督信号快速建立器官拓扑后再平滑释放 SSL/BCP 增益。
- **适用前提与调节准则**：
  - 仅在 `StageAndBudgetPolicy.teacher_readiness_gate = True` 且存在无标签数据流（`ssl_telemetry` 非空或 SSL 臂）时启用。
  - **门控触发区（`macro_dice < teacher_min_macro_dice` 或 `ssl_telemetry.mean_entropy > teacher_max_mean_entropy`）**：规划器应优先保持 `unlabeled_consistency_weight <= 0.05`、`bcp_prob = 0.0`，聚焦有标签强增广（`strong_spatial`）与适度类权重调节，避免大步跃迁。
  - **门控放行区（`macro_dice >= 0.25` 且 `mean_entropy <= 0.65`）**：逐步提升 `unlabeled_consistency_weight`（受 Trust Region 单步增量 `<= 0.40` 约束，目标 `0.35 -> 0.80`）并开启 `bcp_prob = 0.4..0.6`，结合类自适应伪标签阈值 `pseudo_label_class_thresholds` 激活弱类学习。
- **不适用与风险**：
  - 严禁在纯监督（无 `unlabeled` 数据集）实验中依赖 SSL 遥测门控指标进行策略切换；当多模态数据极难（如低对比度小目标导致正常收敛期 `macro_dice` 上限低于 `0.25`）时，应按数据集基准下调 `teacher_min_macro_dice`（如 `0.15`）以免 SSL 被永久锁定。
  - 门控激活时不可将 `lr_scale` 调高至 `> 1.2` 或堆叠过多族参数修改，防止单靠有标签数据剧烈震荡。
- **执行接口**：`StageAndBudgetPolicy.teacher_readiness_gate` / `teacher_min_macro_dice` / `teacher_max_mean_entropy`，由 `StageAndBudgetController.apply_teacher_readiness_gate`、`medagent/runner.py` 与 `ActionProposal.unlabeled_consistency_weight`、`ActionProposal.bcp_prob` 联合执行。
