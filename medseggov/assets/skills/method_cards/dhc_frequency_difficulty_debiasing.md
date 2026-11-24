# 方法卡：频率与难度双路去偏（DHC Frequency & Difficulty Debiasing）

- **目标问题**：在多器官少标签半监督（如 AMOS 15 器官 5% SSL）中，器官体积呈严重长尾分布（`Liver`/`Spleen` 等大器官占比高、早期即高分；`Gallbladder`/`Pancreas`/`Adrenal`/`Duodenum` 等小器官体素极少、易发生伪标签饥饿与梯度淹没）。
- **文献与理论依据**：
  - **DHC（Dynamic Hierarchical Weighting / Distribution-aware Debiasing）** (Wang & Li, MICCAI 2023, `arXiv:2307.11960`)：同时追踪类别**预测频率份额**（`pred_voxel_share_by_class`）与**学习难度**（`1 - control_dev Dice`），对低份额且低 Dice 的弱势器官同时调高采样/损失权重并适度下调伪标签置信门槛。
- **适用前提与调节准则**：
  - 检查 `ssl_telemetry.pred_voxel_share_by_class`、`pass_rate_by_class` 与 `per_class_metrics[c].dice`：
  - 对困难/饥饿弱势器官（如 AMOS Small-6：`Gallbladder`, `Esophagus`, `Pancreas`, `RightAdrenal`, `LeftAdrenal`, `Duodenum`），在 `[0.60, 0.90]` 内适度下调 `pseudo_label_class_thresholds[c]`（`0.60–0.78`），并在 `[1.0, 2.0]` / `[1.0, 3.0]` 内适度提升 `class_loss_weights[c]` 与 `class_sampling_weights[c]`。
  - **保护高分器官原则**：对已高分器官（`dev Dice >= 0.80`），保持 `class_loss_weights[c]=1.0`、`class_sampling_weights[c]=1.0` 且 `pseudo_label_class_thresholds[c] >= 0.85`，防止确认偏误与遗忘。
  - **少标签过拟合联动**：当均值 `train_audit_vs_dev_gap > 0.12` 时，同步设 `case_hardness_gamma=0.0`、`focus_ratio=0.25`、`augmentation_profile="strong_spatial"`、`bcp_prob=0.6` 并平滑提升 `unlabeled_consistency_weight`（`0.6 -> 1.0`）。
- **不适用与风险**：
  - 严禁把强类别阈值降至 `< 0.80` 或无依据压缩保护类损失权重 `< 0.5`。
- **执行接口**：`ActionProposal.pseudo_label_class_thresholds` (`[0.50, 0.98]`), `class_loss_weights` (`[0.5, 2.5]`), `class_sampling_weights` (`[0.1, 5.0]`), `focus_ratio` (`[0.0, 0.7]`)。
