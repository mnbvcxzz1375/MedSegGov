# 方法卡：3D Mean Teacher + BCP 双向复制粘贴与类别自适应伪标签（SSL BCP & Adaptive Thresholding）

- **目标问题**：在极少有标签样本（如 ACDC 5% = 4 患者 / 8 例 3D 体积）下，纯监督训练极易对少数患者过拟合（`train_audit_vs_dev_gap` 显著扩大），且固定高置信阈值（如 `0.85`–`0.95`）会造成弱势类别（`RV`/`MLV`）伪标签饥饿、强类主导确认偏误。
- **文献与理论依据**：
  - **Mean Teacher** (Tarvainen & Valpola, NeurIPS 2017, `arXiv:1703.01780`)：使用参数指数移动平均（EMA，`ema_decay ∈ [0.99, 0.999]`，默认 `0.995`）构造稳定教师网络生成无标签伪标签并用于验证/测试推理。
  - **BCP（Bidirectional Copy-Paste）** (Bai et al., CVPR 2023, `arXiv:2305.00673`)：以 `bcp_prob`（默认 `0.5`）在有标签与无标签 3D 补丁间执行双向区域混合（约 `1/3` 体积比例 3D 方框，有标签框贴入无标签背景与无标签框贴入有标签背景成对交替），弥合有标签/无标签分布鸿沟（ACDC 5% 报告 87.59% Dice）；互补分支以 `1 - bcp_prob` 执行 **UniMatch** (Yang et al., CVPR 2023, `arXiv:2208.09910`) 风格强扰动（对比度/Gamma、高斯噪声与 3D Cutout）弱强一致性约束。
  - **类别自适应阈值（FreeMatch SAT / MetaSSL / DHC）**：借鉴 FreeMatch (Wang et al., ICLR 2023, `arXiv:2205.07246`) 自适应阈值与 MetaSSL (Zhao et al., *IEEE TMI* 2026, `arXiv:2509.01144`) / DHC (Wang & Li, MICCAI 2023, `arXiv:2307.11960`) 去偏思想，按类别在 `[0.65, 0.90]`（Schema 边界 `[0.50, 0.98]`）调节 `pseudo_label_class_thresholds`；**显式摒弃 FreeMatch SAF 均匀类别先验假设**，因为 3D 心脏 MRI 中背景体素占比超过 85%，强行均匀先验会导致前景误报膨胀。
  - **UA-MT 连续不确定性门控** (Yu et al., MICCAI 2019, `arXiv:1907.07034`)：对通过类阈值的体素进一步按归一化 Shannon 熵 $u(x)$ 连续加权 $M_u(x) = \mathbb{I}[c_t(x) \ge \tau_{\hat{c}}] (1 - u(x))^{\beta_u}$（`uncertainty_weight` $\beta_u \in [0.0, 3.0]$，默认 `1.0`）。
- **适用前提与调节准则**：
  - 仅在 `ssl_partition` 严格隔离有标签（4 患者）与无标签（76 患者、`oversample_foreground_percent=0.0`、`target=None`）时启用。
  - 当 `ssl_telemetry.pass_rate_by_class[c] < 0.20` 且 `control_dev` Dice 偏低时，下调该类阈值至 `0.65–0.80`；强类保持 `0.85–0.92`；当 `mean_entropy > 0.60` 或训练初期教师尚不稳定时，保持中等 `unlabeled_consistency_weight`（`0.35–0.60`），待熵下降后再温和提升至 `0.7–1.0`。
- **不适用与风险**：
  - 严禁将 `unlabeled_consistency_weight` 在热身结束即拉满至 `> 1.5`，否则教师早期错误会被强行自我巩固。
  - 任何情况下无标签数据加载器不得读取 GT `class_locations` 或反传无标签真实标签梯度。
- **执行接口**：`ActionProposal.unlabeled_consistency_weight` (`[0.0, 2.0]`), `bcp_prob` (`[0.0, 1.0]`), `pseudo_label_class_thresholds` (`[0.50, 0.98]`), `uncertainty_weight` (`[0.0, 3.0]`), `ema_decay` (`[0.90, 0.9999]`)，由 `medagent/semi_supervised.py` 与 `nnUNetTrainerAgent` 执行。
