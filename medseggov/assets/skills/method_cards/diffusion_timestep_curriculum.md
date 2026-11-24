# 方法卡：扩散时间步课程调度与 DDIM 不确定性加权（Diffusion Timestep Curriculum）

- **目标问题**：在条件 3D 扩散分割范式（`diff_unet` / `ConditionalDiffSeg3D`，$T=100$，3 步 DDIM `75->35->5` 推理）中，均匀采样全区间时间步 $t \in [1, 100]$ 会在早中期把算力浪费在高频细节上，而在后期拓扑已定型时又因高噪声采样分散边界去噪精度。
- **文献与理论依据**：
  - **Diff-UNet / MedSegDiff 时间步分期课程** (Xing et al., 2023; Wu et al., MIDL 2024)：扩散模型天然对应由粗到细的频谱去噪过程——高噪声步（$t \in [45, 95]$）主导全局器官拓扑与宏观定位，低噪声步（$t \in [1, 35]$）主导局部边界锐化与小器官精修；同时在 SSL 中利用双样本随机 DDIM 轨迹方差 + 预测熵联合估计伪标签可靠性。
- **适用前提与调节准则**：
  - 仅当 `exposure_stats.backbone == "diff_unet"` 时启用。
  - **早中期 / 宏观拓扑未稳（`progress < 0.60` 且非边界主导期）**：设置 `diffusion_timestep_mode = "high_noise_topology"`（采样 $t \in [45, 95]$），优先稳定器官全局空间布局与多器官召回。
  - **中后期 / 精修期或边界误差主导（`stage == "targeted_refinement"` 或 `progress >= 0.60` 或边界 FN/FP 突出）**：切换 `diffusion_timestep_mode = "low_noise_boundary"`（采样 $t \in [1, 35]$），集中去噪梯度精修器官边缘与小器官轮廓。
  - 联合 SSL 伪标签门控时，adapter 自动通过 2-sample DDIM 方差与归一化熵共同加权无标签可靠性。
- **不适用与风险**：
  - 非 `diff_unet` 骨干保持 `diffusion_timestep_mode = "uniform"`。
  - 若早期尚未定位成功即切入 `low_noise_boundary`，会导致模型只修补局部噪点而无法纠正整器官漏检或错位。
- **执行接口**：`ActionProposal.diffusion_timestep_mode` (`"uniform" | "high_noise_topology" | "low_noise_boundary"`)，由 `ConditionalDiffSeg3D` 执行。
