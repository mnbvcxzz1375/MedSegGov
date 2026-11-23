---
name: baseline-calibration
description: Stage 2 skill for warmup / fixed-baseline training calibration and establishing the stage reference checkpoint.
---

# Stage Skill: baseline-calibration

## 启用时机
处于热身阶段（`stage == "baseline"` 或 `used_optimizer_steps < warmup_steps`）或运行固定对照组（Arm A）。

## 必须核查的证据
1. `train_monitor` 损失收敛是否数值有限（无 NaN/Inf）。
2. 在热身结束时对固定 `control_dev`（20 患者）执行完整病例评估，建立**阶段参考检查点 (`ref`)** 与各保护类别基准分数 $D_c^{\mathrm{ref}}$。

## 允许动作
- 保持默认基线策略（`policy_version == 0` / `action_type == "keep_current"`）。

## 严禁行为
- 热身期间不得提前开启激进类别重采样或改变损失权重。
- 不得以未固定的随机 patch pseudo Dice 代替 `control_dev` 完整评估建立参考点。
