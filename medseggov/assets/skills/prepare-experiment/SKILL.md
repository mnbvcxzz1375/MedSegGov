---
name: prepare-experiment
description: Stage 1 skill for verifying ACDC data splits, protocol locks, and environment readiness prior to training.
---

# Stage Skill: prepare-experiment

## 启用时机
在正式启动基线训练或自适应控制之前执行一次。

## 必须核查的证据
1. 数据划分患者级互不重叠校验（`assert_patient_disjointness`）：确认 `train`（80 患者）、`control_dev`（20 患者）、`sealed_test`（50 患者）三集完全隔离，`split_sha256` 已记录到 `ProvenanceManifest`。
2. `EvaluationProtocol` 与 `StageAndBudgetPolicy` 已锁定为不可变配置。
3. 工程验收测试（含无干预等价测试）全部通过。

## 允许操作
- 运行数据完整性检查、生成 `ProvenanceManifest`、校验环境与 GPU 型号。

## 严禁行为
- 严禁读取 `sealed_test`（`labelsTs_sealed/`）内容或对其进行任何预测/评价。
- 严禁篡改患者划分、空 GT 统计规则或忽略漏诊病例。
