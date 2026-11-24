---
name: finalize-audit
description: Stage 5 skill for freezing the best qualified checkpoint, running sealed_test evaluation once, and exporting the provenance audit report.
---

# Stage Skill: finalize-audit

## 启用时机
控制器触发 `stop_training` 且 `stage == "finalized"`。

## 执行步骤
1. 加载全局最佳合格检查点 `best_checkpoint`（而非最后一个检查点）。
2. 校验 `HistoryStore` 完整账本（包含所有成功、饱和、失败与回退记录及累计消耗步数）和 `ProvenanceManifest`（记录各分段实际 GPU 型号、`split_sha256`、Skill 版本）。
3. 唯一一次对 `sealed_test`（50 名独立测试患者）执行推理与 `evaluate_checkpoint("sealed_test", ...)`，输出最终报告与逐类指标。

## 严禁行为
- 一旦进入 `finalized` 并读取 `sealed_test` 结果，**严禁以任何理由回退继续训练或重新调参**。
- 不得忽略缺失预测、空预测或空 GT 误报病例。
