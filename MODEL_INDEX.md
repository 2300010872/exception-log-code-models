# 模型索引

本仓库共包含 57 个 `.joblib` 模型，合计约 63.8 MiB。模型单文件均小于 5 MiB，可由普通 Git 管理。

| 分组 | 数量 | 约占空间 | 说明 |
|---|---:|---:|---|
| `artifacts/*_sample/` | 3 | 0.91 MiB | 小样本试运行模型 |
| `artifacts/lightgbm_temporal_drift/` | 1 | 0.79 MiB | 冻结 B 配置时间漂移实验模型 |
| `result/rolling_quarter_models/` | 30 | 49.63 MiB | 10 个季度滚动折，每折保存多个分类模型 |
| `result/exception_types_smoke/` | 3 | 0.08 MiB | 异常类型特征冒烟验证 |
| `result/feature_optimization_pilot/` | 3 | 2.89 MiB | 组合特征试验 |
| `result/feature_optimization_compact_v2_pilot/` | 3 | 2.66 MiB | 精简组合特征试验 |
| `result/lightgbm_class_weight_pilot/` | 3 | 2.89 MiB | 类别权重试验 |
| `result/lightgbm_threshold_quarter_holdout/` | 3 | 2.88 MiB | 整季度校准阈值试验 |
| `result/lightgbm_train_fit_diagnostic/` | 1 | 0.66 MiB | 全训练集重拟合与 loss 诊断 |
| `result/lightgbm_tuning_pilot/` | 3 | 0.13 MiB | 参数调优试验 |
| `result/lightgbm_tuning_f1_pilot/` | 3 | 0.15 MiB | 以主指标选择参数的试验 |
| `result/lightgbm_tuning_nested_f1_pilot/` | 1 | 0.14 MiB | 嵌套滚动调优试验 |

`result/lightgbm_threshold_pilot/` 和 `result/lightgbm_threshold_multiquarter/` 主要保存阈值配置和评估汇总，没有重复保存模型。

每个模型应和以下配套文件一起理解：

- 同目录的 `metrics.json`：模型参数、样本量和评价结果。
- 同目录的 `feature_importance.csv`：训练后特征重要性。
- 对应折的 `model_ready/preprocessing_metadata.json`：预处理规则和特征顺序。
- 阈值实验目录中的 `threshold_config.json`：阈值来源和适用折。

这里没有把某一个模型标记为统一的“最终生产模型”。季度滚动模型用于评估不同时间段的泛化能力；部署前应根据目标预测时间、允许使用的历史数据范围和外层季度结果重新确定训练截止时间，并在不接触未来标签的前提下重拟合最终模型。

完整的机器可读清单位于 `MODEL_MANIFEST.json`。可使用以下命令重新校验和生成清单：

```powershell
.\.venv\Scripts\python.exe tools\validate_model_artifacts.py
```
