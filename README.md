# 异常日志数据分析：代码与模型仓库

本仓库用于处理服务器异常日志和设备信息，构建固定时间窗口及季度特征，并通过季度滚动验证训练和评估二分类模型。仓库保留特征工程程序、训练程序、预处理元数据、模型文件和汇总评估结果，不包含原始数据、加工后的逐样本特征或逐样本预测结果。

## 仓库范围

已包含：

- `src/`：22 个数据处理、特征工程、滚动切分、模型训练和调优脚本。
- `artifacts/`：3 个小样本模型及其汇总指标。
- `result/`：季度滚动模型、调优模型、预处理元数据、汇总指标、特征重要性和诊断图。
- `metadata/`：小样本模型依赖的预处理元数据。
- `MODEL_MANIFEST.json`：所有模型的类型、特征数、阈值、元数据位置、大小和 SHA-256。
- `MODEL_INDEX.md`：模型分组和使用注意事项。

明确不包含：

- `data/` 下的原始 CSV 数据。
- 由程序生成的 Parquet 特征、训练集和验证集。
- `validation_predictions.csv`、`calibration_predictions.csv` 和 `test_predictions.csv` 等逐样本输出。

当前模型共 57 个，合计约 63.8 MiB，最大单文件约 4.35 MiB，因此可以直接使用普通 Git，不需要 Git LFS。模型是训练数据的派生产物，仍应只向有权限的人员提供。

## 环境

项目验证环境为 Python 3.12.13，依赖版本固定在 `requirements.txt`。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux 或 macOS 可将 Python 命令替换为对应虚拟环境中的 `python`。

## 数据准备

数据文件不随仓库发布。取得合法授权后，将以下文件放入本地 `data/`：

```text
data/
  round1_train_nc_down.csv
  round1_train_nc_exceptions.csv
  round1_train_nc_info.csv
  round1_train_nc_sample_label.csv
```

具体说明见 `data/README.md`。`.gitignore` 已阻止原始数据、Parquet 特征和逐样本预测结果被意外提交，不应使用 `git add -f` 绕过这些规则。

## 主要流程

所有命令都从仓库根目录执行。每个脚本均支持 `--help` 查看完整参数。

### 1. 聚合异常日志

```powershell
.\.venv\Scripts\python.exe src\aggregate_exceptions.py
```

该步骤按时间桶压缩重复异常日志，为时间窗口计算生成本地 Parquet 文件。可使用 `--max-rows` 做小样本试跑，取值为 `0` 时处理全量数据。

### 2. 按季度生成时间窗口特征

```powershell
.\.venv\Scripts\python.exe src\build_quarterly_features.py
```

默认生成 48 小时时间窗口的季度特征。可以使用 `--start-quarter`、`--end-quarter` 和 `--max-quarters` 控制处理范围。

### 3. 构建季度滚动切分

```powershell
.\.venv\Scripts\python.exe src\rolling_time_split.py
```

该步骤按时间顺序构建扩展训练窗口和整季度验证集。默认通过 `--purge-hours 48` 在训练集与验证集之间保留隔离区，避免窗口重叠造成时间泄漏。

### 4. 训练滚动模型

```powershell
.\.venv\Scripts\python.exe src\run_rolling_models.py
```

入口程序读取滚动折和季度特征，为每一折独立拟合预处理参数，然后训练多个分类器。可使用 `--start-fold` 和 `--max-folds` 分批执行。

### 5. 运行调优与诊断

```powershell
.\.venv\Scripts\python.exe src\tune_lightgbm_class_weight.py --help
.\.venv\Scripts\python.exe src\tune_lightgbm_quarter_holdout_threshold.py --help
.\.venv\Scripts\python.exe src\run_feature_optimization_pilot.py --help
.\.venv\Scripts\python.exe src\diagnose_lightgbm_train_fit.py --help
.\.venv\Scripts\python.exe tools\run_lightgbm_temporal_drift.py --jobs 4 --threads 4
```

调优脚本覆盖类别权重、模型内部参数、分类阈值和组合特征实验。外层季度验证集只用于最终评价，不参与模型拟合、参数选择或阈值选择。

`run_lightgbm_temporal_drift.py` 使用内部时间段选择树数、独立校准期选择一次 F1 阈值，然后冻结模型、预处理、类别权重和阈值评估 2019Q1–2020Q4。脚本同时输出逐季度指标、active-event recall、top-30 特征 PSI、固定阈值 permutation importance、单变量 AUC/KS、失效候选摘要、图表和可复现运行清单；2021Q1 没有正样本，只作为负样本告警率和输入漂移补充。

## 模型文件

每个 `.joblib` 文件保存一个字典，核心字段通常包括：

- `model`：已拟合分类器。
- `feature_columns`：模型要求的输入特征顺序。
- `default_threshold`：默认分类阈值。
- `diagnostic_threshold` 或 `selected_threshold`：实验中选择的阈值，具体含义以同目录的 `metrics.json` 或 `threshold_config.json` 为准。
- `preprocessing_metadata`：仓库内相对路径，指向对应预处理配置。

示例：

```python
from pathlib import Path

import joblib

artifact_path = Path(
    "result/rolling_quarter_models/fold_01/lightgbm/lightgbm.joblib"
)
artifact = joblib.load(artifact_path)

model = artifact["model"]
feature_columns = artifact["feature_columns"]
threshold = artifact.get("selected_threshold", artifact.get("diagnostic_threshold", 0.5))
metadata_path = Path(artifact["preprocessing_metadata"])
```

输入矩阵必须使用完全一致的预处理规则和 `feature_columns` 顺序。季度折模型代表相应历史窗口下的评估产物，并不自动等同于面向未来所有时段的生产模型。加载 `joblib` 会执行序列化对象中的代码，只应加载可信仓库中的文件。

运行以下命令可验证全部模型、元数据路径和哈希：

```powershell
.\.venv\Scripts\python.exe tools\validate_model_artifacts.py
```

## 目录结构

```text
src/                 数据处理、特征工程、训练和调优程序
artifacts/           小样本试运行模型
result/              滚动模型、实验模型和汇总结果
metadata/            小样本模型的预处理元数据
tools/               模型完整性检查工具
data/README.md       数据取得和本地放置说明
MODEL_INDEX.md       模型分组说明
MODEL_MANIFEST.json  模型校验清单
requirements.txt     Python 依赖版本
```

## 推送到 GitHub

本目录使用全新的 Git 历史，不引用原全量仓库中的任何数据对象。创建空的 GitHub 仓库后，在本地执行：

```powershell
git remote add origin https://github.com/<账号>/<仓库名>.git
git push -u origin main
```

接收方执行 `git clone` 后，VS Code 和 GitLens 会自动识别仓库。GitHub 仓库建议设置为私有；私有仓库也不能替代竞赛数据许可、公司日志保密要求或模型分发授权。
