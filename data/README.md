# 数据目录说明

本目录故意不包含任何原始数据、加工特征、训练样本、验证样本或逐样本预测结果。

取得天池竞赛数据或内部日志的合法访问权限后，将原始文件放在本地：

```text
data/
  round1_train_nc_down.csv
  round1_train_nc_exceptions.csv
  round1_train_nc_info.csv
  round1_train_nc_sample_label.csv
```

程序会在 `data/processed/` 下生成聚合日志、季度窗口特征和滚动切分文件。这些文件均被 `.gitignore` 排除，只保留在本地。

注意：

- 不要使用 `git add -f` 强制提交数据文件。
- 在共享代码或模型前，确认接收方具有相同的数据和模型使用权限。
- 如果文件名或存放位置不同，请通过各脚本的命令行参数显式指定路径。
- 仓库中的预处理元数据只包含特征定义、编码规则、统计量和样本量汇总，不包含逐样本记录。

