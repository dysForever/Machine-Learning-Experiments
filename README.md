# 监督学习手写数字识别

四人使用 scikit-learn 实现八种经典监督学习算法，完成统一数据上的训练评估与前后端演示。以快速完成实验为目标，先跑通基本功能。

## 项目目录

```text
docs/      开发规范与简短 PR 模板
tests/     必要检查
src/       前端、后端、算法、配置与依赖
result/    本地模型和实验结果，生成文件不进 Git
data/      本地数据和固定划分，生成文件不进 Git
README.md  项目入口和运行说明
```

## 文档入口

- [任务书](docs/任务书.md)：总任务、人数和基本功能。
- [项目要求](docs/项目要求.md)：目录、排版、Git 与简单 PR 流程。
- [人员安排](docs/人员安排.md)：四人职责、算法建议、实验口径和完成标准。
- [接口文档](docs/接口文档.md)：前后端接口与算法调用。

## 开发与运行约定

当前为文档与目录骨架，安装、训练和启动命令在功能实现后由 A 补齐。

- 前端位于 `src/frontend/`，后端位于 `src/backend/`，算法位于 `src/ml/`，配置位于 `src/configs/`，Python 依赖位于 `src/requirements.txt`。
- Python 从仓库根运行并设置 `PYTHONPATH=src`；训练和后端保持相同的 `ml.*` 导入名称。
- 八模型共用数据划分和预处理。代码生成 `data/split_manifest.json`；离线训练输出 `result/models/`、`result/metrics.json` 和 `result/predictions.csv`。
- 后端加载本地模型，页面完成样本选择、单模型预测、八模型比较、指标与混淆矩阵展示。
- GitHub 保留源码、配置、依赖、必要测试与开发说明；数据、模型、实验结果、演示材料和实验报告不提交。演示与报告由负责人保存在仓库外。
- 通过个人分支自测后创建 PR，可自行合并；使用[简短 PR 模板](docs/pull_request_template.md)，无需强制他人审批。

## 离线实验与 C 组自测

在仓库根目录、已安装 `src/requirements.txt` 依赖的 Python 环境中运行：

```bash
# 正式八模型训练与汇总，供后端和页面读取
PYTHONPATH=src python -m ml.run_experiment

# C 组四模型独立自测
PYTHONPATH=src python -m ml.run_c
```

正式实验生成 `result/models/<model_id>.joblib`、`result/metrics.json` 和
`result/predictions.csv`，遵循[接口文档](docs/接口文档.md)中的八模型契约。

C 组自测使用相同的公共工厂、固定划分、Pipeline 预处理及评估工具，全部产物写入
`result/group_c/`：四个模型位于 `models/`，局部指标和 1,440 条逐样本预测分别为
`metrics.json` 和 `predictions.csv`。后端读取正式八模型产物；C 组局部结果用于独立自测。
调用 `run_group_c(result_dir)` 时，`result_dir` 表示结果根目录，自测产物同样写入其
`group_c/` 子目录。
