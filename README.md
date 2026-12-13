# 监督学习手写数字识别

四人使用 scikit-learn 实现八种经典监督学习算法，完成统一数据上的训练评估与前后端演示。以快速完成实验为目标，先跑通基本功能。

## 项目目录

```text
docs/          开发规范与简短 PR 模板
tests/         数据、模型和接口的必要检查
src/           前端、后端、算法、配置与依赖
result/        本地模型和实验结果，生成文件不进 Git
data/          本地数据和固定划分，生成文件不进 Git
README.md      项目入口和运行说明
```

## 文档入口

- [任务书](docs/任务书.md)：总任务、人数和基本功能。
- [项目要求](docs/项目要求.md)：目录、排版、Git 与简单 PR 流程。
- [人员安排](docs/人员安排.md)：四人职责、算法建议、实验口径和完成标准。
- [接口文档](docs/接口文档.md)：前后端接口与算法调用。

## 环境要求

| 用途 | 版本 |
| --- | --- |
| Python | 3.12（与 `src/requirements.txt` 中的 scikit-learn 版本配套） |
| Node.js | 20.x（至少 20.19）或 22.12 及以上，仅前端开发与构建需要 |
| pnpm | 与 Node 配套的当前版本 |

模型由 joblib 保存，**训练与服务必须使用同一套 scikit-learn、numpy 版本**，否则可能出现加载告警或预测不一致。

## 安装依赖

先在仓库根目录创建并激活 Python 环境。

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux：

```bash
python -m venv .venv
source .venv/bin/activate
```

在已激活的环境中安装依赖。以下命令适用于两个平台。

```bash
python -m pip install -r src/requirements.txt
python -m pip install -r src/requirements-dev.txt   # 只在运行接口测试时需要

cd src/frontend
pnpm install --frozen-lockfile
cd ../..
```

## 训练与生成结果（离线，一次即可）

在仓库根目录执行，训练和评估只在此处发生，后端不重新训练：

Windows PowerShell：

```powershell
$env:PYTHONPATH = "src"
python -m ml.run_experiment
```

macOS / Linux：

```bash
PYTHONPATH=src python -m ml.run_experiment
```

成功后在本地生成（均不进入 Git）：

```text
result/models/<model_id>.joblib   八个模型
result/metrics.json               八模型指标、每类指标与混淆矩阵
result/predictions.csv            360×8 条逐样本预测
data/split_manifest.json          固定划分的行索引
```

### C 组四模型自测（可选）

Windows PowerShell：

```powershell
$env:PYTHONPATH = "src"
python -m ml.run_c
```

macOS / Linux：

```bash
PYTHONPATH=src python -m ml.run_c
```

C 组自测复用同一套公共工厂、固定划分和评估工具，产物写入 `result/group_c/`
（四个模型、局部 `metrics.json` 与 1,440 条逐样本预测），不会覆盖正式八模型；
后端始终读取 `result/models/` 与 `result/metrics.json`。

## 启动

### 方式一：开发模式（前后端分离）

终端 1 从仓库根目录启动后端，使用已激活的 Python 环境。

Windows PowerShell：

```powershell
$env:PYTHONPATH = "src"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

macOS / Linux：

```bash
PYTHONPATH=src python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

终端 2 从仓库根目录启动前端。

```bash
cd src/frontend
pnpm dev
```

打开 <http://127.0.0.1:5173>，页面通过 Vite 代理访问 `/api`。

### 方式二：单端口演示（构建后由后端托管）

从仓库根目录构建前端。

```bash
cd src/frontend
pnpm build          # 生成 src/frontend/dist
cd ../..
```

回到仓库根目录后，启动后端。

Windows PowerShell：

```powershell
$env:PYTHONPATH = "src"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

macOS / Linux：

```bash
PYTHONPATH=src python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

打开 <http://127.0.0.1:8000>。后端启动时自动加载 `result/models/` 下已训练模型，重启无需重新训练。

## 测试

Windows PowerShell：

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

macOS / Linux：

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

接口检查使用临时目录中的小型模型，不依赖本地训练产物；模型与实验检查会重新训练并核对指标。

## 接口一览

| 方法与路径 | 说明 |
| --- | --- |
| `GET /api/v1/models` | 八个模型的编号、显示名与是否已加载 |
| `GET /api/v1/samples` | 固定测试集 360 条样本 |
| `POST /api/v1/predict` | 单模型预测，返回类别与单样本耗时 |
| `POST /api/v1/compare` | 同一输入运行全部八个模型并给出是否一致 |
| `GET /api/v1/metrics` | 本地 `result/metrics.json` 原样返回 |

字段、校验与错误码见[接口文档](docs/接口文档.md)。

## 页面功能

- 样本选择：按真实标签筛选 360 个测试样本，点选后显示放大像素图。
- 单模型预测：选择任一已加载模型，显示预测类别与推理耗时。
- 八模型对比：同一份像素运行八个模型，标出误判与结果是否一致。
- 指标展示：Accuracy、macro-P/R/F1、训练与推理耗时、每类指标。
- 混淆矩阵：按模型切换，行是真实类别、列是预测类别。

## 常见问题

| 现象 | 处理 |
| --- | --- |
| 页面提示“模型 x/8” | `result/models/` 缺少模型，先执行训练入口 |
| 指标区提示不可用 | 缺少 `result/metrics.json`，训练后重启后端 |
| 模型加载告警或结果异常 | 训练与服务环境的 scikit-learn 版本不一致，按 `src/requirements.txt` 重建环境 |
| 前端 5173 打不开 | 先启动后端 8000，再执行 `pnpm dev`；或改用单端口方式 |
| 端口被占用 | 换 `--port` 并同步修改 `src/frontend/vite.config.js` 的代理目标 |

演示与实验报告由 B 保存在仓库外；仓库只保留源码、配置、依赖、测试与本文档。
