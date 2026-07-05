# CoolingModel

机房冷源系统四类设备的灰箱建模工程，用于完成原始点位数据清洗、特征生成、机理基线拟合、残差模型训练和在线推理服务部署。

工程当前覆盖的设备类型包括：

- 冷冻水泵（CHP）
- 冷却水泵（CWP）
- 冷却塔（CT）
- 冷水机组（Chiller）

## 目录结构

```text
.
├── analysis/              # 单设备分析、增量分析、结果存储
├── apps/                  # API 服务和简单 Web 页面
├── common/                # 配置、数据库、日志、表结构初始化
├── configs/               # 主配置和点位字典
├── data_pipeline/         # ODS / DWD 数据处理流程
├── features/              # 四类设备特征生成逻辑
├── model_files/           # 已训练模型及机理基线参数
├── models/                # 模型训练、推理和注册相关代码
├── physics_baseline/      # 机理基线模型
├── scripts/               # 命令行入口脚本
├── tests/                 # 单元测试
├── .env.example           # 环境变量示例
├── configs/config.yaml    # 主配置文件
└── requirements.txt       # Python 依赖
```

## 环境准备

建议使用 Python 3.10 或更高版本。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux / macOS：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 配置

复制环境变量模板并填写本地连接信息：

```powershell
Copy-Item .env.example .env
```

Linux / macOS：

```bash
cp .env.example .env
```

主要配置项：

| 配置项 | 说明 |
| --- | --- |
| `DB_HOST` | MySQL 地址 |
| `DB_PORT` | MySQL 端口 |
| `DB_USER` | 数据库用户名 |
| `DB_PASS` | 数据库密码 |
| `DB_NAME` | 数据库名 |
| `MODEL_DIR` | 模型文件目录，默认 `./model_files` |
| `DATA_DIR` | 本地数据缓存目录，默认 `./data` |
| `API_HOST` | API 监听地址 |
| `API_PORT` | API 服务端口 |

`configs/config.yaml` 中保留了默认参数和表名配置，实际部署时优先通过 `.env` 注入环境变量。

## 数据处理与训练流程

### 1. 生成 DWD 数据

从原始点位表读取数据，执行清洗、重采样、异常点处理，并保存本地 parquet 缓存。

```bash
python scripts/run_dwd.py
```

强制重新清洗：

```bash
python scripts/run_dwd.py --force
```

### 2. 生成特征表

基于 DWD 缓存生成四类设备特征表。

```bash
python scripts/run_features.py
```

生成结果默认写入 `data/` 目录。

### 3. 训练模型

训练流程包括两部分：

1. 拟合四类设备的机理基线模型；
2. 基于机理残差训练 LightGBM 残差模型。

```bash
python scripts/run_train.py
```

训练完成后，模型文件保存到 `model_files/`。

## 启动推理服务

```bash
python scripts/run_api.py
```

默认服务地址：

```text
http://127.0.0.1:8900
```

FastAPI 文档地址：

```text
http://127.0.0.1:8900/docs
```

Windows 环境下，如果配置的 worker 数量大于 1，启动脚本会自动降为单 worker，避免多进程兼容问题。

## 测试

```bash
pytest
```

测试用例主要覆盖：

- 自动刷新逻辑
- 单设备特征分析
- 增量分析流程
- 设备 API 行为

## 数据与安全约定

仓库不提交以下内容：

- `.env` 本地环境变量文件
- 原始采集数据和训练数据
- 本地 parquet 缓存
- 日志文件
- 报告输出
- IDE 缓存和 agent 指导文件

需要接入真实数据库时，请在本地 `.env` 中配置连接信息。不要将真实地址、账号、密码或生产数据提交到仓库。

## 典型运行顺序

```bash
python scripts/run_dwd.py --force
python scripts/run_features.py
python scripts/run_train.py
python scripts/run_api.py
```

如果已经存在可用模型，也可以直接启动 API 服务。
