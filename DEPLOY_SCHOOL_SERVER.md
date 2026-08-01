# 启研智模学校服务器预部署说明

本文档用于学校服务器本地预部署验收。当前阶段只验证本地页面、异步 worker、报告生成、模型保存和外部验证，不对外公开，不接阿里云，不接 OSS。

## 1. 当前架构

- `app.py`：Streamlit 本地页面、登录/管理入口、参数收集、job 创建、job 状态展示和结果下载入口。
- `cloud_app/jobs.py`：任务创建、查询、claim、状态更新、结果登记的轻量接口层。
- `school_worker/`：学校服务器本地计算 worker。负责 claim queued job，并执行训练、外部验证、报告生成和模型保存。
- `services/storage_service.py`：当前使用 `LocalStorage`，默认根目录为 `outputs/storage`，可通过 `LOCAL_STORAGE_ROOT` 覆盖。未来可替换为 OSS 实现。
- `services/report_service.py`：worker 侧完整 Word / Excel 报告生成。缺少 `python-docx` 时 job 必须 failed，不生成 fallback docx。
- `services/training_modes.py`：`training` job 的 `mode` 分发，包括 `quick_modeling`、`standard_modeling`、`model_comparison`、`topk_retrain`、`rfe_selection`、`lasso_selection`、`elasticnet_selection`、`advanced_feature_search`、`multiomics_joint`。

## 2. 预部署目标

- 只在学校服务器本地运行页面和 worker。
- 暂时不对外公开访问。
- 暂时不接阿里云。
- 暂时不接 OSS。
- 先跑通 worker、demo、报告生成、模型保存、外部验证、失败任务错误追踪。

## 3. 环境准备

建议使用 Python 3.10+。

```bash
conda create -n qiyan-medmodel python=3.10 -y
conda activate qiyan-medmodel
pip install -r requirements.txt
```

复制环境模板：

```bash
cp .env.example .env
```

建议学校服务器本地预部署保留以下默认值：

```bash
APP_ENV=development
QIYAN_PYTHON_BIN=/mnt/diskB/lqq/miniforge3/envs/qiyan-medmodel/bin/python
STORAGE_BACKEND=local
LOCAL_STORAGE_ROOT=outputs/storage
DATABASE_URL=sqlite:///outputs/storage/qiyan_medmodel.db
WORKER_POLL_INTERVAL=5
WORKER_STALE_RUNNING_MINUTES=30
```

检查 `python-docx`：

```bash
python -c "import docx; print('python-docx ok')"
```

初始化数据库和 storage 目录：

```bash
mkdir -p outputs/storage
python scripts/check_env.py
```

如果需要创建管理员账号：

```bash
python scripts/create_admin.py
```

## 4. 启动方式

启动 Streamlit 页面：

```bash
bash scripts/run_app.sh
```

启动 worker：

```bash
bash scripts/run_worker.sh
```

只执行一个 queued job：

```bash
bash scripts/run_worker_once.sh
```

后台运行建议：

```bash
tmux new -s qiyan-app
bash scripts/run_app.sh
```

```bash
tmux new -s qiyan-worker
bash scripts/run_worker.sh
```

或：

```bash
nohup bash scripts/run_app.sh > logs/app.log 2>&1 &
nohup bash scripts/run_worker.sh > logs/worker.log 2>&1 &
```

## 5. 验收方式

编译检查：

```bash
python -m py_compile app.py services/training_modes.py school_worker/executor.py services/report_service.py services/storage_service.py services/job_service.py cloud_app/jobs.py scripts/demo_async_job_flow.py scripts/demo_async_job_modes.py scripts/check_env.py scripts/smoke_test_school_server.py
```

环境检查：

```bash
python scripts/check_env.py
```

异步 mode 验收：

```bash
python scripts/demo_async_job_modes.py
```

完整异步流程验收：

```bash
python scripts/demo_async_job_flow.py
```

学校服务器 smoke test：

```bash
python scripts/smoke_test_school_server.py
```

Streamlit health check：

```bash
curl http://127.0.0.1:8501/_stcore/health
```

查看输出目录：

```bash
find outputs/storage -maxdepth 5 -type f | head -50
```

查看 failed job：

```bash
python - <<'PY'
from services import job_service
for job in job_service.list_jobs(status="failed", limit=20):
    print(job["job_id"], job["task_type"], job.get("error_message"))
PY
```

## 6. 常见错误排查

### python-docx 缺失

现象：`report_generation` job failed，`error_message` 包含 `缺少 python-docx，请安装依赖`。

处理：

```bash
pip install python-docx
python scripts/check_env.py
```

### 路径权限不足

现象：storage 或报告写入失败。

处理：

```bash
mkdir -p outputs/storage
chmod -R u+rwX outputs
python scripts/check_env.py
```

### 数据库不可写

现象：job 创建失败或 SQLite readonly。

处理：确认 `DATABASE_URL` 指向当前用户可写目录，例如：

```bash
DATABASE_URL=sqlite:///outputs/storage/qiyan_medmodel.db
```

### worker 没有 claim job

检查：

```bash
python -m school_worker.worker --once
```

确认 job 状态为 `queued`，并且 worker 使用同一个 `DATABASE_URL`。

### 外部验证缺少训练特征

现象：`external_validation` job failed，错误包含缺失特征名。

处理：外部验证集必须包含训练时保存模型 metadata 中的全部 `feature_columns`，顺序由 worker 对齐，不需要手动排序。

### 报告生成失败

检查 `outputs/storage/users/{user_id}/jobs/{job_id}/error.txt` 和 job 的 `error_message`。优先确认 `python-docx`、`openpyxl`、写入权限。

### 模型文件不存在

确认训练 job 成功，且 `saved_model.model_artifact_path` 存在。不要手动移动 `outputs/storage/users/{user_id}/models/{model_id}`。

### stale running job 恢复

worker 启动时会按 `WORKER_STALE_RUNNING_MINUTES` 恢复超时 running job：

```bash
WORKER_STALE_RUNNING_MINUTES=30 bash scripts/run_worker_once.sh
```

已成功的 job 不会重复执行；claim 使用 SQLite `BEGIN IMMEDIATE`，避免两个 worker 同时 claim 同一任务。
