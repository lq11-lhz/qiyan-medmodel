# 启研智模 RC 验收清单

## 1. 本地启动验收

- `python -m py_compile app.py`
- `python scripts/check_env.py`
- `bash scripts/run_app.sh`
- `curl http://127.0.0.1:8501/_stcore/health`

## 2. 本地异步任务验收

- 快速建模创建 `training / quick_modeling` job。
- 标准建模创建 `training / standard_modeling` job。
- 多模型对比创建 `training / model_comparison` job。
- TopK 创建 `training / topk_retrain` 或 `training / advanced_feature_search` job。
- RFE/Forward 创建 `training / rfe_selection` job。
- LASSO/ElasticNet 创建 `training / lasso_selection` 或 `training / elasticnet_selection` job。
- 临床+组学联合建模创建 `training / multiomics_joint` job。
- 页面只展示 job id、status、progress 和结果下载，不同步跑耗时计算。

## 3. 报告生成验收

- `report_generation` job 由 worker 执行。
- 成功生成 Word 和 Excel。
- 缺少 `python-docx` 时 job failed，错误明确为缺少依赖。
- 不存在 fallback docx 静默生成逻辑。

## 4. 外部验证验收

- 已保存模型创建 `external_validation` job。
- worker 加载保存的 pipeline 和 metadata。
- 外部验证不重新 fit scaler / encoder / selector。
- 缺少训练特征时 job failed，错误包含缺失特征名。

## 5. 模型保存验收

- training job 成功后自动保存最佳模型。
- 模型目录为 `outputs/storage/users/{user_id}/models/{model_id}`。
- metadata 包含 feature columns、target column、metrics、training job id。

## 6. 错误任务验收

- failed job 至少记录 `job_id`、`task_type`、`mode`、`user_id`、`error_message`、`failed_stage`、`input_file_path`、`output_dir`、`traceback_summary`。
- `error.txt` 写入 job output_dir。
- running 超时任务可恢复为 queued。

## 7. 路径与存储验收

- 不硬编码 Windows 路径或 WSL 路径。
- 输出目录隔离到 `users/{user_id}/jobs/{job_id}`。
- 模型目录隔离到 `users/{user_id}/models/{model_id}`。
- 当前使用 LocalStorage，可由 `LOCAL_STORAGE_ROOT` 配置根目录。

## 8. 学校服务器预部署验收

- `conda create -n qiyan-medmodel python=3.10 -y`
- `pip install -r requirements.txt`
- `cp .env.example .env`
- `python scripts/check_env.py`
- `python scripts/smoke_test_school_server.py`
- `bash scripts/run_app.sh`
- `bash scripts/run_worker.sh`
- `bash scripts/run_worker_once.sh`

## 9. 暂不进入阿里云部署的原因

- 当前 RC 目标是学校服务器本地预部署验收。
- 先稳定本地 LocalStorage、SQLite、worker 和报告链路。
- OSS、云数据库、反向代理、域名、HTTPS、云端日志告警尚未联调。

## 10. 下一阶段阿里云 cloud_app + OSS 联调准备项

- 抽象 `storage_service` OSS backend。
- 云数据库连接池和迁移策略。
- worker 与 Web 进程的云端部署拓扑。
- OSS 下载 URL 和权限策略。
- 生产密钥管理。
- 日志、监控、告警和失败 job 重试策略。
- 备份与恢复方案。
