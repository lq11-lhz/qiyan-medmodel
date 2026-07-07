# ClinInsight Studio / 启研智模医学数据智能建模平台

面向医学科研表格数据的单机或内网 Streamlit 平台，支持快速建模、标准建模、外部验证、Word 报告和 Excel 结果导出。本版本增加本地用户认证、任务历史、反馈与管理员后台；不包含校外服务器、worker 或跨服务器任务队列。

## 功能概览

- 中文 Excel / CSV：中文文件名、sheet、列名、分类标签和目标变量可原样显示与导出。
- Excel 多 sheet 选择；CSV 自动尝试 `utf-8-sig`、`utf-8`、`gbk`、`gb18030`。
- 中文图表与 Word/Excel 报告；缺少中文字体时页面提示安装字体。
- 注册、登录、退出、邮箱/短信验证码和 `admin` / 普通用户权限。
- 任务历史、阶段事件、耗时、错误摘要、反馈留言和管理员查看/处理。
- 训练结果复用：相同配置不重复训练，报告导出直接使用已完成结果。

## 安装与启动

```bash
conda create -n clininsight python=3.10
conda activate clininsight
pip install -r requirements.txt
streamlit run app.py
```

数据、数据库、上传文件和生成报告保存在本机工作目录下；部署到内网服务器时请为 `data/` 与 `outputs/` 配置仅服务账号可读写的权限。

## 数据库初始化

默认数据库路径为 `data/clininsight.db`，首次启动应用会自动建表。也可手动执行：

```bash
python -c "from src.platform_services import initialize_database; initialize_database(); print('database initialized')"
```

通过 `APP_DB_PATH` 可指定其他 SQLite 文件路径，后续切换 PostgreSQL 时只需替换 `src/platform_services.py` 的访问层。

## 创建管理员

```bash
python scripts/create_admin.py --username admin --password "change-this-password" --email admin@example.org
```

管理员登录后可查看用户、任务状态、错误事件、功能使用日志和反馈，并更新反馈处理状态。普通用户访问后台会被拒绝。

## 认证配置

将所需变量设置为服务器环境变量；示例见 `config.env.example`。

邮箱验证码使用 SMTP：

```text
SMTP_HOST, SMTP_PORT, SMTP_USERNAME, SMTP_PASSWORD, SMTP_FROM, SMTP_USE_TLS
```

短信验证码当前提供 `SMS_PROVIDER=aliyun` 的真实 RPC 接入结构：

```text
SMS_PROVIDER, SMS_ACCESS_KEY_ID, SMS_ACCESS_KEY_SECRET, SMS_SIGN_NAME,
SMS_TEMPLATE_CODE, SMS_REGION
```

生产环境未配置 SMTP 或短信供应商参数时，页面会提示“认证服务未配置”，不会伪造发送成功。验证码数据库中仅保存哈希，10 分钟过期，消费后记录 `consumed_at`，同一目标 60 秒内不能重复发送。

本地开发可使用固定验证码：

```text
APP_ENV=development
DEV_AUTH_CODE=246810
AUTH_CODE_SECRET=replace-with-random-local-secret
```

`DEV_AUTH_CODE` 仅在 `APP_ENV=development` 时生效；生产环境必须使用真实邮件或短信服务。

## 数据库表

| 表 | 用途 | 关键内容 |
| --- | --- | --- |
| `users` | 用户与权限 | 用户名、邮箱/手机认证状态、密码哈希、角色、登录时间 |
| `verification_codes` | 认证审计 | 验证码哈希、类型、过期/消费时间、发送状态、供应商摘要 |
| `modeling_tasks` | 用户任务历史 | 原始中文文件名、安全文件名、sheet、目标列、模型、进度、指标摘要、报告路径 |
| `task_events` | 阶段状态 | 文件读取、预处理、训练、外部验证、图表、报告及失败事件 |
| `feature_usage_logs` | 功能使用日志 | 用户、关联任务、页面与操作，不记录原始医学数据内容 |
| `feedback` | 反馈处理 | 问题描述、联系方式、关联任务、处理状态及管理员备注 |

日志表只保存必要元信息、指标摘要和错误摘要，不保存上传表格的原始医学记录。

## 中文表格验证

执行真实训练、导出和服务层验证：

```bash
python scripts/verify_chinese_platform.py
```

脚本在 `test_outputs/中文平台验证/` 下生成并验证：

- `测试数据_中文.xlsx`，sheet 为 `临床数据`，列为 `年龄、性别、CRP、治疗结局`，标签为 `有效、无效`。
- UTF-8-SIG 与 GBK 两种中文 CSV。
- `中文建模结果.xlsx` 与 `中文医学分析报告.docx`。
- 注册、开发邮箱验证码、生产短信缺配明确报错、登录、任务状态、admin 查看任务、反馈提交与更新。

既有建模烟测：

```bash
python tests/test_standard_modeling_smoke.py
python tests/test_feature_flow.py
python tests/check_streamlit_ui_compat.py
```

## 部署前人工配置

- 安装 `requirements.txt` 中的全部依赖，特别是 `python-docx` 和生成图表所需的 `kaleido`。
- 在服务器安装可覆盖中文字符的字体，例如 Microsoft YaHei、SimHei 或 Noto Sans CJK SC。
- 配置真实 SMTP 和/或阿里云短信服务密钥，设置强随机 `AUTH_CODE_SECRET`。
- 设置首个管理员账号并保护 SQLite 数据库与 `outputs/uploads/` 权限。
- 若需对 Word 报告进行自动页面渲染检查，安装 LibreOffice 或兼容文档转换程序。
## 认证与数据库

本地开发默认使用 SQLite，连接通过环境变量配置：

```bash
DATABASE_URL=sqlite:///data/qiyan_medmodel.db
```

生产环境可切换为 PostgreSQL：

```bash
DATABASE_URL=postgresql+psycopg2://user:password@host:5432/qiyan_medmodel
```

初始化数据库：

```bash
python scripts/init_db.py
```

创建管理员：

```bash
python scripts/create_admin.py --username admin --password strong-password --email admin@example.com
```

也可以指定平台账号：

```bash
python scripts/create_admin.py --account-id qy10000001 --username admin --password strong-password
```

验证码配置：

- 邮箱：`SMTP_HOST`、`SMTP_PORT`、`SMTP_USERNAME`、`SMTP_PASSWORD`、`SMTP_FROM`、`SMTP_USE_TLS`
- 短信：`SMS_PROVIDER`、`SMS_ACCESS_KEY_ID`、`SMS_ACCESS_KEY_SECRET`、`SMS_SIGN_NAME`、`SMS_TEMPLATE_CODE`、`SMS_REGION`

开发环境可设置固定验证码：

```bash
APP_ENV=development
DEV_AUTH_CODE=246810
```

固定验证码只在 `APP_ENV=development` 时生效。生产环境不会打印或返回验证码。
