# 启研智模｜QiYan MedModel 部署说明

目标服务器访问地址：

```bash
http://219.223.206.111:8501
```

目标项目目录：

```bash
/mnt/diskB/lqq/qiyan_medmodel
```

## 1. 准备代码目录

在服务器上创建项目目录，并把项目代码上传到该目录。不要上传本地真实测试数据、真实患者数据、`test/`、`test_outputs/` 或临时导出结果。

```bash
mkdir -p /mnt/diskB/lqq/qiyan_medmodel
cd /mnt/diskB/lqq/qiyan_medmodel
```

## 2. 创建 Python 环境

推荐使用 Python 3.10 或 3.11。

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 3. 配置访问密码

不要把真实密码写进代码。二选一配置即可：

方式 A：使用环境变量

```bash
export APP_PASSWORD='替换为真实强密码'
```

方式 B：使用 Streamlit secrets

```bash
mkdir -p .streamlit
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
nano .streamlit/secrets.toml
```

`app.py` 会优先读取 `st.secrets["APP_PASSWORD"]`，其次读取环境变量 `APP_PASSWORD`。如果两者都未配置，则不会启用访问密码。

## 4. 启动服务

```bash
chmod +x scripts/run_server.sh
PORT=8501 ./scripts/run_server.sh
```

脚本实际执行：

```bash
streamlit run app.py --server.address 0.0.0.0 --server.port ${PORT:-8501} --server.headless true
```

## 5. 导师访问链接

```bash
http://219.223.206.111:8501
```

如果服务器防火墙或安全组未开放 8501 端口，需要先开放 TCP 8501。

## 6. 隐私与数据要求

- 上传服务器前先排除本地测试数据和真实病例数据。
- 使用系统前先对数据脱敏。
- 不要上传姓名、身份证号、住院号、手机号、详细住址等敏感信息。
- 不要把真实访问密码写入 `app.py`、`requirements.txt`、`DEPLOY.md` 或其他代码文件。
