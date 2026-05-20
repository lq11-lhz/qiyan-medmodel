# Demo Stability Checklist

## 已修复的阻断问题

- 修复 `result_view_split` 在 `st.selectbox(key="result_view_split")` 创建后被再次写入导致的 `StreamlitAPIException`。
- 外部验证完成后不再直接修改 widget key，改为写入 `_prefer_external_result_view`，由结果来源选择器在下次渲染前消费。
- 新增 `safe_selectbox()` 与 `ensure_result_view_split_default()`，确保选择器默认值只在控件创建前初始化。
- 新增 `render_current_step_safely()`，单个步骤运行失败时显示友好的错误提示，并把技术 traceback 收进折叠区。

## 已执行的检查

- `python -m py_compile app.py`
- `grep -n "result_view_split" app.py`
- `grep -n "st.session_state\\[" app.py`
- 通过脚本扫描单行 widget key 创建后同名 `st.session_state[...] = ...` 写入模式，未发现命中。
- 使用可用 Streamlit 环境启动应用；`8501` 被占用时使用 `8502` 冒烟启动。

## 演示前建议流程

1. 启动应用：
   ```bash
   streamlit run app.py --server.address 0.0.0.0 --server.port 8501
   ```
2. 若 `8501` 被占用，换到 `8502`：
   ```bash
   streamlit run app.py --server.address 0.0.0.0 --server.port 8502
   ```
3. 先跑一个小数据标准医学预测模型流程，确认训练、模型对比、外部验证跳过、报告导出可进入。
4. 外部验证演示时准备两类文件：
   - 无目标列：应只输出预测结果与 CSV 下载。
   - 有目标列：应输出外部验证指标、ROC、PR、混淆矩阵。
5. 切换“结果来源”时只选择当前可用项，避免在无标签外部数据时期待外部验证指标。

## 计划覆盖的任务流程

- 快速医学建模：上传数据、变量配置、缺失值处理、训练、外部验证跳过、报告导出。
- 标准医学预测模型：上传数据、质控、变量配置、训练、模型对比、最佳模型、外部验证跳过、报告导出。
- 蛋白组/组学标志物建模：上传组学宽表、选择结局、LASSO / Elastic Net、候选模型训练、模型比较、报告导出。
- 临床+代谢组联合建模：变量分区、固定临床特征、组学筛选、联合建模、特征数比较、报告导出。

## 测试数据文件

- `proteomics_test_from_upload.csv`
- `clinical_metabolomics_test.csv`
- 任意无目标列外部验证 CSV / Excel
- 任意含训练目标列或可手动选择目标列的外部验证 CSV / Excel

## 当前仍需注意

- 当前环境中 `8501` 可能被已有 Streamlit 进程占用，演示前确认端口。
- 若默认 Python 环境没有安装 Streamlit / sklearn，需要使用项目可运行环境启动。
- 真实客户数据中如果外部目标列编码不是二分类，需要先在页面中选择正确目标列并确认阳性类别编码逻辑。
