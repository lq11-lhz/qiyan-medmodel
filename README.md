# 启研智模｜QiYan MedModel

启研 AI Lab 医学科研数据建模平台。原 ClinInsight Studio，现展示品牌为“启研智模｜QiYan MedModel”。

面向临床科研与医学数据分析，支持候选特征构建、多模型比较、交叉验证、特征筛选、外部验证与报告导出。

## 项目用途

- 上传 Excel 或 CSV 数据文件
- 支持多文件上传、共同变量提取和表格合并
- 支持缺失值分析与处理
- 自动探索数据和生成统计信息
- 自动完成机器学习建模
- 支持基于特征重要性 TopK 二次训练
- 支持外部测试集预测与评估
- 提供数据可视化分析
- 支持多模型对比和自动推荐
- 支持结果导出为 Excel 和 Word 报告

## Conda 环境创建方式

```bash
conda create -n excel-ml python=3.10
conda activate excel-ml
```

## 依赖安装方式

```bash
pip install -r requirements.txt
```

如果缺少某些导出功能的依赖，请运行：

```bash
pip install python-docx xlsxwriter kaleido
```

**注意：**
- 如果 Word 报告无法插入图，请运行：`pip install kaleido`
- 如果导出 Excel 有问题，请确保已安装：`pip install openpyxl`

## 启动命令

```bash
streamlit run app.py
```
