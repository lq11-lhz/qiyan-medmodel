import os
import pandas as pd

# 尝试导入可选依赖
try:
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.shared import Inches, Pt
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

try:
    import xlsxwriter
    HAS_XLSXWRITER = True
except ImportError:
    HAS_XLSXWRITER = False


def ensure_output_dir(output_path):
    output_dir = os.path.dirname(output_path)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)


def prepare_figure_for_export(fig):
    """
    将 Plotly 图统一处理成适合 Word 报告插入的白底高清图片。
    """
    if fig is None:
        return None

    title_map = {
        "混淆矩阵": "Confusion Matrix",
        "ROC 曲线": "ROC Curve",
        "Precision-Recall 曲线": "Precision-Recall Curve",
        "阈值-Sensitivity/Specificity 曲线": "Threshold vs Sensitivity/Specificity",
        "阈值-PPV/NPV 曲线": "Threshold vs PPV/NPV",
        "预测概率分布": "Predicted Probability Distribution",
        "多模型交叉验证对比": "Model Performance Comparison",
        "TopK 特征数对模型性能的影响": "TopK Feature Count vs Performance",
        "真实值 vs 预测值": "True vs Predicted",
        "残差图": "Residual Plot",
    }
    axis_map = {
        "预测类别": "Predicted Class",
        "真实类别": "True Class",
        "真实值": "True Value",
        "预测值": "Predicted Value",
        "残差": "Residual",
        "模型与参数": "Model and Parameters",
        "Threshold probability": "Threshold Probability",
        "Net benefit": "Net Benefit",
    }
    current_title = getattr(fig.layout.title, "text", None)
    if current_title in title_map:
        fig.update_layout(title=title_map[current_title])
    if getattr(fig.layout.xaxis.title, "text", None) in axis_map:
        fig.update_xaxes(title=axis_map[fig.layout.xaxis.title.text])
    if getattr(fig.layout.yaxis.title, "text", None) in axis_map:
        fig.update_yaxes(title=axis_map[fig.layout.yaxis.title.text])
    for trace in fig.data:
        if getattr(trace, "name", None) == "随机":
            trace.name = "Random"
        elif getattr(trace, "name", None) == "当前模型":
            trace.name = "Model"
        elif getattr(trace, "name", None) == "模型校准":
            trace.name = "Model Calibration"
        elif getattr(trace, "name", None) == "理想校准":
            trace.name = "Ideal Calibration"

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black", size=14),
        title=dict(font=dict(color="black", size=18)),
        legend=dict(font=dict(color="black")),
        margin=dict(l=80, r=60, t=80, b=80)
    )

    fig.update_xaxes(
        color="black",
        title_font=dict(color="black"),
        tickfont=dict(color="black"),
        showgrid=True,
        gridcolor="rgba(200,200,200,0.35)",
        zerolinecolor="rgba(150,150,150,0.5)"
    )

    fig.update_yaxes(
        color="black",
        title_font=dict(color="black"),
        tickfont=dict(color="black"),
        showgrid=True,
        gridcolor="rgba(200,200,200,0.35)",
        zerolinecolor="rgba(150,150,150,0.5)"
    )

    return fig


def save_plotly_figures(figures_dict, output_dir="outputs/figures/report_figures"):
    """
    保存 Plotly 图形为 PNG，用于 Word 报告
    """
    ensure_output_dir(output_dir)
    
    figure_paths = {}
    figure_status = []
    
    for name, fig in figures_dict.items():
        if fig is not None:
            try:
                filepath = os.path.join(output_dir, f"{name}.png")
                
                # 准备图片样式
                fig = prepare_figure_for_export(fig)
                
                # 保存图片
                fig.write_image(filepath, width=1400, height=850, scale=2)
                
                # 检查文件是否成功保存
                file_exists = os.path.exists(filepath)
                file_size_kb = 0
                if file_exists:
                    file_size_kb = os.path.getsize(filepath) / 1024
                
                # 验证文件大小
                if file_exists and file_size_kb > 5:
                    figure_paths[name] = filepath
                    figure_status.append({
                        'figure_name': name,
                        'path': filepath,
                        'exists': True,
                        'file_size_kb': round(file_size_kb, 2)
                    })
                else:
                    figure_status.append({
                        'figure_name': name,
                        'path': filepath,
                        'exists': file_exists,
                        'file_size_kb': round(file_size_kb, 2)
                    })
            except Exception as e:
                if "kaleido" in str(e).lower():
                    raise ImportError("需要安装 kaleido 库才能保存图片。请运行: pip install -U kaleido")
                figure_status.append({
                    'figure_name': name,
                    'path': '',
                    'exists': False,
                    'file_size_kb': 0
                })
    
    return figure_paths, figure_status


def export_results_to_excel(
    output_path,
    metrics=None,
    result_df=None,
    confusion_matrix_df=None,
    feature_importance_df=None,
    cv_summary_df=None,
    cv_result_df=None,
    compare_result_df=None,
    initial_model_metrics_df=None,
    topk_retrain_metrics_df=None,
    topk_compare_df=None,
    external_predictions_df=None
):
    ensure_output_dir(output_path)
    
    engine = 'openpyxl'
    try:
        with pd.ExcelWriter(output_path, engine=engine) as writer:
            if metrics:
                metrics_df = pd.DataFrame(list(metrics.items()), columns=['Metric', 'Value'])
                metrics_df.to_excel(writer, sheet_name='metrics', index=False)
            
            if result_df is not None:
                # 安全处理 result_df，确保对象列转字符串
                result_df_safe = result_df.copy()
                for col in result_df_safe.columns:
                    if result_df_safe[col].dtype == "object":
                        result_df_safe[col] = result_df_safe[col].astype(str)
                result_df_safe.to_excel(writer, sheet_name='predictions', index=True)
            
            if confusion_matrix_df is not None:
                confusion_matrix_df.to_excel(writer, sheet_name='confusion_matrix', index=True)
            
            if feature_importance_df is not None:
                feature_importance_df.to_excel(writer, sheet_name='feature_importance', index=False)
            
            if cv_summary_df is not None:
                cv_summary_df.to_excel(writer, sheet_name='cv_summary', index=False)
            
            if cv_result_df is not None:
                cv_result_df.to_excel(writer, sheet_name='cv_each_fold', index=False)
            
            if compare_result_df is not None:
                # 安全处理 compare_result_df
                compare_df_safe = compare_result_df.copy()
                for col in compare_df_safe.columns:
                    if compare_df_safe[col].dtype == "object":
                        compare_df_safe[col] = compare_df_safe[col].astype(str)
                compare_df_safe.to_excel(writer, sheet_name='model_comparison', index=False)
            
            if initial_model_metrics_df is not None:
                initial_model_metrics_df.to_excel(writer, sheet_name='initial_model_metrics', index=False)
            
            if topk_retrain_metrics_df is not None:
                topk_retrain_metrics_df.to_excel(writer, sheet_name='topk_retrain_metrics', index=False)
            
            if topk_compare_df is not None:
                topk_compare_df.to_excel(writer, sheet_name='topk_compare', index=False)
            
            if external_predictions_df is not None:
                external_predictions_df.to_excel(writer, sheet_name='external_predictions', index=False)
    except Exception as e:
        raise Exception(f"导出 Excel 失败: {str(e)}")
    
    return output_path


def simplify_columns_for_word(df):
    rename_map = {
        "model_name": "模型",
        "train_auc": "训练集 AUC",
        "valid_auc": "验证集 AUC",
        "test_auc": "验证集 AUC",
        "auc_gap": "AUC 差距",
        "overfit_risk": "过拟合风险",
        "overfit_note": "建议",
        "comprehensive_score": "综合评分",
        "train_samples": "训练样本",
        "test_samples": "测试样本",
        "selected_feature_count": "特征数",
        "feature": "Feature",
        "importance": "Importance",
        "source_model": "Source Model",
        "rank": "Rank",
    }
    if df is None:
        return df
    out = df.copy()
    return out.rename(columns={c: rename_map.get(c, c) for c in out.columns})


def add_table_to_doc(doc, df, caption=None, font_size=8):
    if not HAS_DOCX:
        return
    
    if df is None or len(df) == 0:
        return
    
    if caption:
        p = doc.add_paragraph()
        p.add_run(caption).bold = True
    
    df = simplify_columns_for_word(df)
    table = doc.add_table(rows=df.shape[0]+1, cols=df.shape[1])
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    
    hdr_cells = table.rows[0].cells
    for i, col in enumerate(df.columns):
        hdr_cells[i].text = str(col)
        for paragraph in hdr_cells[i].paragraphs:
            for run in paragraph.runs:
                run.bold = True
                run.font.size = Pt(font_size)
    
    for i, row in enumerate(df.itertuples(index=False)):
        row_cells = table.rows[i+1].cells
        for j, val in enumerate(row):
            if pd.isna(val):
                row_cells[j].text = ""
            elif isinstance(val, float):
                row_cells[j].text = f"{val:.4f}"
            else:
                row_cells[j].text = str(val)
            for paragraph in row_cells[j].paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(font_size)
    
    doc.add_paragraph()


def split_model_metric_tables(metrics_df):
    if metrics_df is None or len(metrics_df) == 0:
        return None, None, None
    core_cols = ["model_name", "Accuracy", "Precision", "Recall", "Sensitivity", "Specificity", "F1", "F1-score", "ROC-AUC", "AUPRC"]
    overfit_cols = ["model_name", "train_auc", "valid_auc", "test_auc", "auc_gap", "overfit_risk", "overfit_note"]
    sample_cols = ["train_samples", "test_samples", "selected_feature_count", "feature_count", "positive_rate", "missing_rate"]

    def pick(cols):
        chosen = []
        labels = set()
        label_map = {"Recall": "Recall/Sensitivity", "Sensitivity": "Recall/Sensitivity", "F1-score": "F1", "valid_auc": "Valid/Test AUC", "test_auc": "Valid/Test AUC"}
        for col in cols:
            label = label_map.get(col, col)
            if col in metrics_df.columns and label not in labels:
                chosen.append(col)
                labels.add(label)
        return metrics_df[chosen].copy() if chosen else None

    return pick(core_cols), pick(overfit_cols), pick(sample_cols)


def add_model_metric_sections(doc, metrics_df, title_prefix="模型性能"):
    core, overfit, sample = split_model_metric_tables(metrics_df)
    if core is not None:
        add_table_to_doc(doc, core, f"{title_prefix} 1：核心性能指标", font_size=8)
    if overfit is not None:
        add_table_to_doc(doc, overfit, f"{title_prefix} 2：过拟合诊断", font_size=8)
    if sample is not None:
        add_table_to_doc(doc, sample, f"{title_prefix} 3：样本与数据状态", font_size=8)


def compact_feature_importance_for_word(feature_importance_df, limit=20):
    if feature_importance_df is None or len(feature_importance_df) == 0:
        return None
    df = feature_importance_df.copy().head(limit)
    if "rank" not in df.columns:
        df.insert(0, "rank", range(1, len(df) + 1))
    cols = [c for c in ["rank", "feature", "importance", "source_model"] if c in df.columns]
    return df[cols]


def add_figure_to_doc(doc, figure_path, title, description):
    """
    向 Word 文档添加图片，包含标题和说明
    """
    if not HAS_DOCX:
        return
    
    # 添加标题
    p = doc.add_paragraph()
    run = p.add_run(title)
    run.bold = True
    
    # 检查图片文件
    if figure_path and os.path.exists(figure_path) and os.path.getsize(figure_path) > 5 * 1024:
        try:
            doc.add_picture(figure_path, width=Inches(5.8))
            
            p = doc.add_paragraph()
            p.add_run(description)
        except Exception as e:
            p = doc.add_paragraph()
            p.add_run(f"{title}: 插入失败 - {str(e)}")
            p.add_run(description)
    else:
        p = doc.add_paragraph()
        p.add_run("该图未成功生成，请检查 outputs/figures/report_figures 中的 PNG 文件。")
        p.add_run(description)
    
    doc.add_paragraph()


def generate_word_report(
    output_path,
    dataset_info,
    task_info,
    metrics=None,
    cv_summary_df=None,
    compare_result_df=None,
    best_model_info=None,
    feature_importance_df=None,
    figure_paths=None,
    initial_model_metrics_df=None,
    topk_retrain_metrics_df=None,
    topk_compare_df=None,
    topk_search_result_df=None,
    topk_delta_df=None,
    topk_best_summary=None,
    medical_context=None,
    variable_role_df=None,
    missing_summary=None,
    threshold_selection=None,
    threshold_metrics=None,
    threshold_comparison_df=None,
    external_metrics=None,
    sample_risk=None,
    data_source_status=None,
    preprocessing_used_for_training=False,
    model_config=None,
    training_log=None,
    selected_models=None,
    feature_columns=None,
    target_column=None,
    final_feature_columns=None,
    final_model_name=None,
    final_topk=None,
):
    if not HAS_DOCX:
        raise ImportError("需要安装 python-docx 库才能导出 Word 报告。请运行: pip install python-docx")
    
    ensure_output_dir(output_path)
    doc = Document()
    section = doc.sections[0]
    section.left_margin = Inches(0.65)
    section.right_margin = Inches(0.65)
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    
    title = doc.add_heading('启研智模｜QiYan MedModel', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle = doc.add_paragraph('启研 AI Lab 医学科研数据建模平台')
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    doc.add_heading('1. 数据来源与研究设计', level=1)
    info_para = doc.add_paragraph()
    
    if dataset_info:
        info_para.add_run(f"文件名: {dataset_info.get('filename', 'N/A')}\n")
        info_para.add_run(f"样本数: {dataset_info.get('sample_count', 0)}\n")
        info_para.add_run(f"特征数: {dataset_info.get('feature_count', 0)}\n")
        info_para.add_run(f"目标变量: {dataset_info.get('target', 'N/A')}\n")
        info_para.add_run(f"数据状态: {data_source_status or 'raw_df'}\n")
    
    design_para = doc.add_paragraph()
    if medical_context:
        for key, value in medical_context.items():
            design_para.add_run(f"{key}: {value}\n")
    else:
        design_para.add_run("研究设计信息未填写，报告仅基于当前建模配置生成。\n")
    
    if task_info:
        info_para.add_run(f"任务类型: {task_info.get('task_type', 'N/A')}\n")
        if task_info.get('class_distribution'):
            info_para.add_run(f"类别分布: {task_info.get('class_distribution')}\n")
        elif task_info.get('target_description'):
            info_para.add_run(f"目标变量描述: {task_info.get('target_description')}\n")
    
    doc.add_heading('2. 数据质控与样本量', level=1)
    if sample_risk:
        risk_para = doc.add_paragraph()
        for key in ["总样本量 N", "阳性样本数", "阴性样本数", "阳性率", "输入特征数", "EPV/EPP", "少数类比例"]:
            if key in sample_risk:
                value = sample_risk[key]
                risk_para.add_run(f"{key}: {value:.4f}\n" if isinstance(value, float) else f"{key}: {value}\n")
        for warning in sample_risk.get("风险提示", []):
            risk_para.add_run(f"风险提示: {warning}\n")
    else:
        doc.add_paragraph("当前任务未生成样本量风险摘要，通常因为任务不是标准二分类或目标变量暂未确认。")

    doc.add_heading('3. 变量角色与建模变量', level=1)
    role_para = doc.add_paragraph()
    role_para.add_run(f"目标变量: {target_column or (dataset_info or {}).get('target', 'N/A')}\n")
    role_para.add_run(f"纳入特征数: {len(feature_columns or [])}\n")
    role_para.add_run(f"最终特征数: {len(final_feature_columns or feature_columns or [])}\n")
    if variable_role_df is not None:
        show_rows = min(30, len(variable_role_df))
        add_table_to_doc(doc, variable_role_df.head(show_rows), f'变量角色表 (前{show_rows}行)')
    else:
        doc.add_paragraph("未保存变量角色配置。")
    
    doc.add_heading('4. 缺失值处理与预处理', level=1)
    missing_para = doc.add_paragraph()
    if missing_summary:
        missing_para.add_run(f"处理前 shape: {missing_summary.get('before_shape')}\n")
        missing_para.add_run(f"处理后 shape: {missing_summary.get('after_shape')}\n")
        missing_para.add_run(f"删除列: {missing_summary.get('deleted_columns', [])}\n")
        missing_para.add_run(f"删除行数: {missing_summary.get('deleted_rows', 0)}\n")
        missing_para.add_run(f"剩余缺失值数量: {missing_summary.get('remaining_missing', 0)}\n")
        missing_para.add_run(f"数值变量填充策略: {missing_summary.get('numeric_strategy', '未记录')}\n")
        missing_para.add_run(f"分类变量填充策略: {missing_summary.get('categorical_strategy', '未记录')}\n")
        missing_para.add_run(f"是否使用 clean_df 建模: {'是' if preprocessing_used_for_training else '否'}\n")
    else:
        missing_para.add_run("未执行缺失值处理，训练使用当前数据状态。\n")
    
    doc.add_heading('5. 模型训练方法', level=1)
    method_para = doc.add_paragraph()
    cfg = model_config or {}
    method_para.add_run(f"任务类型: {cfg.get('task_type') or (task_info or {}).get('task_type', 'N/A')}\n")
    method_para.add_run(f"目标变量: {target_column or (dataset_info or {}).get('target', 'N/A')}\n")
    method_para.add_run(f"阳性类别定义: {(medical_context or {}).get('阳性类别含义', '未填写')}\n")
    method_para.add_run(f"纳入特征数: {len(feature_columns or [])}\n")
    method_para.add_run(f"数据划分方式: train_test_split，固定 random_state=42\n")
    method_para.add_run(f"测试集比例: {cfg.get('test_size', 'N/A')}\n")
    method_para.add_run(f"交叉验证折数: {cfg.get('cv_folds', '未启用')}\n")
    method_para.add_run(f"训练模型列表: {selected_models or cfg.get('model_names', [])}\n")
    method_para.add_run("是否标准化: 对 Logistic Regression、SVM、KNN 等需要标准化的模型在 Pipeline 中自动标准化。\n")
    method_para.add_run("是否独热编码: 当前版本主要使用数值型建模变量，未执行自动独热编码。\n")
    method_para.add_run("是否进行缺失值填充: Pipeline 内含 SimpleImputer；若已执行缺失值处理，则训练优先使用 clean_df。\n")
    method_para.add_run(f"是否使用 TopK 二次训练: {'是' if final_topk or topk_search_result_df is not None else '否'}\n")
    method_para.add_run(f"最终模型选择依据: {final_model_name or best_model_info or '按当前页面最佳模型/TopK 推荐结果'}\n")
    if training_log:
        add_table_to_doc(doc, pd.DataFrame({"training_log": training_log[-20:]}), "训练日志摘要")

    doc.add_heading('6. 内部验证与交叉验证结果', level=1)
    if cv_summary_df is not None:
        cv_para = doc.add_paragraph()
        cv_para.add_run('交叉验证结果如下表所示，其中 mean 表示指标平均值，std 表示标准差。')
        doc.add_paragraph()
        add_table_to_doc(doc, cv_summary_df, '交叉验证汇总表')
    else:
        doc.add_paragraph("本次报告未包含交叉验证汇总；如需内部验证，请在建模配置中启用 CV。")
    if compare_result_df is not None:
        show_rows = min(10, len(compare_result_df))
        add_table_to_doc(doc, compare_result_df.head(show_rows), f'多模型对比结果表 (前{show_rows}行)', font_size=8)

    doc.add_heading('7. 测试集性能与医学专用指标', level=1)
    if metrics:
        is_classification = any(k in metrics for k in ['Accuracy', 'Precision', 'Recall', 'F1'])
        metric_para = doc.add_paragraph()
        if is_classification:
            for key in ['Accuracy', 'Precision', 'Recall', 'F1', 'F1-score', 'ROC-AUC', 'AUPRC', 'Sensitivity', 'Specificity', 'PPV', 'NPV', 'LR+', 'LR-', 'Youden Index', 'Brier Score', 'TP', 'TN', 'FP', 'FN']:
                if key in metrics and metrics[key] is not None:
                    value = metrics[key]
                    metric_para.add_run(f"{key}: {value:.4f}\n" if isinstance(value, (float, int)) else f"{key}: {value}\n")
        else:
            for key in ['R2', 'MAE', 'RMSE']:
                if key in metrics and metrics[key] is not None:
                    metric_para.add_run(f"{key}: {metrics[key]:.4f}\n")
    else:
        doc.add_paragraph("本次报告未包含测试集指标；请先完成模型训练。")

    doc.add_heading('8. 阈值选择与临床解释', level=1)
    if threshold_selection:
        threshold_para = doc.add_paragraph()
        threshold = threshold_selection.get("threshold", threshold_selection)
        threshold_para.add_run(f"最终选择阈值: {threshold}\n")
        threshold_para.add_run(f"阈值选择策略: {threshold_selection.get('source', '默认 0.5')}\n")
        for key in ["sensitivity", "specificity", "PPV", "NPV", "F1", "Youden Index"]:
            if key in threshold_selection:
                threshold_para.add_run(f"{key}: {threshold_selection.get(key):.4f}\n")
        threshold_para.add_run("阈值解释: 若用于筛查场景，应优先关注敏感度；若用于辅助确诊场景，应同时关注特异度和阳性预测值。\n")
        if threshold_metrics:
            metrics_df = pd.DataFrame(list(threshold_metrics.items()), columns=["metric", "value"])
            add_table_to_doc(doc, metrics_df, "当前阈值下的医学指标")
        if threshold_comparison_df is not None:
            add_table_to_doc(doc, threshold_comparison_df, "默认 0.5 阈值与最终阈值对比")
    else:
        doc.add_paragraph("未记录阈值选择结果。")
    
    doc.add_heading('9. ROC / PR / 校准 / DCA', level=1)
    if figure_paths:
        ordered_figures = [
            ("confusion_matrix", "Figure 1 Confusion Matrix", "展示真实类别与预测类别对应关系。"),
            ("roc_curve_medical", "Figure 2 ROC Curve", "评价二分类医学预测模型区分能力。"),
            ("roc_curve", "Figure 2 ROC Curve", "评价二分类模型区分能力。"),
            ("pr_curve", "Figure 3 PR Curve", "类别不平衡场景下建议关注 AUPRC。"),
            ("calibration_curve", "Figure 4 Calibration Curve", "观察预测概率与实际发生率的一致性。"),
            ("dca_curve", "Figure 5 Decision Curve Analysis", "展示不同阈值概率下的临床净获益。"),
            ("feature_importance", "Figure 6 Feature Importance", "展示贡献较高的输入特征。"),
            ("topk_search_trend", "Figure 7 TopK Performance Trend", "展示不同 TopK 下的性能变化。"),
            ("external_confusion_matrix", "Figure 8 External Confusion Matrix", "展示外部验证集真实类别与预测类别对应关系。"),
            ("external_roc_curve", "Figure 9 External ROC Curve", "独立外部数据集上的 ROC 曲线。"),
            ("external_pr_curve", "Figure 10 External PR Curve", "独立外部数据集上的 Precision-Recall 曲线。"),
            ("external_calibration_curve", "Figure 11 External Calibration Curve", "外部验证集预测概率与实际发生率的一致性。"),
        ]
        used_titles = set()
        for key, title, desc in ordered_figures:
            if key in figure_paths and title not in used_titles:
                add_figure_to_doc(doc, figure_paths[key], title, desc)
                used_titles.add(title)
    else:
        doc.add_paragraph("本次报告未生成图表文件；页面指标和表格结果仍可用于解释。")
    
    if best_model_info:
        if best_model_info:
            best_para = doc.add_paragraph()
            best_para.add_run('最佳模型: ').bold = True
            best_para.add_run(f"{best_model_info.get('model', 'N/A')}\n")
            
            best_para.add_run('特征筛选方法: ').bold = True
            best_para.add_run(f"{best_model_info.get('feature_selection', 'N/A')}\n")
            
            if best_model_info.get('top_k') and best_model_info.get('top_k') != '不适用':
                best_para.add_run('最佳 TopK: ').bold = True
                best_para.add_run(f"{best_model_info.get('top_k')}\n")
            
            best_para.add_run('最佳指标 (Mean ± Std): ').bold = True
            best_para.add_run(f"{best_model_info.get('metric', 'N/A')}: {best_model_info.get('mean', 0):.4f} ± {best_model_info.get('std', 0):.4f}\n")
    
    doc.add_heading('10. 特征重要性', level=1)
    if feature_importance_df is not None:
        compact_fi = compact_feature_importance_for_word(feature_importance_df, 20)
        add_table_to_doc(doc, compact_fi, 'Top 20 特征重要性', font_size=8)
    else:
        doc.add_paragraph("当前最终模型未生成可用特征重要性。")
    
    doc.add_heading('11. TopK 特征搜索与最终模型', level=1)
    if initial_model_metrics_df is not None or topk_retrain_metrics_df is not None or topk_search_result_df is not None or topk_best_summary:
        if initial_model_metrics_df is not None:
            add_model_metric_sections(doc, initial_model_metrics_df, "第一阶段模型性能")
        if topk_retrain_metrics_df is not None:
            add_model_metric_sections(doc, topk_retrain_metrics_df, "TopK 二次训练模型性能")
        if topk_compare_df is not None:
            add_table_to_doc(doc, topk_compare_df.head(20), '前后性能变化表 (前20行)', font_size=8)
        if topk_search_result_df is not None:
            compact_cols = [c for c in ["top_k", "model_name", "ROC-AUC", "F1", "AUPRC", "Sensitivity", "Specificity"] if c in topk_search_result_df.columns]
            add_table_to_doc(doc, topk_search_result_df[compact_cols].head(20), 'TopK 逐步搜索结果表 (前20行)', font_size=8)
        if topk_delta_df is not None:
            add_table_to_doc(doc, topk_delta_df.head(20), 'TopK 相对第一次训练变化表 (前20行)', font_size=8)
        if topk_best_summary:
            best_para = doc.add_paragraph()
            best_para.add_run(f"最佳特征数 TopK: {topk_best_summary.get('top_k')}\n")
            best_para.add_run(f"最佳模型: {topk_best_summary.get('model_name')}\n")
            best_para.add_run(f"最终特征列表: {topk_best_summary.get('features', [])}\n")
    else:
        doc.add_paragraph("本次报告未执行 TopK 搜索；最终模型使用全特征集合。")
    
    doc.add_heading('12. 外部验证结果', level=1)
    if external_metrics:
        external_df = pd.DataFrame(list(external_metrics.items()), columns=["指标", "值"])
        add_table_to_doc(doc, external_df, "外部验证性能")
        doc.add_paragraph("采用独立外部数据集对最终模型进行验证，以评估模型在独立队列中的泛化能力。")
    else:
        if external_predictions_df is not None:
            doc.add_paragraph("本次外部数据集未提供目标列，因此未进行外部验证指标评估，仅输出模型预测结果，泛化能力仍需后续带标签数据进一步验证。")
        else:
            doc.add_paragraph("未使用外部验证集。")
    
    doc.add_heading('13. 医学解释性结论', level=1)
    conclusion_para = doc.add_paragraph()
    
    sample_n = dataset_info.get('sample_count', 0) if dataset_info else 0
    target = dataset_info.get('target', 'N/A') if dataset_info else 'N/A'
    base_conclusion = f"本研究为医学数据建模任务，共纳入 {sample_n} 例样本，目标变量为 {target}。"
    if sample_risk:
        base_conclusion += f"其中阳性样本 {sample_risk.get('阳性样本数', 'N/A')} 例，阴性样本 {sample_risk.get('阴性样本数', 'N/A')} 例。"
    
    if best_model_info:
        model_name = best_model_info.get('model', 'N/A')
        metric_name = best_model_info.get('metric', 'N/A')
        mean_val = best_model_info.get('mean', 0)
        std_val = best_model_info.get('std', 0)
        
        base_conclusion += f"多模型交叉验证结果显示，{model_name} 模型在当前数据集上取得较优表现，平均 {metric_name} 为 {mean_val:.4f}，标准差为 {std_val:.4f}。"
        
        if metric_name in ["ROC-AUC", "Accuracy", "R2"]:
            if mean_val >= 0.8:
                base_conclusion += "说明模型具有较好的区分能力。"
            elif mean_val >= 0.65:
                base_conclusion += "说明模型具有一定区分能力，但仍需更多样本验证。"
            else:
                base_conclusion += "说明当前模型区分能力有限。"
        
            if std_val > 0.1:
                base_conclusion += "此外，不同折之间波动较大，说明模型稳定性不足。"
    
    if topk_compare_df is not None and len(topk_compare_df) > 0 and "delta" in topk_compare_df.columns:
        improved_count = int((topk_compare_df["delta"] > 0).sum())
        base_conclusion += f" TopK 二次训练中共有 {improved_count} 个模型指标提升。"
    
    base_conclusion += "建议结合临床场景选择阈值，并优先关注外部验证性能、校准表现和临床净获益。"
    
    conclusion_para.add_run(base_conclusion)
    
    doc.add_heading('14. 局限性与注意事项', level=1)
    doc.add_paragraph(
        "本报告由自动化流程生成，结果应结合研究设计、纳排标准、变量采集时间点和临床专业知识解释。"
        "若存在小样本、高维变量、类别不平衡或训练集与外部验证集分布差异，模型泛化性能需要谨慎评估。"
    )
    
    doc.save(output_path)
    return output_path
