DEFAULT_CHART_PALETTE = [
    "#4C78A8",
    "#F58518",
    "#54A24B",
    "#E45756",
    "#B279A2",
    "#72B7B2",
    "#ECA82C",
    "#809BC8",
]

CHINESE_FONT_FALLBACK = "Microsoft YaHei, SimHei, Noto Sans CJK SC, Source Han Sans SC, Arial Unicode MS, Arial"


def configure_matplotlib_chinese_font():
    """Configure a usable local CJK font and return its family name, or None."""
    try:
        import matplotlib
        from matplotlib import font_manager

        candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC", "Arial Unicode MS"]
        installed = {font.name for font in font_manager.fontManager.ttflist}
        selected = next((font for font in candidates if font in installed), None)
        if selected:
            matplotlib.rcParams["font.sans-serif"] = [selected, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
        return selected
    except Exception:
        return None

BASELINE_COLOR = "#9AA5B1"

MODEL_COLOR_MAP = {
    "Logistic Regression": "#4C78A8",
    "LogisticRegression": "#4C78A8",
    "Random Forest": "#F58518",
    "Random Forest Classifier": "#F58518",
    "RandomForestClassifier": "#F58518",
    "XGBoost": "#54A24B",
    "XGBClassifier": "#54A24B",
    "LightGBM": "#E45756",
    "LGBMClassifier": "#E45756",
    "SVM": "#B279A2",
    "SVC": "#B279A2",
    "Extra Trees": "#72B7B2",
    "Extra Trees Classifier": "#72B7B2",
    "ExtraTreesClassifier": "#72B7B2",
    "KNN": "#ECA82C",
    "KNeighborsClassifier": "#ECA82C",
}

METRIC_COLOR_MAP = {
    "AUC": "#4C78A8",
    "AUROC": "#4C78A8",
    "ROC-AUC": "#4C78A8",
    "test_AUC": "#4C78A8",
    "cv_auc_mean": "#4C78A8",
    "AUPRC": "#72B7B2",
    "Sen": "#F58518",
    "Sensitivity": "#F58518",
    "test_Sen": "#F58518",
    "Spe": "#54A24B",
    "Specificity": "#54A24B",
    "test_Spe": "#54A24B",
    "ACC": "#E45756",
    "Accuracy": "#E45756",
    "test_ACC": "#E45756",
    "F1": "#B279A2",
    "F1-score": "#B279A2",
    "test_F1": "#B279A2",
    "Balanced Accuracy": "#809BC8",
    "PPV": "#ECA82C",
    "NPV": "#809BC8",
}


def normalize_label(label):
    return str(label or "").split(" AUC=")[0].split(" (AUC")[0].strip()


def color_for_model(model_name, fallback_index=0):
    label = normalize_label(model_name)
    if label in MODEL_COLOR_MAP:
        return MODEL_COLOR_MAP[label]
    lowered = label.lower()
    for key, color in MODEL_COLOR_MAP.items():
        if key.lower() in lowered:
            return color
    return DEFAULT_CHART_PALETTE[fallback_index % len(DEFAULT_CHART_PALETTE)]


def color_for_metric(metric_name, fallback_index=0):
    label = str(metric_name or "").replace("_mean", "").strip()
    if label in METRIC_COLOR_MAP:
        return METRIC_COLOR_MAP[label]
    for key, color in METRIC_COLOR_MAP.items():
        if key.lower() in label.lower():
            return color
    if fallback_index is None:
        return None
    return DEFAULT_CHART_PALETTE[fallback_index % len(DEFAULT_CHART_PALETTE)]


def color_for_trace(trace_name, fallback_index=0):
    label = str(trace_name or "")
    lowered = label.lower()
    if any(token in lowered for token in ["reference", "random", "baseline", "参考线", "随机", "ideal", "理想"]):
        return BASELINE_COLOR
    metric_color = color_for_metric(label, None)
    if metric_color:
        return metric_color
    return color_for_model(label, fallback_index)
