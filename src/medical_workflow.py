import numpy as np
import pandas as pd


ROLE_OPTIONS = [
    "患者 ID",
    "结局变量",
    "基线人口学变量",
    "临床评分变量",
    "实验室指标",
    "治疗变量",
    "影像/组学变量",
    "随访后变量",
    "不纳入建模变量",
    "备注/文本变量",
]

LEAKAGE_KEYWORDS = [
    "outcome",
    "result",
    "response",
    "remission",
    "follow",
    "followup",
    "w12",
    "w24",
    "after",
    "post",
    "治疗后",
    "随访",
    "结局",
    "疗效",
]

ID_KEYWORDS = ["patient_id", " id", "id ", "_id", "num", "name", "姓名", "编号", "备注"]


def recommend_variable_role(column_name, dtype, unique_count):
    name = str(column_name).strip()
    lower = name.lower()
    if lower in ["patient_id", "id"] or any(k in lower for k in ["sample_id", "subject_id", "编号", "name"]):
        return "患者 ID"
    if "high_missing" in lower:
        return "不纳入建模变量"
    if any(k in lower for k in ["outcome", "target"]) or "结局" in name:
        return "结局变量"
    if lower in ["y", "label"] or lower.endswith("_label"):
        return "基线人口学变量"
    if any(k in lower for k in ["sex", "gender", "age", "bmi"]):
        return "基线人口学变量"
    if any(k in lower for k in ["comorbidity", "family_history", "history"]):
        return "基线临床变量" if "基线临床变量" in ROLE_OPTIONS else "基线人口学变量"
    if any(k in lower for k in ["score", "das", "vas", "tjc", "sjc", "phga"]):
        return "临床评分变量"
    if any(k in lower for k in ["crp", "esr", "rf", "ccp", "lab", "marker"]):
        return "实验室指标"
    if any(k in lower for k in ["drug", "treat", "therapy", "tnfi", "dmard", "gc"]):
        return "治疗变量"
    if any(k in lower for k in ["protein", "gene", "image", "radiomics", "omics"]):
        return "影像/组学变量"
    if any(k in lower for k in ["follow", "w12", "w24", "post", "after"]) or any(k in name for k in ["随访", "治疗后"]):
        return "随访后变量"
    if dtype == "object" and unique_count > 20:
        return "备注/文本变量"
    return "基线人口学变量"


def build_variable_role_table(df, target_col=None):
    rows = []
    total = len(df)
    for col in df.columns:
        missing_rate = float(df[col].isna().mean()) if total else 0.0
        unique_count = int(df[col].nunique(dropna=True))
        dtype = str(df[col].dtype)
        recommended = recommend_variable_role(col, dtype, unique_count)
        if target_col and col == target_col:
            recommended = "结局变量"
        lower = str(col).lower()
        if "high_missing" in lower:
            recommended = "不纳入建模变量"
        auto_exclude = recommended in ["患者 ID", "结局变量", "备注/文本变量", "不纳入建模变量"] or any(k == lower or k in lower for k in ID_KEYWORDS)
        if target_col and col == target_col:
            auto_exclude = True
        leakage = detect_leakage_risk(col)
        rows.append({
            "列名": col,
            "数据类型": dtype,
            "缺失率": missing_rate,
            "唯一值数量": unique_count,
            "推荐角色": recommended,
            "用户确认角色": recommended,
            "是否纳入模型": not auto_exclude,
            "泄露风险提示": leakage,
        })
    return pd.DataFrame(rows)


def detect_leakage_risk(column_name):
    lower = str(column_name).lower()
    hits = [kw for kw in LEAKAGE_KEYWORDS if kw in lower or kw in str(column_name)]
    if not hits:
        return ""
    return f"变量 {column_name} 可能是随访后变量或结局相关变量，若用于基线预测可能造成数据泄露。"


def get_model_features_from_roles(role_df, numeric_columns, target_col):
    if role_df is None or role_df.empty:
        return [col for col in numeric_columns if col != target_col]
    included = role_df[role_df["是否纳入模型"] == True]["列名"].tolist()
    return [col for col in included if col in numeric_columns and col != target_col]


def compare_train_external_distribution(train_df, external_df, feature_cols, max_features=30):
    rows = []
    for col in feature_cols[:max_features]:
        if col not in train_df.columns or col not in external_df.columns:
            continue
        train_missing = float(train_df[col].isna().mean())
        external_missing = float(external_df[col].isna().mean())
        if pd.api.types.is_numeric_dtype(train_df[col]):
            train_mean = train_df[col].mean()
            ext_mean = external_df[col].mean()
            train_std = train_df[col].std()
            ext_std = external_df[col].std()
            pooled = np.nanmean([train_std, ext_std])
            std_diff = abs(train_mean - ext_mean) / pooled if pooled and not np.isnan(pooled) else np.nan
            rows.append({
                "变量": col,
                "类型": "数值",
                "训练集均值": train_mean,
                "外部集均值": ext_mean,
                "训练集标准差": train_std,
                "外部集标准差": ext_std,
                "训练集缺失率": train_missing,
                "外部集缺失率": external_missing,
                "分布差异提示": "明显差异" if pd.notna(std_diff) and std_diff > 0.5 else "",
            })
        else:
            train_top = train_df[col].astype(str).value_counts(normalize=True).head(1)
            ext_top = external_df[col].astype(str).value_counts(normalize=True).head(1)
            rows.append({
                "变量": col,
                "类型": "分类",
                "训练集主要类别比例": float(train_top.iloc[0]) if len(train_top) else np.nan,
                "外部集主要类别比例": float(ext_top.iloc[0]) if len(ext_top) else np.nan,
                "训练集缺失率": train_missing,
                "外部集缺失率": external_missing,
                "分布差异提示": "",
            })
    return pd.DataFrame(rows)
