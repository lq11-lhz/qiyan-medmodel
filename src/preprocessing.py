import pandas as pd


def analyze_missing_values(df):
    rows = []
    total_rows = len(df)
    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        rows.append({
            "变量名": col,
            "缺失数量": missing_count,
            "缺失比例": 0.0 if total_rows == 0 else missing_count / total_rows,
            "数据类型": str(df[col].dtype),
        })
    return pd.DataFrame(rows).sort_values("缺失比例", ascending=False)


def _fill_with_mode(series):
    mode_values = series.mode(dropna=True)
    if len(mode_values) == 0:
        return series
    return series.fillna(mode_values.iloc[0])


def apply_missing_value_strategy(df, numeric_strategy, categorical_strategy, threshold=0.4):
    clean_df = df.copy()
    before_shape = clean_df.shape
    deleted_columns = []
    deleted_rows_before = len(clean_df)

    threshold_cols = [
        col for col in clean_df.columns
        if len(clean_df) > 0 and clean_df[col].isna().mean() > threshold
    ]
    if numeric_strategy == "删除缺失比例超过阈值的列" or categorical_strategy == "删除缺失比例超过阈值的列":
        deleted_columns = threshold_cols
        clean_df = clean_df.drop(columns=deleted_columns)

    numeric_cols = clean_df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [col for col in clean_df.columns if col not in numeric_cols]

    if numeric_strategy == "删除含缺失值的行":
        clean_df = clean_df.dropna(subset=numeric_cols)
    elif numeric_strategy == "均值填充":
        clean_df[numeric_cols] = clean_df[numeric_cols].fillna(clean_df[numeric_cols].mean())
    elif numeric_strategy == "中位数填充":
        clean_df[numeric_cols] = clean_df[numeric_cols].fillna(clean_df[numeric_cols].median())
    elif numeric_strategy == "众数填充":
        for col in numeric_cols:
            clean_df[col] = _fill_with_mode(clean_df[col])

    if categorical_strategy == "删除含缺失值的行":
        clean_df = clean_df.dropna(subset=categorical_cols)
    elif categorical_strategy == "众数填充":
        for col in categorical_cols:
            clean_df[col] = _fill_with_mode(clean_df[col])
    elif categorical_strategy == "填充为 Unknown":
        clean_df[categorical_cols] = clean_df[categorical_cols].fillna("Unknown")

    clean_df = clean_df.reset_index(drop=True)
    summary = {
        "before_shape": before_shape,
        "after_shape": clean_df.shape,
        "deleted_columns": deleted_columns,
        "deleted_rows": deleted_rows_before - len(clean_df),
        "remaining_missing": int(clean_df.isna().sum().sum()),
    }
    return clean_df, summary


def build_preprocessing_pipeline(strategy="median"):
    from sklearn.impute import SimpleImputer

    return SimpleImputer(strategy=strategy)


def fit_preprocessor_on_train(preprocessor, X_train):
    return preprocessor.fit(X_train)


def transform_with_existing_preprocessor(preprocessor, X):
    return preprocessor.transform(X)
