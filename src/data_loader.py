from io import BytesIO

import pandas as pd


CSV_ENCODINGS = ("utf-8-sig", "utf-8", "gbk", "gb18030")


def _uploaded_bytes(uploaded_file):
    if hasattr(uploaded_file, "getvalue"):
        return uploaded_file.getvalue()
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    payload = uploaded_file.read()
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    return payload


def get_excel_sheet_names(uploaded_file):
    """Return workbook sheet names verbatim, including Chinese names."""
    payload = _uploaded_bytes(uploaded_file)
    return pd.ExcelFile(BytesIO(payload)).sheet_names


def build_column_cleaning_report(original_columns, final_columns):
    rows = []
    cleaned_seen = {}
    for original, final in zip(original_columns, final_columns):
        original_str = str(original)
        stripped = original_str.strip()
        cleaned_seen[stripped] = cleaned_seen.get(stripped, 0) + 1
        has_leading = original_str != original_str.lstrip()
        has_trailing = original_str != original_str.rstrip()
        chinese_preserved = any("\u4e00" <= char <= "\u9fff" for char in stripped) and any("\u4e00" <= char <= "\u9fff" for char in final)
        duplicate_after_cleaning = cleaned_seen[stripped] > 1 or final != stripped
        change_types = []
        if has_leading or has_trailing:
            change_types.append("strip 前后空格")
        if duplicate_after_cleaning:
            change_types.append("重复列自动加后缀")
        if chinese_preserved:
            change_types.append("中文列名保留")
        if not change_types:
            change_types.append("未变化")
        rows.append({
            "original_column": original_str,
            "cleaned_column": stripped,
            "changed": original_str != final,
            "change_type": "；".join(change_types),
            "has_leading_space": has_leading,
            "has_trailing_space": has_trailing,
            "is_chinese_preserved": chinese_preserved,
            "is_duplicate_after_cleaning": duplicate_after_cleaning,
            "final_column": final,
        })
    return pd.DataFrame(rows)


def normalize_column_names(df):
    """Strip surrounding spaces, preserve language, and make duplicate columns explicit."""
    df = df.copy()
    original_columns = list(df.columns)
    cleaned_columns = [str(col).strip() for col in original_columns]
    counts = {}
    final_columns = []
    for col in cleaned_columns:
        counts[col] = counts.get(col, 0) + 1
        final_columns.append(col if counts[col] == 1 else f"{col}__dup{counts[col] - 1}")
    df.columns = final_columns
    df.attrs["column_cleaning_report"] = build_column_cleaning_report(original_columns, final_columns)
    return df


def load_uploaded_file(uploaded_file, sheet_name=None):
    file_extension = uploaded_file.name.split(".")[-1].lower()
    payload = _uploaded_bytes(uploaded_file)

    if file_extension == "csv":
        last_error = None
        for encoding in CSV_ENCODINGS:
            try:
                df = pd.read_csv(BytesIO(payload), encoding=encoding)
                df.attrs["source_encoding"] = encoding
                break
            except UnicodeDecodeError as exc:
                last_error = exc
        else:
            raise ValueError(
                "CSV 文件编码无法识别，请另存为 UTF-8-SIG、UTF-8、GBK 或 GB18030 后重试。"
            ) from last_error
    elif file_extension in ["xlsx", "xls"]:
        df = pd.read_excel(BytesIO(payload), sheet_name=sheet_name or 0)
        df.attrs["selected_sheet_name"] = sheet_name or get_excel_sheet_names(uploaded_file)[0]
    else:
        raise ValueError(f"不支持的文件格式: {file_extension}。请上传 CSV、XLS 或 XLSX 文件。")

    source_attrs = dict(df.attrs)
    normalized = normalize_column_names(df)
    normalized.attrs.update(source_attrs)
    return normalized


def load_data(uploaded_file):
    return load_uploaded_file(uploaded_file)


def summarize_dataframe(df):
    missing_ratio = 0.0 if df.empty else float(df.isna().sum().sum() / (df.shape[0] * max(df.shape[1], 1)))
    return {
        "行数": df.shape[0],
        "列数": df.shape[1],
        "数值型列数量": len(df.select_dtypes(include=["number"]).columns),
        "缺失值比例": missing_ratio,
    }


def get_common_columns(dataframes):
    if not dataframes:
        return []
    common_cols = set(dataframes[0].columns)
    for df in dataframes[1:]:
        common_cols &= set(df.columns)
    return [col for col in dataframes[0].columns if col in common_cols]


def get_unique_columns_by_file(dataframes, file_names):
    all_columns = [set(df.columns) for df in dataframes]
    unique_map = {}
    for idx, (df, file_name) in enumerate(zip(dataframes, file_names)):
        other_cols = set().union(*[cols for j, cols in enumerate(all_columns) if j != idx]) if len(all_columns) > 1 else set()
        unique_map[file_name] = [col for col in df.columns if col not in other_cols]
    return unique_map


def merge_tables_by_common_columns(dataframes, file_names):
    common_cols = get_common_columns(dataframes)
    if not common_cols:
        raise ValueError("多个表格没有共同变量，无法按共同变量纵向合并。")

    merged_parts = []
    for df, file_name in zip(dataframes, file_names):
        part = df[common_cols].copy()
        part.attrs = {}
        part["source_file"] = file_name
        merged_parts.append(part)
    merged = pd.concat(merged_parts, ignore_index=True)
    merged.attrs = {}
    return merged


def merge_tables_by_key(dataframes, key_columns):
    if not key_columns:
        raise ValueError("请先选择用于横向合并的 key column。")
    if not dataframes:
        raise ValueError("没有可合并的数据表。")

    merged = dataframes[0].copy()
    merged.attrs = {}
    for idx, df in enumerate(dataframes[1:], start=2):
        right = df.copy()
        right.attrs = {}
        missing_keys = [col for col in key_columns if col not in df.columns or col not in merged.columns]
        if missing_keys:
            raise ValueError(f"第 {idx} 个表缺少合并键: {missing_keys}")
        merged = merged.merge(right, on=key_columns, how="outer", suffixes=("", f"_file{idx}"))
        merged.attrs = {}
    return merged


def transpose_dataframe(df, use_first_row_as_header=True, use_first_col_as_id=False):
    original_shape = df.shape
    working = df.copy()

    if use_first_col_as_id and working.shape[1] > 0:
        working = working.set_index(working.columns[0])

    transposed = working.transpose()

    if use_first_row_as_header and len(transposed) > 0:
        header = transposed.iloc[0].astype(str).str.strip().tolist()
        transposed = transposed.iloc[1:].copy()
        transposed.columns = header
    else:
        transposed.columns = [str(col).strip() for col in transposed.columns]

    transposed = transposed.reset_index(drop=not use_first_col_as_id)
    transposed = normalize_column_names(transposed)
    return transposed, original_shape, transposed.shape
