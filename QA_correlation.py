# -*- coding: utf-8 -*-
"""
QA correlation script
- 输入：用户提供的 CSV 文件
- 只输出 Pearson
- 终端输出格式改成更像论文 Table II
- 自动处理常见 CSV 编码
"""

import pandas as pd
import numpy as np
import ast
import json
import argparse
import warnings
from scipy.stats import pearsonr

warnings.filterwarnings("ignore")


METRICS = [
    ("LLM",       "Qwen Likert",       ["LLM", "Qwen2.5_7B_Instruct_Likert"]),
    ("LLM",       "Qwen Confidence",   ["LLM", "Qwen2.5_7B_Instruct_Confidence"]),
    ("N-gram",    "ROUGE-1",           ["N_grams", "ROUGE_1"]),
    ("N-gram",    "ROUGE-2",           ["N_grams", "ROUGE_2"]),
    ("N-gram",    "ROUGE-L",           ["N_grams", "ROUGE_L"]),
    ("Embedding", "BERTScore",         ["Embedding", "BERTScore"]),
    ("Matching",  "Exact Match",       ["Matching", "Exact_match"]),
    ("Matching",  "Lexical Match",     ["Matching", "Lexical_match"]),
    ("Graph",     "GT Entity F1",      ["Graphs", "GT Entity F1"]),
    ("Graph",     "GT No WSD F1",      ["Graphs", "GT No WSD F1"]),
    ("Graph",     "GT SMATCH",         ["Graphs", "GT SMATCH"]),
    ("Graph",     "GT Unlabeled F1",   ["Graphs", "GT Unlabeled F1"]),
]

CATEGORY_ORDER = ["LLM", "N-gram", "Embedding", "Matching", "Graph"]


def load_csv_auto(csv_path: str) -> pd.DataFrame:
    encodings = ["utf-8", "utf-8-sig", "gb18030", "gbk", "latin1"]
    last_err = None
    for enc in encodings:
        try:
            df = pd.read_csv(csv_path, encoding=enc)
            print(f"[INFO] CSV loaded successfully with encoding: {enc}")
            return df
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Failed to read CSV: {csv_path}\nLast error: {last_err}")


def safe_parse(x):
    if pd.isna(x):
        return np.nan
    if isinstance(x, dict):
        return x
    if isinstance(x, str):
        x = x.strip()
        if x == "" or x.lower() == "nan":
            return np.nan
        try:
            return json.loads(x)
        except Exception:
            pass
        try:
            return ast.literal_eval(x)
        except Exception:
            return np.nan
    return np.nan


def get_nested_value(d, path):
    cur = d
    for key in path:
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            return np.nan
    return cur


def to_float(x):
    try:
        if pd.isna(x):
            return np.nan
        return float(x)
    except Exception:
        return np.nan


def compute_metric_pearson(metric_series, target_series):
    sub = pd.concat([metric_series, target_series], axis=1).dropna()
    if len(sub) < 2:
        return np.nan, len(sub)
    x = sub.iloc[:, 0]
    y = sub.iloc[:, 1]
    if x.nunique() < 2 or y.nunique() < 2:
        return np.nan, len(sub)
    corr, _ = pearsonr(x, y)
    return corr, len(sub)


def build_metrics_df(df: pd.DataFrame) -> pd.DataFrame:
    if "evaluation" not in df.columns:
        raise ValueError("Column 'evaluation' not found in input CSV.")

    df = df.copy()
    df["evaluation"] = df["evaluation"].apply(safe_parse)
    df = df[df["evaluation"].notna()].copy()

    rows = []
    for _, row in df.iterrows():
        ev = row["evaluation"]
        if not isinstance(ev, dict):
            continue

        item = {
            "Human_Likert": to_float(get_nested_value(ev, ["Human", "Human_Likert"])),
            "Human_Bool": to_float(get_nested_value(ev, ["Human", "Human_Bool"])),
        }

        for category, display_name, path in METRICS:
            item[display_name] = to_float(get_nested_value(ev, path))

        rows.append(item)

    out = pd.DataFrame(rows)
    out = out.dropna(subset=["Human_Likert", "Human_Bool"], how="any")
    return out


def compute_results(metrics_df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for category, display_name, _ in METRICS:
        pearson_likert, n_likert = compute_metric_pearson(metrics_df[display_name], metrics_df["Human_Likert"])
        pearson_bool, n_bool = compute_metric_pearson(metrics_df[display_name], metrics_df["Human_Bool"])

        results.append({
            "Category": category,
            "Metric": display_name,
            "Human Likert": pearson_likert,
            "Human Bool": pearson_bool,
            "N": max(n_likert, n_bool),
        })

    result_df = pd.DataFrame(results)

    # 排序：先按类别，再按 Human Likert 降序
    category_rank = {c: i for i, c in enumerate(CATEGORY_ORDER)}
    result_df["CategoryRank"] = result_df["Category"].map(category_rank).fillna(999)
    result_df = result_df.sort_values(
        by=["CategoryRank", "Human Likert"],
        ascending=[True, False],
        na_position="last"
    ).drop(columns=["CategoryRank"]).reset_index(drop=True)

    return result_df


def fmt_corr(x):
    return "NaN" if pd.isna(x) else f"{x:.3f}"


def print_table_ii_style(result_df: pd.DataFrame):
    width = 86
    line = "=" * width
    subline = "-" * width

    print("\n" + line)
    print("TABLE II".center(width))
    print("Pearson Correlation Between Automatic Metrics and Human Judgements (QA)".center(width))
    print(line)
    print(f"{'Metric':<34}{'Human Likert':>18}{'Human Bool':>16}{'N':>10}")
    print(subline)

    for category in CATEGORY_ORDER:
        cat_df = result_df[result_df["Category"] == category]
        if cat_df.empty:
            continue

        print(f"\n[{category}]")
        for _, row in cat_df.iterrows():
            print(
                f"{row['Metric']:<34}"
                f"{fmt_corr(row['Human Likert']):>18}"
                f"{fmt_corr(row['Human Bool']):>16}"
                f"{int(row['N']):>10}"
            )

    print("\n" + line)
    print("Note: Pearson coefficients are reported. Rows with missing values are excluded metric-wise.")
    print(line + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True, help="Path to input QA CSV")
    parser.add_argument("--output_csv", default="", help="Optional path to save detailed results CSV")
    parser.add_argument(
        "--only_human_eval",
        action="store_true",
        help="Only keep rows with Human_eval == True"
    )
    args = parser.parse_args()

    df = load_csv_auto(args.input_csv)
    print(f"[INFO] Original rows: {len(df)}")

    if args.only_human_eval and "Human_eval" in df.columns:
        before = len(df)
        df = df[df["Human_eval"] == True].copy()
        print(f"[INFO] Rows after filtering Human_eval=True: {len(df)} (from {before})")

    metrics_df = build_metrics_df(df)
    print(f"[INFO] Valid rows with Human_Likert and Human_Bool: {len(metrics_df)}")

    if metrics_df.empty:
        raise ValueError("No valid rows with Human_Likert and Human_Bool were found.")

    result_df = compute_results(metrics_df)
    print_table_ii_style(result_df)

    if args.output_csv:
        result_df.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
        print(f"[INFO] Detailed results saved to: {args.output_csv}")


if __name__ == "__main__":
    main()
