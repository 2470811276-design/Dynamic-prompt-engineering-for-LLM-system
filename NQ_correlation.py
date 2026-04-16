# -*- coding: utf-8 -*-
"""
Pearson correlation for NQ evaluation metrics
- 支持 Short 和 Long
- 只输出 Pearson
- 最终结果直接打印到终端
- 可选保存明细 CSV
"""




import pandas as pd
import numpy as np
import ast
import argparse
import warnings
from scipy.stats import pearsonr

warnings.filterwarnings("ignore")


def load_csv_auto(csv_path: str) -> pd.DataFrame:
    """自动尝试常见编码读取 CSV"""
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


def safe_literal_eval(x):
    """安全解析字符串字典"""
    if pd.isna(x):
        return np.nan
    if isinstance(x, dict):
        return x
    if isinstance(x, str):
        x = x.strip()
        if x.lower() == "nan" or x == "":
            return np.nan
        try:
            return ast.literal_eval(x)
        except Exception:
            return np.nan
    return np.nan


def extract_features(eval_dict):
    """展开 evaluation 列中的嵌套字典"""
    features = {}
    if not isinstance(eval_dict, dict):
        return features

    for category, metrics in eval_dict.items():
        if isinstance(metrics, dict):
            for metric_name, value in metrics.items():
                features[f"{category}_{metric_name}"] = value
    return features


def is_answer_type(col: str, ans_type: str) -> bool:
    """判断某列是否属于指定答案类型"""
    patterns = [
        f"_{ans_type}_Answer",
        f"_{ans_type.lower()}_answer",
    ]
    return any(p in col for p in patterns)


def categorize(metric_name: str) -> str:
    """按论文风格分类指标"""
    if "LLM" in metric_name:
        return "LLM"
    elif "N_grams" in metric_name or "N-grams" in metric_name or "Ngrams" in metric_name:
        return "N-gram"
    elif "Embedding" in metric_name:
        return "Embedding"
    elif "Graphs" in metric_name or "Graph" in metric_name:
        return "Graph"
    elif "Matching" in metric_name:
        return "Matching"
    else:
        return "Other"


def format_metric_name(metric: str, answer_type: str) -> str:
    """简化显示指标名"""
    metric = metric.replace(f"_{answer_type}_Answer", "")
    metric = metric.replace(f"_{answer_type.lower()}_answer", "")
    return metric


def get_metric_columns(df: pd.DataFrame, answer_type: str):
    """筛选当前 answer_type 对应的有效指标列"""
    exclude_cols = {
        "sample_id", "dataset_name", "domain", "lang", "topic", "question",
        "ground_truth", "llm_response", "prompt", "evaluation", "source",
        "graphs", "Human_eval", "Metrics", "Graphs_generated",
        "__index_level_0__", "original_llm_response", "generated_model",
        "graph_failed", "graph_fail_stage", "graph_fail_reason"
    }

    metric_cols = []
    for col in df.columns:
        if col in exclude_cols:
            continue
        if col.startswith("Human_"):
            continue
        if is_answer_type(col, answer_type):
            metric_cols.append(col)

    return metric_cols


def compute_correlations(df: pd.DataFrame, answer_type: str):
    """计算某个 answer_type 下所有指标与人类评分的 Pearson"""
    target_likert = f"Human_Human_Likert_{answer_type}_Answer"
    target_bool = f"Human_Human_Bool_{answer_type}_Answer"

    if target_likert not in df.columns or target_bool not in df.columns:
        print(f"[WARN] Skip {answer_type}: target columns not found.")
        return pd.DataFrame()

    metric_cols = get_metric_columns(df, answer_type)
    if not metric_cols:
        print(f"[WARN] No metric columns found for {answer_type}.")
        return pd.DataFrame()

    results = []

    for col in metric_cols:
        valid_likert = df[col].notna() & df[target_likert].notna()
        valid_bool = df[col].notna() & df[target_bool].notna()

        x_likert = df.loc[valid_likert, col]
        y_likert = df.loc[valid_likert, target_likert]

        x_bool = df.loc[valid_bool, col]
        y_bool = df.loc[valid_bool, target_bool]

        if len(x_likert) >= 2 and x_likert.nunique() > 1 and y_likert.nunique() > 1:
            corr_likert, _ = pearsonr(x_likert, y_likert)
        else:
            corr_likert = np.nan

        if len(x_bool) >= 2 and x_bool.nunique() > 1 and y_bool.nunique() > 1:
            corr_bool, _ = pearsonr(x_bool, y_bool)
        else:
            corr_bool = np.nan

        results.append({
            "Answer_Type": answer_type,
            "Metric": col,
            "Simple_Metric": format_metric_name(col, answer_type),
            "Category": categorize(col),
            "Human Likert": corr_likert,
            "Human Bool": corr_bool,
            "N_Likert": len(x_likert),
            "N_Bool": len(x_bool),
        })

    result_df = pd.DataFrame(results)
    if not result_df.empty:
        result_df = result_df.sort_values(
            by=["Answer_Type", "Category", "Human Likert"],
            ascending=[True, True, False]
        ).reset_index(drop=True)

    return result_df


def print_table_i_style(result_df: pd.DataFrame, title: str = "TABLE I STYLE RESULTS"):
    """按类似论文 Table I 的格式直接打印到终端"""
    if result_df.empty:
        print("[WARN] No results to display.")
        return

    line = "=" * 92
    subline = "-" * 92

    print("\n" + line)
    print(f"{title:^92}")
    print(line)

    for ans_type in result_df["Answer_Type"].unique():
        ans_df = result_df[result_df["Answer_Type"] == ans_type].copy()

        print(f"\n{ans_type} Form")
        print(subline)
        print(f"{'Metric':<48} {'Human Likert':>14} {'Human Bool':>14} {'N':>8}")
        print(subline)

        for category in ["LLM", "N-gram", "Embedding", "Graph", "Matching", "Other"]:
            cat_df = ans_df[ans_df["Category"] == category]
            if cat_df.empty:
                continue

            print(f"\n[{category}]")
            for _, row in cat_df.iterrows():
                metric = str(row["Simple_Metric"])[:48]
                likert = "NaN" if pd.isna(row["Human Likert"]) else f"{row['Human Likert']:.3f}"
                bool_v = "NaN" if pd.isna(row["Human Bool"]) else f"{row['Human Bool']:.3f}"
                n_show = int(max(row["N_Likert"], row["N_Bool"]))
                print(f"{metric:<48} {likert:>14} {bool_v:>14} {n_show:>8}")

        print("\n" + subline)

    print("\nNote: correlations are computed using Pearson only.")
    print(line + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True, help="Input CSV path")
    parser.add_argument("--output_csv", default="", help="Optional: save detailed results to CSV")
    parser.add_argument(
        "--answer_types",
        nargs="+",
        default=["Short", "Long"],
        choices=["Short", "Long"],
        help="Answer types to compute"
    )
    parser.add_argument(
        "--only_human_eval",
        action="store_true",
        help="Only keep rows with Human_eval == True"
    )
    args = parser.parse_args()

    # 1. 读取 CSV
    df = load_csv_auto(args.input_csv)
    print(f"[INFO] Original rows: {len(df)}")

    # 2. 删除 evaluation 缺失
    if "evaluation" not in df.columns:
        raise ValueError("Column 'evaluation' not found in input CSV.")

    df = df.dropna(subset=["evaluation"]).copy()
    print(f"[INFO] Rows after dropping NaN evaluation: {len(df)}")

    # 3. Analysis of evaluation
    df["evaluation"] = df["evaluation"].apply(safe_literal_eval)
    df = df[df["evaluation"].notna()].copy()
    print(f"[INFO] Rows after parsing valid evaluation: {len(df)}")

    # 4. Keep only "Human_eval=True"
    if args.only_human_eval and "Human_eval" in df.columns:
        before = len(df)
        df = df[df["Human_eval"] == True].copy()
        print(f"[INFO] Rows after filtering Human_eval=True: {len(df)} (from {before})")

    # 5. Initiate the evaluation process
    feature_list = df["evaluation"].apply(extract_features)
    feature_df = pd.json_normalize(feature_list)
    df = pd.concat([df.reset_index(drop=True), feature_df.reset_index(drop=True)], axis=1)
    print(f"[INFO] Feature expansion done. Total columns: {df.shape[1]}")

    # 6. Calculate separately for Short / Long
    all_results = []
    for ans_type in args.answer_types:
        res = compute_correlations(df, ans_type)
        if not res.empty:
            all_results.append(res)

    if not all_results:
        print("[ERROR] No valid results computed.")
        return

    final_df = pd.concat(all_results, ignore_index=True)

    # 7. 直接打印到终端
    print_table_i_style(final_df, title="Pearson Correlation Results")

    # 8. 可选保存 CSV
    if args.output_csv:
        final_df.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
        print(f"[INFO] Detailed results saved to: {args.output_csv}")


if __name__ == "__main__":
    main()