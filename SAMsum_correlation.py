import ast
import math
import numpy as np
import pandas as pd
from scipy.stats import pearsonr,spearmanr

# =========================================================
# 1) 文件路径
# =========================================================
CSV_PATH = r"D:\test\test1\eloquence_data_SS_qwen.csv"
OUT_CSV = r"D:\test\test1\table3_qwen_results.csv"

# =========================================================
# 2) 需要统计的键名
# =========================================================
LLAMA_FULL_CONF_KEY = "Meta-Llama-3.1-8B-Instruct"
LLAMA_FACT_CONF_KEY = "Meta-Llama-3.1-8B-Instruct_conf_fact"
LLAMA_FULL_LIKERT_KEY = "Meta-Llama-3.1-8B-Instruct_likert"
LLAMA_FACT_LIKERT_KEY = "Meta-Llama-3.1-8B-Instruct_likert_fact"

QWEN_FULL_CONF_KEY = "Qwen2.5-7B-Instruct"
QWEN_FACT_CONF_KEY = "Qwen2.5-7B-Instruct_conf_fact"
QWEN_FULL_LIKERT_KEY = "Qwen2.5-7B-Instruct_likert"
QWEN_FACT_LIKERT_KEY = "Qwen2.5-7B-Instruct_likert_fact"

# =========================================================
# 3) 工具函数
# =========================================================
def safe_eval_with_numpy_arrays(s: str):
    """
    evaluation 列里有 array([...])，不能只用 ast.literal_eval
    """
    return eval(s, {"__builtins__": {}}, {"array": np.array})


def is_human_eval_true(value) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return False


def to_numpy_1d(x, dtype=float):
    arr = np.array(x, dtype=dtype).reshape(-1)
    return arr


def corr_safe(x, y):
    """
    安全计算 Pearson 相关系数
    """
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)

    mask = ~(np.isnan(x) | np.isnan(y))
    x = x[mask]
    y = y[mask]

    if len(x) < 2:
        return np.nan, np.nan, 0

    if np.allclose(np.std(x), 0) or np.allclose(np.std(y), 0):
        return np.nan, np.nan, len(x)

    r, p = pearsonr(x, y)
    return float(r), float(p), int(len(x))


def fmt(x):
    if pd.isna(x):
        return "N/A"
    return f"{x:.3f}"


# =========================================================
# 4) 读取并展开需要的指标
# =========================================================
df = pd.read_csv(CSV_PATH)

# 只保留 Human_eval == True
df = df[df["Human_eval"].apply(is_human_eval_true)].copy()

records = []

for _, row in df.iterrows():
    ev = safe_eval_with_numpy_arrays(row["evaluation"])

    human = ev["Human"]
    llm = ev["LLM"]

    human_likert = to_numpy_1d(human["Human_Likert"], dtype=float)
    human_bool = to_numpy_1d(human["Human_Bool"], dtype=float)

    rec = {
        "sample_id": row.get("sample_id", None),
        "human_likert_mean": float(np.mean(human_likert)),
        "human_bool_mean": float(np.mean(human_bool)),
    }

    # ---------- Llama ----------
    if LLAMA_FULL_CONF_KEY in llm:
        rec["llama_conf_full"] = float(llm[LLAMA_FULL_CONF_KEY])

    if LLAMA_FACT_CONF_KEY in llm:
        arr = to_numpy_1d(llm[LLAMA_FACT_CONF_KEY], dtype=float)
        rec["llama_conf_fact_mean"] = float(np.mean(arr))
        rec["llama_conf_fact_min"] = float(np.min(arr))

    if LLAMA_FULL_LIKERT_KEY in llm:
        rec["llama_likert_full"] = float(llm[LLAMA_FULL_LIKERT_KEY])

    if LLAMA_FACT_LIKERT_KEY in llm:
        arr = to_numpy_1d(llm[LLAMA_FACT_LIKERT_KEY], dtype=float)
        rec["llama_likert_fact_mean"] = float(np.mean(arr))
        rec["llama_likert_fact_min"] = float(np.min(arr))

    # ---------- Qwen ----------
    if QWEN_FULL_CONF_KEY in llm:
        rec["qwen_conf_full"] = float(llm[QWEN_FULL_CONF_KEY])

    if QWEN_FACT_CONF_KEY in llm:
        arr = to_numpy_1d(llm[QWEN_FACT_CONF_KEY], dtype=float)
        rec["qwen_conf_fact_mean"] = float(np.mean(arr))
        rec["qwen_conf_fact_min"] = float(np.min(arr))

    if QWEN_FULL_LIKERT_KEY in llm:
        rec["qwen_likert_full"] = float(llm[QWEN_FULL_LIKERT_KEY])

    if QWEN_FACT_LIKERT_KEY in llm:
        arr = to_numpy_1d(llm[QWEN_FACT_LIKERT_KEY], dtype=float)
        rec["qwen_likert_fact_mean"] = float(np.mean(arr))
        rec["qwen_likert_fact_min"] = float(np.min(arr))

    records.append(rec)

metric_df = pd.DataFrame(records)

# =========================================================
# 5) 定义要复现的 Table III 风格指标
# =========================================================
metric_map = {
    # 原论文 Llama 行
    "LLM Conf. Fact mean (Llama)": "llama_conf_fact_mean",
    "LLM Conf. Fact min (Llama)": "llama_conf_fact_min",
    "LLM Likert Fact mean (Llama)": "llama_likert_fact_mean",
    "LLM Likert Fact min (Llama)": "llama_likert_fact_min",
    "LLM Likert (Llama)": "llama_likert_full",

    # 你新增的 Qwen 行
    "LLM Conf. Fact mean (Qwen)": "qwen_conf_fact_mean",
    "LLM Conf. Fact min (Qwen)": "qwen_conf_fact_min",
    "LLM Likert Fact mean (Qwen)": "qwen_likert_fact_mean",
    "LLM Likert Fact min (Qwen)": "qwen_likert_fact_min",
    "LLM Likert (Qwen)": "qwen_likert_full",

    # 可选：如果你也想看 full confidence
    "LLM Conf. Full (Llama)": "llama_conf_full",
    "LLM Conf. Full (Qwen)": "qwen_conf_full",
}

# =========================================================
# 6) 计算与 Human Likert mean / Human Bool mean 的相关性
# =========================================================
results = []

for metric_name, col in metric_map.items():
    if col not in metric_df.columns:
        continue

    r_likert, p_likert, n1 = corr_safe(metric_df[col], metric_df["human_likert_mean"])
    r_bool, p_bool, n2 = corr_safe(metric_df[col], metric_df["human_bool_mean"])

    results.append({
        "Metric": metric_name,
        "Human Likert mean": r_likert,
        "Human Bool mean": r_bool,
        "p(Human Likert mean)": p_likert,
        "p(Human Bool mean)": p_bool,
        "N": min(n1, n2),
    })

results_df = pd.DataFrame(results)

# 按 Human Likert mean 从高到低排序，更接近论文 Table III 的展示逻辑
results_df = results_df.sort_values(by="Human Likert mean", ascending=False).reset_index(drop=True)

# 保存
results_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

# =========================================================
# 7) 打印 Table III 风格结果
# =========================================================
print("=" * 80)
print("TABLE III STYLE: SUMMARISATION CORRELATIONS WITH HUMAN JUDGEMENT")
print("=" * 80)
print(f"Samples used: {len(metric_df)}")
print()

header = f"{'Metric':40s} {'Human Likert mean':>18s} {'Human Bool mean':>18s} {'N':>6s}"
print(header)
print("-" * len(header))

for _, r in results_df.iterrows():
    print(
        f"{r['Metric'][:40]:40s} "
        f"{fmt(r['Human Likert mean']):>18s} "
        f"{fmt(r['Human Bool mean']):>18s} "
        f"{int(r['N']):>6d}"
    )

print()
print(f"Saved to: {OUT_CSV}")

# =========================================================
# 8) 如果你想单独打印 Qwen 的核心五行
# =========================================================
print()
print("=" * 80)
print("QWEN ONLY (Core rows matching Table III LLM section)")
print("=" * 80)

qwen_core_order = [
    "LLM Conf. Fact mean (Qwen)",
    "LLM Conf. Fact min (Qwen)",
    "LLM Likert Fact mean (Qwen)",
    "LLM Likert Fact min (Qwen)",
    "LLM Likert (Qwen)",
]

qwen_core = results_df[results_df["Metric"].isin(qwen_core_order)].copy()
qwen_core["order"] = qwen_core["Metric"].apply(lambda x: qwen_core_order.index(x))
qwen_core = qwen_core.sort_values("order")

header2 = f"{'Metric':40s} {'Human Likert mean':>18s} {'Human Bool mean':>18s}"
print(header2)
print("-" * len(header2))

for _, r in qwen_core.iterrows():
    print(
        f"{r['Metric'][:40]:40s} "
        f"{fmt(r['Human Likert mean']):>18s} "
        f"{fmt(r['Human Bool mean']):>18s}"
    )