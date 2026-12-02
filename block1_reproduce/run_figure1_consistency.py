"""
Tái lập Hình 1 bài báo gốc (Mục 5.1 Reproducibility - JSON vs. Native Output Formatting):
- Chạy độ đo Faithfulness trên 30 mẫu WikiEval = 60 câu trả lời (30 standard + 30 ungrounded
  để phân bố điểm phủ đều toàn dải [0.0, 1.0], tránh cụm điểm chỉ ở 1.0).
- Chạy ở `temperature = 0.3` (tránh hiệu ứng trần r=1.00 giả tạo của greedy decoding temp=0.0).
- Chạy 2 lượt liên tiếp (Run 1 vs Run 2) cho cả 2 chế độ `mode="json"` và `mode="native"`
  trên CÙNG giám khảo thống nhất (openai/gpt-oss-120b).
- Đo đầy đủ: Pearson r, Spearman rho, MAE, RMSE, tỉ lệ khớp tuyệt đối và số lỗi phân tích cú pháp (parse error).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys

import pandas as pd

from block1_reproduce.preprocess_wikieval import load_cleaned_wikieval
from src.config import (
    BLOCK1_DIR,
    FIGURE1_CONSISTENCY_SAMPLES,
    FIGURE1_TEMPERATURE,
    JUDGE_MODEL,
)
from src.llm_client import DailyQuotaExhaustedError, GroqLLMClient
from src.paper_metrics import eval_faithfulness
from src.stats_utils import consistency_metrics


COLS = [
    "item_id",
    "sample_id",
    "answer_type",
    "source",
    "temperature",
    "json_run1",
    "json_run2",
    "json_abs_diff",
    "json_run1_err",
    "json_run2_err",
    "native_run1",
    "native_run2",
    "native_abs_diff",
    "native_run1_err",
    "native_run2_err",
    "total_tokens_item",
]


def compute_fig1_summary(df: pd.DataFrame) -> dict:
    j_r1 = pd.to_numeric(df["json_run1"], errors="coerce").tolist()
    j_r2 = pd.to_numeric(df["json_run2"], errors="coerce").tolist()
    n_r1 = pd.to_numeric(df["native_run1"], errors="coerce").tolist()
    n_r2 = pd.to_numeric(df["native_run2"], errors="coerce").tolist()

    json_stats = consistency_metrics(j_r1, j_r2)
    native_stats = consistency_metrics(n_r1, n_r2)

    json_errs = int(df["json_run1_err"].sum() + df["json_run2_err"].sum())
    native_errs = int(df["native_run1_err"].sum() + df["native_run2_err"].sum())
    total_runs_per_mode = int(len(df) * 2)

    return {
        "n_samples_wikieval": int(df["sample_id"].nunique()),
        "n_evaluated_answers": int(len(df)),
        "total_runs_per_mode": total_runs_per_mode,
        "judge_model": JUDGE_MODEL,
        "temperature": float(df["temperature"].iloc[0]) if len(df) else FIGURE1_TEMPERATURE,
        "json_mode": {
            **json_stats,
            "parse_error_count": json_errs,
            "parse_error_rate": float(json_errs / max(1, total_runs_per_mode)),
        },
        "native_mode": {
            **native_stats,
            "parse_error_count": native_errs,
            "parse_error_rate": float(native_errs / max(1, total_runs_per_mode)),
        },
        "total_tokens": int(df["total_tokens_item"].sum()) if len(df) else 0,
    }


def run_figure1(num_samples: int = FIGURE1_CONSISTENCY_SAMPLES, temperature: float = FIGURE1_TEMPERATURE) -> dict:
    records = load_cleaned_wikieval(BLOCK1_DIR)[:num_samples]
    items = []
    item_idx = 0
    for rec in records:
        items.append((item_idx, int(rec["sample_id"]), "standard", rec["source"], rec["question"], rec["answer"], rec["context_v1"]))
        item_idx += 1
        items.append((item_idx, int(rec["sample_id"]), "ungrounded", rec["source"], rec["question"], rec["ungrounded_answer"], rec["context_v1"]))
        item_idx += 1

    csv_path = BLOCK1_DIR / "figure1_consistency.csv"
    summary_path = BLOCK1_DIR / "figure1_consistency_summary.json"

    done_items: set[int] = set()
    if csv_path.exists():
        df_ex = pd.read_csv(csv_path, encoding="utf-8-sig")
        done_items = set(df_ex["item_id"].astype(int).tolist())
        print(f"[Checkpoint] Found {len(done_items)}/{len(items)} completed items in {csv_path.name}")

    llm = GroqLLMClient()
    write_header = not csv_path.exists() or len(done_items) == 0

    with csv_path.open("a" if not write_header else "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLS)
        if write_header:
            writer.writeheader()
            f.flush()

        for iid, sid, atype, src, q, ans, ctx in items:
            if iid in done_items:
                continue

            try:
                jr1 = eval_faithfulness(llm, JUDGE_MODEL, q, ans, ctx, mode="json", temperature=temperature)
                jr2 = eval_faithfulness(llm, JUDGE_MODEL, q, ans, ctx, mode="json", temperature=temperature)
                nr1 = eval_faithfulness(llm, JUDGE_MODEL, q, ans, ctx, mode="native", temperature=temperature)
                nr2 = eval_faithfulness(llm, JUDGE_MODEL, q, ans, ctx, mode="native", temperature=temperature)

                j_diff = abs(jr1.score - jr2.score) if (not math.isnan(jr1.score) and not math.isnan(jr2.score)) else float("nan")
                n_diff = abs(nr1.score - nr2.score) if (not math.isnan(nr1.score) and not math.isnan(nr2.score)) else float("nan")
                toks = jr1.total_tokens + jr2.total_tokens + nr1.total_tokens + nr2.total_tokens

                writer.writerow(
                    {
                        "item_id": iid,
                        "sample_id": sid,
                        "answer_type": atype,
                        "source": src,
                        "temperature": temperature,
                        "json_run1": "" if math.isnan(jr1.score) else round(jr1.score, 6),
                        "json_run2": "" if math.isnan(jr2.score) else round(jr2.score, 6),
                        "json_abs_diff": "" if math.isnan(j_diff) else round(j_diff, 6),
                        "json_run1_err": int(jr1.parse_error),
                        "json_run2_err": int(jr2.parse_error),
                        "native_run1": "" if math.isnan(nr1.score) else round(nr1.score, 6),
                        "native_run2": "" if math.isnan(nr2.score) else round(nr2.score, 6),
                        "native_abs_diff": "" if math.isnan(n_diff) else round(n_diff, 6),
                        "native_run1_err": int(nr1.parse_error),
                        "native_run2_err": int(nr2.parse_error),
                        "total_tokens_item": toks,
                    }
                )
                f.flush()
                done_items.add(iid)
                print(
                    f"[Fig1 {len(done_items):02d}/{len(items):02d}] s={sid:02d} ({atype[:4]}) | "
                    f"JSON={jr1.score:.2f}/{jr2.score:.2f} (err={int(jr1.parse_error)+int(jr2.parse_error)}) | "
                    f"Native={nr1.score:.2f}/{nr2.score:.2f} (err={int(nr1.parse_error)+int(nr2.parse_error)})"
                )
            except DailyQuotaExhaustedError as q_err:
                print(f"\n[STOP - DAILY QUOTA] Figure 1 saved at {len(done_items)}/{len(items)} items: {q_err}")
                df_p = pd.read_csv(csv_path, encoding="utf-8-sig")
                if len(df_p) >= 2:
                    summary_path.write_text(json.dumps(compute_fig1_summary(df_p), ensure_ascii=False, indent=2), encoding="utf-8")
                sys.exit(42)

    df_final = pd.read_csv(csv_path, encoding="utf-8-sig")
    summary = compute_fig1_summary(df_final)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=FIGURE1_CONSISTENCY_SAMPLES)
    parser.add_argument("--temperature", type=float, default=FIGURE1_TEMPERATURE)
    args = parser.parse_args()
    res = run_figure1(num_samples=args.samples, temperature=args.temperature)
    print(json.dumps(res, ensure_ascii=False, indent=2))
