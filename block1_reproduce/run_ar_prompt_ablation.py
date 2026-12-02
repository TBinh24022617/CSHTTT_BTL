"""
Thí nghiệm đối chứng thiết kế Prompt cho Answer Relevance (Mục 5.3 - Ablation N=20 mẫu):
So sánh định lượng giữa:
1. Thiết kế chuẩn bài báo gốc: Gọi ĐỘC LẬP n=3 lần 'Generate a question for the given answer.' (temp=0.5)
   (Tái sử dụng kết quả đã chạy ở table4_per_sample.csv / table4_traces.jsonl để tiết kiệm API)
2. Thiết kế lỗi phổ biến: Gộp 1 lần 'Write 3 different possible questions for the given answer.' (temp=0.5)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys

import pandas as pd

from block1_reproduce.preprocess_wikieval import load_cleaned_wikieval
from src.config import (
    AR_PROMPT_ABLATION_SAMPLES,
    BLOCK1_DIR,
    BLOCK1_PRIMARY_EMBED,
    JUDGE_MODEL,
    RANDOM_SEED,
)
from src.llm_client import DailyQuotaExhaustedError, GroqLLMClient
from src.paper_metrics import eval_answer_relevance, eval_answer_relevance_bundled_different
from src.stats_utils import compute_pairwise_outcomes


COLS = [
    "sample_id",
    "source",
    "indep_ar_high",
    "indep_ar_low",
    "indep_margin",
    "bundled_diff_ar_high",
    "bundled_diff_ar_low",
    "bundled_diff_margin",
    "indep_high_qs",
    "bundled_high_qs",
]


def run_ar_ablation(limit: int = AR_PROMPT_ABLATION_SAMPLES) -> dict:
    records = load_cleaned_wikieval(BLOCK1_DIR)[:limit]
    csv_path = BLOCK1_DIR / "ar_prompt_ablation.csv"
    summary_path = BLOCK1_DIR / "ar_prompt_ablation_summary.json"

    # Đọc kết quả independent n=3 đã có từ Table 4 nếu tồn tại
    t4_scores: dict[int, tuple[float, float]] = {}
    t4_qs: dict[int, list[str]] = {}
    t4_csv = BLOCK1_DIR / "table4_per_sample.csv"
    t4_trace = BLOCK1_DIR / "table4_traces.jsonl"
    if t4_csv.exists():
        df_t4 = pd.read_csv(t4_csv, encoding="utf-8-sig")
        for _, r in df_t4.iterrows():
            t4_scores[int(r["sample_id"])] = (float(r["ragas_ar_high"]), float(r["ragas_ar_low"]))
    if t4_trace.exists():
        for line in t4_trace.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                t4_qs[int(obj["sample_id"])] = obj.get("ar_high_gen_questions", [])

    done_ids: set[int] = set()
    if csv_path.exists():
        df_ex = pd.read_csv(csv_path, encoding="utf-8-sig")
        done_ids = set(df_ex["sample_id"].astype(int).tolist())

    llm = GroqLLMClient()
    write_header = not csv_path.exists() or len(done_ids) == 0

    with csv_path.open("a" if not write_header else "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLS)
        if write_header:
            writer.writeheader()
            f.flush()

        for rec in records:
            sid = int(rec["sample_id"])
            if sid in done_ids:
                continue

            q = rec["question"]
            ans_std = rec["answer"]
            ans_poor = rec["poor_answer"]

            try:
                if sid in t4_scores:
                    ih, il = t4_scores[sid]
                    iqs = t4_qs.get(sid, [])
                else:
                    r_ih = eval_answer_relevance(llm, JUDGE_MODEL, q, ans_std, BLOCK1_PRIMARY_EMBED, n_questions=3, temperature=0.5)
                    r_il = eval_answer_relevance(llm, JUDGE_MODEL, q, ans_poor, BLOCK1_PRIMARY_EMBED, n_questions=3, temperature=0.5)
                    ih, il, iqs = r_ih.score, r_il.score, r_ih.generated_questions

                b_high = eval_answer_relevance_bundled_different(
                    llm, JUDGE_MODEL, q, ans_std, BLOCK1_PRIMARY_EMBED, n_questions=3, temperature=0.5
                )
                b_low = eval_answer_relevance_bundled_different(
                    llm, JUDGE_MODEL, q, ans_poor, BLOCK1_PRIMARY_EMBED, n_questions=3, temperature=0.5
                )

                writer.writerow(
                    {
                        "sample_id": sid,
                        "source": rec["source"],
                        "indep_ar_high": round(ih, 6),
                        "indep_ar_low": round(il, 6),
                        "indep_margin": round(ih - il, 6),
                        "bundled_diff_ar_high": round(b_high.score, 6),
                        "bundled_diff_ar_low": round(b_low.score, 6),
                        "bundled_diff_margin": round(b_high.score - b_low.score, 6),
                        "indep_high_qs": json.dumps(iqs, ensure_ascii=False),
                        "bundled_high_qs": json.dumps(b_high.generated_questions, ensure_ascii=False),
                    }
                )
                f.flush()
                done_ids.add(sid)
                print(
                    f"[AR-Ablation {len(done_ids):02d}/{limit:02d}] id={sid:02d} | "
                    f"Indep={ih:.3f}/{il:.3f} (diff={ih-il:+.3f}) | "
                    f"Bundled={b_high.score:.3f}/{b_low.score:.3f} (diff={b_high.score-b_low.score:+.3f})"
                )
            except DailyQuotaExhaustedError as q_err:
                print(f"\n[STOP - DAILY QUOTA] AR Ablation saved at {len(done_ids)}/{limit}: {q_err}")
                sys.exit(42)

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    indep_out = compute_pairwise_outcomes(df["indep_ar_high"].tolist(), df["indep_ar_low"].tolist(), seed=RANDOM_SEED)
    bund_out = compute_pairwise_outcomes(
        df["bundled_diff_ar_high"].tolist(), df["bundled_diff_ar_low"].tolist(), seed=RANDOM_SEED
    )
    summary = {
        "n_samples": int(len(df)),
        "judge_model": JUDGE_MODEL,
        "embed_model": BLOCK1_PRIMARY_EMBED,
        "independent_3_calls": {
            **indep_out,
            "mean_high": float(df["indep_ar_high"].mean()),
            "mean_low": float(df["indep_ar_low"].mean()),
            "mean_margin": float(df["indep_margin"].mean()),
        },
        "bundled_different_prompt": {
            **bund_out,
            "mean_high": float(df["bundled_diff_ar_high"].mean()),
            "mean_low": float(df["bundled_diff_ar_low"].mean()),
            "mean_margin": float(df["bundled_diff_margin"].mean()),
        },
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=AR_PROMPT_ABLATION_SAMPLES)
    args = parser.parse_args()
    s = run_ar_ablation(limit=args.limit)
    print(json.dumps(s, ensure_ascii=False, indent=2))
