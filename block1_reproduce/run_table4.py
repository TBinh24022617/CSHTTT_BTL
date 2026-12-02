"""
Tái lập Bảng 4 bài báo gốc RAGAS (Es et al., EACL 2024) trên ĐỦ 50 mẫu WikiEval
với DUY NHẤT MỘT giám khảo thống nhất (openai/gpt-oss-120b) và embedding cục bộ (all-MiniLM-L6-v2).

Chạy đủ 3 phương pháp x 3 chiều chất lượng:
1. RAGAS (Faithfulness, Answer Relevance n=3 độc lập temp=0.5, Context Relevance) - JSON mode
2. GPT Score (thang 0-10)
3. GPT Ranking (tráo vị trí ngẫu nhiên với seed=42)

Mọi mẫu hoàn thành được ghi flush tức thì xuống CSV & JSONL để chịu lỗi mạng / hết hạn mức ngày.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from block1_reproduce.preprocess_wikieval import load_cleaned_wikieval
from src.config import (
    BLOCK1_DIR,
    BLOCK1_PRIMARY_EMBED,
    JUDGE_MODEL,
    RANDOM_SEED,
    WIKIEVAL_TOTAL_SAMPLES,
)
from src.llm_client import DailyQuotaExhaustedError, GroqLLMClient
from src.paper_metrics import (
    eval_answer_relevance,
    eval_context_relevance,
    eval_faithfulness,
    eval_gpt_ranking,
    eval_gpt_score,
)
from src.stats_utils import compute_pairwise_outcomes


CSV_COLUMNS = [
    "sample_id",
    "source",
    "judge_model",
    "embed_model",
    # RAGAS scores
    "ragas_faith_high",
    "ragas_faith_low",
    "ragas_faith_parse_err",
    "ragas_ar_high",
    "ragas_ar_low",
    "ragas_ar_parse_err",
    "ragas_cr_high",
    "ragas_cr_low",
    "ragas_cr_parse_err",
    # GPT Score (0-10)
    "gpt_score_faith_high",
    "gpt_score_faith_low",
    "gpt_score_ar_high",
    "gpt_score_ar_low",
    "gpt_score_cr_high",
    "gpt_score_cr_low",
    # GPT Ranking (pseudo 1/0/0.5 after de-shuffling)
    "gpt_rank_faith_high",
    "gpt_rank_faith_low",
    "gpt_rank_faith_gold_slot",
    "gpt_rank_faith_chosen_slot",
    "gpt_rank_ar_high",
    "gpt_rank_ar_low",
    "gpt_rank_ar_gold_slot",
    "gpt_rank_ar_chosen_slot",
    "gpt_rank_cr_high",
    "gpt_rank_cr_low",
    "gpt_rank_cr_gold_slot",
    "gpt_rank_cr_chosen_slot",
    "total_tokens_sample",
]


def compute_table4_summary(df: pd.DataFrame) -> dict[str, Any]:
    paper_ref = {
        "RAGAS": {"faithfulness": 0.95, "answer_relevance": 0.78, "context_relevance": 0.70},
        "GPT Score": {"faithfulness": 0.72, "answer_relevance": 0.52, "context_relevance": 0.63},
        "GPT Ranking": {"faithfulness": 0.54, "answer_relevance": 0.40, "context_relevance": 0.52},
    }
    mapping = {
        "RAGAS": {
            "faithfulness": ("ragas_faith_high", "ragas_faith_low"),
            "answer_relevance": ("ragas_ar_high", "ragas_ar_low"),
            "context_relevance": ("ragas_cr_high", "ragas_cr_low"),
        },
        "GPT Score": {
            "faithfulness": ("gpt_score_faith_high", "gpt_score_faith_low"),
            "answer_relevance": ("gpt_score_ar_high", "gpt_score_ar_low"),
            "context_relevance": ("gpt_score_cr_high", "gpt_score_cr_low"),
        },
        "GPT Ranking": {
            "faithfulness": ("gpt_rank_faith_high", "gpt_rank_faith_low"),
            "answer_relevance": ("gpt_rank_ar_high", "gpt_rank_ar_low"),
            "context_relevance": ("gpt_rank_cr_high", "gpt_rank_cr_low"),
        },
    }

    summary: dict[str, Any] = {
        "n_completed": int(len(df)),
        "judge_model": str(df["judge_model"].iloc[0]) if len(df) else JUDGE_MODEL,
        "embed_model": str(df["embed_model"].iloc[0]) if len(df) else BLOCK1_PRIMARY_EMBED,
        "paper_table4_original": paper_ref,
        "methods": {},
        "mean_scores": {},
        "parse_errors": {
            "ragas_faith": int(df["ragas_faith_parse_err"].sum()) if len(df) else 0,
            "ragas_ar": int(df["ragas_ar_parse_err"].sum()) if len(df) else 0,
            "ragas_cr": int(df["ragas_cr_parse_err"].sum()) if len(df) else 0,
        },
        "total_tokens": int(df["total_tokens_sample"].sum()) if len(df) else 0,
    }

    for method, dims in mapping.items():
        summary["methods"][method] = {}
        summary["mean_scores"][method] = {}
        for dim, (h_col, l_col) in dims.items():
            outcomes = compute_pairwise_outcomes(
                df[h_col].astype(float).tolist(),
                df[l_col].astype(float).tolist(),
                seed=RANDOM_SEED,
            )
            outcomes["paper_original_acc"] = paper_ref[method][dim]
            outcomes["delta_vs_paper_random_tie"] = round(
                outcomes["acc_random_tie"] - paper_ref[method][dim], 4
            )
            summary["methods"][method][dim] = outcomes
            summary["mean_scores"][method][dim] = {
                "high_mean": float(df[h_col].astype(float).mean()),
                "low_mean": float(df[l_col].astype(float).mean()),
            }
    return summary


def run_table4(limit: int = WIKIEVAL_TOTAL_SAMPLES) -> dict[str, Any]:
    records = load_cleaned_wikieval(BLOCK1_DIR)[:limit]
    csv_path = BLOCK1_DIR / "table4_per_sample.csv"
    trace_path = BLOCK1_DIR / "table4_traces.jsonl"
    summary_path = BLOCK1_DIR / "table4_summary.json"

    done_ids: set[int] = set()
    if csv_path.exists():
        existing_df = pd.read_csv(csv_path, encoding="utf-8-sig")
        done_ids = set(existing_df["sample_id"].astype(int).tolist())
        print(f"[Checkpoint] Found {len(done_ids)} completed samples in {csv_path.name}")

    llm = GroqLLMClient()
    write_header = not csv_path.exists() or len(done_ids) == 0

    with (
        csv_path.open("a" if not write_header else "w", encoding="utf-8-sig", newline="") as f_csv,
        trace_path.open("a" if not write_header else "w", encoding="utf-8") as f_trace,
    ):
        writer = csv.DictWriter(f_csv, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
            f_csv.flush()

        for rec in records:
            sid = int(rec["sample_id"])
            if sid in done_ids:
                continue

            q = rec["question"]
            ans_std = rec["answer"]
            ans_ung = rec["ungrounded_answer"]
            ans_poor = rec["poor_answer"]
            ctx_v1 = rec["context_v1"]
            ctx_v2 = rec["context_v2"]

            try:
                # 1. RAGAS Faithfulness (answer vs ungrounded_answer given context_v1)
                f_high = eval_faithfulness(llm, JUDGE_MODEL, q, ans_std, ctx_v1, mode="json", temperature=0.0)
                f_low = eval_faithfulness(llm, JUDGE_MODEL, q, ans_ung, ctx_v1, mode="json", temperature=0.0)

                # 2. RAGAS Answer Relevance (answer vs poor_answer, n=3 independent calls @ temp=0.5)
                ar_high = eval_answer_relevance(
                    llm, JUDGE_MODEL, q, ans_std, BLOCK1_PRIMARY_EMBED, n_questions=3, temperature=0.5, mode="json"
                )
                ar_low = eval_answer_relevance(
                    llm, JUDGE_MODEL, q, ans_poor, BLOCK1_PRIMARY_EMBED, n_questions=3, temperature=0.5, mode="json"
                )

                # 3. RAGAS Context Relevance (context_v1 vs context_v2)
                cr_high = eval_context_relevance(llm, JUDGE_MODEL, q, ctx_v1, mode="json", temperature=0.0)
                cr_low = eval_context_relevance(llm, JUDGE_MODEL, q, ctx_v2, mode="json", temperature=0.0)

                # 4. GPT Score (0-10)
                gs_fh, t_gs1, _ = eval_gpt_score(llm, JUDGE_MODEL, "faithfulness", q, answer=ans_std, context=ctx_v1)
                gs_fl, t_gs2, _ = eval_gpt_score(llm, JUDGE_MODEL, "faithfulness", q, answer=ans_ung, context=ctx_v1)
                gs_ah, t_gs3, _ = eval_gpt_score(llm, JUDGE_MODEL, "answer_relevance", q, answer=ans_std)
                gs_al, t_gs4, _ = eval_gpt_score(llm, JUDGE_MODEL, "answer_relevance", q, answer=ans_poor)
                gs_ch, t_gs5, _ = eval_gpt_score(llm, JUDGE_MODEL, "context_relevance", q, context=ctx_v1)
                gs_cl, t_gs6, _ = eval_gpt_score(llm, JUDGE_MODEL, "context_relevance", q, context=ctx_v2)

                # 5. GPT Ranking (randomized position with seed=42)
                gr_f = eval_gpt_ranking(
                    llm, JUDGE_MODEL, "faithfulness", q, ans_std, ans_ung, context=ctx_v1, sample_idx=sid, seed=RANDOM_SEED
                )
                gr_a = eval_gpt_ranking(
                    llm, JUDGE_MODEL, "answer_relevance", q, ans_std, ans_poor, sample_idx=sid, seed=RANDOM_SEED
                )
                gr_c = eval_gpt_ranking(
                    llm, JUDGE_MODEL, "context_relevance", q, ctx_v1, ctx_v2, sample_idx=sid, seed=RANDOM_SEED
                )

                sample_tokens = (
                    f_high.total_tokens + f_low.total_tokens
                    + ar_high.total_tokens + ar_low.total_tokens
                    + cr_high.total_tokens + cr_low.total_tokens
                    + t_gs1 + t_gs2 + t_gs3 + t_gs4 + t_gs5 + t_gs6
                    + gr_f["total_tokens"] + gr_a["total_tokens"] + gr_c["total_tokens"]
                )

                row_out = {
                    "sample_id": sid,
                    "source": rec["source"],
                    "judge_model": JUDGE_MODEL,
                    "embed_model": BLOCK1_PRIMARY_EMBED,
                    "ragas_faith_high": round(f_high.score, 6) if pd.notna(f_high.score) else "",
                    "ragas_faith_low": round(f_low.score, 6) if pd.notna(f_low.score) else "",
                    "ragas_faith_parse_err": int(f_high.parse_error or f_low.parse_error),
                    "ragas_ar_high": round(ar_high.score, 6) if pd.notna(ar_high.score) else "",
                    "ragas_ar_low": round(ar_low.score, 6) if pd.notna(ar_low.score) else "",
                    "ragas_ar_parse_err": int(ar_high.parse_error or ar_low.parse_error),
                    "ragas_cr_high": round(cr_high.score, 6) if pd.notna(cr_high.score) else "",
                    "ragas_cr_low": round(cr_low.score, 6) if pd.notna(cr_low.score) else "",
                    "ragas_cr_parse_err": int(cr_high.parse_error or cr_low.parse_error),
                    "gpt_score_faith_high": gs_fh,
                    "gpt_score_faith_low": gs_fl,
                    "gpt_score_ar_high": gs_ah,
                    "gpt_score_ar_low": gs_al,
                    "gpt_score_cr_high": gs_ch,
                    "gpt_score_cr_low": gs_cl,
                    "gpt_rank_faith_high": gr_f["high_pseudo_score"],
                    "gpt_rank_faith_low": gr_f["low_pseudo_score"],
                    "gpt_rank_faith_gold_slot": gr_f["gold_slot"],
                    "gpt_rank_faith_chosen_slot": gr_f["chosen_slot"],
                    "gpt_rank_ar_high": gr_a["high_pseudo_score"],
                    "gpt_rank_ar_low": gr_a["low_pseudo_score"],
                    "gpt_rank_ar_gold_slot": gr_a["gold_slot"],
                    "gpt_rank_ar_chosen_slot": gr_a["chosen_slot"],
                    "gpt_rank_cr_high": gr_c["high_pseudo_score"],
                    "gpt_rank_cr_low": gr_c["low_pseudo_score"],
                    "gpt_rank_cr_gold_slot": gr_c["gold_slot"],
                    "gpt_rank_cr_chosen_slot": gr_c["chosen_slot"],
                    "total_tokens_sample": sample_tokens,
                }
                writer.writerow(row_out)
                f_csv.flush()

                trace_obj = {
                    "sample_id": sid,
                    "source": rec["source"],
                    "question": q,
                    "faith_high_verdicts": f_high.verdicts,
                    "faith_low_verdicts": f_low.verdicts,
                    "ar_high_gen_questions": ar_high.generated_questions,
                    "ar_high_sims": ar_high.cosine_similarities,
                    "ar_low_gen_questions": ar_low.generated_questions,
                    "ar_low_sims": ar_low.cosine_similarities,
                    "cr_high_extracted": cr_high.extracted_count,
                    "cr_high_total_sents": cr_high.total_context_sentences,
                    "cr_low_extracted": cr_low.extracted_count,
                    "cr_low_total_sents": cr_low.total_context_sentences,
                }
                f_trace.write(json.dumps(trace_obj, ensure_ascii=False) + "\n")
                f_trace.flush()

                done_ids.add(sid)
                print(
                    f"[Table4 {len(done_ids):02d}/{limit:02d}] id={sid:02d} ({rec['source'][:26]}) | "
                    f"RAGAS F={f_high.score:.2f}/{f_low.score:.2f} "
                    f"AR={ar_high.score:.2f}/{ar_low.score:.2f} "
                    f"CR={cr_high.score:.2f}/{cr_low.score:.2f} | tok={sample_tokens}"
                )

            except DailyQuotaExhaustedError as q_err:
                print(f"\n[STOP - DAILY QUOTA REACHED] Completed {len(done_ids)}/{limit} samples cleanly.")
                print(f"Reason: {q_err}")
                df_partial = pd.read_csv(csv_path, encoding="utf-8-sig")
                if len(df_partial) > 0:
                    summary_path.write_text(
                        json.dumps(compute_table4_summary(df_partial), ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                sys.exit(42)

    df_final = pd.read_csv(csv_path, encoding="utf-8-sig")
    summary = compute_table4_summary(df_final)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=WIKIEVAL_TOTAL_SAMPLES)
    args = parser.parse_args()
    res = run_table4(limit=args.limit)
    print("\n=== TABLE 4 SUMMARY ===")
    for m_name, dims in res["methods"].items():
        print(
            f"{m_name:12s} | Faith={dims['faithfulness']['acc_random_tie']:.3f} (half={dims['faithfulness']['acc_half_tie']:.3f}) "
            f"| AR={dims['answer_relevance']['acc_random_tie']:.3f} (half={dims['answer_relevance']['acc_half_tie']:.3f}) "
            f"| CR={dims['context_relevance']['acc_random_tie']:.3f} (half={dims['context_relevance']['acc_half_tie']:.3f})"
        )
