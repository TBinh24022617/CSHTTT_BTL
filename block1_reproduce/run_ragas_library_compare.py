"""
Đối chiếu trực tiếp giữa cài đặt trung thực theo bài báo EACL 2024 (src/paper_metrics.py)
và thư viện chính chủ `ragas` hiện hành cài trên máy (`ragas==0.4.4`) trên CÙNG 50 mẫu WikiEval,
CÙNG giám khảo (openai/gpt-oss-120b) và CÙNG embedding cục bộ (all-MiniLM-L6-v2).

Lưu ý kỹ thuật Groq (Mục 5.5):
- Đặt `strictness=1` cho `ResponseRelevancy` để tránh lỗi Groq API `400 'n' : number must be at most 1`.
- Ghi nhận đầy đủ lỗi Pydantic/NaN và tác động của cờ phạt né tránh `noncommittal` trong ragas 0.4.4.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import sys
import time
import warnings

import pandas as pd
import ragas
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from ragas.dataset_schema import SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms.base import LangchainLLMWrapper
from ragas.metrics._answer_relevance import ResponseRelevancy
from ragas.metrics._faithfulness import Faithfulness

from block1_reproduce.preprocess_wikieval import load_cleaned_wikieval
from src.config import (
    BLOCK1_DIR,
    BLOCK1_PRIMARY_EMBED,
    JUDGE_MODEL,
    RANDOM_SEED,
    ROOT_DIR,
    WIKIEVAL_TOTAL_SAMPLES,
)
from src.llm_client import load_groq_key_pool
from src.stats_utils import compute_pairwise_outcomes, consistency_metrics

warnings.filterwarnings("ignore", category=DeprecationWarning)

COLS = [
    "sample_id",
    "source",
    "ragas_pkg_version",
    "lib_faith_high",
    "lib_faith_low",
    "lib_faith_nan_err",
    "lib_ar_high",
    "lib_ar_low",
    "lib_ar_nan_err",
    "latency_sec",
]


def _is_daily_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "tokens per day" in msg
        or "(tpd)" in msg
        or "requests per day" in msg
        or "(rpd)" in msg
    )


async def _score_with_retry(metric, sample: SingleTurnSample, max_retries: int = 5) -> tuple[float, bool]:
    for attempt in range(1, max_retries + 1):
        try:
            val = await metric.single_turn_ascore(sample)
            fval = float(val)
            if math.isnan(fval):
                return float("nan"), True
            return fval, False
        except Exception as exc:
            if _is_daily_quota_error(exc):
                raise
            msg = str(exc).lower()
            if "429" in msg or "rate_limit" in msg or "rate limit" in msg:
                wait_s = min(45.0, 6.0 * attempt)
                print(f"  [ragas-lib TPM 429] sleeping {wait_s:.1f}s (attempt {attempt}/{max_retries})...")
                await asyncio.sleep(wait_s)
                continue
            # Lỗi PydanticOutputParserException / OutputParserException của ragas
            return float("nan"), True
    return float("nan"), True


def run_ragas_lib_compare(limit: int = WIKIEVAL_TOTAL_SAMPLES) -> dict:
    key_pool = load_groq_key_pool(ROOT_DIR)
    cur_key_idx = 0

    records = load_cleaned_wikieval(BLOCK1_DIR)[:limit]
    csv_path = BLOCK1_DIR / "ragas_library_compare.csv"
    summary_path = BLOCK1_DIR / "ragas_library_compare_summary.json"

    done_ids: set[int] = set()
    if csv_path.exists():
        df_ex = pd.read_csv(csv_path, encoding="utf-8-sig")
        done_ids = set(df_ex["sample_id"].astype(int).tolist())
        print(f"[Checkpoint] Found {len(done_ids)} completed samples in {csv_path.name}")

    lc_emb = HuggingFaceEmbeddings(
        model_name=BLOCK1_PRIMARY_EMBED,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    ragas_emb = LangchainEmbeddingsWrapper(lc_emb)

    def _build_metrics(api_key_str: str):
        extra_kw = {"reasoning_effort": "low"} if "gpt-oss" in JUDGE_MODEL else {}
        lc_llm_local = ChatGroq(
            model=JUDGE_MODEL,
            api_key=api_key_str,
            temperature=0.0,
            max_tokens=900,
            timeout=45.0,
            max_retries=1,
            **extra_kw,
        )
        r_llm = LangchainLLMWrapper(lc_llm_local)
        return Faithfulness(llm=r_llm), ResponseRelevancy(llm=r_llm, embeddings=ragas_emb, strictness=1)

    faith_metrics = []
    ar_metrics = []
    for k_str in key_pool:
        fm, am = _build_metrics(k_str)
        faith_metrics.append(fm)
        ar_metrics.append(am)
    exhausted_keys: set[int] = set()
    rr_idx = 0

    pkg_ver = getattr(ragas, "__version__", "unknown")
    has_context_relevancy = hasattr(ragas.metrics, "context_relevancy")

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
            ans_ung = rec["ungrounded_answer"]
            ans_poor = rec["poor_answer"]
            ctx_list = [rec["context_v1"]]

            s_fh = SingleTurnSample(user_input=q, response=ans_std, retrieved_contexts=ctx_list)
            s_fl = SingleTurnSample(user_input=q, response=ans_ung, retrieved_contexts=ctx_list)
            s_ah = SingleTurnSample(user_input=q, response=ans_std, retrieved_contexts=ctx_list)
            s_al = SingleTurnSample(user_input=q, response=ans_poor, retrieved_contexts=ctx_list)

            while True:
                active_indices = [i for i in range(len(key_pool)) if i not in exhausted_keys]
                if not active_indices:
                    print(f"\n[STOP - DAILY QUOTA] All {len(key_pool)} keys exhausted at {len(done_ids)}/{limit}.")
                    sys.exit(42)
                use_k = active_indices[rr_idx % len(active_indices)]
                rr_idx += 1
                faith_metric = faith_metrics[use_k]
                ar_metric = ar_metrics[use_k]

                t0 = time.perf_counter()
                try:
                    async def _eval_four():
                        fh, ef1 = await _score_with_retry(faith_metric, s_fh)
                        await asyncio.sleep(0.3)
                        fl, ef2 = await _score_with_retry(faith_metric, s_fl)
                        await asyncio.sleep(0.3)
                        ah, ea1 = await _score_with_retry(ar_metric, s_ah)
                        await asyncio.sleep(0.3)
                        al, ea2 = await _score_with_retry(ar_metric, s_al)
                        return fh, fl, (ef1 or ea1 and ef2), ah, al, (ea1 or ea2)

                    fh, fl, _, ah, al, _ = asyncio.run(_eval_four())
                    f_err = math.isnan(fh) or math.isnan(fl)
                    a_err = math.isnan(ah) or math.isnan(al)
                    dt = time.perf_counter() - t0
                    break
                except Exception as exc:
                    if _is_daily_quota_error(exc):
                        exhausted_keys.add(use_k)
                        rem_cnt = len(key_pool) - len(exhausted_keys)
                        print(f"  [RagasLib Key Failover] Key #{use_k + 1} hit TPD -> {rem_cnt}/{len(key_pool)} keys remaining...")
                        if rem_cnt == 0:
                            print(f"\n[STOP - DAILY QUOTA] All {len(key_pool)} keys exhausted at {len(done_ids)}/{limit}: {exc}")
                            sys.exit(42)
                        continue
                    raise

            if True:
                writer.writerow(
                    {
                        "sample_id": sid,
                        "source": rec["source"],
                        "ragas_pkg_version": pkg_ver,
                        "lib_faith_high": "" if math.isnan(fh) else round(fh, 6),
                        "lib_faith_low": "" if math.isnan(fl) else round(fl, 6),
                        "lib_faith_nan_err": int(f_err),
                        "lib_ar_high": "" if math.isnan(ah) else round(ah, 6),
                        "lib_ar_low": "" if math.isnan(al) else round(al, 6),
                        "lib_ar_nan_err": int(a_err),
                        "latency_sec": round(dt, 3),
                    }
                )
                f.flush()
                done_ids.add(sid)
                print(
                    f"[RagasLib {len(done_ids):02d}/{limit:02d}] id={sid:02d} | "
                    f"LibF={fh:.2f}/{fl:.2f} (err={int(f_err)}) | "
                    f"LibAR={ah:.2f}/{al:.2f} (err={int(a_err)}) | {dt:.1f}s"
                )

    df_lib = pd.read_csv(csv_path, encoding="utf-8-sig")
    f_out = compute_pairwise_outcomes(
        df_lib["lib_faith_high"].astype(float).tolist(),
        df_lib["lib_faith_low"].astype(float).tolist(),
        seed=RANDOM_SEED,
    )
    ar_out = compute_pairwise_outcomes(
        df_lib["lib_ar_high"].astype(float).tolist(),
        df_lib["lib_ar_low"].astype(float).tolist(),
        seed=RANDOM_SEED,
    )

    # Đối chiếu tương quan với cài đặt bài báo gốc nếu đã có table4_per_sample.csv
    corr_with_paper_impl = {}
    t4_csv = BLOCK1_DIR / "table4_per_sample.csv"
    if t4_csv.exists():
        df_t4 = pd.read_csv(t4_csv, encoding="utf-8-sig")
        merged = pd.merge(df_t4, df_lib, on="sample_id", how="inner")
        if len(merged) >= 2:
            corr_with_paper_impl = {
                "faith_high": consistency_metrics(merged["ragas_faith_high"], merged["lib_faith_high"]),
                "faith_low": consistency_metrics(merged["ragas_faith_low"], merged["lib_faith_low"]),
                "ar_high": consistency_metrics(merged["ragas_ar_high"], merged["lib_ar_high"]),
                "ar_low": consistency_metrics(merged["ragas_ar_low"], merged["lib_ar_low"]),
                "lib_ar_low_zero_count_noncommittal": int((merged["lib_ar_low"].fillna(-1) == 0.0).sum()),
                "paper_ar_low_zero_count": int((merged["ragas_ar_low"].fillna(-1) == 0.0).sum()),
            }

    summary = {
        "n_samples": int(len(df_lib)),
        "ragas_version": pkg_ver,
        "judge_model": JUDGE_MODEL,
        "embed_model": BLOCK1_PRIMARY_EMBED,
        "strictness": 1,
        "has_legacy_context_relevancy_attr": has_context_relevancy,
        "faithfulness": {
            **f_out,
            "mean_high": float(df_lib["lib_faith_high"].astype(float).mean()),
            "mean_low": float(df_lib["lib_faith_low"].astype(float).mean()),
            "nan_or_pydantic_errors": int(df_lib["lib_faith_nan_err"].sum()),
        },
        "answer_relevancy": {
            **ar_out,
            "mean_high": float(df_lib["lib_ar_high"].astype(float).mean()),
            "mean_low": float(df_lib["lib_ar_low"].astype(float).mean()),
            "nan_or_pydantic_errors": int(df_lib["lib_ar_nan_err"].sum()),
        },
        "comparison_vs_paper_impl": corr_with_paper_impl,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=WIKIEVAL_TOTAL_SAMPLES)
    args = parser.parse_args()
    res = run_ragas_lib_compare(limit=args.limit)
    print(json.dumps(res, ensure_ascii=False, indent=2))
