"""
Trình điều phối toàn trình Khối 2 (End-to-End Enterprise RAG Quality Evaluation & Optimization):
- Nạp tài liệu nghiệp vụ Quy-che-DTDH-3626.pdf (53 trang, 51 Điều).
- Sinh / nạp bộ 25 câu hỏi kiểm thử chuẩn hóa (17 câu tự sinh trải đều từ Điều 1..51 +
  5 câu thực tế tổng hợp đa điều khoản + 3 câu bẫy âm tính ngoài phạm vi văn bản).
- Chạy song song 2 cấu hình RAG đối lập (`A_baseline` vs. `B_improved`) với mô hình sinh `qwen/qwen3.8-27b`
  và giám khảo độc lập `openai/gpt-oss-120b`.
- Ghi checkpoint từng dòng vào `results/block2/pipeline_results.csv` & `pipeline_traces.jsonl`.
- Xuất `results/human_audit.csv` (utf-8-sig) phục vụ kiểm định thủ công (Mục 4.5) và tính Precision/Recall.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from block2_pipeline.evaluator_diagnostics import (
    DiagnosticThresholds,
    compare_configs_and_recommend,
    evaluate_single_rag_output,
)
from block2_pipeline.ingest import load_document_pages
from block2_pipeline.question_gen import build_question_suite
from block2_pipeline.rag_runner import (
    CONFIG_A_BASELINE,
    CONFIG_B_IMPROVED,
    RAGIndex,
    generate_rag_answer,
)
from src.config import (
    BLOCK2_DIR,
    BLOCK2_PRIMARY_EMBED,
    GENERATOR_MODEL,
    HUMAN_AUDIT_CSV,
    JUDGE_MODEL,
    QUESTIONS_JSON,
    QUY_CHE_OCR_CACHE,
    QUY_CHE_PDF,
)
from src.llm_client import DailyQuotaExhaustedError, GroqLLMClient


RESULT_COLS = [
    "question_id",
    "config",
    "question_type",
    "answerable",
    "chapter",
    "target_articles",
    "question",
    "answer",
    "retrieved_article_refs",
    "retrieved_pages",
    "context_char_len",
    "est_context_tokens",
    "gen_prompt_tokens",
    "gen_completion_tokens",
    "gen_total_tokens",
    "retrieval_latency_sec",
    "generation_latency_sec",
    "total_latency_sec",
    "faithfulness",
    "answer_relevance",
    "raw_answer_relevance",
    "context_relevance",
    "source_coverage",
    "weighted_score",
    "is_refusal",
    "flags",
    "primary_label",
    "root_cause_vi",
    "eval_tokens",
    "parse_error",
]


def export_human_audit_csv(df: pd.DataFrame, questions_map: dict[str, dict], out_csv: Path = HUMAN_AUDIT_CSV) -> Path:
    """
    Xuất bảng kiểm định thủ công (Mục 4.5) ra CSV utf-8-sig mở trực tiếp trên Excel không lỗi font.
    Nếu tệp đã có cột `final_human_label` đã chốt thì bảo toàn nhãn đó khi cập nhật.
    """
    existing_final: dict[tuple[str, str], tuple[str, str]] = {}
    if out_csv.exists():
        old_df = pd.read_csv(out_csv, encoding="utf-8-sig")
        if "final_human_label" in old_df.columns:
            for _, r in old_df.iterrows():
                fl = str(r.get("final_human_label", "")).strip()
                nt = str(r.get("auditor_notes", "")).strip()
                if fl and fl.lower() != "nan":
                    existing_final[(str(r["question_id"]), str(r["config"]))] = (
                        fl,
                        "" if nt.lower() == "nan" else nt,
                    )

    trace_map: dict[tuple[str, str], str] = {}
    trace_path = BLOCK2_DIR / "pipeline_traces.jsonl"
    if trace_path.exists():
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                trace_map[(obj["question_id"], obj["config"])] = obj.get("context_text", "")

    audit_rows = []
    df_sorted = df.sort_values(["question_id", "config"])
    for idx, r in enumerate(df_sorted.to_dict("records"), start=1):
        qid = str(r["question_id"])
        cfg = str(r["config"])
        q_meta = questions_map.get(qid, {})
        ctx_full = trace_map.get((qid, cfg), "")
        saved_lbl, saved_note = existing_final.get((qid, cfg), ("", ""))

        # Nhãn lỗi nhị phân gợi ý sơ bộ (ISSUE vs PASS/SAFE_ABSTENTION) & nhãn chi tiết
        auto_lbl = str(r["primary_label"])
        audit_rows.append(
            {
                "audit_id": f"AUD_{idx:02d}",
                "question_id": qid,
                "config": cfg,
                "question_type": r["question_type"],
                "answerable": r["answerable"],
                "target_articles": r["target_articles"],
                "question": r["question"],
                "source_excerpt": q_meta.get("source_excerpt", "")[:900],
                "retrieved_article_refs": r["retrieved_article_refs"],
                "retrieved_context": ctx_full[:1200],
                "generated_answer": r["answer"],
                "faithfulness": r["faithfulness"],
                "answer_relevance": r["answer_relevance"],
                "context_relevance": r["context_relevance"],
                "source_coverage": r["source_coverage"],
                "weighted_score": r["weighted_score"],
                "auto_flags": r["flags"],
                "auto_primary_label": auto_lbl,
                "auto_root_cause_vi": r["root_cause_vi"],
                "proposed_human_label": auto_lbl,
                "final_human_label": saved_lbl,
                "auditor_notes": saved_note,
            }
        )

    pd.DataFrame(audit_rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    return out_csv


def compute_diagnostic_audit_metrics(audit_csv: Path = HUMAN_AUDIT_CSV) -> dict[str, Any]:
    """
    Tính độ chính xác chẩn đoán (Precision, Recall, F1, Exact Label Agreement)
    giữa Bộ chẩn đoán tự động (`auto_primary_label`) và Nhãn kiểm định thủ công (`final_human_label`).
    """
    if not audit_csv.exists():
        return {"audited": False}
    df = pd.read_csv(audit_csv, encoding="utf-8-sig")
    if "final_human_label" not in df.columns:
        return {"audited": False}
    valid = df[df["final_human_label"].notna() & (df["final_human_label"].astype(str).str.strip() != "")]
    if len(valid) == 0:
        return {"audited": False, "n_total": len(df), "n_audited": 0}

    ok_labels = {"PASS", "SAFE_ABSTENTION"}
    y_pred_issue = [lbl not in ok_labels for lbl in valid["auto_primary_label"].astype(str)]
    y_true_issue = [lbl not in ok_labels for lbl in valid["final_human_label"].astype(str)]

    tp = sum(1 for p, t in zip(y_pred_issue, y_true_issue) if p and t)
    fp = sum(1 for p, t in zip(y_pred_issue, y_true_issue) if p and not t)
    fn = sum(1 for p, t in zip(y_pred_issue, y_true_issue) if (not p) and t)
    tn = sum(1 for p, t in zip(y_pred_issue, y_true_issue) if (not p) and (not t))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    exact_label_acc = float(
        (valid["auto_primary_label"].astype(str) == valid["final_human_label"].astype(str)).mean()
    )

    # Phân rã theo từng nhãn lỗi cụ thể
    per_label: dict[str, dict[str, Any]] = {}
    all_labels = sorted(set(valid["auto_primary_label"].astype(str)) | set(valid["final_human_label"].astype(str)))
    for lbl in all_labels:
        p_l = valid["auto_primary_label"].astype(str) == lbl
        t_l = valid["final_human_label"].astype(str) == lbl
        tp_l = int((p_l & t_l).sum())
        fp_l = int((p_l & (~t_l)).sum())
        fn_l = int(((~p_l) & t_l).sum())
        pr_l = tp_l / (tp_l + fp_l) if (tp_l + fp_l) > 0 else (1.0 if fn_l == 0 else 0.0)
        rc_l = tp_l / (tp_l + fn_l) if (tp_l + fn_l) > 0 else (1.0 if fp_l == 0 else 0.0)
        per_label[lbl] = {
            "support_human": int(t_l.sum()),
            "predicted_auto": int(p_l.sum()),
            "tp": tp_l,
            "fp": fp_l,
            "fn": fn_l,
            "precision": round(pr_l, 4),
            "recall": round(rc_l, 4),
        }

    return {
        "audited": True,
        "n_audited": int(len(valid)),
        "issue_detection_binary": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "overall_accuracy": round((tp + tn) / len(valid), 4),
        },
        "exact_multiclass_agreement": round(exact_label_acc, 4),
        "per_label_breakdown": per_label,
    }


def run_block2_pipeline(limit: int | None = None) -> dict[str, Any]:
    doc_data = load_document_pages(QUY_CHE_PDF, ocr_cache_path=QUY_CHE_OCR_CACHE)
    questions = build_question_suite(QUY_CHE_PDF, QUESTIONS_JSON, n_auto=17, force_regen=False)

    if limit is not None and limit < len(questions):
        # Khi chạy Smoke Test (--limit 4), lấy đủ cả 3 loại câu hỏi để kiểm tra trọn vẹn logic!
        singles = [q for q in questions if q["question_type"] == "auto_single_clause"][: max(1, limit - 2)]
        multis = [q for q in questions if q["question_type"] == "realistic_multi_clause"][:1]
        negs = [q for q in questions if q["question_type"] == "negative_unanswerable"][:1]
        selected_qs = (singles + multis + negs)[:limit]
    else:
        selected_qs = questions

    q_map = {q["id"]: q for q in questions}

    print(f"Building CPU indices for {CONFIG_A_BASELINE.name} and {CONFIG_B_IMPROVED.name}...")
    idx_a = RAGIndex(doc_data, CONFIG_A_BASELINE, embed_model=BLOCK2_PRIMARY_EMBED)
    idx_b = RAGIndex(doc_data, CONFIG_B_IMPROVED, embed_model=BLOCK2_PRIMARY_EMBED)
    configs = [(CONFIG_A_BASELINE, idx_a), (CONFIG_B_IMPROVED, idx_b)]

    csv_path = BLOCK2_DIR / "pipeline_results.csv"
    trace_path = BLOCK2_DIR / "pipeline_traces.jsonl"
    summary_path = BLOCK2_DIR / "block2_summary.json"

    done_pairs: set[tuple[str, str]] = set()
    if csv_path.exists():
        df_ex = pd.read_csv(csv_path, encoding="utf-8-sig")
        done_pairs = set(zip(df_ex["question_id"].astype(str), df_ex["config"].astype(str)))
        print(f"[Checkpoint] Found {len(done_pairs)} completed (question, config) pairs in {csv_path.name}")

    llm = GroqLLMClient()
    thresholds = DiagnosticThresholds()
    write_header = not csv_path.exists() or len(done_pairs) == 0

    with (
        csv_path.open("a" if not write_header else "w", encoding="utf-8-sig", newline="") as f_csv,
        trace_path.open("a" if not write_header else "w", encoding="utf-8") as f_trace,
    ):
        writer = csv.DictWriter(f_csv, fieldnames=RESULT_COLS)
        if write_header:
            writer.writeheader()
            f_csv.flush()

        total_pairs = len(selected_qs) * len(configs)
        for q_obj in selected_qs:
            qid = q_obj["id"]
            for cfg, rag_idx in configs:
                if (qid, cfg.name) in done_pairs:
                    continue

                try:
                    chunks, ret_scores, ret_lat = rag_idx.retrieve(q_obj["question"])
                    gen_out = generate_rag_answer(
                        llm, q_obj["question"], chunks, generator_model=GENERATOR_MODEL
                    )
                    eval_out = evaluate_single_rag_output(
                        llm=llm,
                        question=q_obj["question"],
                        answer=gen_out["answer"],
                        context_text=gen_out["context_text"],
                        retrieved_article_refs=gen_out["retrieved_article_refs"],
                        target_articles=q_obj.get("target_articles", []),
                        source_excerpt=q_obj.get("source_excerpt", ""),
                        answerable=bool(q_obj.get("answerable", True)),
                        judge_model=JUDGE_MODEL,
                        embed_model=BLOCK2_PRIMARY_EMBED,
                        thresholds=thresholds,
                    )

                    tot_lat = ret_lat + gen_out["generation_latency_sec"]
                    sc_val = eval_out["source_coverage"]
                    row = {
                        "question_id": qid,
                        "config": cfg.name,
                        "question_type": q_obj["question_type"],
                        "answerable": bool(q_obj.get("answerable", True)),
                        "chapter": q_obj.get("chapter", ""),
                        "target_articles": json.dumps(q_obj.get("target_articles", []), ensure_ascii=False),
                        "question": q_obj["question"],
                        "answer": gen_out["answer"],
                        "retrieved_article_refs": "; ".join(gen_out["retrieved_article_refs"]),
                        "retrieved_pages": json.dumps(gen_out["retrieved_pages"]),
                        "context_char_len": gen_out["context_char_len"],
                        "est_context_tokens": gen_out["est_context_tokens"],
                        "gen_prompt_tokens": gen_out["prompt_tokens"],
                        "gen_completion_tokens": gen_out["completion_tokens"],
                        "gen_total_tokens": gen_out["total_tokens"],
                        "retrieval_latency_sec": round(ret_lat, 4),
                        "generation_latency_sec": round(gen_out["generation_latency_sec"], 4),
                        "total_latency_sec": round(tot_lat, 4),
                        "faithfulness": "" if math.isnan(eval_out["faithfulness"]) else round(eval_out["faithfulness"], 6),
                        "answer_relevance": "" if math.isnan(eval_out["answer_relevance"]) else round(eval_out["answer_relevance"], 6),
                        "raw_answer_relevance": "" if math.isnan(eval_out["raw_answer_relevance"]) else round(eval_out["raw_answer_relevance"], 6),
                        "context_relevance": "" if math.isnan(eval_out["context_relevance"]) else round(eval_out["context_relevance"], 6),
                        "source_coverage": "" if math.isnan(sc_val) else round(sc_val, 6),
                        "weighted_score": round(eval_out["weighted_score"], 6),
                        "is_refusal": eval_out["is_refusal"],
                        "flags": "; ".join(eval_out["flags"]),
                        "primary_label": eval_out["primary_label"],
                        "root_cause_vi": eval_out["root_cause_vi"],
                        "eval_tokens": eval_out["eval_tokens"],
                        "parse_error": eval_out["parse_error"],
                    }
                    writer.writerow(row)
                    f_csv.flush()

                    trace_record = {
                        "question_id": qid,
                        "config": cfg.name,
                        "question": q_obj["question"],
                        "answer": gen_out["answer"],
                        "context_text": gen_out["context_text"],
                        "retrieved_chunks": [
                            {
                                "chunk_id": c.chunk_id,
                                "article_ref": c.article_ref,
                                "page_num": c.page_num,
                                "char_len": c.char_len,
                                "score": round(sc, 4),
                                "text": c.text,
                            }
                            for c, sc in zip(chunks, ret_scores)
                        ],
                        "faith_verdicts": eval_out["faith_verdicts"],
                        "ar_gen_questions": eval_out["ar_gen_questions"],
                        "ar_cosine_sims": eval_out["ar_cosine_sims"],
                        "cr_extracted_sentences": eval_out["cr_extracted_sentences"],
                        "cr_extracted_count": eval_out["cr_extracted_count"],
                        "cr_total_sentences": eval_out["cr_total_sentences"],
                        "primary_label": eval_out["primary_label"],
                        "root_cause_vi": eval_out["root_cause_vi"],
                    }
                    f_trace.write(json.dumps(trace_record, ensure_ascii=False) + "\n")
                    f_trace.flush()

                    done_pairs.add((qid, cfg.name))
                    sc_disp = f"{sc_val:.2f}" if not math.isnan(sc_val) else "N/A"
                    print(
                        f"[Block2 {len(done_pairs):02d}/{total_pairs:02d}] {qid} ({cfg.name:10s}) | "
                        f"F={eval_out['faithfulness']:.2f} AR={eval_out['answer_relevance']:.2f} "
                        f"CR={eval_out['context_relevance']:.2f} SC={sc_disp} -> {eval_out['primary_label']}"
                    )

                except DailyQuotaExhaustedError as q_err:
                    print(f"\n[STOP - DAILY QUOTA] Block 2 saved at {len(done_pairs)}/{total_pairs} pairs: {q_err}")
                    sys.exit(42)

    df_all = pd.read_csv(csv_path, encoding="utf-8-sig")
    export_human_audit_csv(df_all, q_map, HUMAN_AUDIT_CSV)

    df_a = df_all[df_all["config"] == CONFIG_A_BASELINE.name]
    df_b = df_all[df_all["config"] == CONFIG_B_IMPROVED.name]
    comp = compare_configs_and_recommend(df_a, df_b, thresholds=thresholds)
    audit_metrics = compute_diagnostic_audit_metrics(HUMAN_AUDIT_CSV)

    summary = {
        "document": {
            "file_name": doc_data["source_file"],
            "num_pages": doc_data["num_pages"],
            "extraction_method": doc_data["extraction_method"],
            "total_ocr_chars": sum(p["char_len"] for p in doc_data["pages"]),
            "chunks_A_baseline": len(idx_a.chunks),
            "chunks_B_improved": len(idx_b.chunks),
        },
        "models": {
            "generator_model": GENERATOR_MODEL,
            "judge_model": JUDGE_MODEL,
            "embedding_model": BLOCK2_PRIMARY_EMBED,
        },
        "configs": {
            "A_baseline": vars(CONFIG_A_BASELINE),
            "B_improved": vars(CONFIG_B_IMPROVED),
        },
        "n_questions_evaluated": int(df_all["question_id"].nunique()),
        "n_answerable_evaluated": int(df_a[df_a["answerable"] == True]["question_id"].nunique()),
        "n_negative_evaluated": int(df_a[df_a["answerable"] == False]["question_id"].nunique()),
        "label_distribution": {
            "A_baseline": df_a["primary_label"].value_counts().to_dict(),
            "B_improved": df_b["primary_label"].value_counts().to_dict(),
        },
        **comp,
        "human_audit_validation": audit_metrics,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    res = run_block2_pipeline(limit=args.limit)
    print("\n=== BLOCK 2 SUMMARY ===")
    print(res["recommendation_vi"])
