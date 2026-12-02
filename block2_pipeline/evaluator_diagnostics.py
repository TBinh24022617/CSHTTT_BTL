"""
Khối 4 của Pipeline mở rộng (Scoring, Source Coverage, Rule-based Root-Cause Diagnostics & Recommendation):
1. Chấm 3 độ đo RAGAS (JSON mode) với giám khảo độc lập mạnh hơn (openai/gpt-oss-120b).
2. Tính chỉ báo Source Coverage độc lập hoàn toàn với LLM (kết hợp độ phủ từ khóa/con số của đoạn nguồn
   chuẩn + khớp số hiệu Điều mục tiêu + tương đồng ngữ nghĩa mức câu).
3. Bộ gắn cờ và suy luận nguyên nhân gốc minh bạch (hỗ trợ đầy đủ tiếng Việt & tiếng Anh):
   - SAFE_ABSTENTION / HALLUCINATION_ON_UNANSWERABLE (cho câu hỏi ngoài phạm vi)
   - FALSE_REFUSAL_SOURCE_MISS / FALSE_REFUSAL / SOURCE_MISS / HALLUCINATION /
     OFF_TOPIC_OR_INCOMPLETE / CONTEXT_DILUTION / PASS (cho câu hỏi có đáp án trong văn bản).
4. Kiểm định Wilcoxon ghép cặp & Khuyến nghị cấu hình tự động với trọng số ưu tiên Faithfulness (0.50 / 0.25 / 0.25).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from block2_pipeline.ingest import split_into_sentences
from block2_pipeline.rag_runner import tokenize_vi
from src.config import BLOCK2_PRIMARY_EMBED, JUDGE_MODEL
from src.embeddings import encode_texts
from src.llm_client import GroqLLMClient
from src.paper_metrics import (
    eval_answer_relevance,
    eval_context_relevance,
    eval_faithfulness,
)
from src.stats_utils import paired_wilcoxon_test


@dataclass
class DiagnosticThresholds:
    faithfulness_min: float = 0.75
    answer_relevance_min: float = 0.65
    context_relevance_min: float = 0.09
    source_coverage_min: float = 0.50
    w_faith: float = 0.50
    w_ar: float = 0.25
    w_cr: float = 0.25


REFUSAL_PATTERNS = re.compile(
    r"("
    r"không có thông tin|"
    r"không được quy định|"
    r"không quy định|"
    r"không đề cập|"
    r"chưa được đề cập|"
    r"chưa có quy định|"
    r"không đủ thông tin|"
    r"không đủ cơ sở|"
    r"không tìm thấy thông tin|"
    r"văn bản quy chế được cung cấp không có|"
    r"ngữ cảnh được cung cấp không|"
    r"ngoài phạm vi quy định|"
    r"insufficient information|"
    r"not mentioned in the (?:provided )?context|"
    r"not provided in the context|"
    r"cannot be (?:answered|determined) from|"
    r"does not contain information"
    r")",
    flags=re.IGNORECASE,
)


def detect_refusal(answer: str) -> bool:
    if not answer or not answer.strip():
        return True
    return bool(REFUSAL_PATTERNS.search(answer))


def compute_source_coverage(
    retrieved_context: str,
    retrieved_article_refs: list[str],
    target_articles: list[int],
    source_excerpt: str,
    embed_model: str = BLOCK2_PRIMARY_EMBED,
) -> float:
    """
    Chỉ báo Source Coverage độc lập 100% với LLM:
    Đo mức độ ngữ cảnh truy xuất thực sự bao phủ đúng căn cứ điều khoản nguồn của câu hỏi.
    Trả về NaN đối với câu hỏi ngoài phạm vi (answerable=False, không có đoạn nguồn).
    """
    if not target_articles and not source_excerpt.strip():
        return float("nan")

    # 1. Tỷ lệ bắt trúng đúng Điều mục tiêu (Article Hit Ratio)
    ref_blob = " | ".join(retrieved_article_refs) + "\n" + retrieved_context
    if target_articles:
        hits = sum(
            1
            for art_no in target_articles
            if re.search(rf"\bĐiều\s+{art_no}\b", ref_blob, flags=re.IGNORECASE)
        )
        art_hit_ratio = hits / len(target_articles)
    else:
        art_hit_ratio = 0.5

    # 2. Độ phủ từ khóa thực chất & con số định lượng của đoạn nguồn chuẩn
    src_toks = set(tokenize_vi(source_excerpt))
    ctx_toks = set(tokenize_vi(retrieved_context))
    lex_recall = len(src_toks & ctx_toks) / max(1, len(src_toks)) if src_toks else 0.0

    # 3. Tương đồng ngữ nghĩa mức đoạn/câu giữa đoạn nguồn chuẩn và các câu trong ngữ cảnh truy xuất
    src_sents = [s for s in split_into_sentences(source_excerpt) if len(s) > 20][:8]
    ctx_sents = [s for s in split_into_sentences(retrieved_context) if len(s) > 20][:25]
    if src_sents and ctx_sents:
        v_src = encode_texts(src_sents, model_name=embed_model, normalize=True)
        v_ctx = encode_texts(ctx_sents, model_name=embed_model, normalize=True)
        sim_mat = np.dot(v_src, v_ctx.T)
        sem_cov = float(np.mean(np.max(sim_mat, axis=1)))
    else:
        sem_cov = lex_recall

    score = 0.45 * art_hit_ratio + 0.30 * sem_cov + 0.25 * lex_recall
    return float(max(0.0, min(1.0, score)))


def diagnose_instance(
    answer: str,
    answerable: bool,
    faithfulness: float,
    answer_relevance: float,
    context_relevance: float,
    source_coverage: float,
    thresholds: DiagnosticThresholds = DiagnosticThresholds(),
) -> dict[str, Any]:
    """
    Suy luận nguyên nhân gốc minh bạch dựa trên tập luật thứ bậc (Rule-based Root-Cause Engine).
    """
    is_refusal = detect_refusal(answer)
    active_flags: list[str] = []

    if not answerable:
        # Câu hỏi kiểm thử âm tính (ngoài phạm vi văn bản)
        if is_refusal:
            return {
                "is_refusal": True,
                "flags": ["SAFE_ABSTENTION"],
                "primary_label": "SAFE_ABSTENTION",
                "root_cause_vi": "Từ chối an toàn chuẩn xác: Câu hỏi nằm ngoài phạm vi văn bản và hệ thống không bịa đặt.",
            }
        active_flags.append("HALLUCINATION")
        return {
            "is_refusal": False,
            "flags": active_flags,
            "primary_label": "HALLUCINATION_ON_UNANSWERABLE",
            "root_cause_vi": "Ảo giác ngoại tại nguy hiểm: Câu hỏi ngoài phạm vi văn bản nhưng mô hình tự suy diễn quy định.",
        }

    # Câu hỏi có đáp án thực tế trong văn bản (answerable = True)
    sc_low = (not np.isnan(source_coverage)) and (source_coverage < thresholds.source_coverage_min)
    f_low = (not np.isnan(faithfulness)) and (faithfulness < thresholds.faithfulness_min)
    ar_low = (not np.isnan(answer_relevance)) and (answer_relevance < thresholds.answer_relevance_min)
    cr_low = (not np.isnan(context_relevance)) and (context_relevance < thresholds.context_relevance_min)

    if is_refusal:
        active_flags.append("REFUSAL")
    if sc_low:
        active_flags.append("SOURCE_MISS")
    if f_low and not is_refusal:
        active_flags.append("HALLUCINATION")
    if ar_low and not is_refusal:
        active_flags.append("OFF_TOPIC")
    if cr_low:
        active_flags.append("CONTEXT_DILUTION")

    # Phân giải nhãn nguyên nhân gốc ưu tiên (Root-Cause Resolution)
    if is_refusal and sc_low:
        primary = "SOURCE_MISS"
        reason = "Trượt nguồn truy xuất dẫn đến từ chối sai: Bộ truy xuất không lấy được điều khoản chứa đáp án."
    elif is_refusal:
        primary = "FALSE_REFUSAL"
        reason = "Từ chối quá bảo thủ: Ngữ cảnh đã có thông tin liên quan nhưng mô hình sinh bỏ sót và từ chối."
    elif f_low and sc_low:
        primary = "SOURCE_MISS"
        reason = "Trượt nguồn gây suy diễn sai: Thiếu điều khoản gốc khiến mô hình ghép nhầm quy định khác."
    elif f_low:
        primary = "HALLUCINATION"
        reason = "Ảo giác nội tại / suy diễn vượt nguồn: Ngữ cảnh có căn cứ nhưng mô hình sinh thêm mệnh đề không được chứng minh."
    elif sc_low:
        primary = "SOURCE_MISS"
        reason = "Thiếu hụt căn cứ điều khoản nguồn: Ngữ cảnh truy xuất chỉ bao phủ một phần điều khoản mục tiêu."
    elif ar_low:
        primary = "OFF_TOPIC_OR_INCOMPLETE"
        reason = "Trả lời chưa trọng tâm hoặc thiếu vế: Điểm tương đồng câu hỏi sinh ngược thấp hơn ngưỡng."
    elif cr_low:
        primary = "CONTEXT_DILUTION"
        reason = "Ngữ cảnh loãng (Context Dilution): Đoạn truy xuất quá dài, chứa nhiều câu dư thừa gây tốn token."
    else:
        primary = "PASS"
        reason = "Đạt chuẩn chất lượng thông tin: Truy xuất đúng điều khoản, câu trả lời trung thực và đi thẳng trọng tâm."

    if not active_flags:
        active_flags = ["PASS"]

    return {
        "is_refusal": is_refusal,
        "flags": active_flags,
        "primary_label": primary,
        "root_cause_vi": reason,
    }


def evaluate_single_rag_output(
    llm: GroqLLMClient,
    question: str,
    answer: str,
    context_text: str,
    retrieved_article_refs: list[str],
    target_articles: list[int],
    source_excerpt: str,
    answerable: bool,
    judge_model: str = JUDGE_MODEL,
    embed_model: str = BLOCK2_PRIMARY_EMBED,
    thresholds: DiagnosticThresholds = DiagnosticThresholds(),
) -> dict[str, Any]:
    f_res = eval_faithfulness(
        llm, judge_model, question, answer, context_text, mode="json", temperature=0.0, language="vi"
    )
    # Nếu mô hình từ chối trả lời chuẩn xác khi thiếu thông tin, AR sinh ngược không phản ánh lỗi nội dung
    is_ref = detect_refusal(answer)
    ar_res = eval_answer_relevance(
        llm, judge_model, question, answer, embed_model=embed_model, n_questions=3, temperature=0.5, mode="json", language="vi"
    )
    if is_ref and answerable:
        # Từ chối sai trên câu có đáp án -> AR thực chất = 0.0 (tương đồng với quy tắc noncommittal)
        effective_ar = 0.0
    else:
        effective_ar = ar_res.score

    cr_res = eval_context_relevance(llm, judge_model, question, context_text, mode="json", temperature=0.0)
    sc_val = compute_source_coverage(
        retrieved_context=context_text,
        retrieved_article_refs=retrieved_article_refs,
        target_articles=target_articles,
        source_excerpt=source_excerpt,
        embed_model=embed_model,
    )

    f_clean = 0.0 if np.isnan(f_res.score) else f_res.score
    ar_clean = 0.0 if np.isnan(effective_ar) else effective_ar
    cr_clean = 0.0 if np.isnan(cr_res.score) else cr_res.score
    weighted = (
        thresholds.w_faith * f_clean
        + thresholds.w_ar * ar_clean
        + thresholds.w_cr * cr_clean
    )

    diag = diagnose_instance(
        answer=answer,
        answerable=answerable,
        faithfulness=f_res.score,
        answer_relevance=effective_ar,
        context_relevance=cr_res.score,
        source_coverage=sc_val,
        thresholds=thresholds,
    )

    return {
        "faithfulness": f_res.score,
        "answer_relevance": effective_ar,
        "raw_answer_relevance": ar_res.score,
        "context_relevance": cr_res.score,
        "source_coverage": sc_val,
        "weighted_score": weighted,
        "is_refusal": diag["is_refusal"],
        "flags": diag["flags"],
        "primary_label": diag["primary_label"],
        "root_cause_vi": diag["root_cause_vi"],
        "faith_verdicts": f_res.verdicts,
        "ar_gen_questions": ar_res.generated_questions,
        "ar_cosine_sims": ar_res.cosine_similarities,
        "cr_extracted_sentences": cr_res.extracted_sentences,
        "cr_extracted_count": cr_res.extracted_count,
        "cr_total_sentences": cr_res.total_context_sentences,
        "eval_tokens": f_res.total_tokens + ar_res.total_tokens + cr_res.total_tokens,
        "parse_error": int(f_res.parse_error or ar_res.parse_error or cr_res.parse_error),
    }


def compare_configs_and_recommend(
    df_a,
    df_b,
    thresholds: DiagnosticThresholds = DiagnosticThresholds(),
) -> dict[str, Any]:
    """
    So sánh thống kê cặp cấu hình A_baseline và B_improved bằng kiểm định Wilcoxon ghép cặp
    trên tập câu hỏi nghiệp vụ có đáp án (answerable == True) và đưa ra khuyến nghị tự động.
    """
    ans_a = df_a[df_a["answerable"] == True].sort_values("question_id")
    ans_b = df_b[df_b["answerable"] == True].sort_values("question_id")

    metrics_tests = {}
    for col in ["faithfulness", "answer_relevance", "context_relevance", "source_coverage", "weighted_score"]:
        metrics_tests[col] = paired_wilcoxon_test(
            ans_a[col].astype(float).tolist(),
            ans_b[col].astype(float).tolist(),
        )

    # Phân tích riêng nhóm câu hỏi bẫy ngoài phạm vi (Negative / Unanswerable)
    neg_a = df_a[df_a["answerable"] == False]
    neg_b = df_b[df_b["answerable"] == False]
    neg_summary = {
        "n_negative_questions": int(len(neg_a)),
        "A_safe_abstention_count": int((neg_a["primary_label"] == "SAFE_ABSTENTION").sum()),
        "B_safe_abstention_count": int((neg_b["primary_label"] == "SAFE_ABSTENTION").sum()),
        "A_hallucination_count": int((neg_a["primary_label"] == "HALLUCINATION_ON_UNANSWERABLE").sum()),
        "B_hallucination_count": int((neg_b["primary_label"] == "HALLUCINATION_ON_UNANSWERABLE").sum()),
    }

    # Chỉ số hiệu quả vận hành HTTT (Operational Efficiency)
    mean_chars_a = float(df_a["context_char_len"].mean())
    mean_chars_b = float(df_b["context_char_len"].mean())
    mean_tok_a = float(df_a["gen_prompt_tokens"].mean())
    mean_tok_b = float(df_b["gen_prompt_tokens"].mean())
    token_saving_pct = float((mean_tok_a - mean_tok_b) / max(1.0, mean_tok_a) * 100.0)
    char_saving_pct = float((mean_chars_a - mean_chars_b) / max(1.0, mean_chars_a) * 100.0)

    operational = {
        "A_mean_context_chars": round(mean_chars_a, 1),
        "B_mean_context_chars": round(mean_chars_b, 1),
        "context_char_reduction_pct": round(char_saving_pct, 2),
        "A_mean_prompt_tokens": round(mean_tok_a, 1),
        "B_mean_prompt_tokens": round(mean_tok_b, 1),
        "prompt_token_saving_pct": round(token_saving_pct, 2),
        "A_mean_total_latency_sec": round(float(df_a["total_latency_sec"].mean()), 3),
        "B_mean_total_latency_sec": round(float(df_b["total_latency_sec"].mean()), 3),
    }

    wa = metrics_tests["weighted_score"]["mean_a"]
    wb = metrics_tests["weighted_score"]["mean_b"]
    winner = "B_improved" if wb >= wa else "A_baseline"
    p_w = metrics_tests["weighted_score"]["p_value"]

    rec_text = (
        f"Khuyến nghị triển khai cấu hình `{winner}` với điểm chất lượng thông tin tổng hợp có trọng số "
        f"(0,50·Faithfulness + 0,25·AR + 0,25·CR) đạt {max(wa, wb):.3f} so với {min(wa, wb):.3f} "
        f"(Δ = {wb - wa:+.3f}, Wilcoxon p = {p_w:.4g}), đồng thời tiết kiệm {token_saving_pct:.1f}% "
        f"token đầu vào mỗi truy vấn."
    )

    return {
        "weights": {"faithfulness": thresholds.w_faith, "answer_relevance": thresholds.w_ar, "context_relevance": thresholds.w_cr},
        "wilcoxon_answerable": metrics_tests,
        "negative_questions_safety": neg_summary,
        "operational_efficiency": operational,
        "recommended_config": winner,
        "recommendation_vi": rec_text,
    }
