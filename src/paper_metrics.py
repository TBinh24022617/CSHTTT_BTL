"""
Cài đặt trung thực 100% các độ đo bài báo gốc EACL 2024:
Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2024).
RAGAS: Automated Evaluation of Retrieval Augmented Generation (pp. 150-158).

Hỗ trợ đầy đủ:
- 3 độ đo RAGAS: Faithfulness, Answer Relevance (n=3 lời gọi độc lập), Context Relevance
- 2 chế độ đầu ra: mode="json" (có cấu trúc) và mode="native" (văn bản tự do)
- 2 phương pháp đối chứng (Baselines Bảng 4): GPT Score (thang 0-10) và GPT Ranking (tráo vị trí ngẫu nhiên có seed)
- Hàm đối chứng Ablation thiết kế prompt AR: gọi độc lập n=3 lần vs gộp 1 lần có từ "different".
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.embeddings import mean_question_similarity
from src.llm_client import GroqLLMClient, extract_json_payload


@dataclass
class FaithfulnessResult:
    score: float
    statements: list[str] = field(default_factory=list)
    verdicts: list[dict[str, Any]] = field(default_factory=list)
    supported_count: int = 0
    total_statements: int = 0
    parse_error: bool = False
    error_detail: str = ""
    total_tokens: int = 0
    latency_sec: float = 0.0


@dataclass
class AnswerRelevanceResult:
    score: float
    generated_questions: list[str] = field(default_factory=list)
    cosine_similarities: list[float] = field(default_factory=list)
    parse_error: bool = False
    error_detail: str = ""
    total_tokens: int = 0
    latency_sec: float = 0.0


@dataclass
class ContextRelevanceResult:
    score: float
    extracted_sentences: list[str] = field(default_factory=list)
    extracted_count: int = 0
    total_context_sentences: int = 0
    insufficient_info: bool = False
    parse_error: bool = False
    error_detail: str = ""
    total_tokens: int = 0
    latency_sec: float = 0.0


def count_sentences_en_vi(text: str) -> list[str]:
    """Tách câu nhất quán cho tính mẫu số |c(q)| của Context Relevance."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []
    # Tách theo dấu kết câu (. ! ? ;) khi theo sau bởi khoảng trắng và chữ hoa / số
    parts = re.split(
        r"(?<=[.!?])\s+(?=[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ0-9\"'\(\[])",
        cleaned,
    )
    sents = [p.strip() for p in parts if len(p.strip()) > 3]
    return sents if sents else [cleaned]


# ============================================================================
# 1. FAITHFULNESS: F = |V| / |S|
# ============================================================================
def eval_faithfulness(
    llm: GroqLLMClient,
    model: str,
    question: str,
    answer: str,
    context: str,
    mode: str = "json",
    temperature: float = 0.0,
    language: str = "en",
) -> FaithfulnessResult:
    if not answer or not answer.strip():
        return FaithfulnessResult(score=0.0, parse_error=False)

    lang_note = (
        " Write statements in Vietnamese preserving exact facts."
        if language == "vi"
        else ""
    )
    total_tok = 0
    total_lat = 0.0
    parse_error = False
    err_msgs: list[str] = []

    # --- Bước 1: Tách mệnh đề S(a_s(q)) ---
    if mode == "json":
        p_extract = (
            "Given a question and answer, create one or more statements from each sentence "
            "in the given answer. Each statement must be self-contained without pronouns "
            f"requiring external resolution.{lang_note}\n"
            'Return ONLY a valid JSON object with key "statements" containing a list of strings.\n\n'
            f"question: {question}\n"
            f"answer: {answer}"
        )
        r1 = llm.generate(
            model=model,
            prompt=p_extract,
            temperature=temperature,
            max_tokens=750,
            json_mode=True,
        )
        total_tok += r1.total_tokens
        total_lat += r1.latency_sec
        try:
            obj1 = extract_json_payload(r1.text)
            raw_stmts = obj1.get("statements", []) if isinstance(obj1, dict) else obj1
            if not isinstance(raw_stmts, list):
                raise ValueError("statements is not a list")
            statements = [str(s).strip() for s in raw_stmts if str(s).strip()]
        except Exception as e:
            parse_error = True
            err_msgs.append(f"extract_json_err: {e}")
            statements = []
    else:
        p_extract = (
            "Given a question and answer, create one or more statements from each sentence "
            f"in the given answer.{lang_note}\n"
            "Format your output strictly as a numbered list (1. ..., 2. ...), one statement per line, "
            "with no introductory or concluding text.\n\n"
            f"question: {question}\n"
            f"answer: {answer}"
        )
        r1 = llm.generate(
            model=model,
            prompt=p_extract,
            temperature=temperature,
            max_tokens=750,
            json_mode=False,
        )
        total_tok += r1.total_tokens
        total_lat += r1.latency_sec
        statements = []
        for line in r1.text.splitlines():
            m = re.match(r"^\s*(?:\d+[\.\):]|[-*•])\s+(.+)$", line.strip())
            if m:
                stmt = m.group(1).strip()
                if stmt:
                    statements.append(stmt)
        if not statements:
            parse_error = True
            err_msgs.append("extract_native_no_numbered_statements")
            # Fallback sang tách câu nếu LLM không đánh số
            statements = count_sentences_en_vi(r1.text if r1.text else answer)

    if not statements:
        return FaithfulnessResult(
            score=float("nan") if parse_error else 0.0,
            statements=[],
            verdicts=[],
            supported_count=0,
            total_statements=0,
            parse_error=parse_error,
            error_detail="; ".join(err_msgs),
            total_tokens=total_tok,
            latency_sec=total_lat,
        )

    stmt_block = "\n".join(f"statement {i+1}: {s}" for i, s in enumerate(statements))

    # --- Bước 2: Thẩm định từng mệnh đề v(s_i, c(q)) ---
    if mode == "json":
        p_verify = (
            "Consider the given context and following statements, then determine whether they "
            "are supported by the information present in the context. Provide a brief 1-sentence explanation "
            "(at most 20 words) for each statement before arriving at the verdict (Yes/No).\n"
            'Return ONLY a valid JSON object with key "verdicts", which is a list of objects '
            'in exact order 1..n, each having keys: "id" (int 1..n), '
            '"explanation" (concise string), and "verdict" ("Yes" or "No").\n\n'
            f"context: {context}\n\n"
            f"{stmt_block}"
        )
        r2 = llm.generate(
            model=model,
            prompt=p_verify,
            temperature=temperature,
            max_tokens=1650,
            json_mode=True,
        )
        total_tok += r2.total_tokens
        total_lat += r2.latency_sec
        verdicts_out: list[dict[str, Any]] = []
        try:
            obj2 = extract_json_payload(r2.text)
            vlist = obj2.get("verdicts", []) if isinstance(obj2, dict) else obj2
            if not isinstance(vlist, list) or len(vlist) == 0:
                raise ValueError("verdicts empty or not a list")
            if len(vlist) != len(statements):
                parse_error = True
                err_msgs.append(f"verdict_count_mismatch({len(vlist)}!={len(statements)})")

            for idx, s_txt in enumerate(statements):
                if idx < len(vlist) and isinstance(vlist[idx], dict):
                    item = vlist[idx]
                    raw_v = str(item.get("verdict", "")).strip().lower()
                    reason = str(item.get("explanation", item.get("reason", ""))).strip()
                    if raw_v in ("yes", "true", "1"):
                        v_bool = 1
                    elif raw_v in ("no", "false", "0"):
                        v_bool = 0
                    else:
                        parse_error = True
                        err_msgs.append(f"invalid_verdict_token:{raw_v}")
                        v_bool = 0
                    verdicts_out.append(
                        {"statement": s_txt, "explanation": reason, "verdict": "Yes" if v_bool else "No", "supported": v_bool}
                    )
                else:
                    verdicts_out.append(
                        {"statement": s_txt, "explanation": "Missing verdict", "verdict": "No", "supported": 0}
                    )
        except Exception as e:
            parse_error = True
            err_msgs.append(f"verify_json_err: {e}")
            return FaithfulnessResult(
                score=float("nan"),
                statements=statements,
                verdicts=[],
                supported_count=0,
                total_statements=len(statements),
                parse_error=True,
                error_detail="; ".join(err_msgs),
                total_tokens=total_tok,
                latency_sec=total_lat,
            )
    else:
        p_verify = (
            "Consider the given context and following statements, then determine whether they "
            "are supported by the information present in the context. Provide a brief explanation "
            "for each statement before arriving at the verdict (Yes/No). Provide a final verdict "
            "for each statement in order at the end in the given format. Do not deviate from the "
            "specified format.\n"
            "Required final block format at the very end:\n"
            "Final Verdicts:\n"
            "statement 1: Yes/No\n"
            "...\n"
            "statement n: Yes/No\n\n"
            f"context: {context}\n\n"
            f"{stmt_block}"
        )
        r2 = llm.generate(
            model=model,
            prompt=p_verify,
            temperature=temperature,
            max_tokens=1000,
            json_mode=False,
        )
        total_tok += r2.total_tokens
        total_lat += r2.latency_sec

        # Trích xuất khối Final Verdicts theo đúng định dạng yêu cầu
        tail_text = r2.text
        m_tail = re.search(r"Final\s+Verdicts?\s*:(.*)$", r2.text, flags=re.IGNORECASE | re.DOTALL)
        search_zone = m_tail.group(1) if m_tail else tail_text

        matches = re.findall(
            r"statement\s*(\d+)\s*[:\-–]\s*\**\b(Yes|No)\b\**",
            search_zone,
            flags=re.IGNORECASE,
        )
        by_idx: dict[int, str] = {}
        for idx_str, yn in matches:
            by_idx[int(idx_str)] = yn.capitalize()

        if len(by_idx) != len(statements):
            # Thử bắt fallback dòng đánh số "1. Yes" / "1: No" trong khối cuối
            if m_tail:
                alt_matches = re.findall(
                    r"(?m)^\s*(\d+)[\.\):\-]\s*\**\b(Yes|No)\b\**\s*$",
                    search_zone,
                    flags=re.IGNORECASE,
                )
                for idx_str, yn in alt_matches:
                    by_idx.setdefault(int(idx_str), yn.capitalize())

        if len(by_idx) != len(statements):
            parse_error = True
            err_msgs.append(f"native_verdict_mismatch(found={len(by_idx)},expected={len(statements)})")

        if len(by_idx) == 0:
            return FaithfulnessResult(
                score=float("nan"),
                statements=statements,
                verdicts=[],
                supported_count=0,
                total_statements=len(statements),
                parse_error=True,
                error_detail="; ".join(err_msgs),
                total_tokens=total_tok,
                latency_sec=total_lat,
            )

        verdicts_out = []
        for idx, s_txt in enumerate(statements, start=1):
            yn = by_idx.get(idx, "No")
            v_bool = 1 if yn == "Yes" else 0
            verdicts_out.append(
                {"statement": s_txt, "explanation": "", "verdict": yn, "supported": v_bool}
            )

    sup_count = sum(v["supported"] for v in verdicts_out)
    score = float(sup_count / len(statements))
    return FaithfulnessResult(
        score=score,
        statements=statements,
        verdicts=verdicts_out,
        supported_count=sup_count,
        total_statements=len(statements),
        parse_error=parse_error,
        error_detail="; ".join(err_msgs),
        total_tokens=total_tok,
        latency_sec=total_lat,
    )


# ============================================================================
# 2. ANSWER RELEVANCE: AR = (1/n) * sum_{i=1}^n cos(e(q), e(q_i))
#    Gọi ĐỘC LẬP n=3 lần cùng prompt gốc ở temperature=0.5 (CẤM gộp "different")
# ============================================================================
def eval_answer_relevance(
    llm: GroqLLMClient,
    model: str,
    question: str,
    answer: str,
    embed_model: str,
    n_questions: int = 3,
    temperature: float = 0.5,
    mode: str = "json",
    language: str = "en",
) -> AnswerRelevanceResult:
    if not answer or not answer.strip():
        return AnswerRelevanceResult(score=0.0)

    gen_qs: list[str] = []
    total_tok = 0
    total_lat = 0.0
    parse_error = False
    err_msgs: list[str] = []

    base_instruction = (
        "Generate a question in Vietnamese for the given answer."
        if language == "vi"
        else "Generate a question for the given answer."
    )

    for i in range(n_questions):
        if mode == "json":
            prompt = (
                f"{base_instruction}\n"
                'Return ONLY a valid JSON object with key "question" (string).\n\n'
                f"answer: {answer}"
            )
            resp = llm.generate(
                model=model,
                prompt=prompt,
                temperature=temperature,
                max_tokens=220,
                json_mode=True,
            )
            total_tok += resp.total_tokens
            total_lat += resp.latency_sec
            try:
                obj = extract_json_payload(resp.text)
                q_gen = str(obj.get("question", "")).strip()
                if not q_gen:
                    raise ValueError("Empty question field")
                gen_qs.append(q_gen)
            except Exception as e:
                parse_error = True
                err_msgs.append(f"ar_q{i+1}_err:{e}")
        else:
            prompt = (
                f"{base_instruction}\n"
                "Output ONLY the question text itself without quotes or prefixes.\n\n"
                f"answer: {answer}"
            )
            resp = llm.generate(
                model=model,
                prompt=prompt,
                temperature=temperature,
                max_tokens=220,
                json_mode=False,
            )
            total_tok += resp.total_tokens
            total_lat += resp.latency_sec
            q_gen = re.sub(r"^Question\s*:\s*", "", resp.text.strip(), flags=re.IGNORECASE).strip()
            if q_gen:
                gen_qs.append(q_gen)
            else:
                parse_error = True
                err_msgs.append(f"ar_native_q{i+1}_empty")

    if not gen_qs:
        return AnswerRelevanceResult(
            score=float("nan"),
            generated_questions=[],
            cosine_similarities=[],
            parse_error=True,
            error_detail="; ".join(err_msgs),
            total_tokens=total_tok,
            latency_sec=total_lat,
        )

    score, sims = mean_question_similarity(question, gen_qs, model_name=embed_model)
    return AnswerRelevanceResult(
        score=score,
        generated_questions=gen_qs,
        cosine_similarities=sims,
        parse_error=parse_error,
        error_detail="; ".join(err_msgs),
        total_tokens=total_tok,
        latency_sec=total_lat,
    )


def eval_answer_relevance_bundled_different(
    llm: GroqLLMClient,
    model: str,
    question: str,
    answer: str,
    embed_model: str,
    n_questions: int = 3,
    temperature: float = 0.5,
) -> AnswerRelevanceResult:
    """
    Hàm đối chứng Ablation (Mục 5.3): Gộp 1 lần với chữ 'different'
    ('Write 3 different possible questions for the given answer')
    để chứng minh định lượng hiện tượng ép LLM đào sang chi tiết phụ làm nhiễu điểm AR.
    """
    prompt = (
        f"Write {n_questions} different possible questions for the given answer.\n"
        'Return ONLY a valid JSON object with key "questions" containing a list of strings.\n\n'
        f"answer: {answer}"
    )
    resp = llm.generate(
        model=model,
        prompt=prompt,
        temperature=temperature,
        max_tokens=320,
        json_mode=True,
    )
    try:
        obj = extract_json_payload(resp.text)
        qs = [str(x).strip() for x in obj.get("questions", []) if str(x).strip()]
        if not qs:
            raise ValueError("Empty bundled questions")
        score, sims = mean_question_similarity(question, qs[:n_questions], model_name=embed_model)
        return AnswerRelevanceResult(
            score=score,
            generated_questions=qs[:n_questions],
            cosine_similarities=sims,
            parse_error=False,
            total_tokens=resp.total_tokens,
            latency_sec=resp.latency_sec,
        )
    except Exception as e:
        return AnswerRelevanceResult(
            score=float("nan"),
            parse_error=True,
            error_detail=str(e),
            total_tokens=resp.total_tokens,
            latency_sec=resp.latency_sec,
        )


# ============================================================================
# 3. CONTEXT RELEVANCE: CR = |S_ext| / |S_total|
# ============================================================================
def eval_context_relevance(
    llm: GroqLLMClient,
    model: str,
    question: str,
    context: str,
    mode: str = "json",
    temperature: float = 0.0,
) -> ContextRelevanceResult:
    total_sents = count_sentences_en_vi(context)
    denom = len(total_sents)
    if denom == 0:
        return ContextRelevanceResult(score=0.0)

    if mode == "json":
        prompt = (
            "Please extract relevant sentences from the provided context that can potentially "
            "help answer the following question. If no relevant sentences are found, or if you "
            'believe the question cannot be answered from the given context, set "insufficient_information" '
            "to true and return an empty list. While extracting candidate sentences you're not allowed "
            "to make any changes to sentences from given context.\n"
            'Return ONLY a valid JSON object with keys: "extracted_sentences" (list of exact sentence strings) '
            'and "insufficient_information" (boolean).\n\n'
            f"question: {question}\n"
            f"context: {context}"
        )
        resp = llm.generate(
            model=model,
            prompt=prompt,
            temperature=temperature,
            max_tokens=1550,
            json_mode=True,
        )
        try:
            obj = extract_json_payload(resp.text)
            insuff = bool(obj.get("insufficient_information", False))
            raw_ext = obj.get("extracted_sentences", [])
            if not isinstance(raw_ext, list):
                raise ValueError("extracted_sentences is not a list")
            ext_sents: list[str] = []
            for item in raw_ext:
                s = str(item).strip()
                if s and "insufficient information" not in s.lower():
                    # Tách nếu LLM gộp nhiều câu vào 1 phần tử
                    ext_sents.extend(count_sentences_en_vi(s))
            if insuff or not ext_sents:
                return ContextRelevanceResult(
                    score=0.0,
                    extracted_sentences=[],
                    extracted_count=0,
                    total_context_sentences=denom,
                    insufficient_info=insuff,
                    total_tokens=resp.total_tokens,
                    latency_sec=resp.latency_sec,
                )
            num = min(len(ext_sents), denom)
            return ContextRelevanceResult(
                score=float(num / denom),
                extracted_sentences=ext_sents,
                extracted_count=num,
                total_context_sentences=denom,
                insufficient_info=False,
                total_tokens=resp.total_tokens,
                latency_sec=resp.latency_sec,
            )
        except Exception as e:
            return ContextRelevanceResult(
                score=float("nan"),
                total_context_sentences=denom,
                parse_error=True,
                error_detail=str(e),
                total_tokens=resp.total_tokens,
                latency_sec=resp.latency_sec,
            )
    else:
        prompt = (
            "Please extract relevant sentences from the provided context that can potentially "
            "help answer the following question. If no relevant sentences are found, or if you "
            'believe the question cannot be answered from the given context, return the phrase '
            '"Insufficient Information". While extracting candidate sentences you\'re not allowed '
            "to make any changes to sentences from given context.\n\n"
            f"question: {question}\n"
            f"context: {context}"
        )
        resp = llm.generate(
            model=model,
            prompt=prompt,
            temperature=temperature,
            max_tokens=1100,
            json_mode=False,
        )
        txt = resp.text.strip()
        if not txt or "insufficient information" in txt.lower():
            return ContextRelevanceResult(
                score=0.0,
                extracted_count=0,
                total_context_sentences=denom,
                insufficient_info=True,
                total_tokens=resp.total_tokens,
                latency_sec=resp.latency_sec,
            )
        ext_sents = count_sentences_en_vi(txt)
        num = min(len(ext_sents), denom)
        return ContextRelevanceResult(
            score=float(num / denom),
            extracted_sentences=ext_sents,
            extracted_count=num,
            total_context_sentences=denom,
            total_tokens=resp.total_tokens,
            latency_sec=resp.latency_sec,
        )


# ============================================================================
# 4. BASELINES BẢNG 4: GPT SCORE (0-10) & GPT RANKING (PAIRWISE SHUFFLED)
# ============================================================================
def eval_gpt_score(
    llm: GroqLLMClient,
    model: str,
    dimension: str,
    question: str,
    answer: str = "",
    context: str = "",
) -> tuple[float, int, bool]:
    """
    Baseline 1 (Section 5, p. 154): Cho điểm trực tiếp trong thang 0-10.
    Trả về (score, total_tokens, parse_error).
    """
    if dimension == "faithfulness":
        prompt = (
            "Faithfulness measures the information consistency of the answer against the "
            "given context. Any claims that are made in the answer that cannot be deduced "
            "from context should be penalized.\n"
            "Given an answer and context, assign a score for faithfulness in the range 0-10.\n"
            'Return ONLY a JSON object: {"score": <number between 0 and 10>}.\n\n'
            f"context: {context}\n"
            f"answer: {answer}"
        )
    elif dimension == "answer_relevance":
        prompt = (
            "Answer Relevancy measures the degree to which a response directly addresses "
            "and is appropriate for a given question. It penalizes the presence of redundant "
            "information or incomplete answers given a question.\n"
            "Given a question and answer, assign a score for answer relevancy in the range 0-10.\n"
            'Return ONLY a JSON object: {"score": <number between 0 and 10>}.\n\n'
            f"question: {question}\n"
            f"answer: {answer}"
        )
    elif dimension == "context_relevance":
        prompt = (
            "Context Relevance measures the extent to which the provided context exclusively "
            "contains information that is needed to answer the given question, penalizing "
            "redundant or irrelevant information.\n"
            "Given a question and context, assign a score for context relevance in the range 0-10.\n"
            'Return ONLY a JSON object: {"score": <number between 0 and 10>}.\n\n'
            f"question: {question}\n"
            f"context: {context}"
        )
    else:
        raise ValueError(f"Unknown dimension: {dimension}")

    resp = llm.generate(model=model, prompt=prompt, temperature=0.0, max_tokens=160, json_mode=True)
    try:
        obj = extract_json_payload(resp.text)
        val = float(obj["score"])
        return max(0.0, min(10.0, val)), resp.total_tokens, False
    except Exception:
        m = re.search(r"\b(10(?:\.0+)?|[0-9](?:\.[0-9]+)?)\b", resp.text)
        if m:
            return float(m.group(1)), resp.total_tokens, False
        return float("nan"), resp.total_tokens, True


def eval_gpt_ranking(
    llm: GroqLLMClient,
    model: str,
    dimension: str,
    question: str,
    high_candidate: str,
    low_candidate: str,
    context: str = "",
    sample_idx: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Baseline 2 (Section 5, pp. 154-155): GPT Ranking chọn ứng viên tốt hơn giữa 2 lựa chọn.
    Tráo ngẫu nhiên vị trí Candidate 1 / Candidate 2 bằng seed cố định (seed + sample_idx)
    để triệt tiêu thiên kiến vị trí (position bias).
    """
    rng = np.random.default_rng(seed * 1000 + sample_idx + (1 if dimension == "faithfulness" else 2 if dimension == "answer_relevance" else 3))
    high_is_first = bool(rng.integers(0, 2) == 0)
    cand1, cand2 = (high_candidate, low_candidate) if high_is_first else (low_candidate, high_candidate)
    gold_slot = 1 if high_is_first else 2

    if dimension == "faithfulness":
        prompt = (
            "Faithfulness measures the information consistency of the answer against the "
            "given context. Any claims that are made in the answer that cannot be deduced "
            "from context should be penalized. Given a context and two candidate answers, "
            "select which answer has higher Faithfulness.\n"
            'Return ONLY a JSON object: {"preferred": 1 or 2} (or 0 if strictly tied).\n\n'
            f"question: {question}\n"
            f"context: {context}\n"
            f"answer 1: {cand1}\n"
            f"answer 2: {cand2}"
        )
    elif dimension == "answer_relevance":
        prompt = (
            "Answer Relevancy measures the degree to which a response directly addresses "
            "and is appropriate for a given question. It penalizes the present of redundant "
            "information or incomplete answers given a question. Given an question and answer, "
            "rank each answer based on Answer Relevancy and select the better one.\n"
            'Return ONLY a JSON object: {"preferred": 1 or 2} (or 0 if strictly tied).\n\n'
            f"question: {question}\n"
            f"answer 1: {cand1}\n"
            f"answer 2: {cand2}"
        )
    elif dimension == "context_relevance":
        prompt = (
            "Context Relevance measures the extent to which the retrieved context is focused "
            "and exclusively contains information needed to answer the question, penalizing "
            "redundant passages. Given a question and two candidate contexts, select which "
            "context has higher Context Relevance.\n"
            'Return ONLY a JSON object: {"preferred": 1 or 2} (or 0 if strictly tied).\n\n'
            f"question: {question}\n"
            f"context 1: {cand1}\n"
            f"context 2: {cand2}"
        )
    else:
        raise ValueError(f"Unknown dimension: {dimension}")

    resp = llm.generate(model=model, prompt=prompt, temperature=0.0, max_tokens=180, json_mode=True)
    parse_error = False
    chosen_slot = 0
    try:
        obj = extract_json_payload(resp.text)
        raw_pref = obj.get("preferred", obj.get("winner", 0))
        if isinstance(raw_pref, str):
            if "1" in raw_pref and "2" not in raw_pref:
                chosen_slot = 1
            elif "2" in raw_pref and "1" not in raw_pref:
                chosen_slot = 2
            else:
                chosen_slot = 0
        else:
            chosen_slot = int(raw_pref)
    except Exception:
        parse_error = True
        chosen_slot = 0

    if chosen_slot == gold_slot:
        high_pseudo, low_pseudo = 1.0, 0.0
    elif chosen_slot in (1, 2) and chosen_slot != gold_slot:
        high_pseudo, low_pseudo = 0.0, 1.0
    else:
        high_pseudo, low_pseudo = 0.5, 0.5

    return {
        "gold_slot": gold_slot,
        "chosen_slot": chosen_slot,
        "high_pseudo_score": high_pseudo,
        "low_pseudo_score": low_pseudo,
        "total_tokens": resp.total_tokens,
        "parse_error": parse_error,
    }
