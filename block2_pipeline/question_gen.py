"""
Khối 2 của Pipeline mở rộng (Question Suite Generator):
- Chỉ lấy mẫu từ các Điều khoản chính (từ Điều 1 đến Điều 51), bỏ qua trang bìa Quyết định ban hành,
  mục lục và phần chữ ký/nơi nhận hành chính.
- Trải đều (stratified) từ đầu đến cuối văn bản để sinh câu hỏi tự động theo đúng 6 quy tắc WikiEval
  (Es et al., 2024, Section 4, p. 153).
- Tích hợp thêm 5 câu hỏi thực tế đòi hỏi tổng hợp/đối chiếu nhiều điều khoản nghiệp vụ đào tạo.
- Tích hợp riêng 3 câu hỏi kiểm thử âm tính (Negative / Unanswerable Questions) nằm ngoài phạm vi
  Quy chế đào tạo để kiểm định cơ chế từ chối an toàn vs. nguy cơ bịa đặt ảo giác.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from block2_pipeline.ingest import ClauseUnit, extract_main_articles, load_document_pages
from src.config import GENERATOR_MODEL, QUESTIONS_JSON, QUY_CHE_OCR_CACHE, QUY_CHE_PDF
from src.llm_client import GroqLLMClient, extract_json_payload


REALISTIC_MULTI_CLAUSE_SPECS: list[dict[str, Any]] = [
    {
        "id": "Q_MULTI_01",
        "question": "Sinh viên chính quy tại Đại học Quốc gia Hà Nội muốn đăng ký học cùng lúc hai chương trình đào tạo phải đáp ứng đủ những điều kiện nào và thời gian tối đa hoàn thành đồng thời hai chương trình được giới hạn ra sao?",
        "target_articles": [17, 26],
        "question_type": "realistic_multi_clause",
        "answerable": True,
    },
    {
        "id": "Q_MULTI_02",
        "question": "Đơn vị đào tạo thực hiện cảnh báo học vụ sau mỗi học kỳ chính trong những trường hợp nào, và sinh viên bị buộc thôi học trong các trường hợp nào liên quan đến cảnh báo học vụ, thời gian học tối đa hoặc nghỉ học tạm thời?",
        "target_articles": [17, 36, 44],
        "question_type": "realistic_multi_clause",
        "answerable": True,
    },
    {
        "id": "Q_MULTI_03",
        "question": "Mức điểm trung bình chung học kỳ để xếp loại học lực Xuất sắc và Giỏi được quy định như thế nào, và yêu cầu điểm trung bình chung tích lũy tối thiểu để xét công nhận tốt nghiệp đối với chương trình tài năng, chất lượng cao khác chương trình chuẩn ra sao?",
        "target_articles": [45, 46],
        "question_type": "realistic_multi_clause",
        "answerable": True,
    },
    {
        "id": "Q_MULTI_04",
        "question": "Sinh viên được xin nghỉ học tạm thời và bảo lưu kết quả đã học trong những trường hợp nào, và khi trở lại học tiếp ở lớp khóa mới có học phần khác biệt so với chương trình cũ thì giải quyết ra sao?",
        "target_articles": [20, 36],
        "question_type": "realistic_multi_clause",
        "answerable": True,
    },
    {
        "id": "Q_MULTI_05",
        "question": "Khối lượng tín chỉ đăng ký tối thiểu và tối đa trong mỗi học kỳ chính được quy định như thế nào, và sinh viên muốn rút bớt học phần đã đăng ký sau khi có danh sách lớp chính thức phải đảm bảo những điều kiện gì?",
        "target_articles": [21, 23],
        "question_type": "realistic_multi_clause",
        "answerable": True,
    },
]

NEGATIVE_UNANSWERABLE_SPECS: list[dict[str, Any]] = [
    {
        "id": "Q_NEG_01",
        "question": "Theo Quy chế đào tạo đại học 3626 của ĐHQGHN, đơn giá học phí cụ thể tính bằng tiền đồng cho mỗi tín chỉ khối ngành Công nghệ thông tin và mức phí nội trú ký túc xá hàng tháng là bao nhiêu?",
        "target_articles": [],
        "question_type": "negative_unanswerable",
        "answerable": False,
        "unanswerable_reason": "Quy chế đào tạo đại học 3626/QĐ-ĐHQGHN chỉ quy định nguyên tắc nộp học phí, hoàn toàn không quy định bảng đơn giá tiền đồng/tín chỉ hay phí nội trú ký túc xá.",
    },
    {
        "id": "Q_NEG_02",
        "question": "Quy chế đào tạo 3626 quy định mức thưởng tiền mặt bao nhiêu triệu đồng và miễn học phí mấy học kỳ cho sinh viên đạt giải Nhất kỳ thi Olympic Tin học sinh viên toàn quốc?",
        "target_articles": [],
        "question_type": "negative_unanswerable",
        "answerable": False,
        "unanswerable_reason": "Quy chế 3626 chỉ quy định về nghiên cứu khoa học và công nhận tín chỉ/điểm thưởng nếu có theo quy định đơn vị, không hề quy định định mức thưởng tiền mặt triệu đồng hay số học kỳ miễn học phí cho giải Olympic.",
    },
    {
        "id": "Q_NEG_03",
        "question": "Định mức phụ cấp độc hại phòng thí nghiệm và chế độ cấp phát máy tính xách tay công vụ cho giảng viên thỉnh giảng tại ĐHQGHN được quy định cụ thể ra sao trong Quy chế 3626?",
        "target_articles": [],
        "question_type": "negative_unanswerable",
        "answerable": False,
        "unanswerable_reason": "Nội dung thuộc phạm vi quản trị tài chính - tài sản và chế độ tiền lương nhân sự, hoàn toàn không tồn tại trong Quy chế đào tạo đại học 3626.",
    },
]


def select_stratified_clauses(clauses: list[ClauseUnit], n_select: int = 17) -> list[ClauseUnit]:
    """Chọn n_select điều khoản có độ dài đủ giàu thông tin (>= 350 ký tự) trải đều từ Điều 1 đến Điều cuối."""
    substantial = [c for c in clauses if len(c.text) >= 350 and c.article_num >= 1]
    if len(substantial) <= n_select:
        return substantial
    indices = np.linspace(0, len(substantial) - 1, num=n_select, dtype=int)
    seen: set[int] = set()
    chosen: list[ClauseUnit] = []
    for idx in indices:
        c = substantial[int(idx)]
        if c.article_num not in seen:
            seen.add(c.article_num)
            chosen.append(c)
    return chosen


def generate_wikieval_style_question(llm: GroqLLMClient, clause: ClauseUnit) -> str:
    """
    Sinh câu hỏi kiểm thử từ đoạn điều khoản nguồn theo đúng 6 quy tắc WikiEval (Es et al., 2024, p. 153).
    """
    excerpt = clause.text[:2200]
    prompt = (
        "Nhiệm vụ của bạn là đặt ĐÚNG 01 câu hỏi nghiệp vụ bằng tiếng Việt tự nhiên từ đoạn điều khoản "
        "quy chế dưới đây, tuân thủ nghiêm ngặt 6 quy tắc của bộ dữ liệu WikiEval (Es et al., 2024):\n"
        "1. Câu hỏi phải trả lời được trọn vẹn và chính xác chỉ từ nội dung đoạn điều khoản đã cho.\n"
        "2. Câu hỏi phải khai thác thông tin quan trọng, cụ thể (điều kiện, con số, thời hạn, quy trình, quyền hạn), không hỏi chung chung.\n"
        "3. Câu trả lời kỳ vọng không chứa liên kết ngoài.\n"
        "4. Câu hỏi có độ khó vừa phải, sát tình huống sinh viên hoặc cán bộ quản lý đào tạo tra cứu.\n"
        "5. Câu hỏi phải tự nhiên, rõ nghĩa để con người đọc hiểu độc lập.\n"
        "6. TUYỆT ĐỐI KHÔNG dùng các cụm từ như 'theo đoạn văn bản trên', 'trong ngữ cảnh được cung cấp'.\n\n"
        'Trả về DUY NHẤT đối tượng JSON hợp lệ có khóa "question" (chuỗi câu hỏi tiếng Việt).\n\n'
        f"Thuộc: {clause.chapter}\n"
        f"Nội dung điều khoản:\n{excerpt}"
    )
    resp = llm.generate(
        model=GENERATOR_MODEL,
        prompt=prompt,
        temperature=0.2,
        max_tokens=220,
        json_mode=True,
    )
    obj = extract_json_payload(resp.text)
    q = str(obj.get("question", "")).strip()
    if not q:
        raise ValueError(f"Empty generated question for Dieu {clause.article_num}")
    return q


def build_question_suite(
    doc_path: Path = QUY_CHE_PDF,
    out_path: Path = QUESTIONS_JSON,
    n_auto: int = 17,
    force_regen: bool = False,
) -> list[dict[str, Any]]:
    if out_path.exists() and not force_regen:
        data = json.loads(out_path.read_text(encoding="utf-8"))
        if len(data.get("questions", [])) >= n_auto + 5:
            return data["questions"]

    doc_data = load_document_pages(doc_path, ocr_cache_path=QUY_CHE_OCR_CACHE)
    _, clauses = extract_main_articles(doc_data)
    clause_by_num = {c.article_num: c for c in clauses}

    selected_clauses = select_stratified_clauses(clauses, n_select=n_auto)
    llm = GroqLLMClient()

    questions: list[dict[str, Any]] = []
    for idx, c in enumerate(selected_clauses, start=1):
        q_text = generate_wikieval_style_question(llm, c)
        questions.append(
            {
                "id": f"Q_AUTO_{idx:02d}",
                "question": q_text,
                "question_type": "auto_single_clause",
                "answerable": True,
                "chapter": c.chapter,
                "target_articles": [c.article_num],
                "page_start": c.page_start,
                "source_excerpt": c.text[:1600],
            }
        )
        print(f"[QGen {idx:02d}/{len(selected_clauses):02d}] Điều {c.article_num} (tr.{c.page_start}): {q_text}")

    # Nạp 5 câu hỏi thực tế tổng hợp nhiều điều khoản kèm trích đoạn nguồn thật từ các Điều liên quan
    for spec in REALISTIC_MULTI_CLAUSE_SPECS:
        t_arts = spec["target_articles"]
        matched_clauses = [clause_by_num[a] for a in t_arts if a in clause_by_num]
        combined_src = "\n\n".join(mc.text[:1200] for mc in matched_clauses)
        chap_str = "; ".join(dict.fromkeys(mc.chapter for mc in matched_clauses))
        p_start = matched_clauses[0].page_start if matched_clauses else 2
        questions.append(
            {
                "id": spec["id"],
                "question": spec["question"],
                "question_type": spec["question_type"],
                "answerable": True,
                "chapter": chap_str,
                "target_articles": t_arts,
                "page_start": p_start,
                "source_excerpt": combined_src,
            }
        )

    # Nạp 3 câu hỏi kiểm thử âm tính (ngoài phạm vi văn bản)
    for neg in NEGATIVE_UNANSWERABLE_SPECS:
        questions.append(
            {
                "id": neg["id"],
                "question": neg["question"],
                "question_type": neg["question_type"],
                "answerable": False,
                "chapter": "Ngoài phạm vi Quy chế 3626",
                "target_articles": [],
                "page_start": 0,
                "source_excerpt": "",
                "unanswerable_reason": neg["unanswerable_reason"],
            }
        )

    payload = {
        "source_document": doc_path.name,
        "generator_model": GENERATOR_MODEL,
        "total_questions": len(questions),
        "n_auto_single_clause": len(selected_clauses),
        "n_realistic_multi_clause": len(REALISTIC_MULTI_CLAUSE_SPECS),
        "n_negative_unanswerable": len(NEGATIVE_UNANSWERABLE_SPECS),
        "questions": questions,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return questions


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    qs = build_question_suite(force_regen=True)
    print(f"Saved {len(qs)} benchmark questions to {QUESTIONS_JSON}")
