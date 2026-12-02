"""
Tự động sinh tệp `DEMO_CHEATSHEET.md` đọc trực tiếp số liệu từ `results/experiment_facts.json`
phục vụ buổi bảo vệ Demo 1-1 trực tiếp trên máy với Giảng viên & Trợ giảng:
1. Lộ trình thao tác Demo 5 phút mượt mà trên máy (Terminal + Streamlit Cached & Live Mode).
2. Giải thích từng dòng code cốt lõi theo luồng dữ liệu (Khối 1 & Khối 2).
3. Cách giải thích bản chất toán học (Công thức 2.1 - 2.3) và nguyên nhân chênh lệch số liệu thực tế.
4. Bộ 14 câu hỏi xoáy hay gặp nhất của Giảng viên / Trợ giảng ngành Hệ thống thông tin kèm câu trả lời sắc bén.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from src.config import EXPERIMENT_FACTS_JSON, ROOT_DIR


def generate_cheatsheet() -> Path:
    facts = json.loads(EXPERIMENT_FACTS_JSON.read_text(encoding="utf-8"))
    m = facts["models"]
    ss = facts["sample_sizes"]
    doc_info = facts["enterprise_document"]
    t4 = facts["block1_results"]["table4"]
    emb_ab = facts["block1_results"]["embedding_ablation"]
    ar_ab = facts["block1_results"]["ar_prompt_ablation"]
    lib_cmp = facts["block1_results"]["ragas_library_compare"]
    fig1 = facts["block1_results"]["figure1_consistency"]
    b2 = facts["block2_results"]["summary"]

    rf = t4["methods"]["RAGAS"]["faithfulness"]["acc_random_tie"]
    rar = t4["methods"]["RAGAS"]["answer_relevance"]["acc_random_tie"]
    rcr = t4["methods"]["RAGAS"]["context_relevance"]["acc_random_tie"]

    gsf = t4["methods"]["GPT Score"]["faithfulness"]["acc_random_tie"]
    gsar = t4["methods"]["GPT Score"]["answer_relevance"]["acc_random_tie"]
    gscr = t4["methods"]["GPT Score"]["context_relevance"]["acc_random_tie"]

    grf = t4["methods"]["GPT Ranking"]["faithfulness"]["acc_random_tie"]
    grar = t4["methods"]["GPT Ranking"]["answer_relevance"]["acc_random_tie"]
    grcr = t4["methods"]["GPT Ranking"]["context_relevance"]["acc_random_tie"]

    jr = fig1["json_mode"]["pearson_r"]
    jmae = fig1["json_mode"]["mae"]
    jerr = fig1["json_mode"]["parse_error_count"]
    nr = fig1["native_mode"]["pearson_r"]
    nmae = fig1["native_mode"]["mae"]
    nerr = fig1["native_mode"]["parse_error_count"]

    w_ans = b2["wilcoxon_answerable"]
    op = b2["operational_efficiency"]
    hv = b2.get("human_audit_validation", {}).get("issue_detection_binary", {})

    content = rf"""# DEMO_CHEATSHEET.md — Cẩm nang Bảo vệ & Demo 1-1 Trực tiếp trên Máy
**Học phần:** Cơ sở các hệ thống thông tin (`{facts['student_metadata']['course_code']}`)  
**Sinh viên:** {facts['student_metadata']['student_name']} | **MSSV:** `{facts['student_metadata']['student_id']}` | **Khóa/Ngành:** {facts['student_metadata']['cohort_major']}

---

## PHẦN 1. KỊCH BẢN TRÌNH DIỄN DEMO 1-1 TRONG 5 PHÚT (MƯỢT, KHÔNG CHỜ ĐỢI)

### Bước 1: Mở nhanh môi trường & chứng minh dữ liệu thật trên máy (45 giây)
Mở PowerShell tại thư mục gốc dự án và chạy:
```powershell
.\\\.venv\\Scripts\\Activate.ps1
python scripts/verify_gate6.py
```
- Chỉ cho trợ giảng thấy **Cổng kiểm duyệt 6 điều kiện** báo `"all_6_conditions_passed": true`: toàn bộ CSV gốc, JSONL trace, báo cáo Word/PDF đều đồng bộ từ tệp nguồn sự thật duy nhất `results/experiment_facts.json`.

### Bước 2: Khởi chạy giao diện Web Streamlit (Chế độ Cached + Live 1-Query) (3 phút)
```powershell
.\\\.venv\\Scripts\\streamlit.exe run app\\streamlit_app.py
```
1. **Chế độ 1 — Xem kết quả đã chạy (Cached Demo Mode - 0 giây chờ API):**
   - **Tab 1 (Tổng quan & Khuyến nghị):** Chỉ vào thẻ KPI cho thấy cấu hình `{b2['recommended_config']}` (Hybrid BM25+Dense RRF + Rerank, `chunk=500`, `top_k=3`) đạt điểm tổng hợp trọng số **{w_ans['weighted_score']['mean_b']:.3f}** so với **{w_ans['weighted_score']['mean_a']:.3f}** của `A_baseline` ($p = {w_ans['weighted_score']['p_value']:.4g}$ theo kiểm định Wilcoxon ghép cặp), đồng thời **tiết kiệm {op['prompt_token_saving_pct']:.1f}% token ngữ cảnh đầu vào**.
   - **Tab 2 (Soi chi tiết từng câu):** Chọn 1 câu đa điều khoản (ví dụ `Q_MULTI_01` hoặc `Q_MULTI_02`) để mở rộng danh sách **từng mệnh đề nguyên tử `S1, S2...` kèm phán quyết `Yes/No`**, **3 câu hỏi sinh ngược kèm điểm Cosine**, và **các đoạn `Điều X` trích xuất**. Sau đó chọn `Q_NEG_01` (câu hỏi bẫy hỏi đơn giá học phí tiền đồng/tín chỉ) để cho thấy hệ thống gắn nhãn `SAFE_ABSTENTION` (Từ chối an toàn).
   - **Tab 3 (Kiểm định Thủ công Mục 4.5):** Trình chiếu bảng `human_audit.csv` đối chiếu tự động vs. người chấm (Precision = **{hv.get('precision', 0)*100:.1f}%**, Recall = **{hv.get('recall', 0)*100:.1f}%**).
2. **Chế độ 2 — Hỏi đáp & Chấm trực tiếp 1 câu (Live Query Mode):**
   - Chuyển radio ở thanh bên trái sang **"2. Hỏi đáp & Chấm trực tiếp 1 câu"**, mời trợ giảng gõ trực tiếp bất kỳ câu hỏi nào về Quy chế đào tạo ĐHQGHN (hoặc một câu ngoài phạm vi để thử bẫy ảo giác) và bấm chạy thời gian thực.

---

## PHẦN 2. SƠ ĐỒ GIẢI THÍCH MÃ NGUỒN TỪNG FILE (KHI TRỢ GIẢNG HỎI TỪNG DÒNG CODE)

| Nhóm Module | File cốt lõi | Chức năng & Điểm nhấn kỹ thuật cần chỉ ra khi mở code |
| :--- | :--- | :--- |
| **Lõi dùng chung (`src/`)** | `src/llm_client.py` | Đọc `.env` với `utf-8-sig` khử BOM Windows; đặt `reasoning_effort="low"` cho `{m['judge_llm']}`; lọc thẻ `<think>`; phân biệt lỗi 429 theo phút (TPM -> tự đợi) và hết hạn mức ngày (TPD -> lưu checkpoint sạch và dừng an toàn). |
| | `src/paper_metrics.py` | Cài đặt nguyên bản 3 công thức EACL 2024: `eval_faithfulness` (tách statement + verify `Yes/No`), `eval_answer_relevance` (**gọi độc lập `n=3` lần ở `temp=0.5`**, tuyệt đối không dùng chữ `"different"`), `eval_context_relevance`, cùng `eval_gpt_score` và `eval_gpt_ranking` (tráo vị trí ngẫu nhiên với `seed=42`). |
| | `src/stats_utils.py` | Phá hòa ngẫu nhiên có seed & tính hòa = `0,5`; Bootstrap phi tham số `2.000` lượt (KTC 95%); kiểm định ghép cặp `scipy.stats.wilcoxon`. |
| **Khối 1 (`block1_reproduce/`)** | `preprocess_wikieval.py` | Phát hiện lỗi dữ liệu gốc `WikiEval`: `50/50` dòng `question` có tiền tố `"Question:"`, `50/50` dòng `answer` chuẩn có `"Answer:"` nhưng `ungrounded_answer` chỉ `1/50` và `poor_answer` là `0/50` — nếu không làm sạch sẽ gây rò rỉ nhãn giả tạo cho GPT Ranking! |
| | `run_table4.py` | Chạy đủ `N={ss['wikieval_table4']}` mẫu với 1 giám khảo duy nhất (`{m['judge_llm']}`), flush từng dòng vào `table4_per_sample.csv` + lưu toàn bộ câu hỏi sinh ngược vào `table4_traces.jsonl`. |
| | `run_embedding_ablation.py` | Tái sử dụng đúng tập câu hỏi sinh ngược của `50` mẫu (0 API call), đối sánh 3 mô hình embedding chạy CPU: `all-MiniLM-L6-v2`, `all-mpnet-base-v2`, `paraphrase-multilingual-MiniLM-L12-v2`. |
| | `run_ragas_library_compare.py` | Chạy thư viện `ragas=={facts['environment']['packages']['ragas']}` với `strictness=1` (tránh lỗi Groq `400 n<=1`), chứng minh sự khác biệt do biến phạt né tránh `noncommittal` ở `_answer_relevance.py` dòng 127. |
| | `run_figure1_consistency.py` | Chạy `{ss['figure1_evaluated_answers']}` câu trả lời (`{ss['figure1_wikieval_samples']}` mẫu chuẩn + không căn cứ) × 2 lượt × 2 chế độ JSON/Native ở `temperature={ss['figure1_temperature']}` để đánh giá khách quan không bị hiệu ứng trần. |
| **Khối 2 (`block2_pipeline/`)** | `ingest.py` | Phát hiện PDF scan `"SAO Y"` (`{doc_info['file_name']}` chỉ có `{doc_info['native_pdf_text_chars']}` ký tự chữ ký số), khử con dấu đỏ hành chính trên kênh RGB rồi chạy OCR `Tesseract 5.5` tiếng Việt (`{doc_info['total_ocr_chars_all_pages']:,}` ký tự, tách đúng **51/51 Điều** = `{doc_info['main_articles_chars']:,}` ký tự). |
| | `rag_runner.py` | `A_baseline` (Dense thuần `1200/150/k=5`) đối đầu `B_improved` (Hybrid BM25 tiếng Việt + Dense gộp bằng RRF $k=60$ + Reranking mức câu `500/100/k=3`), sinh câu trả lời bằng `{m['generator_llm']}`. |
| | `evaluator_diagnostics.py` | Tính `Source Coverage` độc lập LLM + Cây luật chẩn đoán nguyên nhân gốc (bắt cả câu bẫy âm tính `SAFE_ABSTENTION` vs `HALLUCINATION_ON_UNANSWERABLE`) + Khuyến nghị trọng số `0,50 / 0,25 / 0,25`. |

---

## PHẦN 3. TÓM TẮT SỐ LIỆU THỰC NGHIỆM CỐT LÕI CẦN NHỚ

1. **Bảng 4 tái lập (`N={ss['wikieval_table4']}`, Giám khảo `{m['judge_llm']}`, phá hòa ngẫu nhiên seed=42):**
   - **RAGAS:** Faithfulness = **{rf:.2f}** (gốc `0,95`), Answer Relevance = **{rar:.2f}** (gốc `0,78`), Context Relevance = **{rcr:.2f}** (gốc `0,70`).
   - **GPT Score:** Faithfulness = **{gsf:.2f}** (gốc `0,72`), Answer Relevance = **{gsar:.2f}** (gốc `0,52`), Context Relevance = **{gscr:.2f}** (gốc `0,63`).
   - **GPT Ranking:** Faithfulness = **{grf:.2f}** (gốc `0,54`), Answer Relevance = **{grar:.2f}** (gốc `0,40`), Context Relevance = **{grcr:.2f}** (gốc `0,52`).
2. **Hình 1 tái lập (`N={ss['figure1_evaluated_answers']}` câu trả lời ở `temp={ss['figure1_temperature']}`):**
   - **JSON Mode:** Pearson $r = {jr:.3f}$, $\\text{{MAE}} = {jmae:.3f}$, Lỗi parse = `{jerr}/{fig1['total_runs_per_mode']}`.
   - **Native Mode:** Pearson $r = {nr:.3f}$, $\\text{{MAE}} = {nmae:.3f}$, Lỗi parse = `{nerr}/{fig1['total_runs_per_mode']}`.
3. **Khối 2 trên Quy chế ĐHQGHN (`N={ss['block2_total_questions']}` câu = `{ss['block2_answerable_questions']}` trong phạm vi + `{ss['block2_negative_questions']}` câu bẫy âm tính):**
   - `A_baseline`: F = **{w_ans['faithfulness']['mean_a']:.3f}**, AR = **{w_ans['answer_relevance']['mean_a']:.3f}**, CR = **{w_ans['context_relevance']['mean_a']:.3f}**, SC = **{w_ans['source_coverage']['mean_a']:.3f}**, Điểm trọng số = **{w_ans['weighted_score']['mean_a']:.3f}**.
   - `B_improved`: F = **{w_ans['faithfulness']['mean_b']:.3f}**, AR = **{w_ans['answer_relevance']['mean_b']:.3f}**, CR = **{w_ans['context_relevance']['mean_b']:.3f}**, SC = **{w_ans['source_coverage']['mean_b']:.3f}**, Điểm trọng số = **{w_ans['weighted_score']['mean_b']:.3f}** (Wilcoxon $p = {w_ans['weighted_score']['p_value']:.4g}$).

---

## PHẦN 4. BỘ 14 CÂU HỎI XOÁY HAY GẶP KHI BẢO VỆ 1-1 & GỢI Ý TRẢ LỜI GỌN, TRÚNG ĐÍCH

1. **Hỏi: Vì sao đề tài đánh giá RAG lại thuộc môn Cơ sở các Hệ thống thông tin chứ không phải môn Xử lý ngôn ngữ tự nhiên?**
   - *Trả lời:* Trong HTTT hiện đại, RAG đóng vai trò hệ thống cung cấp thông tin hỗ trợ tác nghiệp và ra quyết định (DSS/KMS). Em không huấn luyện mô hình ngôn ngữ mới mà giải quyết bài toán **Quản trị Chất lượng Thông tin (Information Quality)** theo khung Wang & Strong (1996) và DeLone & McLean (2003): làm sao đo lường tự động tính xác thực (Faithfulness), tính liên quan (Answer Relevance), tính súc tích (Context Relevance), kiểm soát rủi ro ảo giác và tối ưu chi phí vận hành (token/độ trễ) trước khi đưa hệ thống vào tổ chức.

2. **Hỏi: Tại sao kết quả GPT Score và GPT Ranking trong thực nghiệm tái lập lại tăng mạnh so với bài báo gốc năm 2024 (thậm chí tiệm cận hoặc vượt RAGAS ở một số chiều)?**
   - *Trả lời:* Bài báo gốc năm 2023–2024 dùng `gpt-3.5-turbo-16k` vốn rất nhạy cảm với thiên kiến vị trí (position bias) và kém hiệu chuẩn điểm trực tiếp (nên GPT Ranking gốc chỉ đạt `0,40–0,54`, ngang đoán mò). Khi thay bằng mô hình thế hệ mới `{m['judge_llm']}` (120B tham số có suy luận), khả năng so sánh trực tiếp cặp câu trả lời trong cùng một cửa sổ ngữ cảnh của GPT Ranking mạnh lên vượt bậc. Tuy nhiên, RAGAS vẫn giữ giá trị cốt lõi không thể thay thế trong HTTT là **khả năng giải trình mức mệnh đề (explainability)** và chấm điểm tuyệt đối cho **từng câu trả lời đơn lẻ** trong môi trường vận hành thực tế (nơi không có sẵn 2 ứng viên để xếp hạng bắt cặp).

3. **Hỏi: Tại sao khi cài đặt Answer Relevance, em không gộp prompt bảo LLM sinh luôn 3 câu hỏi khác nhau trong 1 lần gọi để tiết kiệm gấp 3 lần API?**
   - *Trả lời:* Vì từ khóa `"different"` trong prompt gộp (`"Write 3 different possible questions"`) buộc LLM sau khi sinh câu hỏi chính ở lượt 1 phải cố đào bới các chi tiết phụ ở lượt 2 và 3 để không trùng lặp, làm điểm Cosine trung bình của câu trả lời đầy đủ bị kéo tụt xuống bất công. Em đã chứng minh định lượng điều này bằng thực nghiệm đối chứng trên `{ss['ar_prompt_ablation']}` mẫu ở Mục 3.3 (`run_ar_prompt_ablation.py`), và cài đặt chuẩn xác công thức gốc: gọi **độc lập `n=3` lần** ở `temperature=0.5`.

4. **Hỏi: Vì sao khi chạy thư viện `ragas==0.4.4` qua Groq API phải truyền `strictness=1`?**
   - *Trả lời:* Trong mã nguồn `ragas`, tham số `strictness` được truyền thẳng vào tham số `n` (số completion sinh song song trong 1 request) của API tương thích OpenAI. Groq API hiện giới hạn cứng `n=1` (nếu `strictness=3` mặc định sẽ báo lỗi `400 'n' : number must be at most 1`). Đây là hạn chế kiến trúc của thư viện `ragas` khi giả định mọi nhà cung cấp đều hỗ trợ `n > 1` như OpenAI.

5. **Hỏi: Sự khác biệt lớn nhất giữa công thức Answer Relevance trên bài báo EACL 2024 và thư viện `ragas==0.4.4` hiện hành là gì?**
   - *Trả lời:* Ở bài báo gốc (Công thức 1, trang 152), AR chỉ tính trung bình Cosine giữa câu hỏi gốc và các câu hỏi sinh ngược. Còn trong `ragas==0.4.4` (`_answer_relevance.py` dòng 127), công thức bị đổi thành `cosine_sim.mean() * int(not all_noncommittal)`. Nếu câu trả lời mang tính né tránh (như nhiều câu `poor_answer` trong `WikiEval` có câu *"have not been provided"*), `ragas` phạt `noncommittal=1` làm điểm AR sập thẳng về `0,00`.

6. **Hỏi: Tại sao ở Khối 2 em phải dùng 2 mô hình khác nhau (`{m['generator_llm']}` để sinh và `{m['judge_llm']}` để chấm)?**
   - *Trả lời:* Để loại bỏ **thiên vị tự chấm (self-preference / narcissistic bias)** — hiện tượng một LLM thường chấm điểm ưu ái cho văn phong và suy luận do chính nó sinh ra. Việc dùng `{m['generator_llm']}` (họ Qwen 27B, giỏi tiếng Việt tự nhiên) làm mô hình sinh và `{m['judge_llm']}` (họ GPT-OSS 120B lớn hơn gấp hơn 4 lần, khác nhà phát triển) làm giám khảo đảm bảo tính khách quan kiểm toán độc lập trong HTTT.

7. **Hỏi: File `Quy-che-DTDH-3626.pdf` gặp vấn đề gì khi đưa vào RAG thông thường và em đã xử lý thế nào?**
   - *Trả lời:* Đây là văn bản hành chính đóng dấu đỏ `"SAO Y"` thực tế của ĐHQGHN: `pymupdf.get_text()` chỉ đọc được đúng `{doc_info['native_pdf_text_chars']}` ký tự chữ ký số ở góc trang 1, còn toàn bộ 53 trang nội dung là ảnh quét có con dấu mộc đỏ đè lên chữ. Em thiết kế cổng kiểm tra mật độ ký tự tự động: khi phát hiện `< 150` ký tự/trang, hệ thống tự động lọc phổ màu đỏ của con dấu trên không gian RGB trước khi chạy `Tesseract 5.5` (`vie.traineddata` chuẩn LSTM, 300 DPI), thu hồi sạch `{doc_info['total_ocr_chars_all_pages']:,}` ký tự và tách trọn vẹn **51/51 Điều**.

8. **Hỏi: Tại sao khi sinh bộ câu hỏi kiểm thử Khối 2, em phải bỏ trang 1 của file PDF?**
   - *Trả lời:* Trang 1 là **Quyết định hành chính ban hành quy chế** (cũng đánh số *Điều 1, Điều 2, Điều 3* về hiệu lực và trách nhiệm thi hành của Chánh Văn phòng), trong khi nội dung nghiệp vụ của Quy chế đào tạo thực sự bắt đầu từ Trang 2 (*Chương I – Điều 1. Phạm vi điều chỉnh*). Nếu không lọc bỏ Trang 1 và phần chữ ký/nơi nhận cuối văn bản, bộ sinh câu hỏi sẽ lấy nhầm thủ tục hành chính thay vì quy định nghiệp vụ cốt lõi.

9. **Hỏi: Độ đo RAGAS có điểm mù nào khiến em phải tự bổ sung chỉ báo `Source Coverage` ở Khối 2?**
   - *Trả lời:* Cả 3 độ đo của RAGAS đều là *reference-free* và chỉ nhìn vào đoạn ngữ cảnh `c(q)` đã truy xuất được chứ không biết kho tri thức gốc còn có gì khác. Nếu bộ truy xuất lấy nhầm điều khoản (`Source Miss`) và mô hình sinh thành thật trả lời *"Ngữ cảnh không có thông tin"*, Faithfulness có thể vẫn cao vì mô hình không bịa, nhưng người dùng không nhận được thông tin vốn có sẵn trong Quy chế! Chỉ báo `Source Coverage` đo trực tiếp mức độ bắt trúng điều khoản và từ khóa nguồn hoàn toàn độc lập với LLM, giúp tách bạch lỗi ở **Khối Truy xuất** với lỗi ở **Khối Sinh**.

10. **Hỏi: Tại sao em đưa thêm 3 câu hỏi "bẫy" ngoài phạm vi văn bản (Negative Questions) vào Khối 2?**
    - *Trả lời:* Trong thực tế vận hành tại trường đại học, sinh viên rất hay hỏi những thứ nằm ở văn bản khác (như mức thu tiền học phí từng tín chỉ hay tiền thưởng giải Olympic). Với những câu này, một HTTT an toàn **phải từ chối trả lời (`SAFE_ABSTENTION`)** chứ không được dùng tri thức tiền huấn luyện để đoán mò (`HALLUCINATION_ON_UNANSWERABLE`). Nếu dùng chung tiêu chuẩn với câu hỏi thường thì câu từ chối sẽ bị phạt oan ở điểm AR; tách riêng nhóm câu hỏi âm tính giúp đánh giá chính xác năng lực quản trị rủi ro của hệ thống.

11. **Hỏi: Vì sao ở Hình 1 (JSON vs. Native), em chạy ở `temperature = 0.3` thay vì `temperature = 0.0`?**
    - *Trả lời:* Ở `temperature = 0.0` (greedy decoding), cùng một đầu vào gần như luôn cho ra chuỗi token y hệt nhau ở cả hai chế độ, tạo ra **hiệu ứng trần giả tạo ($r \\approx 1,00$)** che khuất sự bất ổn định của văn bản tự do. Đặt `temperature = 0.3` mô phỏng đúng phương sai ngẫu nhiên thực tế của LLM và bóc tách rõ ưu thế của định dạng JSON về độ ổn định điểm số cũng như triệt tiêu lỗi phân tích cú pháp (parse error).

12. **Hỏi: Tại sao kiểm định thống kê ở Chương 4 dùng kiểm định phi tham số Wilcoxon ghép cặp thay vì kiểm định $t$-test?**
    - *Trả lời:* Điểm Faithfulness, Context Relevance và Source Coverage bị chặn trong đoạn $[0, 1]$ và có phân bố lệch mạnh (nhiều điểm đạt trần `1,00`), vi phạm giả định phân phối chuẩn của kiểm định $t$-test tham số. Kiểm định dấu hạng **Wilcoxon ghép cặp (Paired Wilcoxon signed-rank test)** trên từng cặp câu hỏi `(A_baseline, B_improved)` không đòi hỏi phân phối chuẩn và có hiệu lực thống kê chuẩn mực trên cỡ mẫu `22` câu hỏi nghiệp vụ.

13. **Hỏi: Vì sao công thức khuyến nghị cấu hình ở Khối 2 đặt trọng số `0,50·Faithfulness + 0,25·AR + 0,25·CR`?**
    - *Trả lời:* Đối với văn bản quy chế pháp quy trong tổ chức (như điều kiện buộc thôi học, xét tốt nghiệp), rủi ro thông tin sai sự thật (ảo giác — vi phạm Faithfulness) gây hậu quả nghiêm trọng hơn nhiều so với việc ngữ cảnh hơi dài (CR thấp) hay diễn đạt hơi dư ý (AR giảm nhẹ). Do đó trọng số quản trị HTTT ưu tiên `50%` cho tính trung thực và chia đều `25%` cho hai chiều còn lại.

14. **Hỏi: Tại sao Mục 4.5 phải xuất `human_audit.csv` để đối chiếu nhãn người chấm thay vì tin hoàn toàn vào bộ chẩn đoán tự động?**
    - *Trả lời:* Nếu dùng chính điểm RAGAS để gắn cờ lỗi rồi tự kết luận bộ gắn cờ đúng 100% thì sẽ rơi vào ngụy biện **tự đánh giá khép kín (circular validation)**. Đối chiếu độc lập với nhãn kiểm định thủ công trên từng câu trả lời thật giúp đo được tường minh **Precision / Recall** của bộ chẩn đoán và phát hiện trung thực cả những ca dương tính giả / âm tính giả.
"""
    out_path = ROOT_DIR / "DEMO_CHEATSHEET.md"
    out_path.write_text(content, encoding="utf-8")
    return out_path


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    p = generate_cheatsheet()
    print(f"Generated {p}")
