# DEMO_CHEATSHEET.md — Cẩm nang Bảo vệ & Demo 1-1 Trực tiếp trên Máy
**Học phần:** Cơ sở các hệ thống thông tin (`2627I_INT3201_3`)  
**Sinh viên:** Nguyễn Đình Thanh Bình | **MSSV:** `24022617` | **Khóa/Ngành:** K69 – Ngành Hệ thống thông tin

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
   - **Tab 1 (Tổng quan & Khuyến nghị):** Chỉ vào thẻ KPI cho thấy cấu hình `B_improved` (Hybrid BM25+Dense RRF + Rerank, `chunk=500`, `top_k=3`) đạt điểm tổng hợp trọng số **0.739** so với **0.628** của `A_baseline` ($p = 0.001673$ theo kiểm định Wilcoxon ghép cặp), đồng thời **tiết kiệm 66.2% token ngữ cảnh đầu vào**.
   - **Tab 2 (Soi chi tiết từng câu):** Chọn 1 câu đa điều khoản (ví dụ `Q_MULTI_01` hoặc `Q_MULTI_02`) để mở rộng danh sách **từng mệnh đề nguyên tử `S1, S2...` kèm phán quyết `Yes/No`**, **3 câu hỏi sinh ngược kèm điểm Cosine**, và **các đoạn `Điều X` trích xuất**. Sau đó chọn `Q_NEG_01` (câu hỏi bẫy hỏi đơn giá học phí tiền đồng/tín chỉ) để cho thấy hệ thống gắn nhãn `SAFE_ABSTENTION` (Từ chối an toàn).
   - **Tab 3 (Kiểm định Thủ công Mục 4.5):** Trình chiếu bảng `human_audit.csv` đối chiếu tự động vs. người chấm (Precision = **90.5%**, Recall = **90.5%**).
2. **Chế độ 2 — Hỏi đáp & Chấm trực tiếp 1 câu (Live Query Mode):**
   - Chuyển radio ở thanh bên trái sang **"2. Hỏi đáp & Chấm trực tiếp 1 câu"**, mời trợ giảng gõ trực tiếp bất kỳ câu hỏi nào về Quy chế đào tạo ĐHQGHN (hoặc một câu ngoài phạm vi để thử bẫy ảo giác) và bấm chạy thời gian thực.

---

## PHẦN 2. SƠ ĐỒ GIẢI THÍCH MÃ NGUỒN TỪNG FILE (KHI TRỢ GIẢNG HỎI TỪNG DÒNG CODE)

| Nhóm Module | File cốt lõi | Chức năng & Điểm nhấn kỹ thuật cần chỉ ra khi mở code |
| :--- | :--- | :--- |
| **Lõi dùng chung (`src/`)** | `src/llm_client.py` | Đọc `.env` với `utf-8-sig` khử BOM Windows; đặt `reasoning_effort="low"` cho `openai/gpt-oss-120b`; lọc thẻ `<think>`; phân biệt lỗi 429 theo phút (TPM -> tự đợi) và hết hạn mức ngày (TPD -> lưu checkpoint sạch và dừng an toàn). |
| | `src/paper_metrics.py` | Cài đặt nguyên bản 3 công thức EACL 2024: `eval_faithfulness` (tách statement + verify `Yes/No`), `eval_answer_relevance` (**gọi độc lập `n=3` lần ở `temp=0.5`**, tuyệt đối không dùng chữ `"different"`), `eval_context_relevance`, cùng `eval_gpt_score` và `eval_gpt_ranking` (tráo vị trí ngẫu nhiên với `seed=42`). |
| | `src/stats_utils.py` | Phá hòa ngẫu nhiên có seed & tính hòa = `0,5`; Bootstrap phi tham số `2.000` lượt (KTC 95%); kiểm định ghép cặp `scipy.stats.wilcoxon`. |
| **Khối 1 (`block1_reproduce/`)** | `preprocess_wikieval.py` | Phát hiện lỗi dữ liệu gốc `WikiEval`: `50/50` dòng `question` có tiền tố `"Question:"`, `50/50` dòng `answer` chuẩn có `"Answer:"` nhưng `ungrounded_answer` chỉ `1/50` và `poor_answer` là `0/50` — nếu không làm sạch sẽ gây rò rỉ nhãn giả tạo cho GPT Ranking! |
| | `run_table4.py` | Chạy đủ `N=50` mẫu với 1 giám khảo duy nhất (`openai/gpt-oss-120b`), flush từng dòng vào `table4_per_sample.csv` + lưu toàn bộ câu hỏi sinh ngược vào `table4_traces.jsonl`. |
| | `run_embedding_ablation.py` | Tái sử dụng đúng tập câu hỏi sinh ngược của `50` mẫu (0 API call), đối sánh 3 mô hình embedding chạy CPU: `all-MiniLM-L6-v2`, `all-mpnet-base-v2`, `paraphrase-multilingual-MiniLM-L12-v2`. |
| | `run_ragas_library_compare.py` | Chạy thư viện `ragas==0.4.4` với `strictness=1` (tránh lỗi Groq `400 n<=1`), chứng minh sự khác biệt do biến phạt né tránh `noncommittal` ở `_answer_relevance.py` dòng 127. |
| | `run_figure1_consistency.py` | Chạy `50` câu trả lời (`25` mẫu chuẩn + không căn cứ) × 2 lượt × 2 chế độ JSON/Native ở `temperature=0.3` để đánh giá khách quan không bị hiệu ứng trần. |
| **Khối 2 (`block2_pipeline/`)** | `ingest.py` | Phát hiện PDF scan `"SAO Y"` (`Quy-che-DTDH-3626.pdf` chỉ có `70` ký tự chữ ký số), khử con dấu đỏ hành chính trên kênh RGB rồi chạy OCR `Tesseract 5.5` tiếng Việt (`95,300` ký tự, tách đúng **51/51 Điều** = `92,969` ký tự). |
| | `rag_runner.py` | `A_baseline` (Dense thuần `1200/150/k=5`) đối đầu `B_improved` (Hybrid BM25 tiếng Việt + Dense gộp bằng RRF $k=60$ + Reranking mức câu `500/100/k=3`), sinh câu trả lời bằng `qwen/qwen3.8-27b`. |
| | `evaluator_diagnostics.py` | Tính `Source Coverage` độc lập LLM + Cây luật chẩn đoán nguyên nhân gốc (bắt cả câu bẫy âm tính `SAFE_ABSTENTION` vs `HALLUCINATION_ON_UNANSWERABLE`) + Khuyến nghị trọng số `0,50 / 0,25 / 0,25`. |

---

## PHẦN 3. TÓM TẮT SỐ LIỆU THỰC NGHIỆM CỐT LÕI CẦN NHỚ

1. **Bảng 4 tái lập (`N=50`, Giám khảo `openai/gpt-oss-120b`, phá hòa ngẫu nhiên seed=42):**
   - **RAGAS:** Faithfulness = **0.96** (gốc `0,95`), Answer Relevance = **0.48** (gốc `0,78`), Context Relevance = **0.90** (gốc `0,70`).
   - **GPT Score:** Faithfulness = **0.98** (gốc `0,72`), Answer Relevance = **0.94** (gốc `0,52`), Context Relevance = **0.74** (gốc `0,63`).
   - **GPT Ranking:** Faithfulness = **1.00** (gốc `0,54`), Answer Relevance = **0.98** (gốc `0,40`), Context Relevance = **0.68** (gốc `0,52`).
2. **Hình 1 tái lập (`N=50` câu trả lời ở `temp=0.3`):**
   - **JSON Mode:** Pearson $r = 0.989$, $\\text{MAE} = 0.025$, Lỗi parse = `2/100`.
   - **Native Mode:** Pearson $r = 0.979$, $\\text{MAE} = 0.030$, Lỗi parse = `1/100`.
3. **Khối 2 trên Quy chế ĐHQGHN (`N=25` câu = `22` trong phạm vi + `3` câu bẫy âm tính):**
   - `A_baseline`: F = **0.862**, AR = **0.770**, CR = **0.096**, SC = **0.868**, Điểm trọng số = **0.628**.
   - `B_improved`: F = **0.895**, AR = **0.851**, CR = **0.305**, SC = **0.827**, Điểm trọng số = **0.739** (Wilcoxon $p = 0.001673$).

---

## PHẦN 4. BỘ 14 CÂU HỎI XOÁY HAY GẶP KHI BẢO VỆ 1-1 & GỢI Ý TRẢ LỜI GỌN, TRÚNG ĐÍCH

1. **Hỏi: Vì sao đề tài đánh giá RAG lại thuộc môn Cơ sở các Hệ thống thông tin chứ không phải môn Xử lý ngôn ngữ tự nhiên?**
   - *Trả lời:* Trong HTTT hiện đại, RAG đóng vai trò hệ thống cung cấp thông tin hỗ trợ tác nghiệp và ra quyết định (DSS/KMS). Em không huấn luyện mô hình ngôn ngữ mới mà giải quyết bài toán **Quản trị Chất lượng Thông tin (Information Quality)** theo khung Wang & Strong (1996) và DeLone & McLean (2003): làm sao đo lường tự động tính xác thực (Faithfulness), tính liên quan (Answer Relevance), tính súc tích (Context Relevance), kiểm soát rủi ro ảo giác và tối ưu chi phí vận hành (token/độ trễ) trước khi đưa hệ thống vào tổ chức.

2. **Hỏi: Tại sao kết quả GPT Score và GPT Ranking trong thực nghiệm tái lập lại tăng mạnh so với bài báo gốc năm 2024 (thậm chí tiệm cận hoặc vượt RAGAS ở một số chiều)?**
   - *Trả lời:* Bài báo gốc năm 2023–2024 dùng `gpt-3.5-turbo-16k` vốn rất nhạy cảm với thiên kiến vị trí (position bias) và kém hiệu chuẩn điểm trực tiếp (nên GPT Ranking gốc chỉ đạt `0,40–0,54`, ngang đoán mò). Khi thay bằng mô hình thế hệ mới `openai/gpt-oss-120b` (120B tham số có suy luận), khả năng so sánh trực tiếp cặp câu trả lời trong cùng một cửa sổ ngữ cảnh của GPT Ranking mạnh lên vượt bậc. Tuy nhiên, RAGAS vẫn giữ giá trị cốt lõi không thể thay thế trong HTTT là **khả năng giải trình mức mệnh đề (explainability)** và chấm điểm tuyệt đối cho **từng câu trả lời đơn lẻ** trong môi trường vận hành thực tế (nơi không có sẵn 2 ứng viên để xếp hạng bắt cặp).

3. **Hỏi: Tại sao khi cài đặt Answer Relevance, em không gộp prompt bảo LLM sinh luôn 3 câu hỏi khác nhau trong 1 lần gọi để tiết kiệm gấp 3 lần API?**
   - *Trả lời:* Vì từ khóa `"different"` trong prompt gộp (`"Write 3 different possible questions"`) buộc LLM sau khi sinh câu hỏi chính ở lượt 1 phải cố đào bới các chi tiết phụ ở lượt 2 và 3 để không trùng lặp, làm điểm Cosine trung bình của câu trả lời đầy đủ bị kéo tụt xuống bất công. Em đã chứng minh định lượng điều này bằng thực nghiệm đối chứng trên `20` mẫu ở Mục 3.3 (`run_ar_prompt_ablation.py`), và cài đặt chuẩn xác công thức gốc: gọi **độc lập `n=3` lần** ở `temperature=0.5`.

4. **Hỏi: Vì sao khi chạy thư viện `ragas==0.4.4` qua Groq API phải truyền `strictness=1`?**
   - *Trả lời:* Trong mã nguồn `ragas`, tham số `strictness` được truyền thẳng vào tham số `n` (số completion sinh song song trong 1 request) của API tương thích OpenAI. Groq API hiện giới hạn cứng `n=1` (nếu `strictness=3` mặc định sẽ báo lỗi `400 'n' : number must be at most 1`). Đây là hạn chế kiến trúc của thư viện `ragas` khi giả định mọi nhà cung cấp đều hỗ trợ `n > 1` như OpenAI.

5. **Hỏi: Sự khác biệt lớn nhất giữa công thức Answer Relevance trên bài báo EACL 2024 và thư viện `ragas==0.4.4` hiện hành là gì?**
   - *Trả lời:* Ở bài báo gốc (Công thức 1, trang 152), AR chỉ tính trung bình Cosine giữa câu hỏi gốc và các câu hỏi sinh ngược. Còn trong `ragas==0.4.4` (`_answer_relevance.py` dòng 127), công thức bị đổi thành `cosine_sim.mean() * int(not all_noncommittal)`. Nếu câu trả lời mang tính né tránh (như nhiều câu `poor_answer` trong `WikiEval` có câu *"have not been provided"*), `ragas` phạt `noncommittal=1` làm điểm AR sập thẳng về `0,00`.

6. **Hỏi: Tại sao ở Khối 2 em phải dùng 2 mô hình khác nhau (`qwen/qwen3.8-27b` để sinh và `openai/gpt-oss-120b` để chấm)?**
   - *Trả lời:* Để loại bỏ **thiên vị tự chấm (self-preference / narcissistic bias)** — hiện tượng một LLM thường chấm điểm ưu ái cho văn phong và suy luận do chính nó sinh ra. Việc dùng `qwen/qwen3.8-27b` (họ Qwen 27B, giỏi tiếng Việt tự nhiên) làm mô hình sinh và `openai/gpt-oss-120b` (họ GPT-OSS 120B lớn hơn gấp hơn 4 lần, khác nhà phát triển) làm giám khảo đảm bảo tính khách quan kiểm toán độc lập trong HTTT.

7. **Hỏi: File `Quy-che-DTDH-3626.pdf` gặp vấn đề gì khi đưa vào RAG thông thường và em đã xử lý thế nào?**
   - *Trả lời:* Đây là văn bản hành chính đóng dấu đỏ `"SAO Y"` thực tế của ĐHQGHN: `pymupdf.get_text()` chỉ đọc được đúng `70` ký tự chữ ký số ở góc trang 1, còn toàn bộ 53 trang nội dung là ảnh quét có con dấu mộc đỏ đè lên chữ. Em thiết kế cổng kiểm tra mật độ ký tự tự động: khi phát hiện `< 150` ký tự/trang, hệ thống tự động lọc phổ màu đỏ của con dấu trên không gian RGB trước khi chạy `Tesseract 5.5` (`vie.traineddata` chuẩn LSTM, 300 DPI), thu hồi sạch `95,300` ký tự và tách trọn vẹn **51/51 Điều**.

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
