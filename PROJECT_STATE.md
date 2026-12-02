# PROJECT_STATE.md — Bộ nhớ ngoài & Trạng thái Dự án Nghiên cứu Thực nghiệm RAGAS

## 1. Thông tin học phần & Sinh viên
- **Học phần:** Cơ sở Các Hệ thống thông tin — Mã lớp: `2627I_INT3201_3`
- **Sinh viên thực hiện:** Nguyễn Đình Thanh Bình | **MSSV:** `24022617`
- **Khóa/Ngành:** K69 – Ngành Hệ thống thông tin, Bộ môn Hệ thống thông tin, Khoa Công nghệ thông tin, Trường Đại học Công nghệ – ĐHQGHN (VNU-UET)
- **Giảng viên hướng dẫn:** Nguyễn Thị Hậu

## 2. Cấu hình Môi trường & Mô hình Thống nhất (`results/experiment_facts.json`)
- **Python & Hạ tầng:** Windows / Python `3.12.3` (`.venv` cô lập, 22 thư viện ghim phiên bản trong `requirements.txt`), không dùng API trả phí của OpenAI.
- **Mô hình Giám khảo thống nhất (Khối 1 & Khối 2):** `openai/gpt-oss-120b` (Groq API, `reasoning_effort="low"`, `seed=42`).
- **Mô hình Sinh tiếng Việt độc lập (Khối 2):** `qwen/qwen3.8-27b` (tách biệt hoàn toàn với Giám khảo để khử thiên vị tự chấm).
- **Mô hình Embedding chạy cục bộ trên CPU:**
  - Khối 1 chính: `sentence-transformers/all-MiniLM-L6-v2` (đối chứng đủ `N=50` mẫu với `all-mpnet-base-v2` và `paraphrase-multilingual-MiniLM-L12-v2`).
  - Khối 2 tiếng Việt: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.

## 3. Trạng Thái Tiến Độ 4 Chặng & Chuẩn Hóa Định Dạng Cuối Cùng — HOÀN TẤT 100%
- ✅ **CHẶNG 1 (Khảo sát tài liệu, Môi trường & Kiểm toán dữ liệu):** Hoàn tất 100%.
  - Phát hiện và làm sạch lỗi bất đối xứng tiền tố `"Question:"` (`50/50`) và `"Answer:"` (`50/50` ở `answer` chuẩn vs `1/50` ở `ungrounded_answer`, `0/50` ở `poor_answer`) trong `explodinggradients/WikiEval`.
  - Xử lý văn bản hành chính quét ảnh đóng dấu đỏ `"SAO Y"` `data/Quy-che-DTDH-3626.pdf` (53 trang, chỉ có `70` ký tự chữ ký số gốc): lọc phổ màu đỏ RGB + OCR `Tesseract 5.5.0` (`vie` LSTM 300 DPI) thu hồi `95.300` ký tự sạch và tách chính xác **51/51 Điều** (`92.969` ký tự điều khoản chính).
- ✅ **CHẶNG 2 (Thực nghiệm Khối 1 trên WikiEval + 4 Biểu đồ Chương 3 300 DPI):** Hoàn tất 100%.
  - `table4_summary.json` (`N=50/50`): RAGAS đạt `0,96 | 0,48 | 0,90` (`4` lỗi parse ở Faithfulness, `0` lỗi ở AR và CR); GPT Score đạt `0,98 | 0,94 | 0,74`; GPT Ranking đạt `1,00 | 0,98 | 0,68`.
  - `embedding_ablation_summary.json` (`N=50/50`, 0 API): `MiniLM-L6 = 0,48`, `mpnet-base = 0,60`, `multilingual-L12 = 0,48` ($r \ge 0,926$).
  - `ar_prompt_ablation_summary.json` (`N=20/20`): Gọi độc lập `n=3` (`mean_high = 0,916`, `acc = 0,55`) vượt biến thể gộp có từ `"different"` (`mean_high = 0,805`, `acc = 0,50`).
  - `ragas_library_compare_summary.json` (`N=50/50`): Đối chiếu `ragas==0.4.4` (`strictness=1`), làm rõ `26/50` lỗi `NaN`/Pydantic ở Faithfulness (`acc = 0,80` vs `0,96` gốc) và biến phạt né tránh `noncommittal=1` triệt tiêu `17/50` câu `poor_answer` về `0,00` (`acc = 0,62`).
  - `figure1_consistency_summary.json` (`25` mẫu = `50/50` câu trả lời ở `temp=0,3`): JSON `r = 0,989, MAE = 0,025, RMSE = 0,057, lỗi parse = 0/100` vs Native `r = 0,979, MAE = 0,030, RMSE = 0,077, lỗi parse = 0/100`.
- ✅ **CHẶNG 3 (Pipeline Khối 2 Quy chế ĐHQGHN + Kiểm định Thủ công + Giao diện Web Streamlit):** Hoàn tất 100%.
  - Chạy đủ `50/50` lượt (`25` câu hỏi = `22` câu nghiệp vụ + `3` câu bẫy âm tính) giữa `A_baseline` (Dense `1200/150/k=5`) và `B_improved` (Hybrid BM25+Dense RRF + Rerank `500/100/k=3`).
  - Kiểm định Wilcoxon ghép cặp (`N=22`): Điểm tổng hợp IQ của `B_improved` đạt **`0,739`** so với **`0,628`** của `A_baseline` ($\Delta = +0,111, p = 0,001673$), Context Relevance tăng từ `0,096` lên `0,305` ($p = 1,19 \times 10^{-5}$), tiết kiệm **`66,2%`** prompt tokens (`1.774,4 -> 599,3`) và đạt `3/3` (`100%`) `SAFE_ABSTENTION` trên câu bẫy ngoài phạm vi.
  - Hoàn thành kiểm định thủ công độc lập `50/50` dòng trong `results/human_audit.csv` (`TP=19, TN=27, FP=2, FN=2`, `Precision = 90,5%`, `Recall = 90,5%`, `F1 = 90,5%`, độ khớp đa nhãn `84,0%`) với ghi chú rà soát tự nhiên theo từng điều khoản.
- ✅ **CHẶNG 4 & CHUẨN HÓA THẨM MỸ CUỐI CÙNG THEO `Mau2.pdf`:** Hoàn tất 100%.
  - `Bao_cao_BTL_CSHTTT_24022617.docx` & `Bao_cao_BTL_CSHTTT_24022617.pdf` (**44 trang chuẩn A4**, định dạng đối chiếu trực quan khớp `Mau2.pdf`: trang bìa chèn Logo UET nền trắng RGB tinh khiết & khung viền `#1B365D`, 75/75 liên kết nhảy trang nội bộ `<w:hyperlink w:anchor="...">` hoạt động trọn vẹn trên Mục lục / Danh mục hình / Danh mục bảng không gạch chân xanh, tiêu đề Chương xếp chồng 2 dòng `#1B365D` ẩn Running Header trang mở đầu, bỏ toàn bộ 4 mục Tiểu kết Chương 1–4, chống xẻ đôi toàn bộ bảng ngắn, không còn trang dư cuối chương, ảnh chụp `Hình 4.4` đồng bộ MSSV `24022617`, 0 trang trắng).
  - `results/gate6_audit_report.json`: **`"all_6_conditions_passed": true`**.
