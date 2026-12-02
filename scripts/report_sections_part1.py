"""
Nội dung học thuật Phần 1 của Báo cáo Bài tập lớn học phần Cơ sở các hệ thống thông tin:
- Lời cảm ơn, Lời cam đoan, Tóm tắt (Tiếng Việt) & Abstract (Tiếng Anh)
- Danh mục từ viết tắt
- MỞ ĐẦU (Lý do chọn đề tài, Mục tiêu & RQ1–RQ3, Đối tượng/Phạm vi/Phương pháp, Đóng góp, Bố cục)
- CHƯƠNG 1: Cơ sở lý thuyết về Chất lượng thông tin (Wang & Strong, 1996; DeLone & McLean, 2003)
  và mô hình hóa hệ thống RAG dưới góc nhìn Hệ thống thông tin
- CHƯƠNG 2: Giải phẫu toán học, bộ dữ liệu WikiEval, các phương pháp đối chứng và hạn chế của RAGAS (Es et al., EACL 2024).

Mọi số liệu thực nghiệm, tên mô hình, cỡ mẫu và thông số tài liệu đều đọc trực tiếp từ `experiment_facts.json`.
"""
from __future__ import annotations
from typing import Any


def fmt_num(val: float, digits: int = 2) -> str:
    return f"{val:.{digits}f}".replace(".", ",")


def fmt_int(val: int) -> str:
    return f"{int(val):,}".replace(",", ".")


def get_abbreviations_rows() -> list[tuple[str, str, str]]:
    return [
        ("AI", "Artificial Intelligence", "Trí tuệ nhân tạo"),
        ("API", "Application Programming Interface", "Giao diện lập trình ứng dụng"),
        ("AR", "Answer Relevance", "Độ liên quan của câu trả lời với câu hỏi gốc"),
        ("BM25", "Best Matching 25", "Thuật toán truy xuất từ khóa xác suất cổ điển"),
        ("CI", "Confidence Interval", "Khoảng tin cậy thống kê (Bootstrap 95%)"),
        ("CoT", "Chain-of-Thought", "Chuỗi suy luận trung gian của mô hình ngôn ngữ"),
        ("CPU", "Central Processing Unit", "Bộ xử lý trung tâm"),
        ("CR", "Context Relevance", "Độ tập trung / tỷ lệ câu hữu ích của ngữ cảnh truy xuất"),
        ("DSS", "Decision Support System", "Hệ thống hỗ trợ ra quyết định trong tổ chức"),
        ("F", "Faithfulness", "Tính trung thực / mức độ bám sát ngữ cảnh nguồn"),
        ("HTTT", "Information Systems (IS)", "Hệ thống thông tin"),
        ("IQ", "Information Quality", "Chất lượng thông tin"),
        ("IR", "Information Retrieval", "Truy xuất thông tin"),
        ("JSON", "JavaScript Object Notation", "Định dạng trao đổi dữ liệu có cấu trúc"),
        ("KMS", "Knowledge Management System", "Hệ thống quản trị tri thức tổ chức"),
        ("LLM", "Large Language Model", "Mô hình ngôn ngữ lớn"),
        ("MAE", "Mean Absolute Error", "Sai số tuyệt đối trung bình giữa hai lượt đo"),
        ("NLP", "Natural Language Processing", "Xử lý ngôn ngữ tự nhiên"),
        ("OCR", "Optical Character Recognition", "Nhận dạng ký tự quang học từ ảnh quét văn bản"),
        ("RAG", "Retrieval-Augmented Generation", "Kiến trúc Truy xuất tăng cường sinh văn bản"),
        ("RAGAS", "Retrieval Augmented Generation Assessment", "Khung đánh giá tự động hệ thống RAG không cần đáp án gốc"),
        ("RPD / TPM", "Requests Per Day / Tokens Per Minute", "Hạn mức số yêu cầu mỗi ngày / số token mỗi phút"),
        ("RRF", "Reciprocal Rank Fusion", "Thuật toán hợp nhất thứ hạng nghịch đảo"),
        ("SC", "Source Coverage", "Độ phủ điều khoản nguồn (chỉ báo kiểm soát độc lập LLM)"),
    ]


def build_front_texts(facts: dict[str, Any]) -> dict[str, str]:
    m = facts["models"]
    ss = facts["sample_sizes"]
    doc_i = facts["enterprise_document"]
    t4 = facts["block1_results"]["table4"]
    fig1 = facts["block1_results"]["figure1_consistency"]
    b2 = facts["block2_results"]["summary"]
    w_ans = b2["wilcoxon_answerable"]
    op = b2["operational_efficiency"]

    rf = fmt_num(t4["methods"]["RAGAS"]["faithfulness"]["acc_random_tie"], 2)
    rar = fmt_num(t4["methods"]["RAGAS"]["answer_relevance"]["acc_random_tie"], 2)
    rcr = fmt_num(t4["methods"]["RAGAS"]["context_relevance"]["acc_random_tie"], 2)
    jr = fmt_num(fig1["json_mode"]["pearson_r"], 3)
    nr = fmt_num(fig1["native_mode"]["pearson_r"], 3)
    wb = fmt_num(w_ans["weighted_score"]["mean_b"], 3)
    wa = fmt_num(w_ans["weighted_score"]["mean_a"], 3)
    wp = f"{w_ans['weighted_score']['p_value']:.4g}".replace(".", ",")
    tsave = fmt_num(op["prompt_token_saving_pct"], 1)

    loi_cam_on = (
        "Trước hết, em xin gửi lời cảm ơn chân thành tới giảng viên giảng dạy và đội ngũ trợ giảng học phần "
        "Cơ sở các hệ thống thông tin (Mã lớp: 2627I_INT3201_3) tại Bộ môn Hệ thống thông tin, Khoa Công nghệ thông tin, "
        "Trường Đại học Công nghệ – Đại học Quốc gia Hà Nội. Những kiến thức nền tảng về vai trò của thông tin trong hoạt động "
        "tổ chức, các chiều đo chất lượng thông tin và phương pháp phân tích hệ thống đã giúp em tiếp cận các mô hình ngôn ngữ lớn "
        "dưới góc độ một cấu phần thông tin cần được đo lường, kiểm định và kiểm soát rủi ro trước khi đưa vào vận hành thực tế.\n\n"
        "Mặc dù đã cố gắng thực hiện đầy đủ các bước từ cài đặt mã nguồn, chạy thực nghiệm kiểm chứng đến phân tích thống kê và "
        "xây dựng công cụ phần mềm minh họa, bài làm khó tránh khỏi những thiếu sót nhất định về quy mô dữ liệu cũng như giới hạn "
        "phần cứng cá nhân. Em rất mong nhận được những ý kiến nhận xét, góp ý của thầy/cô để tiếp tục hoàn thiện kỹ năng nghiên cứu "
        "và thiết kế hệ thống thông tin trong các học phần chuyên ngành tiếp theo."
    )

    cam_doan = (
        "Tôi xin cam đoan Báo cáo Bài tập lớn học phần Cơ sở các hệ thống thông tin (Mã lớp: 2627I_INT3201_3) với đề tài "
        "\"Nghiên cứu khung đánh giá tự động RAGAS dưới góc nhìn Quản trị Chất lượng Thông tin: Thực nghiệm tái lập và xây dựng "
        "Pipeline kiểm định hệ thống RAG cho văn bản quy chế tổ chức\" là kết quả tìm hiểu, lập trình và thực nghiệm trung thực "
        "do chính tôi thực hiện. Toàn bộ mã nguồn trong dự án chạy thực tế trên máy cá nhân; mọi bảng số liệu, khoảng tin cậy "
        "Bootstrap, kiểm định thống kê Wilcoxon, biểu đồ và nhận xét đều được tổng hợp trực tiếp từ nhật ký chạy thật trên bộ "
        "dữ liệu chuẩn WikiEval và văn bản Quy chế đào tạo đại học tại Đại học Quốc gia Hà Nội (Quyết định số 3626/QĐ-ĐHQGHN). "
        "Tôi hoàn toàn chịu trách nhiệm trước Nhà trường và Bộ môn về tính trung thực học thuật của báo cáo này."
    )

    tom_tat = (
        "Kiến trúc Truy xuất tăng cường sinh văn bản (Retrieval-Augmented Generation – RAG) đang được nhiều trường đại học và doanh nghiệp "
        "ứng dụng để tích hợp Mô hình Ngôn ngữ Lớn (LLMs) vào Hệ thống Quản trị Tri thức (KMS) và Hệ thống Hỗ trợ Ra quyết định (DSS) "
        "trên kho văn bản quy định nội bộ. Xét dưới góc nhìn Quản trị Chất lượng Thông tin (Information Quality – IQ), một hệ thống RAG "
        "thiếu cơ chế kiểm định định lượng thường phát sinh hai nhóm lỗi độc lập: lỗi truy xuất (bỏ sót điều khoản nguồn hoặc nạp ngữ cảnh "
        "dư thừa gây loãng thông tin và tăng chi phí token) và lỗi sinh văn bản (ảo giác nội tại làm sai lệch quy định hoặc ảo giác ngoại tại "
        "đưa thêm chi tiết ngoài văn bản). Báo cáo đặt bài toán đánh giá RAG trong khung lý thuyết Chất lượng thông tin của Wang & Strong (1996) "
        "và Mô hình thành công Hệ thống thông tin của DeLone & McLean (2003). Trên cơ sở đó, bài làm phân tích, tái lập thực nghiệm và mở rộng "
        "khung đánh giá tự động không cần đáp án chuẩn RAGAS (Es et al., EACL 2024) bằng API mô hình nguồn mở miễn phí và mô hình nhúng "
        "(embedding) chạy cục bộ trên CPU.\n\n"
        f"Ở Khối thực nghiệm 1 (Chương 3), báo cáo kiểm tra chất lượng dữ liệu gốc và tái lập Bảng 4 trên đủ N = {ss['wikieval_table4']} mẫu "
        f"của tập `explodinggradients/WikiEval` với một mô hình giám khảo thống nhất `{m['judge_llm']}` kết hợp embedding cục bộ "
        f"`{m['block1_primary_embedding']}`. Độ đồng thuận với người chấm đạt Faithfulness = {rf}, Answer Relevance = {rar} và "
        f"Context Relevance = {rcr}. Bài làm tiếp tục thực hiện bốn thực nghiệm đối chứng: (i) đối chứng thiết kế prompt trên N = {ss['ar_prompt_ablation']} "
        f"mẫu làm rõ tác động gây lệch chủ đề của từ khóa 'different' khi sinh câu hỏi ngược; (ii) đối chứng 3 mô hình embedding cục bộ trên đủ "
        f"N = {ss['wikieval_table4']} mẫu với 0 truy vấn API; (iii) đối chiếu trực tiếp với thư viện `ragas=={facts['environment']['packages']['ragas']}` "
        f"(làm rõ cơ chế phạt câu trả lời né tránh `noncommittal` và việc gỡ bỏ `context_relevancy`); và (iv) tái lập Hình 1 trên "
        f"{ss['figure1_evaluated_answers']} câu trả lời ({ss['figure1_wikieval_samples']} mẫu WikiEval) ở temperature = {fmt_num(ss['figure1_temperature'], 1)}, "
        f"ghi nhận chế độ JSON đạt hệ số tương quan Pearson r = {jr} so với r = {nr} ở chế độ văn bản tự do (Native).\n\n"
        f"Từ các hạn chế phân tích được ở bài báo gốc, Khối thực nghiệm 2 (Chương 4) xây dựng Pipeline khép kín 4 khối kiểm định và tối ưu hóa "
        f"cấu hình RAG trên văn bản Quy chế đào tạo đại học tại ĐHQGHN (`{doc_i['file_name']}`, {doc_i['num_pages']} trang bản quét đóng dấu đỏ 'SAO Y', "
        f"thu hồi {fmt_int(doc_i['total_ocr_chars_all_pages'])} ký tự qua bước lọc phổ màu đỏ kết hợp OCR Tesseract 5.5 và tách đủ "
        f"{doc_i['num_articles_extracted']} Điều với {fmt_int(doc_i['main_articles_chars'])} ký tự nội dung chính). Trên bộ câu hỏi kiểm thử gồm "
        f"{ss['block2_total_questions']} câu tiếng Việt ({ss['block2_answerable_questions']} câu hỏi nghiệp vụ trong phạm vi văn bản và "
        f"{ss['block2_negative_questions']} câu hỏi bẫy ngoài phạm vi), hệ thống tách riêng mô hình sinh `{m['generator_llm']}` với giám khảo độc lập "
        f"`{m['judge_llm']}`, đồng thời bổ sung chỉ báo Source Coverage độc lập LLM và bộ luật chẩn đoán nguyên nhân gốc. Kiểm định dấu hạng Wilcoxon "
        f"ghép cặp cho thấy cấu hình `B_improved` (Hybrid BM25 + Dense gộp bằng RRF kèm Reranking, chunk = 500, top_k = 3) nâng điểm chất lượng tổng hợp "
        f"từ {wa} lên {wb} (p = {wp}) và tiết kiệm {tsave}% token ngữ cảnh đầu vào, đi kèm rà soát thủ công 50 câu trả lời và giao diện Web Streamlit hai chế độ."
    )

    abstract_en = (
        "Retrieval-Augmented Generation (RAG) is increasingly adopted by universities and enterprises to integrate Large Language Models "
        "(LLMs) into Knowledge Management Systems (KMS) and Decision Support Systems (DSS) over internal regulatory documents. From an "
        "Information Systems (IS) governance perspective, operating RAG pipelines without quantitative auditing exposes organizations to "
        "two distinct failure modes: retrieval errors (missing relevant clauses or retrieving noisy contexts that inflate token costs) and "
        "generation errors (intrinsic distortion or extrinsic fabrication). Grounded in Wang and Strong's (1996) Information Quality framework "
        "and DeLone and McLean's (2003) IS Success Model, this report analyzes, empirically reproduces, and extends the reference-free RAGAS "
        "evaluation framework (Es et al., EACL 2024) using free-tier open-weights LLM APIs and local CPU embeddings.\n\n"
        f"In Block 1 (Chapter 3), this study audits prefix asymmetries in the raw dataset and reproduces Table 4 across all N = {ss['wikieval_table4']} "
        f"samples of `explodinggradients/WikiEval` using a unified open-weights judge (`{m['judge_llm']}`) and local Sentence-Transformers "
        f"embeddings (`{m['block1_primary_embedding']}`), obtaining human-agreement accuracies of {t4['methods']['RAGAS']['faithfulness']['acc_random_tie']:.2f} "
        f"(Faithfulness), {t4['methods']['RAGAS']['answer_relevance']['acc_random_tie']:.2f} (Answer Relevance), and "
        f"{t4['methods']['RAGAS']['context_relevance']['acc_random_tie']:.2f} (Context Relevance). Additional experiments include an N = {ss['ar_prompt_ablation']} "
        f"prompt-design ablation, a zero-API-cost N = {ss['wikieval_table4']} comparison across three local embedding models, a code and empirical "
        f"comparison against `ragas=={facts['environment']['packages']['ragas']}`, and a Figure 1 consistency test over {ss['figure1_evaluated_answers']} "
        f"responses at temperature = {ss['figure1_temperature']}.\n\n"
        f"In Block 2 (Chapter 4), the report implements a four-stage RAG Quality Auditing and Configuration Optimization Pipeline evaluated on Vietnam "
        f"National University, Hanoi's 53-page undergraduate academic regulations (`{doc_i['file_name']}`, a red-stamped scanned PDF yielding "
        f"{doc_i['total_ocr_chars_all_pages']:,} OCR-cleaned characters across {doc_i['num_articles_extracted']} articles). Separating `{m['generator_llm']}` "
        f"as Vietnamese generator from `{m['judge_llm']}` as independent judge across {ss['block2_total_questions']} benchmark queries "
        f"({ss['block2_answerable_questions']} in-scope regulatory queries and {ss['block2_negative_questions']} out-of-scope trap queries), and combining "
        f"an LLM-independent Source Coverage indicator with rule-based root-cause diagnostics, paired Wilcoxon signed-rank tests confirm that Hybrid "
        f"BM25+Dense RRF retrieval with sentence-level reranking improves composite IQ from {w_ans['weighted_score']['mean_a']:.3f} to "
        f"{w_ans['weighted_score']['mean_b']:.3f} (p = {w_ans['weighted_score']['p_value']:.4g}) while reducing input prompt tokens by "
        f"{op['prompt_token_saving_pct']:.1f}%. Manual verification of all 50 outputs and a dual-mode Streamlit web application complete the system."
    )

    return {
        "loi_cam_on": loi_cam_on,
        "tom_tat": tom_tat,
        "abstract_en": abstract_en,
        "cam_doan": cam_doan,
    }


def get_intro_sections(facts: dict[str, Any]) -> list[tuple[str, list[str]]]:
    m = facts["models"]
    ss = facts["sample_sizes"]
    doc_i = facts["enterprise_document"]

    return [
        (
            "1. Tính cấp thiết và lý do chọn đề tài dưới góc nhìn Hệ thống thông tin",
            [
                "Tại các trường đại học, cơ quan hành chính và doanh nghiệp, khối lượng văn bản quy định nội bộ như quy chế đào tạo, quy trình nghiệp vụ chuẩn (SOP), chính sách nhân sự hay quy định tài chính ngày càng lớn và thường xuyên được cập nhật. Dưới góc nhìn của ngành Hệ thống thông tin (Information Systems – IS), khó khăn thực tế không nằm ở khâu lưu trữ tệp văn bản, mà nằm ở khâu chuyển hóa dữ liệu phi cấu trúc thành thông tin chính xác, đúng ngữ cảnh và kịp thời để hỗ trợ người dùng ra quyết định hàng ngày. Với các cổng tra cứu từ khóa truyền thống, sinh viên, cố vấn học tập hoặc chuyên viên quản lý vẫn phải tự mở các tệp PDF dài hàng chục trang và đối chiếu thủ công từng điều khoản liên quan.",
                "Sự phổ biến của các Mô hình Ngôn ngữ Lớn (Large Language Models – LLMs) giúp việc hỏi đáp bằng ngôn ngữ tự nhiên thuận tiện hơn. Tuy nhiên, việc dùng LLM độc lập (standalone LLM) trong môi trường tổ chức gặp hai hạn chế lớn: dữ liệu huấn luyện bị giới hạn theo thời điểm cắt (knowledge cutoff) và mô hình dễ sinh ra các câu trả lời trôi chảy nhưng sai lệch so với quy định gốc — tức hiện tượng ảo giác (hallucination) (Ji et al., 2023). Kiến trúc Truy xuất tăng cường sinh văn bản (Retrieval-Augmented Generation – RAG) (Lewis et al., 2020) khắc phục vấn đề này bằng cách truy xuất các đoạn văn bản liên quan từ kho tài liệu nội bộ của tổ chức, sau đó yêu cầu LLM tổng hợp câu trả lời bám sát phần căn cứ vừa tìm được.",
                "Dù vậy, nhiều dự án thử nghiệm RAG hiện nay chủ yếu tập trung xây dựng giao diện hỏi đáp mà đánh giá chất lượng đầu ra một cách cảm tính qua một vài câu hỏi kiểm tra bằng mắt thường. Khi thay đổi kích thước cắt đoạn (chunk size), số đoạn ngữ cảnh nạp vào (top-k), thuật toán tìm kiếm (vector ngữ nghĩa thuần hay kết hợp từ khóa BM25) hoặc thay đổi mô hình sinh câu trả lời, người quản trị hệ thống thiếu bộ thước đo định lượng để xác định cấu hình mới thực sự giảm lỗi ảo giác hay chỉ làm loãng ngữ cảnh và tăng chi phí API. Mặt khác, việc yêu cầu chuyên gia nghiệp vụ biên soạn sẵn bộ đáp án tham chiếu (ground-truth reference) cho hàng trăm câu hỏi mỗi khi cập nhật quy chế rất tốn thời gian và nhân lực.",
                "Khung đánh giá RAGAS (Retrieval Augmented Generation Assessment) của Es, James, Espinosa-Anke và Schockaert công bố tại Hội nghị EACL 2024 đề xuất hướng tiếp cận tự động không cần đáp án chuẩn (reference-free) thông qua ba độ đo: Faithfulness (Tính trung thực), Answer Relevance (Độ liên quan câu trả lời) và Context Relevance (Độ tập trung ngữ cảnh). Tuy nhiên, toàn bộ thực nghiệm trong bài báo gốc được thực hiện trên các API trả phí của OpenAI (`gpt-3.5-turbo-16k` và `text-embedding-ada-002`) với ngữ liệu là các đoạn mở đầu Wikipedia tiếng Anh ngắn gọn. Đối với các tổ chức trong nước vốn cần tiết kiệm chi phí bản quyền API, bảo mật dữ liệu nội bộ và xử lý văn bản quy chế tiếng Việt dài nhiều điều khoản hoặc quét từ bản giấy đóng dấu đỏ, việc kiểm chứng mức độ tin cậy và giới hạn thực tế của RAGAS là vấn đề thiết thực cả về học thuật lẫn kỹ nghệ HTTT.",
            ],
        ),
        (
            "2. Mục tiêu nghiên cứu và Ba câu hỏi nghiên cứu cốt lõi (RQ1 – RQ3)",
            [
                "Mục tiêu tổng quát của báo cáo là phân tích khung đánh giá tự động RAGAS dưới khung lý thuyết Quản trị Chất lượng Thông tin trong tổ chức, tái lập trung thực và kiểm chứng phản biện các kết quả của bài báo gốc khi sử dụng mô hình nguồn mở miễn phí kết hợp embedding chạy cục bộ trên CPU. Từ những hạn chế xác định được qua thực nghiệm, báo cáo thiết kế và cài đặt một Pipeline phần mềm khép kín giúp tự động chấm điểm, chẩn đoán nguyên nhân lỗi và khuyến nghị cấu hình RAG phù hợp cho văn bản quy chế tiếng Việt thực tế.",
                "Để cụ thể hóa mục tiêu trên một cách định lượng, báo cáo tập trung trả lời ba câu hỏi nghiên cứu (Research Questions) xuyên suốt:",
                f"• Câu hỏi nghiên cứu 1 (RQ1 – Khả năng thay thế hạ tầng đóng bằng mô hình mở & cục bộ): Khi thay mô hình giám khảo trả phí của OpenAI bằng mô hình nguồn mở miễn phí qua API (`{m['judge_llm']}`) và thay mô hình nhúng đám mây bằng các mô hình chạy cục bộ trên CPU (`{m['block1_primary_embedding'].split('/')[-1]}`, `all-mpnet-base-v2`, `paraphrase-multilingual-MiniLM-L12-v2`), các độ đo RAGAS có còn đạt mức đồng thuận với người chấm như bài báo gốc EACL 2024 công bố hay không?",
                "• Câu hỏi nghiên cứu 2 (RQ2 – Tính ổn định của thứ tự ưu việt giữa các phương pháp đánh giá): Thứ tự 'RAGAS vượt trội hơn GPT Score và GPT Ranking trên cả ba chiều chất lượng' tại Bảng 4 của bài báo gốc có còn giữ nguyên khi sử dụng các mô hình ngôn ngữ lớn thế hệ mới có khả năng suy luận tốt hơn `gpt-3.5-turbo-16k` hay không, và sự thay đổi đó có ý nghĩa gì đối với việc thiết kế cơ chế kiểm toán HTTT?",
                f"• Câu hỏi nghiên cứu 3 (RQ3 – Tác động thực tế của ép định dạng có cấu trúc JSON): Việc ép đầu ra định dạng có cấu trúc (JSON mode) có giúp điểm số đánh giá ổn định hơn và giảm lỗi phân tích cú pháp (parse error) giữa các lượt chạy liên tiếp ở chế độ lấy mẫu ngẫu nhiên (temperature = {fmt_num(ss['figure1_temperature'], 1)}) so với chế độ văn bản tự do (Native text) như nhận định tại Mục 5.1 của bài báo gốc hay không?",
            ],
        ),
        (
            "3. Đối tượng, phạm vi và phương pháp nghiên cứu thực nghiệm",
            [
                "Đối tượng nghiên cứu của đề tài gồm ba phần: (1) cơ sở lý thuyết về Chất lượng thông tin trong HTTT (khung Wang & Strong, 1996; mô hình DeLone & McLean, 2003) đặt trong mối liên hệ với kiến trúc RAG; (2) công thức toán học, cách thiết kế lời nhắc (prompt) và sự thay đổi mã nguồn của bộ độ đo RAGAS từ bài báo EACL 2024 sang thư viện phần mềm hiện hành; và (3) quy trình kiểm định chất lượng kèm chẩn đoán nguyên nhân gốc cho hệ thống hỏi đáp văn bản quy chế tổ chức.",
                f"Về phạm vi thực nghiệm, toàn bộ dự án được triển khai trên máy tính cá nhân Windows (Python {facts['environment']['python_version']}, chạy CPU, không dùng API trả phí của OpenAI) và chia thành hai khối: Khối 1 thực hiện trên đủ N = {ss['wikieval_table4']} mẫu của tập dữ liệu gốc `explodinggradients/WikiEval` để đối sánh trực tiếp với bài báo gốc; Khối 2 thực hiện trên văn bản `{doc_i['file_name']}` (Quyết định số 3626/QĐ-ĐHQGHN ban hành Quy chế đào tạo đại học tại Đại học Quốc gia Hà Nội, dài {doc_i['num_pages']} trang với {doc_i['num_articles_extracted']} Điều thuộc 9 Chương) cùng bộ kiểm thử {ss['block2_total_questions']} câu hỏi tiếng Việt.",
                "Phương pháp nghiên cứu kết hợp phân tích lý thuyết hệ thống với thực nghiệm định lượng có đối chứng. Mọi phép chạy đều cố định hạt giống ngẫu nhiên (seed = 42), ghi lưu kết quả từng mẫu ngay xuống đĩa cứng (checkpoint CSV/JSONL), tính khoảng tin cậy phi tham số Bootstrap 95% (2.000 lượt lấy mẫu lại), kiểm định dấu hạng Wilcoxon ghép cặp giữa các cấu hình RAG trên cùng tập câu hỏi, và đối chiếu độc lập với bảng rà soát thủ công (`human_audit.csv`).",
            ],
        ),
        (
            "4. Đóng góp chính của báo cáo",
            [
                "Thứ nhất, về góc nhìn Hệ thống thông tin: Báo cáo thiết lập bảng ánh xạ rõ ràng giữa các độ đo RAGAS với 4 nhóm chiều Chất lượng thông tin của Wang & Strong (1996) và mô hình thành công HTTT của DeLone & McLean (2003). Đồng thời, bài làm phân tích 4 khoảng trống quản trị mà bộ ba RAGAS không tự phát hiện được (tính hiệu lực thời gian của văn bản, sai sót OCR ở tài liệu nguồn, lỗi trượt điều khoản gây từ chối trả lời sai, và câu hỏi ngoài phạm vi văn bản), làm cơ sở thiết kế các tầng kiểm soát bổ sung.",
                f"Thứ hai, về thực nghiệm tái lập và đối chiếu mã nguồn: Báo cáo phát hiện và định lượng sự bất đối xứng tiền tố ('Question:' / 'Answer:') trong tập dữ liệu gốc WikiEval; kiểm chứng thực nghiệm độ lệch điểm do từ khóa 'different' trong prompt sinh câu hỏi ngược; và làm rõ sự khác biệt công thức giữa bài báo EACL 2024 với thư viện `ragas=={facts['environment']['packages']['ragas']}` (cờ phạt `noncommittal` và giới hạn tham số `n=1` trên Groq API).",
                "Thứ ba, về xây dựng hệ thống mở rộng: Báo cáo cài đặt hoàn chỉnh Pipeline 4 khối tổng quát hóa được cho tệp PDF/DOCX/TXT bất kỳ, xử lý được tệp PDF hành chính quét ảnh có đóng dấu đỏ ('SAO Y'), kết hợp tìm kiếm lai Hybrid (BM25 + Dense Vector qua RRF) với chỉ báo Source Coverage độc lập LLM, nhóm câu hỏi bẫy âm tính và giao diện Web Streamlit hai chế độ phục vụ kiểm tra trực quan.",
            ],
        ),
        (
            "5. Bố cục của báo cáo",
            [
                "Ngoài phần Mở đầu, Kết luận, Tài liệu tham khảo và 03 Phụ lục kỹ thuật, nội dung chính của báo cáo gồm 4 chương: Chương 1 trình bày cơ sở lý thuyết về Chất lượng thông tin và mô hình hóa hệ thống RAG dưới góc nhìn quản trị HTTT; Chương 2 phân tích công thức toán học, dữ liệu WikiEval và các hạn chế của bài báo gốc RAGAS (EACL 2024); Chương 3 trình bày thiết kế, kết quả thực nghiệm tái lập Khối 1 trên WikiEval, các thí nghiệm đối chứng và trả lời ba câu hỏi nghiên cứu RQ1–RQ3; Chương 4 trình bày kiến trúc, kết quả thực nghiệm, rà soát thủ công và giao diện phần mềm của Pipeline kiểm định chất lượng RAG trên Quy chế đào tạo đại học tại ĐHQGHN.",
            ],
        ),
    ]


def get_chapter1_sections(facts: dict[str, Any]) -> list[tuple[str, list[str]]]:
    return [
        (
            "1.1. Hệ thống thông tin tri thức trong tổ chức và vai trò của kiến trúc RAG",
            [
                "Theo Laudon & Laudon (2020), một hệ thống thông tin trong tổ chức là tập hợp các thành phần phần cứng, phần mềm, cơ sở dữ liệu, quy trình và con người cùng phối hợp thu thập, xử lý, lưu trữ và phân phối thông tin nhằm phục vụ hoạt động tác nghiệp, điều phối và ra quyết định. Trong các loại hình hệ thống thông tin cấp tổ chức, Hệ thống Quản trị Tri thức (Knowledge Management Systems – KMS) và Hệ thống Hỗ trợ Ra quyết định (Decision Support Systems – DSS) đóng vai trò kết nối kho quy định nội bộ với quyết định xử lý công việc cụ thể của từng cá nhân.",
                "Khác với dữ liệu giao dịch có cấu trúc lưu trong cơ sở dữ liệu quan hệ (như bảng điểm, danh mục môn học hay chứng từ thu học phí) vốn truy vấn chính xác bằng câu lệnh SQL, phần lớn quy định điều chỉnh hoạt động của tổ chức lại nằm dưới dạng văn bản ngôn ngữ tự nhiên dài và có nhiều tham chiếu chéo. Ví dụ, trong quản lý đào tạo đại học, việc xác định một sinh viên năm thứ ba có đủ điều kiện đăng ký học cùng lúc hai chương trình hay thuộc diện cảnh báo học vụ đòi hỏi phải đối chiếu đồng thời nhiều điều, khoản và ngoại lệ rải rác trong quy chế.",
                "Trước khi kiến trúc RAG phổ biến, các tổ chức thường phải lựa chọn giữa hai cách tiếp cận có nhiều đánh đổi. Cách thứ nhất là lập trình hệ chuyên gia dựa trên tập luật cứng (rule-based systems) cho kết quả chính xác nhưng tốn công viết lại mã nguồn mỗi khi văn bản sửa đổi. Cách thứ hai là dùng tìm kiếm toàn văn (full-text search) chỉ trả về danh sách tệp tài liệu để người dùng tự đọc. Kiến trúc RAG (Lewis et al., 2020) kết hợp ưu điểm của cả hai hướng bằng cách tách riêng bộ nhớ tri thức bên ngoài (non-parametric memory — kho văn bản quy chế đã lập chỉ mục) khỏi bộ sinh ngôn ngữ (parametric memory — mô hình LLM). Khi tổ chức ban hành quy chế mới, quản trị viên chỉ cần cập nhật lại kho tài liệu nguồn mà không cần huấn luyện lại mô hình.",
                "Tuy vậy, việc đưa một mô hình sinh văn bản xác suất vào luồng cung cấp thông tin làm thay đổi đáng kể bài toán kiểm soát chất lượng phần mềm. Một truy vấn SQL viết đúng luôn cho kết quả tất định; trong khi đó, một hệ thống RAG có thể trả lời đúng ở câu hỏi đầu nhưng lại ghép nhầm điều kiện của hệ chính quy sang hệ vừa làm vừa học ở câu hỏi tiếp theo, hoặc tự suy diễn mức xử phạt không có trong văn bản. Vì lý do đó, dưới góc độ Hệ thống thông tin, RAG cần được đặt trong quy trình Quản trị Chất lượng Thông tin thay vì chỉ đánh giá như một mô hình sinh văn bản đơn thuần.",
            ],
        ),
        (
            "1.2. Khung lý thuyết Chất lượng thông tin của Wang & Strong (1996) và Mô hình thành công HTTT của DeLone & McLean (2003)",
            [
                "Để đánh giá hệ thống RAG gắn với nhu cầu sử dụng thực tế trong tổ chức thay vì chỉ dựa trên các độ đo trùng khớp từ vựng như BLEU hay ROUGE, báo cáo dựa trên hai khung lý thuyết nền tảng của ngành Hệ thống thông tin: Khung phân cấp Chất lượng dữ liệu/thông tin của Wang & Strong (1996) và Mô hình thành công Hệ thống thông tin cập nhật của DeLone & McLean (2003).",
                "Trong nghiên cứu 'Beyond Accuracy: What Data Quality Means to Data Consumers', Wang và Strong (1996) chỉ ra rằng chất lượng thông tin không chỉ là độ chính xác nội tại, mà là 'mức độ phù hợp để sử dụng' (fitness for use) xét từ nhu cầu của người tiêu thụ thông tin. Từ khảo sát thực nghiệm, hai tác giả nhóm 15 chiều chất lượng vào 4 nhóm chính: (1) Chất lượng nội tại (Intrinsic IQ) — phản ánh việc thông tin tự thân có đúng sự thật, đáng tin cậy và ít sai sót hay không (Accuracy, Believability, Objectivity, Reputation); (2) Chất lượng theo ngữ cảnh (Contextual IQ) — yêu cầu thông tin phải liên quan trực tiếp đến tác vụ hiện tại, đầy đủ, kịp thời và có dung lượng vừa đủ (Relevancy, Completeness, Timeliness, Appropriate Amount of Data, Value-Added); (3) Chất lượng biểu diễn (Representational IQ) — đòi hỏi thông tin được trình bày súc tích, nhất quán và dễ hiểu (Concise Representation, Consistent Representation, Interpretability, Ease of Understanding); và (4) Chất lượng tiếp cận (Accessibility IQ) — đảm bảo khả năng truy cập thuận tiện kèm phân quyền an toàn (Accessibility, Access Security).",
                "Bên cạnh đó, Mô hình thành công HTTT của DeLone & McLean (2003) làm rõ mối quan hệ nhân quả giữa chất lượng kỹ thuật và giá trị mang lại cho tổ chức. Theo mô hình này, hiệu quả của một HTTT bắt nguồn từ ba trụ cột đầu vào: Chất lượng hệ thống (System Quality — thời gian phản hồi, tính ổn định, chi phí tài nguyên), Chất lượng thông tin (Information Quality — tính xác thực, tính liên quan, tính đầy đủ của thông tin đầu ra) và Chất lượng dịch vụ (Service Quality — khả năng hỗ trợ và giải trình khi có sự cố). Ba yếu tố này quyết định Ý định sử dụng (Intention to Use) và Sự hài lòng của người dùng (User Satisfaction), từ đó mới chuyển hóa thành Lợi ích ròng cho tổ chức (Net Benefits — rút ngắn thời gian tra cứu, giảm sai sót nghiệp vụ và tiết kiệm chi phí vận hành).",
                "Áp dụng mô hình DeLone & McLean (2003) vào hệ thống hỏi đáp quy chế dựa trên RAG có thể thấy rõ vai trò then chốt của việc kiểm soát Chất lượng thông tin. Nếu hệ thống có tốc độ phản hồi nhanh và giao diện thân thiện (System Quality tốt) nhưng lại cung cấp sai điều kiện xét tốt nghiệp hoặc sai ngưỡng cảnh báo học vụ (Information Quality kém), người dùng sẽ nhanh chóng mất niềm tin và quay về cách tra cứu thủ công trên tệp PDF gốc, khiến hệ thống không tạo ra Lợi ích ròng trong thực tế.",
            ],
        ),
        (
            "1.3. Mô hình hóa hệ thống RAG như một HTTT 5 khối và phân tách hai điểm phát sinh lỗi độc lập",
            [
                "Để chẩn đoán nguyên nhân gây suy giảm chất lượng thông tin một cách tường minh, báo cáo mô hình hóa hệ thống RAG thành dây chuyền xử lý thông tin gồm 5 khối chức năng nối tiếp (minh họa tại Hình 1.1): (1) Khối Nguồn dữ liệu tổ chức (Organizational Data Sources) lưu trữ văn bản quy chế gốc dạng PDF, bản quét đóng dấu hoặc DOCX; (2) Khối Tiền xử lý và Lưu trữ tri thức (Ingestion & Knowledge Store) thực hiện trích xuất văn bản/OCR, làm sạch, cắt đoạn (chunking) và lập chỉ mục; (3) Khối Truy xuất thông tin (Retrieval Module) nhận câu hỏi q của người dùng để tìm tập đoạn ngữ cảnh c(q); (4) Khối Sinh thông tin (Generation Module) dùng LLM tổng hợp c(q) thành câu trả lời a_s(q); và (5) Khối Đầu ra hỗ trợ quyết định (Decision-Making Output) cung cấp thông tin cho người dùng cuối.",
                "Cách tiếp cận theo kiến trúc HTTT khác với đánh giá hộp đen đầu-cuối ở chỗ tách biệt rõ hai điểm phát sinh lỗi độc lập trên dây chuyền này:",
                "• Điểm phát sinh lỗi thứ nhất — Lỗi tại Khối Truy xuất (Retrieval Failures): Xảy ra trước khi LLM sinh câu trả lời và gồm hai trường hợp ngược nhau. Trường hợp thứ nhất là Trượt nguồn (Source Miss / Low Recall): bộ truy xuất không lấy được đoạn văn bản chứa quy định cần tìm (ví dụ do cắt đoạn quá dài làm mờ vector ngữ nghĩa, hoặc chỉ dùng tìm kiếm vector thuần nên bỏ sót số hiệu điều khoản cụ thể như 'quá 24 tín chỉ điểm F'). Trường hợp thứ hai là Ngữ cảnh loãng (Context Dilution / Low Precision): bộ truy xuất nạp quá nhiều đoạn văn không liên quan do đặt top-k lớn hoặc chunk dài. Nghiên cứu 'Lost in the Middle' của Liu et al. (2024) chỉ ra rằng khi ngữ cảnh đầu vào quá dài và lẫn nhiều câu nhiễu, khả năng mô hình chú ý đúng thông tin nằm ở giữa ngữ cảnh giảm đi rõ rệt, đồng thời làm tăng lượng token tiêu thụ và độ trễ phản hồi.",
                "• Điểm phát sinh lỗi thứ hai — Lỗi tại Khối Sinh (Generative Hallucinations & Alignment Failures): Ngay cả khi Khối Truy xuất đã cung cấp đúng đoạn ngữ cảnh c(q), mô hình sinh vẫn có thể mắc ba dạng lỗi chất lượng thông tin. Thứ nhất là Ảo giác nội tại (Intrinsic Hallucination) — câu trả lời diễn giải sai hoặc mâu thuẫn với thông tin trong c(q) (chẳng hạn ngữ cảnh ghi 'từ 2,50 trở lên' nhưng mô hình tóm tắt thành 'trên 2,50', hoặc gán nhầm điều kiện của chương trình chuẩn sang chương trình chất lượng cao). Thứ hai là Ảo giác ngoại tại (Extrinsic Hallucination) — mô hình tự đưa thêm con số, mức lệ phí hoặc thủ tục từ dữ liệu tiền huấn luyện bên ngoài không có trong c(q). Thứ ba là Lạc trọng tâm hoặc Từ chối sai (Answer Irrelevance / False Refusal) — câu trả lời không sai so với c(q) nhưng bỏ sót vế câu hỏi, trả lời lan man, hoặc từ chối trả lời dù thông tin đã có sẵn trong ngữ cảnh.",
            ],
        ),
        (
            "1.4. Ánh xạ 3 độ đo RAGAS sang khung Chất lượng thông tin và nhận diện 4 điểm mù quản trị ngoài phạm vi RAGAS",
            [
                "Đặt ba độ đo của RAGAS (Es et al., 2024) lên dây chuyền 5 khối HTTT và khung Wang & Strong (1996), có thể thấy rõ vai trò kiểm soát riêng biệt của từng độ đo (tổng hợp tại Bảng 1.1). Độ đo Faithfulness kiểm tra Điểm lỗi #2 (Khối Sinh) thông qua tỷ lệ mệnh đề trong câu trả lời được suy dẫn hợp lệ từ ngữ cảnh c(q), tương ứng với chiều Believability (Tính đáng tin) và Free-of-Error (Ít sai sót nội tại) thuộc nhóm Intrinsic IQ. Độ đo Answer Relevance đánh giá mức độ câu trả lời giải quyết đúng câu hỏi tại Điểm lỗi #2, phản ánh chiều Relevancy (Tính liên quan) và Completeness (Tính đầy đủ) thuộc nhóm Contextual IQ. Trong khi đó, Context Relevance kiểm tra Điểm lỗi #1 (Khối Truy xuất) bằng tỷ lệ câu thực sự cần thiết trên tổng số câu trong c(q), gắn trực tiếp với chiều Appropriate Amount of Data (Lượng dữ liệu vừa đủ), Concise Representation (Biểu diễn súc tích) và hiệu quả chi phí token thuộc trụ cột System Quality của DeLone & McLean (2003).",
                "Mặc dù vậy, việc sử dụng duy nhất bộ ba RAGAS để kết luận một hệ thống RAG đủ điều kiện vận hành là chưa đầy đủ. Cả ba độ đo của RAGAS đều chỉ kiểm tra tính nhất quán nội bộ bên trong bộ ba (q, c(q), a_s(q)) mà không đối chiếu với kho dữ liệu gốc hay bối cảnh nghiệp vụ bên ngoài. Bảng 1.2 tổng hợp bốn 'điểm mù quản trị' mà RAGAS nguyên bản không đo lường được:",
                "1. Điểm mù về Tính kịp thời và Hiệu lực văn bản (Timeliness / Currency): Nếu kho dữ liệu của đơn vị vô tình lưu bản quy chế cũ đã hết hiệu lực thay vì Quyết định 3626/QĐ-ĐHQGHN hiện hành, bộ truy xuất vẫn lấy đoạn cũ và LLM vẫn trả lời bám sát đoạn đó. Khi ấy, cả Faithfulness, Answer Relevance và Context Relevance đều có thể đạt mức gần 1,00 nhưng thông tin cung cấp cho người học lại sai về mặt hiệu lực áp dụng.",
                "2. Điểm mù về Độ chính xác của tài liệu nguồn và Nhiễu trích xuất (Source Accuracy & Ingestion Noise): Văn bản hành chính trong thực tế thường là tệp PDF quét ảnh có đóng dấu mộc đỏ. Nếu bước OCR nhận dạng nhầm 'từ 2,50' thành '3,50' và mô hình trả lời '3,50' đúng theo văn bản OCR lỗi đó, Faithfulness vẫn chấm 1,00 vì RAGAS mặc định coi c(q) là chuẩn đối chiếu.",
                "3. Điểm mù về Độ phủ nguồn và hiện tượng Từ chối trả lời do trượt điều khoản (Corpus Recall & Source Miss): Giả sử quy định nằm ở Điều 44 của Quy chế nhưng bộ truy xuất hoạt động kém chỉ lấy lên Điều 10 và Điều 12, khiến mô hình sinh trả lời 'Văn bản được cung cấp không có thông tin về nội dung này'. Câu từ chối này không bịa thêm chi tiết ngoài ngữ cảnh nên không bị bắt lỗi ảo giác, làm người vận hành khó nhận ra bộ truy xuất đã bỏ sót Điều 44 vốn tồn tại ngay trong kho tài liệu. Hạn chế này là cơ sở trực tiếp để Chương 4 bổ sung chỉ báo Source Coverage độc lập với LLM.",
                "4. Điểm mù đối với các câu hỏi ngoài phạm vi văn bản (Out-of-Scope / Unanswerable Queries): Khi người dùng hỏi nội dung không quy định trong tài liệu (ví dụ hỏi đơn giá tiền học phí mỗi tín chỉ trong Quy chế đào tạo), phản hồi đúng đắn của hệ thống là từ chối trả lời an toàn (Safe Abstention). Tuy nhiên, nếu tính thẳng bằng công thức Answer Relevance gốc, câu từ chối sẽ sinh ra các câu hỏi ngược chung chung, kéo điểm tương đồng Cosine xuống thấp và đánh giá nhầm một phản hồi an toàn thành lỗi chất lượng kém.",
            ],
        ),
    ]


def get_chapter2_sections(facts: dict[str, Any]) -> list[tuple[str, list[str]]]:
    return [
        (
            "2.1. Đặt bài toán đánh giá không cần đáp án chuẩn (Reference-free Evaluation) của Es et al. (2024)",
            [
                "Tại Hội nghị EACL 2024 (System Demonstrations, tr. 150–158), Shahul Es, Jithin James, Luis Espinosa-Anke và Steven Schockaert công bố khung đánh giá RAGAS (Retrieval Augmented Generation Assessment) nhằm giải quyết vướng mắc phổ biến khi phát triển hệ thống RAG: sự phụ thuộc vào bộ đáp án mẫu do con người gán nhãn (human-annotated reference answers). Nhóm tác giả chỉ ra rằng các độ đo NLP trước đó gặp hai rào cản khi áp dụng cho RAG: nhóm dựa trên xác suất token như Perplexity hay BARTScore (Yuan et al., 2021) yêu cầu truy cập phân phối log-probabilities vốn không mở trên nhiều API thương mại; trong khi nhóm so khớp với câu trả lời tham chiếu như BERTScore (Zhang et al., 2020) không thể dùng ngay khi tổ chức triển khai hệ thống trên kho tài liệu nội bộ mới chưa có sẵn đáp án chuẩn.",
                "Để đánh giá không cần đáp án gốc, Es et al. (2024) biểu diễn mỗi lượt hỏi đáp của hệ thống RAG qua ba thành phần quan sát được: câu hỏi đầu vào q, ngữ cảnh truy xuất c(q), và câu trả lời sinh ra a_s(q). Ý tưởng trung tâm của RAGAS là tách bài toán đánh giá chất lượng tổng thể thành ba phép kiểm tra từng đôi một giữa ba thành phần trên: (1) cặp a_s(q) ↔ c(q) đo Faithfulness (mức độ câu trả lời bám sát ngữ cảnh); (2) cặp a_s(q) ↔ q đo Answer Relevance (mức độ câu trả lời đi thẳng vào câu hỏi); và (3) cặp c(q) ↔ q đo Context Relevance (mức độ cô đọng của ngữ cảnh truy xuất đối với câu hỏi).",
            ],
        ),
        (
            "2.2. Giải phẫu toán học và cơ chế thiết kế Prompt của ba độ đo cốt lõi (Công thức 2.1 – 2.3)",
            [
                "Điểm khác biệt chính của RAGAS so với cách yêu cầu LLM chấm điểm trực tiếp từ 0 đến 10 nằm ở nguyên tắc phân rã tác vụ (task decomposition). Mô hình ngôn ngữ chỉ đảm nhiệm các bước xử lý đơn vị rõ ràng như tách mệnh đề đơn, kiểm tra suy dẫn nhị phân Yes/No, sinh câu hỏi ngược và trích xuất câu nguyên văn; điểm số cuối cùng được tính bằng công thức xác định.",
                "Thứ nhất, độ đo Tính trung thực – Faithfulness (Công thức 2.1): Câu trả lời a_s(q) được xem là trung thực với ngữ cảnh c(q) nếu mọi khẳng định thông tin nêu trong a_s(q) đều có thể suy ra từ c(q). Quy trình tính điểm gồm hai bước gọi LLM kế tiếp nhau (minh họa tại Hình 2.1). Ở Bước 1 (Statement Extraction), thay vì chấm cả đoạn trả lời dài gồm nhiều ý ghép chung, LLM tách từng câu trong a_s(q) thành tập các mệnh đề nguyên tử độc lập, tự đủ nghĩa S(a_s(q)) = {s_1, s_2, ..., s_m} theo lời nhắc: 'Given a question and answer, create one or more statements from each sentence in the given answer.' Ở Bước 2 (Statement Verification), từng mệnh đề s_i trong S(a_s(q)) được đối chiếu với ngữ cảnh c(q) qua hàm kiểm chứng nhị phân v(s_i, c(q)) nhận giá trị 1 (Yes — được ngữ cảnh hỗ trợ) hoặc 0 (No — không có căn cứ hoặc mâu thuẫn với ngữ cảnh) sau một câu giải thích ngắn. Gọi V là tập con các mệnh đề được xác nhận Yes, điểm Faithfulness được tính bằng tỷ số:",
                "[[EQ_2_1]]",
                "Cách tính hai bước ở Công thức (2.1) giúp định vị lỗi ảo giác rõ ràng hơn lối chấm cảm tính cả đoạn. Chẳng hạn, nếu câu trả lời ghép một ý đúng ('Einstein sinh tại Đức') với một ý sai ngày tháng ('ngày 20 tháng 3 năm 1879' thay vì '14 tháng 3'), phép tách mệnh đề sẽ chấm s_1 = Yes và s_2 = No, cho kết quả F = 1/2 = 0,50 đồng thời chỉ rõ mệnh đề nào sai.",
                "Thứ hai, độ đo Độ liên quan của câu trả lời – Answer Relevance (Công thức 2.2): Câu trả lời a_s(q) đạt độ liên quan cao nếu giải quyết trực tiếp và đầy đủ câu hỏi q (không xét tính đúng sai thực tế vốn đã đo ở Faithfulness), đồng thời bị giảm điểm nếu trả lời thiếu vế hoặc kèm nhiều chi tiết thừa. RAGAS lượng hóa tính chất này qua mức độ khôi phục thông tin câu hỏi: nếu a_s(q) trả lời sát trọng tâm q, thì khi chỉ đọc a_s(q) mà không biết q, một LLM sẽ sinh ngược lại được các câu hỏi q_i có ngữ nghĩa gần sát với q. Ngược lại, nếu a_s(q) bỏ sót ý hoặc lan man sang nội dung phụ, câu hỏi sinh ngược q_i sẽ lệch khỏi câu hỏi gốc làm độ tương đồng giảm xuống. Cụ thể, từ câu trả lời a_s(q), hệ thống gọi LLM sinh n câu hỏi giả định q_1, q_2, ..., q_n với lời nhắc ngắn 'Generate a question for the given answer. answer: [answer]', sau đó nhúng q và từng q_i bằng mô hình embedding e(·) để tính trung bình độ tương đồng Cosine:",
                "[[EQ_2_2]]",
                "Một chi tiết kỹ thuật đáng lưu ý ở Công thức (2.2) — sẽ được kiểm chứng thực nghiệm tại Mục 3.3 — là n câu hỏi q_i cần được lấy mẫu độc lập từ cùng lời nhắc 'Generate a question for the given answer' ở nhiệt độ dương (bài báo dùng n = 3, temperature = 0,5). Nếu người lập trình gộp thành một lần gọi duy nhất với yêu cầu 'Write 3 different possible questions for the given answer', từ khóa 'different' sẽ buộc mô hình sau khi đặt câu hỏi chính ở vị trí đầu tiên phải chuyển sang hỏi các chi tiết phụ ở câu thứ hai và thứ ba để tránh trùng lặp, làm giảm điểm trung bình của chính những câu trả lời đầy đủ.",
                "Thứ ba, độ đo Độ tập trung ngữ cảnh – Context Relevance (Công thức 2.3): Ngữ cảnh c(q) đạt chất lượng cao nếu chỉ chứa vừa đủ các câu cần thiết để trả lời q mà không lẫn nhiều câu dư thừa. Để đo tỷ lệ này, RAGAS yêu cầu LLM trích xuất nguyên văn tập con các câu liên quan S_ext từ c(q) kèm ràng buộc không được tự ý sửa đổi câu chữ; nếu c(q) không đủ thông tin trả lời, mô hình trả về 'Insufficient Information' (tương ứng |S_ext| = 0). Điểm Context Relevance được xác định theo tỷ số:",
                "[[EQ_2_3]]",
            ],
        ),
        (
            "2.3. Bộ dữ liệu kiểm chuẩn WikiEval và cấu trúc các cặp đối sánh",
            [
                "Do tại thời điểm nghiên cứu chưa có bộ dữ liệu công khai nào gán nhãn con người đồng thời trên cả ba chiều chất lượng RAG, nhóm tác giả Es et al. (2024) đã xây dựng tập kiểm chuẩn WikiEval (`explodinggradients/WikiEval` trên Hugging Face) gồm N = 50 mẫu. Các mẫu được lấy từ 50 trang Wikipedia tiếng Anh mô tả các sự kiện diễn ra từ năm 2022 trở đi — tức sau mốc dữ liệu huấn luyện của `gpt-3.5-turbo-16k` — nhằm hạn chế việc mô hình dựa vào trí nhớ tham số có sẵn khi trả lời và đánh giá.",
                "Mỗi mẫu trong WikiEval được thiết kế để tạo ra các cặp ứng viên có chất lượng chênh lệch rõ ràng trên từng chiều đo (minh họa trực tiếp từ bài báo gốc tại Hình 2.2, Hình 2.3 và Hình 2.4). Trước hết, từ đoạn mở đầu của bài viết Wikipedia đóng vai trò ngữ cảnh chuẩn (`context_v1`), tác giả dùng ChatGPT sinh một câu hỏi theo 6 quy tắc kiểm soát chất lượng và sinh câu trả lời chuẩn bám sát ngữ cảnh (`answer`).",
                "Sau đó, ba cặp đối chứng được thiết lập và giao cho hai người chấm độc lập thông thạo tiếng Anh xác nhận nhãn (đạt mức đồng thuận liên người chấm khoảng 95% ở Faithfulness và Context Relevance, khoảng 90% ở Answer Relevance): (1) Với Faithfulness (Bảng 1 gốc – Hình 2.2), câu trả lời chuẩn (`answer`) được đặt cạnh câu trả lời sinh ra khi không cấp ngữ cảnh (`ungrounded_answer` — thường sai lệch chi tiết thực tế); (2) Với Answer Relevance (Bảng 2 gốc – Hình 2.3), câu trả lời chuẩn được so sánh với câu trả lời thiếu ý sinh từ lời nhắc 'Answer the given question in an incomplete manner' (`poor_answer`); và (3) Với Context Relevance (Bảng 3 gốc – Hình 2.4), ngữ cảnh cô đọng (`context_v1`) được so sánh với ngữ cảnh mở rộng (`context_v2`) có chèn thêm các câu lấy từ những trang Wikipedia liên kết ngược cùng chủ đề rộng nhưng không trực tiếp trả lời câu hỏi.",
            ],
        ),
        (
            "2.4. Hai phương pháp đối chứng (GPT Score, GPT Ranking), kết quả Bảng 4 gốc và phân tích Mục 5.1 (Hình 1 gốc)",
            [
                "Để đánh giá hiệu quả của việc phân rã công thức trong RAGAS, Mục 5 của bài báo gốc so sánh tỷ lệ bắt cặp khớp với người chấm (pairwise agreement accuracy) giữa RAGAS và hai cách chấm trực tiếp bằng LLM trên cùng mô hình `gpt-3.5-turbo-16k`:",
                "• Baseline 1 – GPT Score (Chấm điểm trực tiếp thang 0–10): Cung cấp định nghĩa bằng lời của chiều chất lượng rồi yêu cầu LLM cho điểm từ 0 đến 10 cho từng ứng viên độc lập. Ứng viên có điểm cao hơn được tính là thắng; các cặp bằng điểm (ties) được phá hòa ngẫu nhiên.",
                "• Baseline 2 – GPT Ranking (Xếp hạng trực tiếp giữa hai ứng viên): Đưa đồng thời cả hai câu trả lời (`answer 1`, `answer 2`) hoặc hai ngữ cảnh (`context 1`, `context 2`) vào chung một lời nhắc kèm định nghĩa độ đo và yêu cầu LLM chọn phương án tốt hơn.",
                "Tại Bảng 4 gốc (trích nguyên bản ở Hình 2.5), Es et al. (2024) công bố RAGAS đạt độ đồng thuận 0,95 (Faithfulness), 0,78 (Answer Relevance) và 0,70 (Context Relevance), cao hơn đáng kể so với GPT Score (0,72; 0,52; 0,63) và GPT Ranking (0,54; 0,40; 0,52 — xấp xỉ mức chọn ngẫu nhiên 50%). Nhóm tác giả nhận định rằng Answer Relevance có độ đồng thuận thấp hơn Faithfulness do ranh giới giữa hai câu trả lời đôi khi khá gần nhau, còn Context Relevance là chiều khó nhất vì `gpt-3.5-turbo-16k` gặp hạn chế khi lọc câu từ ngữ cảnh dài.",
                "Ngoài độ chính xác bắt cặp, tại Mục 5.1 (Reproducibility), bài báo thảo luận tính ổn định giữa các lượt chạy của bộ đánh giá dựa trên LLM. Nhóm tác giả cho rằng việc yêu cầu LLM xuất kết quả theo định dạng có cấu trúc JSON giúp giảm lỗi đọc dữ liệu đầu ra và tạo điểm số nhất quán hơn giữa hai lượt chạy liên tiếp so với chế độ văn bản tự do không ép JSON (Native), minh họa qua biểu đồ phân tán ở Hình 1 gốc (trích tại Hình 2.6).",
            ],
        ),
        (
            "2.5. Sáu hạn chế của bài báo gốc và định hướng thiết kế Chương 3 – 4",
            [
                "Từ việc đối chiếu văn bản bài báo EACL 2024 với dữ liệu phát hành và yêu cầu triển khai HTTT trong thực tế, báo cáo tổng hợp 6 hạn chế kỹ thuật và phương pháp luận của nghiên cứu gốc (Bảng 2.1) để định hướng trực tiếp cho Chương 3 và Chương 4:",
                "1. Phụ thuộc hoàn toàn vào API thương mại trả phí của OpenAI: Mọi kết quả ở Bảng 4 đều chạy trên `gpt-3.5-turbo-16k` và `text-embedding-ada-002`. Dù tại Mục 8 (Limitations, tr. 156) các tác giả có đề cập sự cần thiết của việc thử nghiệm mô hình mở, bài báo chưa công bố kết quả thực nghiệm nào với LLM nguồn mở hay mô hình embedding chạy cục bộ.",
                "2. Cỡ mẫu nhỏ N = 50 nhưng thiếu khoảng tin cậy và không công bố tỷ lệ hòa (ties): Trên 50 cặp mẫu, mỗi mẫu lệch làm thay đổi 0,02 (2%) độ chính xác nên khoảng tin cậy 95% khá rộng. Việc chỉ báo cáo kết quả sau khi phá hòa ngẫu nhiên khiến người đọc khó phân biệt trường hợp phương pháp chấm sai thực sự với trường hợp phương pháp cho điểm bằng nhau (như cùng chấm 9/10 ở GPT Score).",
                "3. Thiếu thông số thiết lập thực nghiệm ở Hình 1 (Mục 5.1): Biểu đồ Hình 1 gốc chỉ hiển thị hơn một chục điểm dữ liệu mà không nêu rõ đánh giá trên độ đo nào, cỡ mẫu bao nhiêu, tham số nhiệt độ (temperature) bằng bao nhiêu, hệ số tương quan Pearson r hay tỷ lệ lỗi phân tích cú pháp cụ thể.",
                "4. Sự khác biệt lớn giữa công thức bài báo và thư viện `ragas` hiện hành: Đoạn mã minh họa tại Mục 6 bài báo gốc gọi `context_relevancy`, nhưng trong các bản thư viện mới như `ragas==0.4.4`, độ đo này đã bị gỡ bỏ; đồng thời `ResponseRelevancy` được bổ sung biến phạt `noncommittal` và cơ chế ép lược đồ `PydanticPrompt` dễ phát sinh giá trị `NaN` khi chạy qua các API ngoài OpenAI.",
                "5. Ngữ liệu kiểm thử ngắn, đơn ngữ tiếng Anh và còn lỗi tiền tố hệ thống: Các đoạn mở đầu Wikipedia trong WikiEval có cấu trúc đơn giản hơn nhiều so với văn bản quy chế tiếng Việt dài hàng chục trang gồm nhiều chương, điều, khoản tham chiếu lẫn nhau.",
                "6. Chưa khép kín từ điểm số đánh giá sang chẩn đoán nguyên nhân gốc và tối ưu cấu hình: Các điểm số rời rạc như Faithfulness hay Context Relevance chưa tự động chỉ ra lỗi nằm ở bước OCR, cách chia đoạn chunking, thuật toán tìm kiếm hay do câu hỏi vượt phạm vi tài liệu để hỗ trợ quản trị viên chọn cấu hình phù hợp.",
            ],
        ),
    ]
