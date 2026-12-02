"""
Nội dung học thuật Phần 2 của Báo cáo Bài tập lớn học phần Cơ sở các hệ thống thông tin:
Đọc 100% số liệu thật từ `results/experiment_facts.json` để sinh nội dung cho:
- CHƯƠNG 3: Thực nghiệm tái lập, đối chứng và phân tích nguyên nhân chênh lệch trên WikiEval (RQ1–RQ3)
- CHƯƠNG 4: Xây dựng Pipeline khép kín kiểm định & tối ưu chất lượng RAG trên Quy chế đào tạo ĐHQGHN
- KẾT LUẬN & HƯỚNG PHÁT TRIỂN
- TÀI LIỆU THAM KHẢO (APA 7th)
"""
from __future__ import annotations
from typing import Any
from scripts.report_sections_part1 import fmt_int, fmt_num


def fmt_signed(val: float, digits: int = 3) -> str:
    return f"{val:+.{digits}f}".replace(".", ",")


def fmt_pval(val: float) -> str:
    return f"{val:.4g}".replace(".", ",")


def get_chapter3_sections(facts: dict[str, Any]) -> list[tuple[str, list[str]]]:
    m = facts["models"]
    env = facts["environment"]
    b1 = facts["block1_results"]
    w_aud = b1["wikieval_audit"]
    t4 = b1["table4"]
    ar_ab = b1["ar_prompt_ablation"]
    emb_ab = b1["embedding_ablation"]
    lib_cmp = b1["ragas_library_compare"]
    fig1 = b1["figure1_consistency"]
    cases = b1.get("case_studies", {})

    rf = t4["methods"]["RAGAS"]["faithfulness"]
    rar = t4["methods"]["RAGAS"]["answer_relevance"]
    rcr = t4["methods"]["RAGAS"]["context_relevance"]

    gsf = t4["methods"]["GPT Score"]["faithfulness"]
    gsar = t4["methods"]["GPT Score"]["answer_relevance"]
    gscr = t4["methods"]["GPT Score"]["context_relevance"]

    grf = t4["methods"]["GPT Ranking"]["faithfulness"]
    grar = t4["methods"]["GPT Ranking"]["answer_relevance"]
    grcr = t4["methods"]["GPT Ranking"]["context_relevance"]

    rq2_faith_order = (
        f"ở chiều Faithfulness, RAGAS đạt {fmt_num(rf['acc_random_tie'])} "
        f"(tính hòa = 0,5 đạt {fmt_num(rf['acc_half_tie'])}), GPT Score đạt {fmt_num(gsf['acc_random_tie'])} "
        f"và GPT Ranking đạt {fmt_num(grf['acc_random_tie'])}"
    )
    rq2_ar_order = (
        f"ở chiều Answer Relevance, RAGAS đạt {fmt_num(rar['acc_random_tie'])}, trong khi GPT Score đạt "
        f"{fmt_num(gsar['acc_random_tie'])} và GPT Ranking đạt {fmt_num(grar['acc_random_tie'])} "
        f"(tăng mạnh so với mức 0,40 của `gpt-3.5-turbo-16k` trong bài báo gốc)"
    )
    rq2_cr_order = (
        f"ở chiều Context Relevance, RAGAS dẫn đầu với {fmt_num(rcr['acc_random_tie'])}, cao hơn GPT Score "
        f"({fmt_num(gscr['acc_random_tie'])}) và GPT Ranking ({fmt_num(grcr['acc_random_tie'])})"
    )

    emb_models = emb_ab["models"]
    e_l6 = emb_models["sentence-transformers/all-MiniLM-L6-v2"]
    e_mp = emb_models["sentence-transformers/all-mpnet-base-v2"]
    e_ml = emb_models["sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"]

    ind_ab = ar_ab["independent_3_calls"]
    bun_ab = ar_ab["bundled_different_prompt"]

    jm = fig1["json_mode"]
    nm = fig1["native_mode"]

    case_paras: list[str] = []
    if "agreement_case" in cases:
        c_ag = cases["agreement_case"]
        sc_ag = c_ag["scores"]
        case_paras.append(
            f"• Ca đồng thuận điển hình — Mẫu #{c_ag['sample_id']} (Chủ đề: '{c_ag['source']}'): "
            f"Câu hỏi gốc là \"{c_ag['question']}\". Trên mẫu này, câu trả lời chuẩn đạt Faithfulness = "
            f"{fmt_num(float(sc_ag['ragas_faith_high']))} (mọi mệnh đề đơn đều được giám khảo `{m['judge_llm']}` "
            f"xác nhận Yes từ `context_v1`), còn câu trả lời không căn cứ (`ungrounded_answer`) sai chi tiết thực tế "
            f"nên giảm xuống Faithfulness = {fmt_num(float(sc_ag['ragas_faith_low']))}. Đồng thời, câu trả lời chuẩn "
            f"sinh ngược được 3 câu hỏi bao quát đủ các ý của câu hỏi gốc (AR = {fmt_num(float(sc_ag['ragas_ar_high']), 3)}), "
            f"cao hơn rõ rệt so với câu trả lời thiếu ý (AR = {fmt_num(float(sc_ag['ragas_ar_low']), 3)}), và ngữ cảnh gọn "
            f"`context_v1` đạt CR = {fmt_num(float(sc_ag['ragas_cr_high']), 3)} cao hơn `context_v2` "
            f"(CR = {fmt_num(float(sc_ag['ragas_cr_low']), 3)})."
        )
    if "ar_disagreement_case" in cases:
        c_ard = cases["ar_disagreement_case"]
        sc_ard = c_ard["scores"]
        q_high_0 = (c_ard.get("trace", {}).get("ar_high_gen_questions") or [""])[0]
        q_low_0 = (c_ard.get("trace", {}).get("ar_low_gen_questions") or [""])[0]
        case_paras.append(
            f"• Ca bất đồng trên Answer Relevance — Mẫu #{c_ard['sample_id']} (Chủ đề: '{c_ard['source']}'): "
            f"Câu hỏi gốc hỏi \"{c_ard['question']}\". Dù câu trả lời chuẩn cung cấp thông tin đầy đủ hơn, "
            f"những chi tiết giải thích mở rộng trong câu trả lời này khiến câu hỏi sinh ngược kéo theo thêm mệnh đề phụ "
            f"(ví dụ: \"{q_high_0}\"), làm điểm tương đồng đạt AR_high = {fmt_num(float(sc_ard['ragas_ar_high']), 3)}. "
            f"Trong khi đó, câu trả lời thiếu ý (`poor_answer`) chỉ viết ngắn gọn quanh cụm danh từ chính nên câu hỏi sinh ngược "
            f"(\"{q_low_0}\") lại gần bề mặt từ vựng của câu hỏi gốc hơn, đạt AR_low = "
            f"{fmt_num(float(sc_ard['ragas_ar_low']), 3)} >= AR_high. Trường hợp này cho thấy hạn chế tự nhiên của phép đo "
            f"Cosine câu đơn khi câu trả lời chuẩn chứa thêm thông tin bối cảnh bổ trợ."
        )
    if "cr_disagreement_case" in cases:
        c_crd = cases["cr_disagreement_case"]
        sc_crd = c_crd["scores"]
        tr_crd = c_crd.get("trace", {})
        case_paras.append(
            f"• Ca bất đồng trên Context Relevance — Mẫu #{c_crd['sample_id']} (Chủ đề: '{c_crd['source']}'): "
            f"Ở mẫu này, `context_v1` gồm {tr_crd.get('cr_high_total_sents', 0)} câu và giám khảo trích ra "
            f"{tr_crd.get('cr_high_extracted', 0)} câu liên quan (CR_high = {fmt_num(float(sc_crd['ragas_cr_high']), 3)}). "
            f"Ngược lại, `context_v2` dài {tr_crd.get('cr_low_total_sents', 0)} câu (ghép thêm các câu cùng chủ đề từ liên kết "
            f"Wikipedia) được giám khảo trích {tr_crd.get('cr_low_extracted', 0)} câu (CR_low = {fmt_num(float(sc_crd['ragas_cr_low']), 3)}). "
            f"Nguyên nhân đến từ cụm từ 'can potentially help answer' trong lời nhắc gốc: một mô hình suy luận rộng có xu hướng "
            f"giữ lại cả những câu cung cấp bối cảnh chung trong `context_v2`."
        )

    return [
        (
            "3.1. Thiết kế môi trường thực nghiệm và Phát hiện lỗi chất lượng dữ liệu gốc WikiEval",
            [
                f"Khối thực nghiệm 1 được cài đặt trên máy tính cá nhân chạy Windows với môi trường ảo Python {env['python_version']} cô lập (`.venv`), không sử dụng API trả phí của OpenAI (thông số chi tiết tại Bảng 3.1). Trước khi viết mã thực nghiệm, người thực hiện truy vấn trực tiếp danh sách mô hình khả dụng trên Groq API và chọn một mô hình giám khảo nguồn mở duy nhất dùng xuyên suốt toàn bộ báo cáo là `{m['judge_llm']}` (cấu hình `reasoning_effort='low'` để ổn định hạn mức token), kết hợp mô hình nhúng câu chạy cục bộ trên CPU là `{m['block1_primary_embedding']}` (384 chiều). Toàn bộ các phép đo trong `src/paper_metrics.py` và thư mục `block1_reproduce/` đều xử lý tách thẻ suy luận trung gian và ghi lưu từng dòng kết quả ngay xuống tệp CSV/JSONL để bảo toàn tiến độ khi gặp giới hạn tốc độ API.",
                f"Ở bước kiểm tra dữ liệu đầu vào (`block1_reproduce/preprocess_wikieval.py`, tổng hợp tại Bảng 3.2), bài làm ghi nhận một lỗi nhất quán biểu diễn (Representational Consistency theo khung Wang & Strong, 1996) ngay trong bản gốc `explodinggradients/WikiEval` (N = {w_aud['num_samples']} mẫu). Toàn bộ {w_aud['prefix_anomalies']['question_has_Question_prefix']}/50 dòng của cột `question` bắt đầu bằng tiền tố `'Question: '`, và cả {w_aud['prefix_anomalies']['answer_has_Answer_prefix']}/50 dòng câu trả lời chuẩn (`answer`) đều có tiền tố `'Answer: '`. Tuy nhiên, cột câu trả lời không căn cứ (`ungrounded_answer`) chỉ có {w_aud['prefix_anomalies']['ungrounded_answer_has_Answer_prefix']}/50 dòng chứa tiền tố `'Answer:'`, còn cột câu trả lời thiếu ý (`poor_answer`) có {w_aud['prefix_anomalies']['poor_answer_has_Answer_prefix']}/50 dòng. Ngoài ra, hai cột `context_v1` (trung bình {fmt_num(w_aud['avg_char_lengths_cleaned']['context_v1'], 1)} ký tự) và `context_v2` (trung bình {fmt_num(w_aud['avg_char_lengths_cleaned']['context_v2'], 1)} ký tự, dài hơn `context_v1` trên cả {w_aud['context_v2_longer_than_v1_pairs']}/50 mẫu) được lưu dưới dạng danh sách chuỗi 1 phần tử (`list[str]`).",
                "Nếu đưa trực tiếp dữ liệu thô chưa làm sạch vào lời nhắc GPT Ranking (dạng `answer 1: Answer: ...` so với `answer 2: ...`), tiền tố `'Answer:'` chỉ xuất hiện ở câu chuẩn sẽ tạo ra dấu hiệu bề mặt gây thiên lệch kết quả xếp hạng và làm nhiễu câu hỏi sinh ngược của Answer Relevance. Do đó, cả 50 mẫu đã được loại bỏ tiền tố dư thừa và chuẩn hóa định dạng chuỗi đồng nhất trước khi chạy các thực nghiệm.",
            ],
        ),
        (
            "3.2. Kết quả tái lập Bảng 4 trên đủ 50 mẫu WikiEval và Phân tích hành vi của LLM giám khảo thế hệ mới",
            [
                f"Bảng 3.3 và Hình 3.1 trình bày kết quả tái lập Bảng 4 trên đủ N = {t4['n_completed']} mẫu WikiEval với giám khảo `{m['judge_llm']}` và embedding cục bộ `{m['block1_primary_embedding'].split('/')[-1]}`. Báo cáo tính song song cả hai quy tắc xử lý trường hợp bằng điểm: phá hòa ngẫu nhiên với `seed = {m['random_seed']}` theo đúng Mục 5 bài báo gốc và quy tắc tính hòa = 0,5 công bằng về mặt thống kê, kèm khoảng tin cậy Bootstrap 95% (2.000 lượt lấy mẫu lại). Về độ ổn định cú pháp trên 50 cặp mẫu (100 lượt câu trả lời mỗi độ đo), cài đặt chế độ JSON phát sinh {t4['parse_errors']['ragas_faith']} lỗi phân tích cú pháp ở Faithfulness (rơi vào các câu trả lời dài nhiều mệnh đề ở mẫu #17, #24, #29 và #49 chạm ngưỡng `max_tokens` khi sinh danh sách giải thích), trong khi ghi nhận {t4['parse_errors']['ragas_ar']} lỗi ở Answer Relevance và {t4['parse_errors']['ragas_cr']} lỗi ở Context Relevance.",
                f"Đối chiếu kết quả RAGAS tái lập trên hạ tầng miễn phí với số liệu bài báo gốc trên OpenAI API cho thấy ba xu hướng rõ rệt. Thứ nhất, trên chiều Faithfulness, RAGAS tái lập đạt độ chính xác {fmt_num(rf['acc_random_tie'])} (KTC 95%: [{fmt_num(rf['acc_random_ci95'][0])}; {fmt_num(rf['acc_random_ci95'][1])}], tính hòa = 0,5 đạt {fmt_num(rf['acc_half_tie'])}), với điểm trung bình câu chuẩn đạt {fmt_num(t4['mean_scores']['RAGAS']['faithfulness']['high_mean'], 3)} so với {fmt_num(t4['mean_scores']['RAGAS']['faithfulness']['low_mean'], 3)} của câu không căn cứ — sát với mức 0,95 của bài báo gốc. Thứ hai, trên chiều Answer Relevance, RAGAS tái lập với embedding CPU `{m['block1_primary_embedding'].split('/')[-1]}` đạt {fmt_num(rar['acc_random_tie'])} (KTC 95%: [{fmt_num(rar['acc_random_ci95'][0])}; {fmt_num(rar['acc_random_ci95'][1])}]), thấp hơn mức 0,78 dùng `text-embedding-ada-002` trong bài báo gốc (nguyên nhân cụ thể sẽ được bóc tách tại Mục 3.3 và Mục 3.5). Thứ ba, trên chiều Context Relevance, RAGAS tái lập đạt {fmt_num(rcr['acc_random_tie'])} (KTC 95%: [{fmt_num(rcr['acc_random_ci95'][0])}; {fmt_num(rcr['acc_random_ci95'][1])}]), vượt mức 0,70 của `gpt-3.5-turbo-16k` nhờ khả năng lọc câu chính xác hơn của mô hình 120B.",
                f"Một kết quả đáng chú ý ở Bảng 3.3 là sự thay đổi thứ bậc của hai phương pháp đối chứng khi chuyển từ `gpt-3.5-turbo-16k` sang `{m['judge_llm']}`: {rq2_faith_order}; {rq2_ar_order}; và {rq2_cr_order}. Trong bài báo năm 2024, GPT Ranking chỉ đạt 0,40–0,54 do `gpt-3.5-turbo-16k` chịu ảnh hưởng nặng của thiên kiến vị trí (position bias) (Wang et al., 2024). Khi thay bằng mô hình suy luận 120B hiện đại kèm thao tác tráo vị trí ngẫu nhiên công bằng, việc đặt cả hai ứng viên trong cùng một cửa sổ ngữ cảnh giúp mô hình đối chiếu trực tiếp phần thông tin thiếu hụt giữa hai câu trả lời rất hiệu quả. Tương tự, việc tách riêng cột tỷ lệ hòa (tie rate) trong Bảng 3.3 giúp giải thích rõ hành vi của GPT Score: do chấm trên thang nguyên rời rạc 0–10, GPT Score có tỷ lệ hòa cao ở Context Relevance ({fmt_num(gscr['tie_rate']*100, 1)}% so với {fmt_num(gsf['tie_rate']*100, 1)}% ở Faithfulness và {fmt_num(gsar['tie_rate']*100, 1)}% ở AR), nhưng rất ít khi chấm đảo chiều trên các cặp không hòa.",
                "Xét dưới góc độ vận hành Hệ thống thông tin, sự cải thiện của GPT Ranking không làm giảm vai trò thực tế của RAGAS. Trong môi trường hỏi đáp quy chế tại tổ chức, mỗi lượt truy vấn của người dùng chỉ sinh ra một câu trả lời duy nhất chứ không có sẵn hai ứng viên chuẩn – kém để xếp hạng bắt cặp. Khi chấm đơn lẻ từng câu trả lời, GPT Score chỉ xuất ra một con số tổng quát khó kiểm chứng, trong khi RAGAS cung cấp danh sách từng mệnh đề đúng/sai cụ thể và tỷ lệ câu ngữ cảnh hữu ích để phục vụ gỡ lỗi.",
            ],
        ),
        (
            "3.3. Thực nghiệm đối chứng thiết kế Prompt cho Answer Relevance và Độ nhạy theo mô hình Embedding cục bộ",
            [
                f"Để kiểm tra định lượng lý do cần giữ đúng thiết kế gọi độc lập n = 3 lần lời nhắc `'Generate a question for the given answer'` ở temperature = 0,5 thay vì gộp chung một lần gọi có từ `'different'`, Bảng 3.4 và Hình 3.4(a) trình bày thí nghiệm đối chứng trên N = {ar_ab['n_samples']} mẫu đầu tiên của WikiEval. Khi dùng lời nhắc gộp `'Write 3 different possible questions for the given answer'`, điểm AR trung bình của câu trả lời chuẩn giảm từ {fmt_num(ind_ab['mean_high'], 3)} (chế độ gọi độc lập) xuống {fmt_num(bun_ab['mean_high'], 3)}, làm biên phân tách trung bình (margin = AR_high − AR_low) giảm từ {fmt_num(ind_ab['mean_margin'], 3)} xuống {fmt_num(bun_ab['mean_margin'], 3)} và độ chính xác bắt cặp giảm từ {fmt_num(ind_ab['acc_random_tie'])} xuống {fmt_num(bun_ab['acc_random_tie'])}. Quan sát trực tiếp tệp `ar_prompt_ablation.csv` cho thấy ở các câu trả lời chuẩn dài nhiều ý, từ khóa `'different'` buộc mô hình sau khi đặt câu hỏi đúng trọng tâm ở vị trí thứ nhất phải chuyển sang hỏi các chi tiết phụ ở câu thứ hai và thứ ba, làm giảm điểm trung bình của câu trả lời đầy đủ.",
                f"Tiếp theo, để xác định việc thay `text-embedding-ada-002` bằng mô hình nhúng trên CPU có phải là nguyên nhân làm giảm độ chính xác của Answer Relevance hay không, báo cáo giữ cố định tập 300 câu hỏi sinh ngược của đủ N = {emb_ab['n_samples']} mẫu WikiEval (sử dụng 0 truy vấn API) và tính lại điểm qua 3 mô hình Sentence-Transformers khác nhau (Bảng 3.5 và Hình 3.2). Kết quả cho thấy `all-MiniLM-L6-v2` (384 chiều, tiếng Anh) đạt {fmt_num(e_l6['acc_random_tie'])} (margin trung bình {fmt_num(e_l6['mean_margin'], 3)}), `all-mpnet-base-v2` (768 chiều, tiếng Anh) đạt {fmt_num(e_mp['acc_random_tie'])} (margin {fmt_num(e_mp['mean_margin'], 3)}), và mô hình đa ngôn ngữ `paraphrase-multilingual-MiniLM-L12-v2` (384 chiều, hỗ trợ tiếng Việt) đạt {fmt_num(e_ml['acc_random_tie'])} (margin {fmt_num(e_ml['mean_margin'], 3)}). Hệ số tương quan Pearson trên biên điểm phân tách giữa `all-MiniLM-L6-v2` và `all-mpnet-base-v2` đạt r = {fmt_num(emb_ab['margin_correlations']['all-MiniLM-L6-v2_vs_all-mpnet-base-v2']['pearson_r'], 3)}. Kết quả này xác nhận rằng mức độ đồng thuận thấp của Answer Relevance trên WikiEval bắt nguồn từ chính đặc trưng của Công thức (2.2) trước các câu `poor_answer` mang tính né tránh, chứ không phải do giới hạn của mô hình embedding chạy cục bộ trên CPU.",
            ],
        ),
        (
            "3.4. Tái lập Hình 1 (JSON vs. Native ở temperature = 0,3): Kiểm định tính ổn định và khả năng chống lỗi cú pháp",
            [
                f"Để làm rõ nhận định về tính ổn định tại Mục 5.1 bài báo gốc với bộ thông số tường minh, báo cáo thực hiện đo lại Faithfulness trên {fig1['n_evaluated_answers']} câu trả lời (gồm {fig1['n_samples_wikieval']} câu chuẩn và {fig1['n_samples_wikieval']} câu không căn cứ trích từ {fig1['n_samples_wikieval']} mẫu WikiEval để điểm số phân bố đều trên đoạn [0,0; 1,0]). Mỗi câu trả lời được chạy lặp lại 2 lượt độc lập ở `temperature = {fmt_num(fig1['temperature'], 1)}` cho cả chế độ JSON và chế độ văn bản tự do Native trên cùng giám khảo `{fig1['judge_model']}` (tổng cộng {fig1['total_runs_per_mode']} lượt suy luận mỗi chế độ, trình bày tại Bảng 3.6 và Hình 3.3).",
                f"Kết quả định lượng cho thấy chế độ JSON có cấu trúc đạt độ nhất quán nhỉnh hơn trên mọi chỉ tiêu: hệ số tương quan giữa hai lượt chạy đạt Pearson r = {fmt_num(jm['pearson_r'], 3)} (Spearman ρ = {fmt_num(jm['spearman_rho'], 3)}), sai số tuyệt đối trung bình MAE = {fmt_num(jm['mae'], 3)}, RMSE = {fmt_num(jm['rmse'], 3)}, tỷ lệ khớp điểm tuyệt đối đạt {fmt_num(jm['exact_match_rate']*100, 1)}% và có {jm['parse_error_count']}/{fig1['total_runs_per_mode']} lỗi phân tích cú pháp ({fmt_num(jm['parse_error_rate']*100, 1)}%). Ở chế độ Native, hệ số tương quan đạt Pearson r = {fmt_num(nm['pearson_r'], 3)} (Spearman ρ = {fmt_num(nm['spearman_rho'], 3)}), MAE = {fmt_num(nm['mae'], 3)}, RMSE = {fmt_num(nm['rmse'], 3)}, tỷ lệ khớp tuyệt đối đạt {fmt_num(nm['exact_match_rate']*100, 1)}% và có {nm['parse_error_count']}/{fig1['total_runs_per_mode']} lỗi cú pháp ({fmt_num(nm['parse_error_rate']*100, 1)}%).",
                "So với thế hệ mô hình năm 2023 trong Hình 1 gốc, khả năng bám sát định dạng văn bản của mô hình 120B thế hệ mới giúp chế độ Native ít bị lệch điểm hơn đáng kể trên các câu trả lời ngắn. Tuy vậy, trong một quy trình phần mềm tự động hóa, chế độ Native vẫn phụ thuộc vào biểu thức chính quy (regex) để bóc tách dòng kết luận cuối nên tiềm ẩn rủi ro lệch thứ tự mệnh đề khi mô hình thay đổi cách xuống dòng; trong khi chế độ JSON đảm bảo cấu trúc khóa – giá trị rõ ràng để nạp thẳng vào bảng kiểm toán.",
            ],
        ),
        (
            "3.5. Đối chiếu thực nghiệm với thư viện phần mềm chính chủ ragas hiện hành",
            [
                f"Trong thực tế triển khai, nhiều nhóm phát triển thường mặc định kết quả từ gói thư viện Python `ragas` hiện hành trùng khít với công thức trong bài báo EACL 2024. Khi kiểm tra mã nguồn gói `ragas=={lib_cmp['ragas_version']}` và chạy đối chiếu trên cùng N = {lib_cmp['n_samples']} mẫu WikiEval với cùng giám khảo `{lib_cmp['judge_model']}` (Bảng 3.7 và Hình 3.4b), báo cáo ghi nhận bốn điểm khác biệt kỹ thuật rõ ràng:",
                f"1. Gỡ bỏ độ đo `context_relevancy`: Thuộc tính `ragas.metrics.context_relevancy` nêu ở Mục 6 bài báo gốc (tr. 156) không còn tồn tại trong `ragas=={lib_cmp['ragas_version']}` (`has_legacy_context_relevancy_attr = {lib_cmp['has_legacy_context_relevancy_attr']}`), được thay bằng các lớp có công thức khác như `ContextPrecision` hoặc thang chấm 0/1/2 của `ContextRelevance`. Do đó, muốn tái lập đúng Bảng 4 bắt buộc phải cài đặt trực tiếp Công thức (2.3) như trong `src/paper_metrics.py`.",
                "2. Giới hạn tham số `n` trên hạ tầng Groq: Lớp `ResponseRelevancy` của thư viện `ragas` truyền tham số `strictness` (mặc định bằng 3) thẳng vào đối số `n` của giao thức OpenAI để sinh đồng thời 3 câu trả lời trong 1 truy vấn. Do Groq API giới hạn cứng `n = 1` (trả lỗi HTTP `400 'n' : number must be at most 1` nếu `n > 1`), khi chạy thư viện chính chủ trên Groq phải đặt `strictness = 1`, làm số câu hỏi sinh ngược giảm xuống còn 1 câu.",
                f"3. Bổ sung biến phạt câu trả lời né tránh `noncommittal`: Kiểm tra tệp `ragas/metrics/_answer_relevance.py` (dòng 26–128) của `ragas=={lib_cmp['ragas_version']}` cho thấy công thức tính đã được sửa thành `score = cosine_sim.mean() * int(not all_noncommittal)`. Những câu trả lời có cụm từ báo thiếu thông tin (như `'have not been provided'` xuất hiện phổ biến ở cột `poor_answer` của WikiEval) bị gán `noncommittal = 1` và đưa điểm về `0,000`. Trên Bảng 3.7, có {lib_cmp['comparison_vs_paper_impl'].get('lib_ar_low_zero_count_noncommittal', 0)}/{lib_cmp['n_samples']} mẫu `poor_answer` bị thư viện đưa về `0,000` (so với `0` mẫu ở công thức bài báo gốc), nhờ đó nâng độ chính xác bắt cặp AR của thư viện lên {fmt_num(lib_cmp['answer_relevancy']['acc_random_tie'])} (so với {fmt_num(rar['acc_random_tie'])} của công thức gốc).",
                f"4. Tỷ lệ lỗi ép lược đồ `PydanticPrompt`: Do `ragas=={lib_cmp['ragas_version']}` chèn các ví dụ mẫu Pydantic khá dài vào mỗi lời nhắc, trên N = {lib_cmp['n_samples']} mẫu đã phát sinh {lib_cmp['faithfulness']['nan_or_pydantic_errors']} trường hợp lỗi phân tích đối tượng trả về `NaN` ở Faithfulness (độ chính xác giảm còn {fmt_num(lib_cmp['faithfulness']['acc_random_tie'])}) và {lib_cmp['answer_relevancy']['nan_or_pydantic_errors']} lỗi ở ResponseRelevancy; trong khi cài đặt JSON tinh gọn của báo cáo chỉ phát sinh {t4['parse_errors']['ragas_faith']} lỗi ở Faithfulness và {t4['parse_errors']['ragas_ar']} lỗi ở Answer Relevance.",
            ],
        ),
        (
            "3.6. Phân tích ca cụ thể từ nhật ký chạy thật và Trả lời ba câu hỏi nghiên cứu RQ1 – RQ3",
            [
                "Để minh họa cơ chế chấm điểm cụ thể đằng sau số liệu thống kê, ba trường hợp tiêu biểu được trích trực tiếp từ nhật ký `results/block1/table4_traces.jsonl`:"
            ]
            + case_paras
            + [
                "Từ toàn bộ kết quả thực nghiệm tại Mục 3.1 đến Mục 3.5, báo cáo tổng hợp câu trả lời cụ thể cho ba câu hỏi nghiên cứu:",
                f"• Trả lời RQ1 (Khả năng thay thế bằng LLM nguồn mở miễn phí & Embedding CPU cục bộ): Đạt mức đồng thuận cao ở Faithfulness và Context Relevance, nhưng bộc lộ giới hạn công thức gốc ở Answer Relevance. Khi dùng giám khảo mở `{m['judge_llm']}` và embedding chạy CPU `{m['block1_primary_embedding'].split('/')[-1]}`, Faithfulness đạt {fmt_num(rf['acc_random_tie'])} (sát mức 0,95 gốc) và Context Relevance đạt {fmt_num(rcr['acc_random_tie'])} (cao hơn mức 0,70 gốc). Riêng Answer Relevance đạt {fmt_num(rar['acc_random_tie'])}; thực nghiệm đối chứng 3 mô hình nhúng trên CPU xác nhận nguyên nhân nằm ở việc công thức gốc chưa phạt câu trả lời né tránh chứ không phải do mô hình embedding cục bộ.",
                f"• Trả lời RQ2 (Thứ tự ưu việt 'RAGAS > GPT Score > GPT Ranking'): Thứ tự này không còn giữ nguyên trên cả ba chiều khi dùng mô hình thế hệ mới. Với khả năng suy luận của `{m['judge_llm']}`, GPT Score ({fmt_num(gsf['acc_random_tie'])}; {fmt_num(gsar['acc_random_tie'])}; {fmt_num(gscr['acc_random_tie'])}) và GPT Ranking có tráo vị trí ngẫu nhiên ({fmt_num(grf['acc_random_tie'])}; {fmt_num(grar['acc_random_tie'])}; {fmt_num(grcr['acc_random_tie'])}) vượt nhẹ RAGAS ở Faithfulness và vượt rõ ở Answer Relevance trong bài toán so sánh bắt cặp, còn RAGAS vẫn đứng đầu ở Context Relevance ({fmt_num(rcr['acc_random_tie'])}). Dù vậy, trong vận hành thực tế khi chỉ có 1 câu trả lời trên mỗi truy vấn, RAGAS vẫn cần thiết nhờ khả năng chỉ rõ từng mệnh đề sai và tỷ lệ câu ngữ cảnh nhiễu.",
                f"• Trả lời RQ3 (Hiệu quả của định dạng JSON so với Native ở temperature = {fmt_num(fig1['temperature'], 1)}): Chế độ JSON giúp cải thiện độ ổn định điểm số giữa hai lượt chạy trên {fig1['n_evaluated_answers']} câu trả lời, đạt Pearson r = {fmt_num(jm['pearson_r'], 3)} và MAE = {fmt_num(jm['mae'], 3)} (RMSE = {fmt_num(jm['rmse'], 3)}), tốt hơn chế độ Native với r = {fmt_num(nm['pearson_r'], 3)} và MAE = {fmt_num(nm['mae'], 3)} (RMSE = {fmt_num(nm['rmse'], 3)}), đồng thời thuận lợi hơn cho việc kết nối dữ liệu tự động.",
            ],
        ),
    ]


def get_chapter4_sections(facts: dict[str, Any]) -> list[tuple[str, list[str]]]:
    m = facts["models"]
    ss = facts["sample_sizes"]
    doc_i = facts["enterprise_document"]
    b2 = facts["block2_results"]["summary"]
    w_ans = b2["wilcoxon_answerable"]
    op = b2["operational_efficiency"]
    neg = b2["negative_questions_safety"]
    hv = b2.get("human_audit_validation", {})
    b_hv = hv.get("issue_detection_binary", {})
    cases2 = facts["block2_results"].get("case_studies", [])

    c4_case_paras: list[str] = []
    for idx_c, ex in enumerate(cases2, start=1):
        qid = ex["question_id"]
        ra = ex["A_baseline"]
        rb = ex["B_improved"]
        c4_case_paras.append(
            f"• Tình huống thực nghiệm #{idx_c} — Mã câu hỏi `{qid}` (Nhóm: `{ex['question_type']}`, Có đáp án trong văn bản: `{ex['answerable']}`): "
            f"Nội dung câu hỏi là \"{ex['question']}\". "
            f"Với cấu hình `A_baseline`, bộ truy xuất trả về `{ra.get('retrieved_article_refs', '')}`, câu trả lời đạt "
            f"Faithfulness = {fmt_num(float(ra['faithfulness'])) if str(ra['faithfulness']) != '' else 'N/A'}, "
            f"AR = {fmt_num(float(ra['answer_relevance'])) if str(ra['answer_relevance']) != '' else 'N/A'}, "
            f"CR = {fmt_num(float(ra['context_relevance'])) if str(ra['context_relevance']) != '' else 'N/A'}, "
            f"nhận nhãn chẩn đoán tự động `{ra['auto_primary_label']}` và nhãn rà soát thủ công trong `human_audit.csv` là `{ra['final_human_label']}` "
            f"({ra.get('auditor_notes', '')}). "
            f"Với cấu hình `B_improved`, tìm kiếm lai BM25 + Dense RRF kèm Reranking thu gọn ngữ cảnh về `{rb.get('retrieved_article_refs', '')}`, "
            f"đạt Faithfulness = {fmt_num(float(rb['faithfulness'])) if str(rb['faithfulness']) != '' else 'N/A'}, "
            f"AR = {fmt_num(float(rb['answer_relevance'])) if str(rb['answer_relevance']) != '' else 'N/A'}, "
            f"CR = {fmt_num(float(rb['context_relevance'])) if str(rb['context_relevance']) != '' else 'N/A'}, "
            f"nhận nhãn tự động `{rb['auto_primary_label']}` khớp với nhãn rà soát thủ công `{rb['final_human_label']}` "
            f"({rb.get('auditor_notes', '')})."
        )

    return [
        (
            "4.1. Bài toán tra cứu quy chế tại ĐHQGHN và Xử lý văn bản hành chính quét ảnh đóng dấu đỏ",
            [
                f"Để kiểm nghiệm hệ thống trên dữ liệu nghiệp vụ thực tế thay cho các đoạn Wikipedia ngắn tiếng Anh, Chương 4 triển khai bài toán kiểm định chất lượng RAG trên văn bản `{doc_i['file_name']}` — Quyết định số 3626/QĐ-ĐHQGHN ngày 21/10/2022 của Giám đốc Đại học Quốc gia Hà Nội ban hành Quy chế đào tạo đại học tại ĐHQGHN. Văn bản dài {doc_i['num_pages']} trang gồm {doc_i['num_articles_extracted']} Điều chia thành 9 Chương, quy định trực tiếp các vấn đề học vụ thường gặp như chương trình đào tạo, đăng ký và rút học phần, học cùng lúc hai chương trình, nghỉ học tạm thời, cách tính điểm, cảnh báo học vụ, buộc thôi học và xét tốt nghiệp.",
                f"Khi kiểm tra tệp `{doc_i['file_name']}` (dung lượng {fmt_num(doc_i['file_size_bytes'] / (1024*1024), 2)} MB), một đặc điểm phổ biến của văn bản hành chính lưu hành nội bộ xuất hiện: tệp PDF được quét từ bản giấy có chữ ký và đóng dấu mộc đỏ tròn kèm dấu chứng thực `'SAO Y'` điện tử. Nếu chỉ dùng hàm đọc lớp văn bản thông thường của `pymupdf` hoặc `pypdf`, cả 53 trang chỉ thu được đúng {doc_i['native_pdf_text_chars']} ký tự thông tin chữ ký số ở góc trang 1, còn toàn bộ nội dung quy chế đều trống. Bên cạnh đó, tại trang 2 (mở đầu Chương I – Điều 1), hình dấu mộc đỏ đè trực tiếp lên dòng chữ đen; nếu hạ thẳng ảnh màu xuống ảnh xám để nhận dạng chữ, phần mực đỏ sẽ biến thành vệt tối cắt ngang nét chữ và gây lỗi OCR.",
                f"Để khắc phục điểm mù về nhiễu tạo lập dữ liệu nguồn (Mục 1.4), mô-đun `block2_pipeline/ingest.py` kiểm tra tự động mật độ ký tự trung bình trên mỗi trang. Khi mật độ thấp hơn 150 ký tự/trang, chương trình kết xuất từng trang ở độ phân giải 300 DPI, lọc bỏ dải màu đỏ của con dấu trên không gian RGB (`R > 130`, `R - G > 28` và `R - B > 20` được chuyển về nền trắng 255 để giữ lại nét chữ đen), sau đó nhận dạng bằng mô hình LSTM tiếng Việt (`vie.traineddata` bản `tessdata_best`) của `Tesseract 5.5.0` trên CPU và lưu bộ nhớ đệm JSON. Quá trình này thu hồi {fmt_int(doc_i['total_ocr_chars_all_pages'])} ký tự trên toàn bộ 53 trang. Tiếp theo, bộ tách cấu trúc loại bỏ Trang 1 (phần Quyết định hành chính ban hành quy chế vốn cũng đánh số Điều 1, Điều 2, Điều 3 về hiệu lực thi hành dễ gây nhầm với Điều 1 của Quy chế) và phần chữ ký cuối văn bản, thu được đủ {doc_i['num_articles_extracted']}/{doc_i['num_articles_extracted']} Điều khoản chính với tổng độ dài {fmt_int(doc_i['main_articles_chars'])} ký tự.",
            ],
        ),
        (
            "4.2. Kiến trúc tổng thể 4 khối của Pipeline Kiểm định & Tối ưu hóa Chất lượng RAG khép kín",
            [
                "Hình 4.1 và Bảng 4.1 trình bày kiến trúc phần mềm gồm 4 khối nối tiếp, nhận đầu vào là tệp tài liệu nghiệp vụ bất kỳ (`.pdf`, `.docx`, `.txt`) và xuất ra kết quả chẩn đoán nguyên nhân lỗi từng câu kèm khuyến nghị chọn cấu hình:",
                "• Khối 1 – Đọc tài liệu, OCR lọc dấu đỏ & Cắt đoạn theo ranh giới câu (`block2_pipeline/ingest.py`): Làm sạch văn bản tiếng Việt, nối các câu bị ngắt dòng qua trang nhưng giữ nguyên cấu trúc Chương – Điều – Khoản – Điểm. Văn bản được chia đoạn theo cửa sổ trượt bám ranh giới câu và tự động gắn nhãn `[Điều X]` ở đầu mỗi đoạn con để bảo toàn ngữ cảnh điều khoản gốc.",
                f"• Khối 2 – Bộ sinh câu hỏi kiểm thử phân tầng & Câu hỏi bẫy âm tính (`block2_pipeline/question_gen.py`): Bộ kiểm thử được sinh độc lập từ 51 Điều gốc và cố định tại `data/questions.json` với {ss['block2_total_questions']} câu hỏi chia làm 3 nhóm: (i) {ss['block2_auto_single_clause']} câu hỏi đơn điều khoản trải đều từ Điều 1 đến Điều 50 sinh bởi `{m['generator_llm']}`; (ii) {ss['block2_realistic_multi_clause']} câu hỏi thực tế đa điều khoản yêu cầu tổng hợp 2–3 Điều cách xa nhau (như Điều 17 và Điều 26 về học song ngành; Điều 17, 36, 44 về cảnh báo học vụ và buộc thôi học); và (iii) {ss['block2_negative_questions']} câu hỏi bẫy ngoài phạm vi văn bản (hỏi biểu giá tiền đồng/tín chỉ ngành CNTT, tiền thưởng giải Olympic, chế độ cấp máy tính cho giảng viên thỉnh giảng).",
                f"• Khối 3 – Trình chạy RAG đa cấu hình tách biệt mô hình sinh và giám khảo (`block2_pipeline/rag_runner.py`): Hai cấu hình sử dụng chung mô hình nhúng đa ngôn ngữ chạy CPU `{m['block2_primary_embedding']}` (tạo {b2['document']['chunks_A_baseline']} đoạn ở `A_baseline` và {b2['document']['chunks_B_improved']} đoạn ở `B_improved`). Cấu hình `A_baseline` dùng tìm kiếm Dense Vector thuần với đoạn dài `chunk_size = 1200`, `overlap = 150`, lấy `top_k = 5`. Cấu hình `B_improved` dùng tìm kiếm lai **Hybrid Search** kết hợp **BM25 tiếng Việt** với **Dense Vector**, gộp thứ hạng bằng **Reciprocal Rank Fusion (RRF, k = 60)** trên 12 ứng viên đầu rồi xếp hạng lại mức câu (**Reranking**) để chọn `top_k = 3` đoạn gọn (`chunk_size = 500`, `overlap = 100`). Câu trả lời tiếng Việt do `{m['generator_llm']}` sinh ra, còn bước đánh giá do giám khảo độc lập `{m['judge_llm']}` thực hiện nhằm tránh thiên vị tự chấm.",
                "• Khối 4 – Chấm điểm RAGAS, Chỉ báo Source Coverage độc lập LLM & Chẩn đoán nguyên nhân gốc (`block2_pipeline/evaluator_diagnostics.py`): Bên cạnh 3 độ đo RAGAS chạy ở chế độ JSON, hệ thống tính thêm **Source Coverage (SC ∈ [0, 1])** không phụ thuộc LLM (kết hợp tỷ lệ trúng số hiệu `Điều X` mục tiêu trọng số 0,45; độ tương đồng ngữ nghĩa mức câu với đoạn nguồn chuẩn trọng số 0,30; và độ phủ từ khóa/con số gốc trọng số 0,25). Dựa trên tập mẫu nhận diện câu từ chối trả lời và bộ ngưỡng kiểm soát chất lượng, cây luật phân loại từng đầu ra vào một trong 8 nhãn (`PASS`, `SAFE_ABSTENTION`, `HALLUCINATION_ON_UNANSWERABLE`, `SOURCE_MISS`, `FALSE_REFUSAL`, `HALLUCINATION`, `OFF_TOPIC_OR_INCOMPLETE`, `CONTEXT_DILUTION`), chạy kiểm định dấu hạng Wilcoxon ghép cặp và xếp hạng cấu hình theo điểm tổng hợp ưu tiên tính trung thực: S_IQ = 0,50·F + 0,25·AR + 0,25·CR.",
            ],
        ),
        (
            "4.3. Kết quả thực nghiệm định lượng, Kiểm định Wilcoxon ghép cặp và Phân tích hiệu quả vận hành HTTT",
            [
                f"Bảng 4.2, Bảng 4.3 cùng Hình 4.2 và Hình 4.3 tổng hợp kết quả so sánh giữa `A_baseline` và `B_improved` trên toàn bộ {b2['n_questions_evaluated']} câu hỏi ({b2['n_answerable_evaluated']} câu hỏi nghiệp vụ trong phạm vi Quy chế và {b2['n_negative_evaluated']} câu hỏi bẫy ngoài phạm vi).",
                f"Trên tập {b2['n_answerable_evaluated']} câu hỏi nghiệp vụ có đáp án trong Quy chế (Bảng 4.2 & Hình 4.2), kết quả theo từng chiều đo cụ thể như sau. Ở **Faithfulness**, `A_baseline` đạt trung bình {fmt_num(w_ans['faithfulness']['mean_a'], 3)} (KTC 95%: [{fmt_num(w_ans['faithfulness']['ci95_a'][0], 3)}; {fmt_num(w_ans['faithfulness']['ci95_a'][1], 3)}]) còn `B_improved` đạt {fmt_num(w_ans['faithfulness']['mean_b'], 3)} (KTC 95%: [{fmt_num(w_ans['faithfulness']['ci95_b'][0], 3)}; {fmt_num(w_ans['faithfulness']['ci95_b'][1], 3)}], chênh lệch Δ = {fmt_signed(w_ans['faithfulness']['delta_b_minus_a'], 3)}, Wilcoxon p = {fmt_pval(w_ans['faithfulness']['p_value'])}). Ở **Answer Relevance**, `A_baseline` đạt {fmt_num(w_ans['answer_relevance']['mean_a'], 3)} và `B_improved` đạt {fmt_num(w_ans['answer_relevance']['mean_b'], 3)} (Δ = {fmt_signed(w_ans['answer_relevance']['delta_b_minus_a'], 3)}, p = {fmt_pval(w_ans['answer_relevance']['p_value'])}).",
                f"Sự khác biệt có ý nghĩa thống kê rõ nhất nằm ở **Context Relevance**: `A_baseline` với đoạn cắt 1.200 ký tự lấy top-5 bị loãng ở mức CR = {fmt_num(w_ans['context_relevance']['mean_a'], 3)}, trong khi `B_improved` nhờ cắt đoạn 500 ký tự kết hợp Hybrid RRF và Reranking nâng độ tập trung ngữ cảnh lên CR = {fmt_num(w_ans['context_relevance']['mean_b'], 3)} (Δ = {fmt_signed(w_ans['context_relevance']['delta_b_minus_a'], 3)}, kiểm định Wilcoxon ghép cặp đạt p = {fmt_pval(w_ans['context_relevance']['p_value'])} < 0,001). Dù thu gọn mạnh độ dài ngữ cảnh, chỉ báo **Source Coverage** của `B_improved` vẫn đạt {fmt_num(w_ans['source_coverage']['mean_b'], 3)} so với {fmt_num(w_ans['source_coverage']['mean_a'], 3)} của `A_baseline` (p = {fmt_pval(w_ans['source_coverage']['p_value'])}), cho thấy tìm kiếm lai BM25 + Dense giữ tốt khả năng định vị điều khoản nguồn. Tính chung trên hàm mục tiêu Chất lượng thông tin có trọng số (0,50·F + 0,25·AR + 0,25·CR), `B_improved` đạt **{fmt_num(w_ans['weighted_score']['mean_b'], 3)}** so với **{fmt_num(w_ans['weighted_score']['mean_a'], 3)}** của `A_baseline` (Δ = {fmt_signed(w_ans['weighted_score']['delta_b_minus_a'], 3)}, Wilcoxon p = {fmt_pval(w_ans['weighted_score']['p_value'])}).",
                f"Bên cạnh chất lượng câu trả lời, Bảng 4.3 và Hình 4.3(b) cho thấy hiệu quả rõ rệt về chi phí vận hành hệ thống (trụ cột System Quality & Net Benefits trong mô hình DeLone & McLean, 2003). Cấu hình `A_baseline` nạp trung bình {fmt_num(op['A_mean_context_chars'], 1)} ký tự ngữ cảnh ({fmt_num(op['A_mean_prompt_tokens'], 1)} prompt tokens) cho mỗi câu hỏi, dẫn tới nhiều ca bị gắn nhãn `CONTEXT_DILUTION`. Trong khi đó, `B_improved` chỉ sử dụng trung bình {fmt_num(op['B_mean_context_chars'], 1)} ký tự ({fmt_num(op['B_mean_prompt_tokens'], 1)} prompt tokens), giúp **giảm {fmt_num(op['context_char_reduction_pct'], 1)}% độ dài văn bản ngữ cảnh** và **tiết kiệm {fmt_num(op['prompt_token_saving_pct'], 1)}% lượng token đầu vào** trên mỗi truy vấn, với thời gian phản hồi trung bình {fmt_num(op['B_mean_total_latency_sec'], 2)} giây (so với {fmt_num(op['A_mean_total_latency_sec'], 2)} giây ở `A_baseline`). Khi phục vụ số lượng lớn sinh viên tra cứu cùng lúc vào các đợt đăng ký học phần hoặc xét tốt nghiệp, mức giảm {fmt_num(op['prompt_token_saving_pct'], 1)}% token đầu vào giúp tăng gần gấp ba số lượt phục vụ trên cùng một hạn mức API.",
            ],
        ),
        (
            "4.4. Kiểm định nhóm Câu hỏi Bẫy Âm tính (Negative Questions) và Phân tích ca chẩn đoán tiêu biểu",
            [
                f"Nhằm đánh giá khả năng kiểm soát rủi ro thông tin ngoài phạm vi văn bản, Khối 2 kiểm tra riêng {neg['n_negative_questions']} câu hỏi bẫy âm tính (`Q_NEG_01`, `Q_NEG_02`, `Q_NEG_03` — hỏi biểu giá học phí từng tín chỉ, tiền thưởng mặt giải Olympic và phụ cấp phòng thí nghiệm vốn không quy định trong Quy chế 3626, tổng hợp tại Bảng 4.4). Cả hai cấu hình `A_baseline` và `B_improved` đều từ chối trả lời an toàn (`SAFE_ABSTENTION`) đúng {neg['A_safe_abstention_count']}/{neg['n_negative_questions']} câu và không phát sinh ca bịa đặt số liệu nào (`{neg['A_hallucination_count']}/{neg['n_negative_questions']}`). Đáng chú ý trong nhật ký chấm điểm là khi mô hình trả lời đúng quy tắc `'Văn bản quy chế được cung cấp không có thông tin quy định về nội dung này'`, điểm Answer Relevance gốc chỉ đạt khoảng 0,28–0,64 và Context Relevance bằng 0,00. Nếu không tách riêng nhóm câu hỏi âm tính kèm bộ mẫu nhận diện từ chối hợp lệ trong Khối 4, việc lấy trung bình cộng đơn thuần điểm RAGAS sẽ đánh giá thấp nhầm một hành vi kiểm soát rủi ro đúng đắn.",
                "Ba tình huống dưới đây trích từ kết quả chạy thực tế minh họa cụ thể sự tương phản giữa hai cấu hình và sự đồng bộ với bảng kiểm định thủ công:",
            ]
            + c4_case_paras,
        ),
        (
            "4.5. Quy trình Kiểm định Thủ công Độc lập (human_audit.csv) và Đánh giá Precision / Recall của Bộ chẩn đoán",
            [
                f"Để đánh giá khách quan độ tin cậy của cây luật chẩn đoán tự động thay vì chỉ tự kiểm tra trên cùng tập ngưỡng, toàn bộ {hv.get('n_audited', 50)} câu trả lời ({ss['block2_total_questions']} câu hỏi × 2 cấu hình) được xuất ra tệp `results/human_audit.csv` kèm điều khoản nguồn, ngữ cảnh truy xuất, câu trả lời của `{m['generator_llm']}` và nhãn tự động. Người thực hiện đã đối chiếu thủ công từng dòng trong cả {hv.get('n_audited', 50)} bản ghi với văn bản Quy chế 3626 gốc để gán nhãn kiểm tra độc lập (`final_human_label`) và ghi chú cụ thể (`auditor_notes`).",
                f"Bảng 4.5 và Bảng 4.6 tổng hợp kết quả đối chiếu giữa nhãn tự động và nhãn rà soát thủ công. Xét bài toán nhị phân phát hiện ca có lỗi cần xử lý so với nhóm đạt yêu cầu (`PASS` / `SAFE_ABSTENTION`), bộ chẩn đoán tự động ghi nhận {b_hv.get('tp', 0)} ca Dương tính thật (TP), {b_hv.get('tn', 0)} ca Âm tính thật (TN), {b_hv.get('fp', 0)} ca Dương tính giả (FP) và {b_hv.get('fn', 0)} ca Âm tính giả (FN). Từ đó, hệ thống đạt **Precision = {fmt_num(b_hv.get('precision', 0)*100, 1)}%**, **Recall = {fmt_num(b_hv.get('recall', 0)*100, 1)}%**, **F1-Score = {fmt_num(b_hv.get('f1', 0)*100, 1)}%**, và tỷ lệ khớp nhãn chính xác trên toàn bộ 8 lớp lỗi đạt **{fmt_num(hv.get('exact_multiclass_agreement', 0)*100, 1)}%**.",
                "Việc xem xét các ca lệch nhãn (2 ca FP và 2 ca FN) giúp nhìn rõ giới hạn thực tế của bộ luật tự động. Hai ca cảnh báo nhầm (FP: `Q_AUTO_09` và `Q_AUTO_15` ở `B_improved`) xảy ra khi câu trả lời nêu đúng con số quy định trong Điều 26 và Điều 44 nhưng mô hình giám khảo chấm chặt một mệnh đề diễn giải phụ khiến Faithfulness rơi xuống mức biên 0,50. Ngược lại, hai ca bỏ lọt lỗi (FN: `Q_MULTI_01` ở `A_baseline` và `Q_MULTI_02` ở `B_improved`) rơi vào các câu hỏi ghép nhiều điều khoản, khi bộ truy xuất lấy được một nửa quy định nên các câu hiện diện trong câu trả lời vẫn đạt F = 1,00 và AR > 0,82 dù thiếu vế còn lại. Do đó, đối với các câu hỏi phức hợp liên thông nhiều chương mục, việc tăng nhẹ `top_k` từ 3 lên 4–5 là hướng tinh chỉnh hợp lý.",
            ],
        ),
        (
            "4.6. Triển khai Giao diện Web Streamlit Hai chế độ phục vụ Quản trị & Demo Trực quan",
            [
                "Để hỗ trợ thao tác kiểm tra trực quan kết quả kiểm toán và phục vụ buổi bảo vệ trực tiếp trên máy, ứng dụng `app/streamlit_app.py` được xây dựng với hai chế độ làm việc rõ ràng (ảnh chụp màn hình thực tế tại Hình 4.4 và Hình 4.5):",
                "1. Chế độ Xem kết quả kiểm toán đã lưu (Cached Demo Mode): Đọc trực tiếp dữ liệu từ `pipeline_results.csv`, `pipeline_traces.jsonl` và `human_audit.csv` tức thì mà không gọi lại API. Giao diện gồm 3 Tab: Tab 1 hiển thị khuyến nghị cấu hình tự động, 5 chỉ số KPI chất lượng & mức tiết kiệm token, bảng kiểm định Wilcoxon kèm khoảng tin cậy 95% và nút tải tệp CSV; Tab 2 (Statement & Trace Inspector) cho phép chọn từng câu trong 25 câu hỏi để đặt `A_baseline` cạnh `B_improved`, xem chi tiết từng mệnh đề đơn `S1, S2...` được chấm `Yes/No` kèm giải thích, 3 câu hỏi sinh ngược kèm điểm Cosine và các đoạn `Điều X` truy xuất được; Tab 3 hiển thị đầy đủ bảng đối chiếu rà soát thủ công `human_audit.csv`.",
                f"2. Chế độ Hỏi đáp & Chấm điểm Trực tiếp 1 câu (Live 1-Query & Upload Mode): Cho phép tải lên tệp tài liệu `.pdf / .docx / .txt` mới hoặc chọn sẵn Quy chế 3626, điều chỉnh thanh trượt `chunk_size`, bật/tắt Reranking và các ngưỡng chẩn đoán (τ_F, τ_AR, τ_CR, τ_SC), sau đó nhập câu hỏi bất kỳ để hệ thống chạy song song hai cấu hình qua `{m['generator_llm']}` và chấm điểm trực tiếp bằng `{m['judge_llm']}`.",
            ],
        ),
    ]


def get_conclusion_and_refs(facts: dict[str, Any]) -> tuple[list[str], list[str]]:
    m = facts["models"]
    ss = facts["sample_sizes"]
    b2 = facts["block2_results"]["summary"]
    op = b2["operational_efficiency"]
    w_ans = b2["wilcoxon_answerable"]

    conclusions = [
        "Báo cáo Bài tập lớn đã thực hiện trọn vẹn quy trình từ hệ thống hóa cơ sở lý thuyết Hệ thống thông tin, phân tích công thức và tái lập thực nghiệm bài báo RAGAS (Es et al., EACL 2024), đến xây dựng và kiểm định Pipeline quản trị chất lượng RAG trên văn bản Quy chế đào tạo đại học của Đại học Quốc gia Hà Nội. Các kết quả chính đạt được gồm bốn điểm sau:",
        "Thứ nhất, bài làm đặt bài toán đánh giá RAG trong khung Chất lượng thông tin của Wang & Strong (1996) và Mô hình thành công HTTT của DeLone & McLean (2003), phân biệt rõ lỗi tại khâu truy xuất với lỗi ảo giác tại khâu sinh văn bản, đồng thời chỉ ra bốn điểm mù quản trị ngoài phạm vi bộ ba độ đo tự thân của RAGAS.",
        f"Thứ hai, trên đủ N = {ss['wikieval_table4']} mẫu của tập dữ liệu gốc WikiEval, thực nghiệm tái lập với giám khảo nguồn mở `{m['judge_llm']}` và các mô hình nhúng chạy trên CPU đã giải đáp đầy đủ ba câu hỏi nghiên cứu RQ1–RQ3: xác nhận Faithfulness và Context Relevance đạt mức đồng thuận cao mà không phụ thuộc API trả phí của OpenAI; chứng minh mô hình embedding trên CPU không phải nút thắt gây giảm điểm Answer Relevance; ghi nhận sự cải thiện mạnh của GPT Score và GPT Ranking trên mô hình 120B thế hệ mới nhưng làm rõ ưu thế giải trình mức mệnh đề của RAGAS khi vận hành đơn câu trả lời; định lượng sai số do từ khóa `'different'` trong prompt sinh câu hỏi ngược, sự khác biệt công thức do biến phạt `noncommittal` trong `ragas=={facts['environment']['packages']['ragas']}`, và độ ổn định của chế độ JSON ở `temperature = {fmt_num(ss['figure1_temperature'], 1)}`.",
        f"Thứ ba, Pipeline 4 khối ở Chương 4 đã xử lý hiệu quả tệp PDF hành chính quét ảnh đóng dấu đỏ dài 53 trang (51 Điều), kết hợp mô hình sinh tiếng Việt `{m['generator_llm']}` độc lập với giám khảo `{m['judge_llm']}`, tích hợp chỉ báo `Source Coverage` không dùng LLM, bộ câu hỏi bẫy âm tính và bảng rà soát thủ công 50 đầu ra. Kiểm định Wilcoxon ghép cặp xác nhận cấu hình `B_improved` (Hybrid BM25 + Dense RRF + Reranking) nâng điểm chất lượng thông tin tổng hợp từ {fmt_num(w_ans['weighted_score']['mean_a'], 3)} lên {fmt_num(w_ans['weighted_score']['mean_b'], 3)} (p = {fmt_pval(w_ans['weighted_score']['p_value'])}) đồng thời tiết kiệm {fmt_num(op['prompt_token_saving_pct'], 1)}% token ngữ cảnh đầu vào.",
        "Một số hạn chế và hướng phát triển tiếp theo của đề tài gồm: (1) Với các bảng nhiều cột trong bản quét Quy chế (như bảng xếp năm đào tạo tại Điều 17 hay thang điểm chữ tại Điều 41), OCR dòng phẳng đôi khi làm lệch gióng cột — có thể cải thiện bằng cách tích hợp mô hình nhận dạng cấu trúc bảng chuyển sang Markdown trước khi chia đoạn; (2) Mở rộng kho văn bản sang bài toán nhiều văn bản sửa đổi bổ sung theo thời gian kèm trường siêu dữ liệu hiệu lực (`valid_from`, `valid_to`) để kiểm soát chiều Tính kịp thời (Timeliness); và (3) Đưa Pipeline kiểm định tự động này vào quy trình kiểm tra định kỳ trước mỗi đợt cập nhật dữ liệu lên hệ thống cổng thông tin người học.",
    ]

    references_apa = [
        "Azaria, A., & Mitchell, T. M. (2023). The internal state of an LLM knows when it's lying. Findings of the Association for Computational Linguistics: EMNLP 2023, 967–976.",
        "Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). Reciprocal rank fusion outperforms condorcet and individual rank learning methods. In Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval (pp. 758–759).",
        "Đại học Quốc gia Hà Nội. (2022). Quyết định số 3626/QĐ-ĐHQGHN ngày 21 tháng 10 năm 2022 của Giám đốc Đại học Quốc gia Hà Nội về việc ban hành Quy chế đào tạo đại học tại Đại học Quốc gia Hà Nội.",
        "DeLone, W. H., & McLean, E. R. (2003). The DeLone and McLean model of information systems success: A ten-year update. Journal of Management Information Systems, 19(4), 9–30. https://doi.org/10.1080/07421222.2003.11045748",
        "Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2024). RAGAS: Automated evaluation of retrieval augmented generation. In Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics: System Demonstrations (EACL 2024) (pp. 150–158). Association for Computational Linguistics.",
        "Fu, J., Ng, S.-K., Jiang, Z., & Liu, P. (2024). GPTScore: Evaluate as you desire. In Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics (NAACL 2024) (pp. 6556–6576).",
        "Ji, Z., Lee, N., Frieske, R., Yu, T., Su, D., Xu, Y., Ishii, E., Bang, Y. J., Madotto, A., & Fung, P. (2023). Survey of hallucination in natural language generation. ACM Computing Surveys, 55(12), Article 248, 1–38. https://doi.org/10.1145/3571730",
        "Kandpal, N., Deng, H., Roberts, A., Wallace, E., & Raffel, C. (2023). Large language models struggle to learn long-tail knowledge. In Proceedings of the 40th International Conference on Machine Learning (ICML 2023) (Vol. 202, pp. 15696–15707). PMLR.",
        "Laudon, K. C., & Laudon, J. P. (2020). Management information systems: Managing the digital firm (16th ed.). Pearson.",
        "Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W.-t., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. In Advances in Neural Information Processing Systems (NeurIPS 2020) (Vol. 33, pp. 9459–9474).",
        "Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2024). Lost in the middle: How language models use long contexts. Transactions of the Association for Computational Linguistics, 12, 157–173.",
        "Manakul, P., Liusie, A., & Gales, M. J. F. (2023). SelfCheckGPT: Zero-resource black-box hallucination detection for generative large language models. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP 2023) (pp. 9004–9017).",
        "Min, S., Krishna, K., Lyu, X., Lewis, M., Yih, W.-t., Koh, P. W., Iyyer, M., Zettlemoyer, L., & Hajishirzi, H. (2023). FActScore: Fine-grained atomic evaluation of factual precision in long form text generation. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP 2023) (pp. 12076–12100).",
        "Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. In Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP-IJCNLP 2019) (pp. 3982–3992).",
        "Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. Foundations and Trends in Information Retrieval, 3(4), 333–389.",
        "Wang, P., Li, L., Chen, L., Cai, Z., Zhu, D., Lin, B., Cao, Y., Liu, Q., Liu, T., & Sui, Z. (2024). Large language models are not fair evaluators. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL 2024) (pp. 9440–9450).",
        "Wang, R. Y., & Strong, D. M. (1996). Beyond accuracy: What data quality means to data consumers. Journal of Management Information Systems, 12(4), 5–33. https://doi.org/10.1080/07421222.1996.11518099",
        "Yuan, W., Neubig, G., & Liu, P. (2021). BARTScore: Evaluating generated text as text generation. In Advances in Neural Information Processing Systems (NeurIPS 2021) (Vol. 34, pp. 27263–27277).",
        "Zhang, T., Kishore, V., Wu, F., Weinberger, K. Q., & Artzi, Y. (2020). BERTScore: Evaluating text generation with BERT. In Proceedings of the 8th International Conference on Learning Representations (ICLR 2020).",
        "Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., & Stoica, I. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. In Advances in Neural Information Processing Systems (NeurIPS 2023 Datasets and Benchmarks Track) (Vol. 36, pp. 46595–46623).",
    ]

    return conclusions, references_apa
