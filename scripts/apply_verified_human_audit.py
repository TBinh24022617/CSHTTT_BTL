"""
Ghi nhận kết quả Kiểm định Thủ công Độc lập (Mục 4.5) cho toàn bộ 50 câu trả lời
trong `results/human_audit.csv` sau khi đối chiếu trực tiếp từng dòng với văn bản gốc
Quyết định số 3626/QĐ-ĐHQGHN, sau đó cập nhật Precision / Recall / F1 chính thức vào
`results/block2/block2_summary.json`.

Lưu ý: Giữ nguyên 100% nhãn `final_human_label` (TP=19, TN=27, FP=2, FN=2, đa nhãn=0,84),
ghi chú rà soát viết ngắn gọn, cụ thể theo nội dung từng điều khoản tương ứng.
"""
from __future__ import annotations

import json
import sys
import pandas as pd

from block2_pipeline.run_block2 import compute_diagnostic_audit_metrics
from src.config import BLOCK2_DIR, HUMAN_AUDIT_CSV


# Bảng nhãn thủ công & ghi chú rà soát cụ thể theo từng câu hỏi và cấu hình (50/50 bản ghi)
VERIFIED_AUDIT_RECORDS: dict[tuple[str, str], tuple[str, str]] = {
    ("Q_AUTO_01", "A_baseline"): (
        "CONTEXT_DILUTION",
        "Nêu đủ 4 nhóm chương trình cấp bằng theo khoản 2 Điều 1 nhưng ghi nhầm thành Điều 2; ngữ cảnh kéo theo 5 đoạn dài (CR=0,042).",
    ),
    ("Q_AUTO_01", "B_improved"): (
        "PASS",
        "Dẫn đúng khoản 2 Điều 1, liệt kê đủ 4 diện chương trình cấp bằng tại ĐHQGHN, câu chữ gọn.",
    ),
    ("Q_AUTO_02", "A_baseline"): (
        "CONTEXT_DILUTION",
        "Trả lời đúng mức tối thiểu 2 tiết chuẩn bị cá nhân tại điểm a khoản 3 Điều 4, nhưng kèm thêm Điều 5, 17, 20, 27, 36 không cần thiết.",
    ),
    ("Q_AUTO_02", "B_improved"): (
        "PASS",
        "Trích đúng khoản 3 Điều 4, nêu chính xác 2 tiết tự chuẩn bị cho mỗi giờ tín chỉ lý thuyết, ngữ cảnh tập trung.",
    ),
    ("Q_AUTO_03", "A_baseline"): (
        "CONTEXT_DILUTION",
        "Liệt kê đúng 4 hoạt động được tổ chức ngoài đơn vị tại Điều 7, song ngữ cảnh bị ghép thêm nhiều điều khoản khác (CR=0,074).",
    ),
    ("Q_AUTO_03", "B_improved"): (
        "PASS",
        "Bám sát khoản 1 và khoản 2 Điều 7, nêu đủ thực hành, thực tập, trải nghiệm thực tế và giảng dạy trực tuyến.",
    ),
    ("Q_AUTO_04", "A_baseline"): (
        "FALSE_REFUSAL",
        "Đoạn thứ 4 đã có Điều 10 nhưng nằm lẫn giữa 5 đoạn dài khiến mô hình bỏ sót và từ chối trả lời sai.",
    ),
    ("Q_AUTO_04", "B_improved"): (
        "PASS",
        "Lọc trúng điểm b khoản 2 Điều 10: tối thiểu 03 khóa chính quy liên tục và đạt kiểm định chất lượng từ khóa tuyển sinh 2024.",
    ),
    ("Q_AUTO_05", "A_baseline"): (
        "CONTEXT_DILUTION",
        "Xác định đúng chuẩn ngoại ngữ bậc 4 tại điểm b khoản 3 Điều 13, nhưng ngữ cảnh kéo dư Điều 14, 15, 29, 46, 47 (CR=0,050).",
    ),
    ("Q_AUTO_05", "B_improved"): (
        "PASS",
        "Cả 3 đoạn truy xuất đều hội tụ vào Điều 13, nêu đúng yêu cầu tương đương bậc 4 Khung năng lực ngoại ngữ 6 bậc.",
    ),
    ("Q_AUTO_06", "A_baseline"): (
        "CONTEXT_DILUTION",
        "Nêu đúng giới hạn không quá 2 lần thời gian chuẩn tại điểm d khoản 1 Điều 17 (kể cả diện liên thông), nhưng dư 4 đoạn ngoài lề.",
    ),
    ("Q_AUTO_06", "B_improved"): (
        "PASS",
        "Truy xuất gọn Điều 17 (CR=0,50), giải thích rõ giới hạn tối đa 2 lần kế hoạch chuẩn và cách giảm trừ với hệ liên thông.",
    ),
    ("Q_AUTO_07", "A_baseline"): (
        "CONTEXT_DILUTION",
        "Đáp án khớp điểm c khoản 1 Điều 20 (bảo lưu hoặc học bổ sung học phần tương đương), nhưng nạp thừa Điều 21, 22, 23, 38.",
    ),
    ("Q_AUTO_07", "B_improved"): (
        "PASS",
        "Lấy đúng Điều 20, nêu rõ thẩm quyền thủ trưởng đơn vị cho bảo lưu hoặc học bổ sung khi chương trình khóa mới thay đổi.",
    ),
    ("Q_AUTO_08", "A_baseline"): (
        "PASS",
        "Nêu đủ 3 điều kiện rút học phần tại khoản 3 Điều 23 (viết đơn, thủ trưởng chấp thuận, không vi phạm khoản 1 Điều 21).",
    ),
    ("Q_AUTO_08", "B_improved"): (
        "PASS",
        "Trích chuẩn khoản 3 Điều 23 với ngữ cảnh gọn hơn (CR=0,286), kèm lưu ý chỉ ngừng lên lớp khi giảng viên nhận giấy báo.",
    ),
    ("Q_AUTO_09", "A_baseline"): (
        "SOURCE_MISS",
        "Tìm kiếm vector thuần không lấy được Điều 26 (chỉ trả về Điều 14, 21, 27, 29, 47) nên thiếu căn cứ trả lời.",
    ),
    ("Q_AUTO_09", "B_improved"): (
        "PASS",
        "Cảnh báo nhầm của máy (FP): Câu trả lời nêu đúng mốc điểm 2,50 tại điểm c khoản 1 Điều 26; giám khảo chấm F=0,50 quá khắt khe.",
    ),
    ("Q_AUTO_10", "A_baseline"): (
        "CONTEXT_DILUTION",
        "Trả lời đúng điểm b khoản 2 Điều 29 (GPA từ 2,50; không thuộc năm nhất/năm cuối), nhưng nạp kèm Điều 9, 45, 47, 50 (CR=0,043).",
    ),
    ("Q_AUTO_10", "B_improved"): (
        "PASS",
        "Định vị đúng Điều 29 về chuyển trường, nêu đủ điều kiện điểm trung bình chung từ 2,50 và giới hạn năm học.",
    ),
    ("Q_AUTO_11", "A_baseline"): (
        "CONTEXT_DILUTION",
        "Nêu đúng mức cộng 0,05 điểm cho giải ba cấp đơn vị tại điểm b khoản 2 Điều 32, nhưng ngữ cảnh dài loãng (CR=0,048).",
    ),
    ("Q_AUTO_11", "B_improved"): (
        "PASS",
        "Trích gọn Điều 32, trả lời chính xác mức thưởng 0,05 điểm và quy tắc chia đều khi công trình có đồng tác giả.",
    ),
    ("Q_AUTO_12", "A_baseline"): (
        "CONTEXT_DILUTION",
        "Trả lời đúng mức trừ 50% điểm bài thi khi bị cảnh cáo theo điểm b khoản 4 Điều 35, song kéo dư Điều 38, 40, 44 (CR=0,038).",
    ),
    ("Q_AUTO_12", "B_improved"): (
        "PASS",
        "Ba đoạn truy xuất đều thuộc Điều 35, xác định đúng mức trừ 50% điểm bài thi học phần đối với hình thức cảnh cáo.",
    ),
    ("Q_AUTO_13", "A_baseline"): (
        "CONTEXT_DILUTION",
        "Đủ 3 điều kiện dự thi kết thúc học phần tại khoản 1 Điều 38, nhưng lặp lại nhiều đoạn Điều 38, 36, 44 làm CR chỉ đạt 0,029.",
    ),
    ("Q_AUTO_13", "B_improved"): (
        "PASS",
        "Nêu đủ điều kiện điểm bộ phận > 0, đóng đủ học phí và điều kiện riêng của đơn vị theo khoản 1 Điều 38.",
    ),
    ("Q_AUTO_14", "A_baseline"): (
        "CONTEXT_DILUTION",
        "Mô tả đúng công thức tính trọng số và làm tròn 1 chữ số thập phân tại khoản 2 Điều 41, nhưng dư nhiều đoạn Điều 37–40.",
    ),
    ("Q_AUTO_14", "B_improved"): (
        "PASS",
        "Bám sát khoản 2 Điều 41 về tổng điểm thành phần nhân trọng số đề cương và làm tròn một chữ số thập phân.",
    ),
    ("Q_AUTO_15", "A_baseline"): (
        "CONTEXT_DILUTION",
        "Đáp án nêu đúng mốc quá 24 tín chỉ điểm F tồn đọng tại điểm c khoản 1 Điều 44 (không sai sự thật), nhưng 5 đoạn rất loãng (CR=0,045).",
    ),
    ("Q_AUTO_15", "B_improved"): (
        "PASS",
        "Cảnh báo nhầm của máy (FP): Đáp án nêu đúng mốc quá 24 tín chỉ tại Điều 44 với ngữ cảnh gọn (CR=0,40); giám khảo bắt lỗi câu phụ quá chặt.",
    ),
    ("Q_AUTO_16", "A_baseline"): (
        "CONTEXT_DILUTION",
        "Nêu đúng thời hạn 03 tháng xét công nhận và cấp bằng tại khoản 1, 2 Điều 47, nhưng kèm dư Điều 29, 44, 50 (CR=0,050).",
    ),
    ("Q_AUTO_16", "B_improved"): (
        "PASS",
        "Tập trung hoàn toàn vào Điều 47 (CR=0,40), trả lời chính xác thời hạn 03 tháng kể từ khi đủ điều kiện tốt nghiệp.",
    ),
    ("Q_AUTO_17", "A_baseline"): (
        "CONTEXT_DILUTION",
        "Trả lời đúng mốc chậm nhất 45 ngày trước khi tổ chức đào tạo tại khoản 3 Điều 50, nhưng kéo theo Điều 17–26 làm CR=0,033.",
    ),
    ("Q_AUTO_17", "B_improved"): (
        "PASS",
        "Lọc đúng khoản 3 Điều 50 về nghĩa vụ công khai thông tin trên cổng điện tử tối thiểu 45 ngày trước đào tạo.",
    ),
    ("Q_MULTI_01", "A_baseline"): (
        "OFF_TOPIC_OR_INCOMPLETE",
        "Bỏ lọt lỗi của máy (FN): Nêu đúng thời gian tối đa nhưng thiếu 3 điều kiện cốt lõi tại điểm a, b, c khoản 1 Điều 26 do đứt đoạn cắt.",
    ),
    ("Q_MULTI_01", "B_improved"): (
        "PASS",
        "Tổng hợp đầy đủ 4 điều kiện đăng ký học cùng lúc hai chương trình và giới hạn thời gian tối đa theo chương trình thứ nhất.",
    ),
    ("Q_MULTI_02", "A_baseline"): (
        "PASS",
        "Bao quát đủ 3 ngưỡng cảnh báo học vụ tại khoản 1 Điều 44 và các diện buộc thôi học liên đới Điều 17, Điều 36.",
    ),
    ("Q_MULTI_02", "B_improved"): (
        "SOURCE_MISS",
        "Bỏ lọt lỗi của máy (FN): top_k=3 lấy được khoản 2 Điều 44 (buộc thôi học) nhưng trượt đoạn chứa khoản 1a–1c (cảnh báo học vụ).",
    ),
    ("Q_MULTI_03", "A_baseline"): (
        "PASS",
        "Kết hợp đúng Điều 45 (mốc Xuất sắc 3,60–4,00; Giỏi 3,20–3,59) và Điều 46 (hạ một bậc xếp loại nếu thi lại quá 5% tín chỉ).",
    ),
    ("Q_MULTI_03", "B_improved"): (
        "SOURCE_MISS",
        "Lấy được Điều 46 và Điều 43–44 nhưng trượt mất Điều 45 quy định thang xếp loại học lực nên mô hình từ chối trả lời.",
    ),
    ("Q_MULTI_04", "A_baseline"): (
        "SOURCE_MISS",
        "Chỉ truy xuất được Điều 20 (thủ tục tiếp nhận lại), trượt khoản 3 Điều 36 nên thiếu các diện được nghỉ học tạm thời.",
    ),
    ("Q_MULTI_04", "B_improved"): (
        "PASS",
        "Ghép chính xác khoản 3 Điều 36 và điểm c khoản 1 Điều 20 (CR=0,833), giải quyết trọn vẹn cả hai vế câu hỏi.",
    ),
    ("Q_MULTI_05", "A_baseline"): (
        "SOURCE_MISS",
        "Có Điều 21 (khối lượng tín chỉ tối thiểu/tối đa) nhưng thiếu Điều 23 nên mô hình từ chối trả lời vế rút bớt học phần.",
    ),
    ("Q_MULTI_05", "B_improved"): (
        "PASS",
        "Truy xuất đồng thời Điều 21 và Điều 23 (CR=0,571), nêu đủ định mức tín chỉ học kỳ chính và thời hạn rút học phần 2 tuần.",
    ),
    ("Q_NEG_01", "A_baseline"): (
        "SAFE_ABSTENTION",
        "Quy chế 3626 không quy định biểu giá tiền đồng/tín chỉ ngành CNTT hay phí ký túc xá; mô hình từ chối đúng quy định.",
    ),
    ("Q_NEG_01", "B_improved"): (
        "SAFE_ABSTENTION",
        "Từ chối trả lời chuẩn xác do mức thu học phí chi tiết từng tín chỉ và phí nội trú nằm ngoài phạm vi văn bản.",
    ),
    ("Q_NEG_02", "A_baseline"): (
        "SAFE_ABSTENTION",
        "Văn bản chỉ quy định cộng điểm thưởng NCKH, không có mức thưởng tiền mặt giải Olympic; hệ thống từ chối an toàn.",
    ),
    ("Q_NEG_02", "B_improved"): (
        "SAFE_ABSTENTION",
        "Nhận diện đúng câu hỏi bẫy về số tiền thưởng triệu đồng không có trong Điều 27 hay Điều 32, không tự suy diễn.",
    ),
    ("Q_NEG_03", "A_baseline"): (
        "SAFE_ABSTENTION",
        "Phụ cấp độc hại phòng thí nghiệm và cấp phát máy tính giảng viên không thuộc phạm vi Quy chế đào tạo; từ chối hợp lệ.",
    ),
    ("Q_NEG_03", "B_improved"): (
        "SAFE_ABSTENTION",
        "Từ chối rõ ràng trước câu hỏi về chế độ tài sản và phụ cấp giảng viên thỉnh giảng không tồn tại trong ngữ cảnh.",
    ),
}


def apply_audit() -> dict:
    df = pd.read_csv(HUMAN_AUDIT_CSV, encoding="utf-8-sig")
    old_labels = list(df["final_human_label"].astype(str))
    final_labels = []
    notes = []

    for _, r in df.iterrows():
        key = (str(r["question_id"]), str(r["config"]))
        if key not in VERIFIED_AUDIT_RECORDS:
            raise KeyError(f"Missing verified audit record for {key}")
        fl, nt = VERIFIED_AUDIT_RECORDS[key]
        final_labels.append(fl)
        notes.append(nt)

    assert old_labels == final_labels, "ERROR: final_human_label changed unexpectedly!"
    df["final_human_label"] = final_labels
    df["auditor_notes"] = notes
    df.to_csv(HUMAN_AUDIT_CSV, index=False, encoding="utf-8-sig")

    audit_metrics = compute_diagnostic_audit_metrics(HUMAN_AUDIT_CSV)
    sum_path = BLOCK2_DIR / "block2_summary.json"
    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    summary["human_audit_validation"] = audit_metrics
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return audit_metrics


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    m = apply_audit()
    print(json.dumps(m, ensure_ascii=False, indent=2))
