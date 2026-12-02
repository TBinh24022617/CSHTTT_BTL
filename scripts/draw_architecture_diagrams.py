"""
Sinh 3 sơ đồ kiến trúc lý thuyết & phương pháp luận độ phân giải cao (300 DPI, tiếng Việt chuẩn,
không chứa ký tự emoji/subscript thiếu glyph gây ô vuông trên font Arial Windows)
để chèn trực tiếp vào Chương 1, Chương 2 và Chương 4 của Báo cáo:
1. fig1_1_rag_is_architecture.png
2. fig2_1_statement_verification_flow.png
3. fig4_1_block2_pipeline_architecture.png
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from src.config import FIGURES_DIR, GENERATOR_MODEL, JUDGE_MODEL, BLOCK2_PRIMARY_EMBED


def _setup() -> None:
    plt.rcParams["font.sans-serif"] = ["Arial", "Segoe UI", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _draw_box(ax, x, y, w, h, title, body, fc="#eef4fb", ec="#2b5c8f", title_color="#102a43", fontsize=9.0):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.6,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h - 0.028,
        title,
        ha="center",
        va="top",
        fontsize=fontsize + 0.7,
        fontweight="bold",
        color=title_color,
    )
    if body:
        ax.text(
            x + w / 2,
            y + (h - 0.055) / 2,
            body,
            ha="center",
            va="center",
            fontsize=fontsize - 0.3,
            color="#1f2933",
            linespacing=1.35,
        )


def _arrow(ax, x1, y1, x2, y2, color="#334e68", style="-|>", lw=1.6, rad=0.0):
    conn = f"arc3,rad={rad}" if rad != 0.0 else "arc3,rad=0.0"
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle=style,
        connectionstyle=conn,
        mutation_scale=14,
        linewidth=lw,
        color=color,
    )
    ax.add_patch(arr)


def draw_fig1_rag_is_architecture(out_dir: Path = FIGURES_DIR) -> Path:
    _setup()
    fig, ax = plt.subplots(figsize=(14.2, 6.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.985,
        "MÔ HÌNH HÓA HỆ THỐNG RAG DƯỚI GÓC NHÌN QUẢN TRỊ CHẤT LƯỢNG THÔNG TIN (IS PERSPECTIVE)",
        ha="center",
        va="top",
        fontsize=12.5,
        fontweight="bold",
        color="#102a43",
    )

    y0, h0, w0 = 0.46, 0.27, 0.165
    xs = [0.025, 0.22, 0.415, 0.61, 0.805]
    blocks = [
        ("1. NGUỒN DỮ LIỆU\nTỔ CHỨC", "Văn bản quy chế,\nhợp đồng, SOP\n(PDF scan / DOCX)", "#f0f4f8", "#486581"),
        ("2. XỬ LÝ & LƯU TRỮ\nTRI THỨC", "OCR lọc nhiễu,\ncắt đoạn (Chunking),\nVector & Chỉ mục BM25", "#e6f2ff", "#1d4ed8"),
        ("3. KHỐI TRUY XUẤT\n(RETRIEVAL)", "Đối sánh truy vấn q\nvới kho tri thức\nsinh ngữ cảnh c(q)", "#e6fffa", "#0f766e"),
        ("4. KHỐI SINH TT\n(GENERATION)", "LLM tổng hợp c(q)\nsinh câu trả lời a_s(q)\nphục vụ người dùng", "#fef3c7", "#b45309"),
        ("5. RA QUYẾT ĐỊNH\nNGHIỆP VỤ", "Cán bộ / Sinh viên\ntác nghiệp & tuân thủ\n(DeLone & McLean)", "#ede9fe", "#6d28d9"),
    ]
    for (title, body, fc, ec), x in zip(blocks, xs):
        _draw_box(ax, x, y0, w0, h0, title, body, fc=fc, ec=ec, fontsize=8.8)

    for i in range(4):
        _arrow(ax, xs[i] + w0 + 0.014, y0 + h0 / 2, xs[i + 1] - 0.014, y0 + h0 / 2)

    # Hàng trên: 2 Điểm phát sinh lỗi độc lập (tách rõ khỏi dòng tiêu đề chính)
    _draw_box(
        ax,
        0.31,
        0.79,
        0.29,
        0.115,
        "ĐIỂM LỖI #1: LỖI TRUY XUẤT",
        "Trượt nguồn (Source Miss) hoặc Ngữ cảnh loãng (Dilution)",
        fc="#fee2e2",
        ec="#dc2626",
        title_color="#991b1b",
        fontsize=8.3,
    )
    _arrow(ax, 0.46, 0.775, 0.495, 0.745, color="#dc2626")

    _draw_box(
        ax,
        0.63,
        0.79,
        0.33,
        0.115,
        "ĐIỂM LỖI #2: LỖI SINH (ẢO GIÁC)",
        "Ảo giác nội tại (bóp méo c(q)) & Ngoại tại (bịa ngoài c(q))",
        fc="#fee2e2",
        ec="#b91c1c",
        title_color="#991b1b",
        fontsize=8.3,
    )
    _arrow(ax, 0.76, 0.775, 0.70, 0.745, color="#b91c1c")

    # Hàng dưới
    _draw_box(
        ax,
        0.03,
        0.06,
        0.57,
        0.31,
        "TẦNG KIỂM ĐỊNH TỰ ĐỘNG RAGAS (Ánh xạ Khung IQ Wang & Strong, 1996)",
        "• Context Relevance (CR) -> Chiều Concise / Appropriate Amount (Kiểm soát nhiễu tại Khối 3)\n"
        "• Faithfulness (F) -> Chiều Intrinsic Believability & Free-of-Error (Chặn ảo giác tại Khối 4)\n"
        "• Answer Relevance (AR) -> Chiều Contextual Relevancy & Completeness (Độ sát câu hỏi tại Khối 4)",
        fc="#ecfdf5",
        ec="#059669",
        title_color="#065f46",
        fontsize=8.6,
    )
    _arrow(ax, 0.495, 0.445, 0.35, 0.385, color="#059669")
    _arrow(ax, 0.69, 0.445, 0.46, 0.385, color="#059669")

    _draw_box(
        ax,
        0.63,
        0.06,
        0.34,
        0.31,
        "KHOẢNG TRỐNG QUẢN TRỊ NGOÀI PHẠM VI RAGAS",
        "• Tính kịp thời (Timeliness): Văn bản hết hiệu lực\n"
        "• Độ chính xác nguồn gốc: Lỗi OCR / sai lệch dữ liệu gốc\n"
        "• Độ phủ nguồn thực (Source Coverage): Từ chối sai\n"
        "-> Cần bổ sung Kiểm soát Ingest & Source Coverage!",
        fc="#fff7ed",
        ec="#ea580c",
        title_color="#9a3412",
        fontsize=8.5,
    )

    out_path = out_dir / "fig1_1_rag_is_architecture.png"
    fig.savefig(str(out_path), bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def draw_fig2_statement_verification(out_dir: Path = FIGURES_DIR) -> Path:
    _setup()
    fig, ax = plt.subplots(figsize=(13.8, 5.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.975,
        "CƠ CHẾ PHÂN RÃ MỆNH ĐỀ NGUYÊN TỬ & KIỂM CHỨNG BẮT LỖI ẢO GIÁC CỦA ĐỘ ĐO FAITHFULNESS",
        ha="center",
        va="top",
        fontsize=12.0,
        fontweight="bold",
        color="#102a43",
    )

    _draw_box(
        ax,
        0.02,
        0.53,
        0.25,
        0.33,
        "ĐẦU VÀO CÂU TRẢ LỜI a_s(q)",
        '"Christopher Nolan đạo diễn phim\nOppenheimer và Brad Pitt đóng vai\nchính J. Robert Oppenheimer."',
        fc="#f8fafc",
        ec="#475569",
        fontsize=8.6,
    )

    _draw_box(
        ax,
        0.02,
        0.09,
        0.25,
        0.34,
        "NGỮ CẢNH TRUY XUẤT c(q)",
        '"Oppenheimer (2023) do Christopher\nNolan viết kịch bản và đạo diễn.\nCillian Murphy thủ vai Oppenheimer..."',
        fc="#eff6ff",
        ec="#2563eb",
        fontsize=8.5,
    )

    _draw_box(
        ax,
        0.32,
        0.53,
        0.29,
        0.33,
        "BƯỚC 1: TÁCH MỆNH ĐỀ S(a_s(q))",
        "s1: Christopher Nolan đạo diễn\n    bộ phim Oppenheimer.\n\n"
        "s2: Brad Pitt đóng vai J. Robert\n    Oppenheimer trong phim.",
        fc="#fef9c3",
        ec="#ca8a04",
        fontsize=8.6,
    )
    _arrow(ax, 0.284, 0.695, 0.306, 0.695)

    _draw_box(
        ax,
        0.66,
        0.49,
        0.32,
        0.37,
        "BƯỚC 2: HÀM KIỂM CHỨNG v(s_i, c(q))",
        "• v(s1, c(q)) = Yes (1) [HỢP LỆ]\n  Khớp trực tiếp câu 1 trong c(q).\n\n"
        "• v(s2, c(q)) = No (0) [ẢO GIÁC]\n  Mâu thuẫn với c(q) (Cillian Murphy,\n  không phải Brad Pitt).",
        fc="#ecfdf5",
        ec="#059669",
        fontsize=8.5,
    )
    _arrow(ax, 0.624, 0.695, 0.646, 0.695)
    # Đường cong đi qua khe thoáng giữa hàng trên và hàng dưới, không cắt qua hộp Bước 3
    _arrow(ax, 0.284, 0.34, 0.646, 0.56, color="#2563eb", rad=-0.10)

    _draw_box(
        ax,
        0.35,
        0.09,
        0.63,
        0.29,
        "BƯỚC 3: TỔNG HỢP ĐIỂM TRUNG THỰC TƯỜNG MINH F = |V| / |S|",
        "|S| = 2 mệnh đề nguyên tử   |   |V| = 1 mệnh đề được chứng minh   =>   Faithfulness F = 1 / 2 = 0,50\n"
        "Ưu điểm vượt trội so với GPT Score: Chỉ rõ chính xác mệnh đề s2 bị ảo giác thay vì một con số hộp đen cảm tính.",
        fc="#ede9fe",
        ec="#7c3aed",
        title_color="#4c1d95",
        fontsize=8.6,
    )
    _arrow(ax, 0.82, 0.475, 0.76, 0.395, color="#7c3aed")

    out_path = out_dir / "fig2_1_statement_verification_flow.png"
    fig.savefig(str(out_path), bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def draw_fig4_pipeline_architecture(out_dir: Path = FIGURES_DIR) -> Path:
    _setup()
    fig, ax = plt.subplots(figsize=(14.2, 6.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.975,
        "KIẾN TRÚC PIPELINE KHÉP KÍN KIỂM ĐỊNH & TỐI ƯU HÓA CHẤT LƯỢNG RAG CHO TÀI LIỆU NGHIỆP VỤ (KHỐI 2)",
        ha="center",
        va="top",
        fontsize=12.0,
        fontweight="bold",
        color="#102a43",
    )

    _draw_box(
        ax,
        0.02,
        0.48,
        0.21,
        0.38,
        "KHỐI 1: INGEST & CHUNK",
        "• Đọc PDF / DOCX / TXT\n"
        "• Tự động phát hiện PDF scan\n"
        "  + Lọc dấu đỏ + OCR Việt\n"
        "• Tách Điều 1..51 sạch\n"
        "• Cắt đoạn theo ranh giới câu",
        fc="#e0f2fe",
        ec="#0284c7",
        fontsize=8.4,
    )

    _draw_box(
        ax,
        0.26,
        0.48,
        0.21,
        0.38,
        "KHỐI 2: QUESTION SUITE",
        f"• Mô hình: {GENERATOR_MODEL}\n"
        "• 17 câu tự sinh trải đều\n"
        "  từ Điều 1..51 (WikiEval rule)\n"
        "• 5 câu tổng hợp đa điều khoản\n"
        "• 3 câu bẫy âm tính ngoài VB",
        fc="#fef3c7",
        ec="#d97706",
        fontsize=8.4,
    )

    _draw_box(
        ax,
        0.50,
        0.48,
        0.23,
        0.38,
        "KHỐI 3: MULTI-CONFIG RAG",
        f"• Embed: {BLOCK2_PRIMARY_EMBED.split('/')[-1]}\n"
        "• A_baseline: Dense thuần\n"
        "  (chunk=1200, overlap=150, k=5)\n"
        "• B_improved: Hybrid BM25+Dense\n"
        "  RRF + Rerank (chunk=500, k=3)\n"
        f"• Sinh đáp án: {GENERATOR_MODEL}",
        fc="#dcfce7",
        ec="#16a34a",
        fontsize=8.2,
    )

    _draw_box(
        ax,
        0.76,
        0.48,
        0.22,
        0.38,
        "KHỐI 4: CHẤM & CHẨN ĐOÁN",
        f"• Giám khảo: {JUDGE_MODEL}\n"
        "• RAGAS JSON (F, AR, CR)\n"
        "• Source Coverage (độc lập LLM)\n"
        "• Suy luận nguyên nhân gốc\n"
        "• Kiểm định Wilcoxon ghép cặp\n"
        "• Khuyến nghị (0,5 / 0,25 / 0,25)",
        fc="#f3e8ff",
        ec="#7e22ce",
        fontsize=8.2,
    )

    _arrow(ax, 0.242, 0.67, 0.248, 0.67)
    _arrow(ax, 0.482, 0.67, 0.488, 0.67)
    _arrow(ax, 0.742, 0.67, 0.748, 0.67)

    _draw_box(
        ax,
        0.08,
        0.07,
        0.84,
        0.29,
        "TẦNG QUẢN TRỊ CON NGƯỜI TRONG VÒNG LẶP & GIAO DIỆN WEB STREAMLIT (app/streamlit_app.py)",
        "• Xuất bảng kiểm định thủ công human_audit.csv -> Đối chiếu nhãn người chấm tính Precision / Recall bộ chẩn đoán (Mục 4.5)\n"
        "• Chế độ 1 (Cached Demo): Trình chiếu tức thì bảng tổng quan, Wilcoxon, biểu đồ & soi từng mệnh đề Đúng/Sai phục vụ bảo vệ 1-1\n"
        "• Chế độ 2 (Live 1-Query): Tải tài liệu mới, tùy chỉnh tham số và chạy đối sánh + chấm điểm thời gian thực cho câu hỏi bất kỳ",
        fc="#f1f5f9",
        ec="#334155",
        title_color="#0f172a",
        fontsize=8.6,
    )
    _arrow(ax, 0.87, 0.466, 0.74, 0.375, color="#334155")
    _arrow(ax, 0.40, 0.375, 0.58, 0.466, color="#334155")

    out_path = out_dir / "fig4_1_block2_pipeline_architecture.png"
    fig.savefig(str(out_path), bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p1 = draw_fig1_rag_is_architecture()
    p2 = draw_fig2_statement_verification()
    p3 = draw_fig4_pipeline_architecture()
    print("Saved architecture diagrams:", p1, p2, p3)
