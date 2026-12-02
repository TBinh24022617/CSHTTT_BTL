"""
Trích xuất sắc nét (300 DPI) các bảng và hình gốc từ bài báo EACL 2024:
Es et al. (2024) - RAGAS: Automated Evaluation of Retrieval Augmented Generation
(2024.eacl-demo.16.pdf) để đưa vào Chương 2 của Báo cáo.
"""
from pathlib import Path
import pymupdf


def crop_pdf_regions(pdf_path: Path, out_dir: Path, dpi: int = 300) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(str(pdf_path))

    # Page 5 (index 4): rect ~ (595.28, 841.89)
    # Page 6 (index 5): rect ~ (595.28, 841.89)
    p5 = doc[4]
    p6 = doc[5]

    # Locate exact caption positions dynamically for precision
    t1_cap = p5.search_for("Table 1:")[0]
    t2_cap = p5.search_for("Table 2:")[0]
    t3_cap = p6.search_for("Table 3:")[0]
    t4_cap = p6.search_for("Table 4:")[0]
    f1_cap = p6.search_for("Figure 1:")[0]

    crops = {
        "paper_table1_faithfulness.png": (
            p5,
            pymupdf.Rect(65, 62, 530, t1_cap.y1 + 6),
        ),
        "paper_table2_answer_relevance.png": (
            p5,
            pymupdf.Rect(65, t1_cap.y1 + 10, 530, t2_cap.y1 + 12),
        ),
        "paper_table3_context_relevance.png": (
            p6,
            pymupdf.Rect(65, 62, 530, t3_cap.y1 + 14),
        ),
        "paper_table4_main_results.png": (
            p6,
            pymupdf.Rect(65, t3_cap.y1 + 22, 295, t4_cap.y1 + 32),
        ),
        "paper_figure1_json_vs_native.png": (
            p6,
            pymupdf.Rect(300, f1_cap.y0 - 131, 532, f1_cap.y1 + 36),
        ),
    }

    saved = {}
    for fname, (page, rect) in crops.items():
        pix = page.get_pixmap(clip=rect, dpi=dpi)
        out_path = out_dir / fname
        pix.save(str(out_path))
        saved[fname] = str(out_path)
        print(f"Saved {fname}: {pix.width}x{pix.height}px -> {out_path}")
    return saved


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    crop_pdf_regions(
        pdf_path=root / "2024.eacl-demo.16.pdf",
        out_dir=root / "results" / "figures" / "paper_originals",
        dpi=300,
    )
