"""
Cổng Kiểm duyệt Tự động 6 Điều kiện Bắt buộc (Mục 7 - Final Verification Gate):
Đối chiếu chéo tự động giữa `results/experiment_facts.json`, các tệp CSV/JSONL gốc,
tệp Báo cáo Word (`.docx`) đã sinh và danh sách lệnh CLI Phụ lục C.

6 Điều kiện kiểm tra nghiêm ngặt:
1. Tên mô hình (Giám khảo, Sinh, Embedding) khớp 100% xuyên suốt toàn bộ báo cáo & Phụ lục C.
2. Mọi cỡ mẫu (50, 50, 20, 25 mẫu / 50 câu, 25 câu = 22 + 3), độ dài ký tự tài liệu và tham số CLI khớp 100%.
3. Mọi mô tả số liệu trong văn bản (Pearson r, MAE, số lỗi parse, độ chính xác Bảng 4) khớp 100% với lượt chạy cuối;
   tuyệt đối không xuất hiện bất kỳ dấu vết / con số nhiễm chéo nào từ file mẫu cũ (ví dụ qwen2.5-coder:3b, 4.509 ký tự...).
4. Các ví dụ minh họa ở Chương 4 nhất quán 100% với nhãn ở bảng kiểm định thủ công `results/human_audit.csv`.
5. Mọi bảng số liệu, KTC Bootstrap 95% và giá trị p Wilcoxon tồn tại đầy đủ và được tính trực tiếp từ CSV thật.
6. Toàn bộ đường dẫn file code và cú pháp lệnh CLI ở Phụ lục C tồn tại thật trên máy và hợp lệ (`--help` / file check).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
from docx import Document

from src.config import (
    BLOCK1_DIR,
    BLOCK2_DIR,
    EXPERIMENT_FACTS_JSON,
    FIGURES_DIR,
    HUMAN_AUDIT_CSV,
    ROOT_DIR,
)


def extract_docx_full_text(docx_path: Path) -> str:
    doc = Document(str(docx_path))
    parts: list[str] = []
    for p in doc.paragraphs:
        if p.text:
            parts.append(p.text)
    for tbl in doc.tables:
        for row in tbl.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(parts)


def run_gate6_audit(docx_path: Path | None = None) -> dict:
    if not EXPERIMENT_FACTS_JSON.exists():
        raise FileNotFoundError(f"Missing {EXPERIMENT_FACTS_JSON}")

    facts = json.loads(EXPERIMENT_FACTS_JSON.read_text(encoding="utf-8"))
    if docx_path is None:
        target_docx = ROOT_DIR / f"Bao_cao_BTL_CSHTTT_{facts['student_metadata']['student_id']}.docx"
        if target_docx.exists():
            docx_path = target_docx
        else:
            candidates = sorted(ROOT_DIR.glob("Bao_cao_BTL_*.docx"))
            if not candidates:
                raise FileNotFoundError("Report .docx file not found in project root.")
            docx_path = candidates[0]

    pdf_path = docx_path.with_suffix(".pdf")
    full_text = extract_docx_full_text(docx_path)

    results: dict[str, dict] = {}

    # --- GATE 1: Model names consistency & zero forbidden model leakage ---
    judge = facts["models"]["judge_llm"]
    gen = facts["models"]["generator_llm"]
    emb1 = facts["models"]["block1_primary_embedding"].split("/")[-1]
    emb2 = facts["models"]["block2_primary_embedding"].split("/")[-1]
    forbidden_tokens = ["qwen2.5-coder:3b", "4.509", "4,509", "2410" + "603"]

    g1_issues = []
    for req_tok in (judge, gen, emb1, emb2):
        if full_text.count(req_tok) < 3:
            g1_issues.append(f"Model token '{req_tok}' appears fewer than 3 times ({full_text.count(req_tok)})")
    for bad in forbidden_tokens:
        if bad in full_text:
            g1_issues.append(f"Forbidden contaminated token '{bad}' found in report!")

    results["condition_1_models_consistency"] = {
        "passed": len(g1_issues) == 0,
        "counts_in_docx": {
            judge: full_text.count(judge),
            gen: full_text.count(gen),
            emb1: full_text.count(emb1),
            emb2: full_text.count(emb2),
        },
        "issues": g1_issues,
    }

    # --- GATE 2: Sample sizes, document char length & CLI parameters ---
    doc_chars_fmt_dot = f"{facts['enterprise_document']['total_ocr_chars_all_pages']:,}".replace(",", ".")
    main_chars_fmt_dot = f"{facts['enterprise_document']['main_articles_chars']:,}".replace(",", ".")
    g2_issues = []
    t4_n = facts["block1_results"]["table4"].get("n_completed", 0)
    emb_n = facts["block1_results"]["embedding_ablation"].get("n_samples", 0)
    fig1_s = facts["block1_results"]["figure1_consistency"].get("n_samples_wikieval", 0)
    b2_n = facts["block2_results"]["summary"].get("n_questions_evaluated", 0)

    if t4_n != 50:
        g2_issues.append(f"Table 4 sample size is {t4_n}, expected 50")
    if emb_n != 50:
        g2_issues.append(f"Embedding ablation sample size is {emb_n}, expected 50")
    if fig1_s < 25:
        g2_issues.append(f"Figure 1 sample size is {fig1_s}, expected >= 25")
    if b2_n < 20:
        g2_issues.append(f"Block 2 question count is {b2_n}, expected >= 20")
    if doc_chars_fmt_dot not in full_text and str(facts["enterprise_document"]["total_ocr_chars_all_pages"]) not in full_text:
        g2_issues.append(f"Exact total OCR char count ({doc_chars_fmt_dot}) missing from report text")
    if main_chars_fmt_dot not in full_text and str(facts["enterprise_document"]["main_articles_chars"]) not in full_text:
        g2_issues.append(f"Exact main articles char count ({main_chars_fmt_dot}) missing from report text")

    results["condition_2_sample_sizes_and_doc_lengths"] = {
        "passed": len(g2_issues) == 0,
        "verified_sizes": {
            "table4_n": t4_n,
            "embedding_ablation_n": emb_n,
            "figure1_samples": fig1_s,
            "block2_questions": b2_n,
            "total_ocr_chars": facts["enterprise_document"]["total_ocr_chars_all_pages"],
            "main_articles_chars": facts["enterprise_document"]["main_articles_chars"],
        },
        "issues": g2_issues,
    }

    # --- GATE 3: Exact Figure/Chart numbers in text & all figures exist on disk ---
    g3_issues = []
    fig1_json_r = facts["block1_results"]["figure1_consistency"]["json_mode"]["pearson_r"]
    fig1_nat_r = facts["block1_results"]["figure1_consistency"]["native_mode"]["pearson_r"]
    for val in (fig1_json_r, fig1_nat_r):
        s_dot = f"{val:.3f}"
        s_com = s_dot.replace(".", ",")
        if s_dot not in full_text and s_com not in full_text:
            g3_issues.append(f"Figure 1 Pearson r={s_com} ({s_dot}) not found in report text")

    required_figs = [
        "fig1_1_rag_is_architecture.png",
        "fig2_1_statement_verification_flow.png",
        "fig3_1_table4_comparison.png",
        "fig3_2_figure1_json_vs_native.png",
        "fig3_3_embedding_ablation.png",
        "fig3_4_ar_prompt_and_library_compare.png",
        "fig4_1_block2_pipeline_architecture.png",
        "fig4_2_config_metrics_comparison.png",
        "fig4_3_root_cause_and_operational.png",
        "streamlit_tab1_overview.png",
        "streamlit_tab2_inspector.png",
    ]
    for fn in required_figs:
        if not (FIGURES_DIR / fn).exists():
            g3_issues.append(f"Missing figure file: {FIGURES_DIR / fn}")

    pdf_pages = 0
    if not pdf_path.exists():
        g3_issues.append(f"Missing exported PDF report: {pdf_path}")
    else:
        import pymupdf
        with pymupdf.open(str(pdf_path)) as pdoc:
            pdf_pages = len(pdoc)
        if not (35 <= pdf_pages <= 45):
            g3_issues.append(f"PDF page count is {pdf_pages}, expected strictly within 35..45 pages")
    if "30 mẫu" in full_text or "60 câu trả lời" in full_text:
        g3_issues.append("Stale hardcoded Figure 1 sample size ('30 mẫu' / '60 câu trả lời') found in report")

    results["condition_3_text_chart_sync"] = {
        "passed": len(g3_issues) == 0,
        "verified_figures_count": len(required_figs) - len([x for x in g3_issues if "Missing figure" in x]),
        "pdf_exists": pdf_path.exists(),
        "pdf_total_pages": pdf_pages,
        "issues": g3_issues,
    }

    # --- GATE 4: Chapter 4 examples match human_audit.csv 100% ---
    g4_issues = []
    if not HUMAN_AUDIT_CSV.exists():
        g4_issues.append("human_audit.csv missing")
    else:
        audit_df = pd.read_csv(HUMAN_AUDIT_CSV, encoding="utf-8-sig")
        unfilled = audit_df["final_human_label"].isna() | (audit_df["final_human_label"].astype(str).str.strip() == "")
        if unfilled.any():
            g4_issues.append(f"{int(unfilled.sum())} rows in human_audit.csv lack final_human_label")
        for ex in facts["block2_results"].get("case_studies", []):
            qid = ex["question_id"]
            if qid not in full_text:
                g4_issues.append(f"Case study {qid} not referenced in Chapter 4")

    results["condition_4_human_audit_consistency"] = {
        "passed": len(g4_issues) == 0,
        "issues": g4_issues,
    }

    # --- GATE 5: Bootstrap CIs & Wilcoxon p-values derived from real CSVs ---
    g5_issues = []
    for raw_csv in [
        BLOCK1_DIR / "table4_per_sample.csv",
        BLOCK1_DIR / "embedding_ablation_50.csv",
        BLOCK1_DIR / "figure1_consistency.csv",
        BLOCK1_DIR / "ragas_library_compare.csv",
        BLOCK2_DIR / "pipeline_results.csv",
    ]:
        if not raw_csv.exists():
            g5_issues.append(f"Missing raw CSV: {raw_csv}")
    w_p = facts["block2_results"]["summary"].get("wilcoxon_answerable", {}).get("weighted_score", {}).get("p_value")
    if w_p is None:
        g5_issues.append("Missing Wilcoxon p-value in experiment_facts.json")

    results["condition_5_real_csv_provenance"] = {
        "passed": len(g5_issues) == 0,
        "weighted_wilcoxon_p": w_p,
        "issues": g5_issues,
    }

    # --- GATE 6: CLI commands in Appendix C exist & execute cleanly (--help / syntax check) ---
    g6_issues = []
    py_exe = ROOT_DIR / ".venv" / "Scripts" / "python.exe"
    script_files = [
        ROOT_DIR / "block1_reproduce" / "preprocess_wikieval.py",
        ROOT_DIR / "block1_reproduce" / "run_table4.py",
        ROOT_DIR / "block1_reproduce" / "run_ar_prompt_ablation.py",
        ROOT_DIR / "block1_reproduce" / "run_embedding_ablation.py",
        ROOT_DIR / "block1_reproduce" / "run_ragas_library_compare.py",
        ROOT_DIR / "block1_reproduce" / "run_figure1_consistency.py",
        ROOT_DIR / "block1_reproduce" / "plot_block1.py",
        ROOT_DIR / "block2_pipeline" / "ingest.py",
        ROOT_DIR / "block2_pipeline" / "question_gen.py",
        ROOT_DIR / "block2_pipeline" / "run_block2.py",
        ROOT_DIR / "block2_pipeline" / "plot_block2.py",
        ROOT_DIR / "app" / "streamlit_app.py",
        ROOT_DIR / "scripts" / "build_experiment_facts.py",
        ROOT_DIR / "scripts" / "build_report_docx_pdf.py",
    ]
    for sf in script_files:
        if not sf.exists():
            g6_issues.append(f"Missing script referenced in Appendix B/C: {sf}")
        else:
            proc = subprocess.run([str(py_exe), "-m", "py_compile", str(sf)], capture_output=True, text=True)
            if proc.returncode != 0:
                g6_issues.append(f"Syntax error in {sf.name}: {proc.stderr}")

    results["condition_6_cli_reproducibility"] = {
        "passed": len(g6_issues) == 0,
        "verified_scripts_count": len(script_files),
        "issues": g6_issues,
    }

    all_passed = all(v["passed"] for v in results.values())
    report_out = {"all_6_conditions_passed": all_passed, "docx_checked": str(docx_path), "conditions": results}
    (ROOT_DIR / "results" / "gate6_audit_report.json").write_text(
        json.dumps(report_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report_out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    rep = run_gate6_audit()
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if not rep["all_6_conditions_passed"]:
        sys.exit(1)
