"""
Giao diện Web Streamlit phục vụ Demo 1-1 trực tiếp với Giảng viên / Trợ giảng:
Hỗ trợ 2 chế độ hoạt động rõ ràng (Mục 9.4):
1. Chế độ Xem kết quả thực nghiệm đã lưu (Cached Demo Mode): Nạp tức thì 0 giây chờ API,
   trình chiếu bảng tổng quan, kiểm định Wilcoxon, biểu đồ đối sánh, kiểm định thủ công (Mục 4.5)
   và soi chi tiết từng mệnh đề Đúng/Sai của từng câu hỏi.
2. Chế độ Hỏi đáp & Chấm điểm Trực tiếp (Live 1-Query & Custom Upload Mode): Cho phép tải lên
   tài liệu PDF/DOCX/TXT bất kỳ hoặc dùng sẵn Quy chế 3626, tùy chỉnh cấu hình chunk/top_k/ngưỡng,
   gõ câu hỏi bất kỳ và chạy đối sánh 2 cấu hình + chấm RAGAS thời gian thực.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from block2_pipeline.evaluator_diagnostics import (
    DiagnosticThresholds,
    evaluate_single_rag_output,
)
from block2_pipeline.ingest import load_document_pages
from block2_pipeline.rag_runner import (
    CONFIG_A_BASELINE,
    CONFIG_B_IMPROVED,
    RAGConfig,
    RAGIndex,
    generate_rag_answer,
)
from src.config import (
    BLOCK2_DIR,
    BLOCK2_PRIMARY_EMBED,
    FIGURES_DIR,
    GENERATOR_MODEL,
    HUMAN_AUDIT_CSV,
    JUDGE_MODEL,
    QUY_CHE_OCR_CACHE,
    QUY_CHE_PDF,
)
from src.llm_client import GroqLLMClient


st.set_page_config(
    page_title="RAG Information Quality Governance & Optimization (RAGAS)",
    page_icon="📊",
    layout="wide",
)

BADGE_COLORS = {
    "PASS": "#1b7e3c",
    "SAFE_ABSTENTION": "#0d6efd",
    "CONTEXT_DILUTION": "#d97706",
    "OFF_TOPIC_OR_INCOMPLETE": "#ca8a04",
    "SOURCE_MISS": "#dc2626",
    "FALSE_REFUSAL": "#9333ea",
    "HALLUCINATION": "#b91c1c",
    "HALLUCINATION_ON_UNANSWERABLE": "#7f1d1d",
}


def _badge_html(label: str) -> str:
    color = BADGE_COLORS.get(label, "#475569")
    return (
        f'<span style="background:{color};color:white;padding:3px 10px;'
        f'border-radius:12px;font-weight:700;font-size:0.84rem;">{label}</span>'
    )


@st.cache_data(show_spinner=False)
def load_cached_results():
    res_csv = BLOCK2_DIR / "pipeline_results.csv"
    sum_json = BLOCK2_DIR / "block2_summary.json"
    trace_jsonl = BLOCK2_DIR / "pipeline_traces.jsonl"

    if not res_csv.exists() or not sum_json.exists():
        return None, None, {}, None

    df = pd.read_csv(res_csv, encoding="utf-8-sig")
    summary = json.loads(sum_json.read_text(encoding="utf-8"))
    traces = {}
    if trace_jsonl.exists():
        for line in trace_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                traces[(obj["question_id"], obj["config"])] = obj

    audit_df = pd.read_csv(HUMAN_AUDIT_CSV, encoding="utf-8-sig") if HUMAN_AUDIT_CSV.exists() else None
    return df, summary, traces, audit_df


@st.cache_resource(show_spinner="Đang khởi tạo chỉ mục Vector & BM25 trên CPU...")
def get_live_indices(doc_path_str: str, chunk_a: int, topk_a: int, chunk_b: int, topk_b: int, rerank_b: bool):
    p = Path(doc_path_str)
    cache_p = QUY_CHE_OCR_CACHE if p.name == QUY_CHE_PDF.name else None
    doc_data = load_document_pages(p, ocr_cache_path=cache_p)
    cfg_a = RAGConfig("A_baseline", "dense", chunk_size=chunk_a, overlap=min(150, chunk_a // 5), top_k=topk_a, use_rerank=False)
    cfg_b = RAGConfig("B_improved", "hybrid_rrf", chunk_size=chunk_b, overlap=min(100, chunk_b // 5), top_k=topk_b, use_rerank=rerank_b)
    idx_a = RAGIndex(doc_data, cfg_a, embed_model=BLOCK2_PRIMARY_EMBED)
    idx_b = RAGIndex(doc_data, cfg_b, embed_model=BLOCK2_PRIMARY_EMBED)
    return doc_data, idx_a, idx_b


st.title("📊 Hệ thống Kiểm định & Tối ưu Chất lượng Thông tin RAG (RAGAS Pipeline)")
st.caption(
    f"Học phần: Cơ sở Các Hệ thống thông tin (`2627I_INT3201_3`) | SV: Nguyễn Đình Thanh Bình (`24022617`) | "
    f"GVHD: Nguyễn Thị Hậu | Mô hình sinh: `{GENERATOR_MODEL}` | Giám khảo: `{JUDGE_MODEL}`"
)

with st.sidebar:
    st.header("⚙️ Chế độ Vận hành")
    app_mode = st.radio(
        "Chọn chế độ trình diễn:",
        options=[
            "1. Xem kết quả đã chạy (Cached Demo)",
            "2. Hỏi đáp & Chấm trực tiếp 1 câu (Live Query)",
        ],
        index=0,
    )
    st.divider()
    st.subheader("Ngưỡng Chẩn đoán Chất lượng")
    tau_f = st.slider("Ngưỡng Faithfulness (τ_F)", 0.40, 1.00, 0.75, 0.05)
    tau_ar = st.slider("Ngưỡng Answer Relevance (τ_AR)", 0.40, 1.00, 0.65, 0.05)
    tau_cr = st.slider("Ngưỡng Context Relevance (τ_CR)", 0.05, 0.60, 0.09, 0.02)
    tau_sc = st.slider("Ngưỡng Source Coverage (τ_SC)", 0.20, 0.90, 0.50, 0.05)


if app_mode.startswith("1."):
    df, summary, traces, audit_df = load_cached_results()
    if df is None or summary is None:
        st.warning("Chưa có dữ liệu chạy lưu sẵn trong `results/block2/`. Hãy chạy `python block2_pipeline/run_block2.py` trước.")
        st.stop()

    tab_overview, tab_inspect, tab_audit = st.tabs(
        [
            "📈 Tab 1: Tổng quan, Kiểm định Wilcoxon & Khuyến nghị",
            "🔍 Tab 2: Soi chi tiết từng câu (Mệnh đề & Ngữ cảnh)",
            "✅ Tab 3: Kiểm định Thủ công & Quản trị Rủi ro (Mục 4.5)",
        ]
    )

    with tab_overview:
        st.success(f"**Khuyến nghị Hệ thống Thông tin:** {summary['recommendation_vi']}")

        w_stats = summary["wilcoxon_answerable"]
        op = summary["operational_efficiency"]
        neg = summary["negative_questions_safety"]

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(
            "Faithfulness (B vs A)",
            f"{w_stats['faithfulness']['mean_b']:.3f}",
            f"{w_stats['faithfulness']['delta_b_minus_a']:+.3f} (A={w_stats['faithfulness']['mean_a']:.3f})",
        )
        c2.metric(
            "Answer Relevance (B vs A)",
            f"{w_stats['answer_relevance']['mean_b']:.3f}",
            f"{w_stats['answer_relevance']['delta_b_minus_a']:+.3f} (A={w_stats['answer_relevance']['mean_a']:.3f})",
        )
        c3.metric(
            "Context Relevance (B vs A)",
            f"{w_stats['context_relevance']['mean_b']:.3f}",
            f"{w_stats['context_relevance']['delta_b_minus_a']:+.3f} (A={w_stats['context_relevance']['mean_a']:.3f})",
        )
        c4.metric(
            "Source Coverage (B vs A)",
            f"{w_stats['source_coverage']['mean_b']:.3f}",
            f"{w_stats['source_coverage']['delta_b_minus_a']:+.3f} (A={w_stats['source_coverage']['mean_a']:.3f})",
        )
        c5.metric(
            "Tiết kiệm Prompt Token",
            f"{op['prompt_token_saving_pct']:.1f}%",
            f"{op['B_mean_prompt_tokens']:.0f} vs {op['A_mean_prompt_tokens']:.0f} tok/câu",
        )

        st.subheader("Bảng Kiểm định Thống kê Ghép cặp Wilcoxon (Nhóm câu hỏi có đáp án trong Quy chế)")
        stat_rows = []
        metric_names_vi = {
            "faithfulness": "Faithfulness (Tính trung thực)",
            "answer_relevance": "Answer Relevance (Độ liên quan câu trả lời)",
            "context_relevance": "Context Relevance (Độ tập trung ngữ cảnh)",
            "source_coverage": "Source Coverage (Độ phủ điều khoản nguồn)",
            "weighted_score": "Điểm tổng hợp (0,50·F + 0,25·AR + 0,25·CR)",
        }
        for k, label_vi in metric_names_vi.items():
            st_k = w_stats[k]
            stat_rows.append(
                {
                    "Chỉ số Chất lượng Thông tin": label_vi,
                    "A_baseline (Mean ± CI95%)": f"{st_k['mean_a']:.3f} [{st_k['ci95_a'][0]:.3f}, {st_k['ci95_a'][1]:.3f}]",
                    "B_improved (Mean ± CI95%)": f"{st_k['mean_b']:.3f} [{st_k['ci95_b'][0]:.3f}, {st_k['ci95_b'][1]:.3f}]",
                    "Chênh lệch (B - A)": f"{st_k['delta_b_minus_a']:+.3f}",
                    "Thống kê W": st_k["statistic"],
                    "Giá trị p (Wilcoxon)": f"{st_k['p_value']:.4g}",
                    "Ý nghĩa (α=0,05)": "Có ý nghĩa TK ✅" if st_k["significant_005"] else "Không khác biệt",
                }
            )
        st.dataframe(pd.DataFrame(stat_rows), width="stretch", hide_index=True)

        col_chart1, col_chart2 = st.columns(2)
        f42 = FIGURES_DIR / "fig4_2_config_metrics_comparison.png"
        f43 = FIGURES_DIR / "fig4_3_root_cause_and_operational.png"
        if f42.exists():
            col_chart1.image(str(f42), caption="Đối sánh điểm chất lượng thông tin A_baseline vs B_improved")
        if f43.exists():
            col_chart2.image(str(f43), caption="Phân bố nguyên nhân gốc & Hiệu quả vận hành HTTT")

        col_dl1, col_dl2 = st.columns(2)
        col_dl1.download_button(
            "📥 Tải toàn bộ kết quả Pipeline (CSV)",
            data=df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
            file_name="pipeline_results.csv",
            mime="text/csv",
        )
        if audit_df is not None:
            col_dl2.download_button(
                "📥 Tải bảng Kiểm định Thủ công human_audit.csv",
                data=audit_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
                file_name="human_audit.csv",
                mime="text/csv",
            )

    with tab_inspect:
        q_list = df[["question_id", "question_type", "question"]].drop_duplicates().to_dict("records")
        q_options = {
            f"[{r['question_id']} | {r['question_type']}] {r['question'][:95]}...": r["question_id"]
            for r in q_list
        }
        selected_label = st.selectbox("Chọn câu hỏi kiểm thử để mổ xẻ chi tiết:", list(q_options.keys()))
        sel_qid = q_options[selected_label]

        sub_q = df[df["question_id"] == sel_qid]
        row_first = sub_q.iloc[0]
        st.markdown(f"**Câu hỏi đầy đủ (`{sel_qid}`):** {row_first['question']}")
        st.markdown(
            f"- **Phân loại:** `{row_first['question_type']}` | **Có trong Quy chế:** `{row_first['answerable']}` "
            f"| **Điều mục tiêu:** `{row_first['target_articles']}` | **Thuộc:** `{row_first['chapter']}`"
        )

        col_a, col_b = st.columns(2)
        for col_ui, cfg_name in [(col_a, "A_baseline"), (col_b, "B_improved")]:
            with col_ui:
                r_cfg = sub_q[sub_q["config"] == cfg_name].iloc[0]
                tr = traces.get((sel_qid, cfg_name), {})
                st.markdown(f"### Cấu hình `{cfg_name}` {_badge_html(str(r_cfg['primary_label']))}", unsafe_allow_html=True)
                st.caption(f"**Chẩn đoán nguyên nhân gốc:** {r_cfg['root_cause_vi']}")

                sc_txt = f"{float(r_cfg['source_coverage']):.2f}" if pd.notna(r_cfg["source_coverage"]) and str(r_cfg["source_coverage"]) != "" else "N/A"
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Faithfulness", f"{float(r_cfg['faithfulness']):.2f}")
                m2.metric("Answer Rel.", f"{float(r_cfg['answer_relevance']):.2f}")
                m3.metric("Context Rel.", f"{float(r_cfg['context_relevance']):.2f}")
                m4.metric("Source Cov.", sc_txt)

                st.markdown("**Câu trả lời sinh ra:**")
                st.info(str(r_cfg["answer"]))

                st.markdown("**1. Kiểm chứng từng Mệnh đề (Statement-level Faithfulness):**")
                verdicts = tr.get("faith_verdicts", [])
                if verdicts:
                    for idx_v, v in enumerate(verdicts, start=1):
                        icon = "✅ Yes" if v.get("supported") == 1 else "❌ No"
                        st.markdown(f"- **[{icon}] S{idx_v}:** {v.get('statement', '')}")
                        if v.get("explanation"):
                            st.caption(f"   ↳ *Giải thích giám khảo:* {v['explanation']}")
                else:
                    st.write("Không có mệnh đề tách ra.")

                st.markdown("**2. Câu hỏi sinh ngược & Cosine Similarity (Answer Relevance n=3):**")
                gqs = tr.get("ar_gen_questions", [])
                gsims = tr.get("ar_cosine_sims", [])
                for idx_g, (gq, gs) in enumerate(zip(gqs, gsims), start=1):
                    st.markdown(f"- **Q_gen {idx_g}** (`cos = {gs:.3f}`): *{gq}*")

                with st.expander(f"3. Các đoạn ngữ cảnh truy xuất ({r_cfg['context_char_len']} ký tự | {r_cfg['retrieved_article_refs']})"):
                    st.markdown(
                        f"**Context Relevance:** trích `{tr.get('cr_extracted_count', 0)}/{tr.get('cr_total_sentences', 0)}` câu cốt lõi."
                    )
                    for ch in tr.get("retrieved_chunks", []):
                        st.markdown(f"**`{ch['chunk_id']}` — {ch['article_ref']} (Trang {ch['page_num']}, score={ch['score']}):**")
                        st.text(ch["text"])

    with tab_audit:
        st.subheader("Bảng Đối chiếu Nhãn Tự động vs. Nhãn Kiểm định Thủ công (Mục 4.5)")
        hv = summary.get("human_audit_validation", {})
        if hv.get("audited"):
            b_stat = hv["issue_detection_binary"]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Precision phát hiện lỗi", f"{b_stat['precision']*100:.1f}%")
            k2.metric("Recall phát hiện lỗi", f"{b_stat['recall']*100:.1f}%")
            k3.metric("F1-Score chẩn đoán", f"{b_stat['f1']*100:.1f}%")
            k4.metric("Đồng thuận đa nhãn chính xác", f"{hv['exact_multiclass_agreement']*100:.1f}%")
        if audit_df is not None:
            st.dataframe(
                audit_df[
                    [
                        "audit_id",
                        "question_id",
                        "config",
                        "question_type",
                        "faithfulness",
                        "answer_relevance",
                        "context_relevance",
                        "source_coverage",
                        "auto_primary_label",
                        "final_human_label",
                        "auditor_notes",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )

else:
    st.subheader("⚡ Hỏi đáp & Chấm điểm RAGAS Thời gian thực (Live 1-Query Demo)")
    uploaded = st.file_uploader(
        "Tải lên tài liệu nghiệp vụ mới (.pdf, .docx, .txt) — hoặc để trống để dùng Quy chế Đào tạo ĐHQGHN (53 trang):",
        type=["pdf", "docx", "txt"],
    )

    c_cfg1, c_cfg2, c_cfg3 = st.columns(3)
    live_chunk_a = c_cfg1.number_input("A_baseline chunk_size", 600, 2400, 1200, 100)
    live_chunk_b = c_cfg2.number_input("B_improved chunk_size", 250, 1000, 500, 50)
    live_rerank_b = c_cfg3.checkbox("Bật Reranking cho B_improved", value=True)

    default_q = "Sinh viên bị cảnh báo kết quả học tập mỗi học kỳ trong những trường hợp nào và tối đa bao nhiêu lần thì bị buộc thôi học?"
    live_question = st.text_input("Nhập câu hỏi bất kỳ từ Giảng viên / Trợ giảng:", value=default_q)
    live_answerable = st.checkbox("Câu hỏi này thuộc phạm vi nội dung tài liệu (bỏ chọn nếu thử câu hỏi bẫy ngoài văn bản)", value=True)

    if st.button("🚀 Chạy song song 2 cấu hình RAG & Chấm RAGAS trực tiếp", type="primary"):
        if uploaded is not None:
            tmp_dir = Path(tempfile.mkdtemp())
            doc_path = tmp_dir / uploaded.name
            doc_path.write_bytes(uploaded.getvalue())
        else:
            doc_path = QUY_CHE_PDF

        doc_data, idx_a, idx_b = get_live_indices(
            str(doc_path), int(live_chunk_a), 5, int(live_chunk_b), 3, bool(live_rerank_b)
        )
        llm = GroqLLMClient()
        thresholds = DiagnosticThresholds(
            faithfulness_min=tau_f,
            answer_relevance_min=tau_ar,
            context_relevance_min=tau_cr,
            source_coverage_min=tau_sc,
        )

        col_la, col_lb = st.columns(2)
        for col_ui, cfg_label, rag_idx in [(col_la, "A_baseline", idx_a), (col_lb, "B_improved", idx_b)]:
            with col_ui:
                with st.spinner(f"Đang chạy truy xuất, sinh câu trả lời & chấm RAGAS cho `{cfg_label}`..."):
                    chunks, scores, r_lat = rag_idx.retrieve(live_question)
                    gen = generate_rag_answer(llm, live_question, chunks, generator_model=GENERATOR_MODEL)
                    ev = evaluate_single_rag_output(
                        llm=llm,
                        question=live_question,
                        answer=gen["answer"],
                        context_text=gen["context_text"],
                        retrieved_article_refs=gen["retrieved_article_refs"],
                        target_articles=[],
                        source_excerpt="",
                        answerable=live_answerable,
                        judge_model=JUDGE_MODEL,
                        embed_model=BLOCK2_PRIMARY_EMBED,
                        thresholds=thresholds,
                    )

                st.markdown(f"### `{cfg_label}` {_badge_html(ev['primary_label'])}", unsafe_allow_html=True)
                st.caption(f"{ev['root_cause_vi']} | Ngữ cảnh: {gen['context_char_len']} ký tự ({gen['prompt_tokens']} prompt tok)")
                k1, k2, k3 = st.columns(3)
                k1.metric("Faithfulness", f"{ev['faithfulness']:.2f}")
                k2.metric("Answer Rel.", f"{ev['answer_relevance']:.2f}")
                k3.metric("Context Rel.", f"{ev['context_relevance']:.2f}")

                st.info(gen["answer"])
                st.markdown("**Kiểm chứng từng mệnh đề (Faithfulness Verdicts):**")
                for i_v, v in enumerate(ev["faith_verdicts"], start=1):
                    mark = "✅ Yes" if v.get("supported") == 1 else "❌ No"
                    st.markdown(f"- **[{mark}] S{i_v}:** {v.get('statement', '')}")
                    if v.get("explanation"):
                        st.caption(f"   ↳ {v['explanation']}")
                with st.expander("Xem các câu hỏi sinh ngược & đoạn ngữ cảnh trích xuất"):
                    for i_q, (gq, gs) in enumerate(zip(ev["ar_gen_questions"], ev["ar_cosine_sims"]), start=1):
                        st.write(f"Q_gen {i_q} (cos={gs:.3f}): {gq}")
                    st.divider()
                    st.text(gen["context_text"])
