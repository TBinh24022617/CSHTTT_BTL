"""
Sinh toàn bộ biểu đồ học thuật độ phân giải cao (300 DPI) cho Chương 4 (Khối 2):
1. fig4_2_config_metrics_comparison.png: So sánh đa chiều A_baseline vs. B_improved (Faithfulness, AR, CR, Source Coverage, Điểm trọng số + KTC Bootstrap 95% + p Wilcoxon).
2. fig4_3_root_cause_and_operational.png: Phân bố nhãn chẩn đoán nguyên nhân gốc (A vs B) & Hiệu quả vận hành HTTT (Độ dài ngữ cảnh / Tiết kiệm Token).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import BLOCK2_DIR, FIGURES_DIR


def _setup_style() -> None:
    plt.rcParams["font.sans-serif"] = ["Arial", "Segoe UI", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def plot_config_metrics_comparison(out_dir: Path = FIGURES_DIR) -> Path:
    _setup_style()
    s = json.loads((BLOCK2_DIR / "block2_summary.json").read_text(encoding="utf-8"))
    w_stats = s["wilcoxon_answerable"]

    keys = ["faithfulness", "answer_relevance", "context_relevance", "source_coverage", "weighted_score"]
    labels = [
        "Faithfulness\n(Trung thực)",
        "Answer Relevance\n(Liên quan câu trả lời)",
        "Context Relevance\n(Tập trung ngữ cảnh)",
        "Source Coverage\n(Độ phủ điều khoản)",
        "Weighted IQ Score\n(0,5F + 0,25AR + 0,25CR)",
    ]

    means_a = [w_stats[k]["mean_a"] for k in keys]
    means_b = [w_stats[k]["mean_b"] for k in keys]
    err_a_low = [means_a[i] - w_stats[keys[i]]["ci95_a"][0] for i in range(len(keys))]
    err_a_high = [w_stats[keys[i]]["ci95_a"][1] - means_a[i] for i in range(len(keys))]
    err_b_low = [means_b[i] - w_stats[keys[i]]["ci95_b"][0] for i in range(len(keys))]
    err_b_high = [w_stats[keys[i]]["ci95_b"][1] - means_b[i] for i in range(len(keys))]

    fig, ax = plt.subplots(figsize=(12.6, 5.2))
    x = np.arange(len(keys))
    width = 0.34

    ba = ax.bar(
        x - width / 2,
        means_a,
        width,
        yerr=[err_a_low, err_a_high],
        capsize=4,
        label="A_baseline (Dense Vector, chunk=1200, top_k=5)",
        color="#5975A4",
        alpha=0.9,
    )
    bb = ax.bar(
        x + width / 2,
        means_b,
        width,
        yerr=[err_b_low, err_b_high],
        capsize=4,
        label="B_improved (Hybrid BM25+Dense RRF + Rerank, chunk=500, top_k=3)",
        color="#2E8B57",
        alpha=0.92,
    )

    for grp_idx, bars in enumerate((ba, bb)):
        err_hi = err_a_high if grp_idx == 0 else err_b_high
        for b_i, b in enumerate(bars):
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2,
                min(1.08, h + err_hi[b_i] + 0.018),
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
            )

    for i, k in enumerate(keys):
        pval = w_stats[k]["p_value"]
        sig_tag = f"p={pval:.3g}*" if pval < 0.05 else f"p={pval:.2f}"
        top_y = max(w_stats[k]["ci95_a"][1], w_stats[k]["ci95_b"][1]) + 0.075
        ax.text(
            x[i],
            min(1.13, top_y),
            sig_tag,
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#b22222" if pval < 0.05 else "#555555",
            fontweight="bold" if pval < 0.05 else "normal",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Điểm chất lượng thông tin trung bình (Thang 0–1)", fontsize=10.5)
    ax.set_title(
        f"Đối sánh Chất lượng Thông tin trên Quy chế Đào tạo ĐHQGHN (N={s['n_answerable_evaluated']} câu hỏi nghiệp vụ có đáp án)\n"
        f"Sinh câu trả lời: {s['models']['generator_model']} | Giám khảo độc lập: {s['models']['judge_model']}",
        fontsize=11.5,
        fontweight="bold",
        pad=32,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, fontsize=9.2, frameon=True)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    out_path = out_dir / "fig4_2_config_metrics_comparison.png"
    fig.savefig(str(out_path), bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def plot_root_cause_and_operational(out_dir: Path = FIGURES_DIR) -> Path:
    _setup_style()
    s = json.loads((BLOCK2_DIR / "block2_summary.json").read_text(encoding="utf-8"))
    dist_a = s["label_distribution"]["A_baseline"]
    dist_b = s["label_distribution"]["B_improved"]

    label_order = [
        ("PASS", "PASS\n(Đạt chuẩn)"),
        ("SAFE_ABSTENTION", "SAFE_ABSTENTION\n(Từ chối an toàn)"),
        ("CONTEXT_DILUTION", "CONTEXT_DILUTION\n(Ngữ cảnh loãng)"),
        ("OFF_TOPIC_OR_INCOMPLETE", "OFF_TOPIC\n(Thiếu ý/Lạc đề)"),
        ("SOURCE_MISS", "SOURCE_MISS\n(Trượt nguồn)"),
        ("FALSE_REFUSAL", "FALSE_REFUSAL\n(Từ chối sai)"),
        ("HALLUCINATION", "HALLUCINATION\n(Ảo giác nội tại)"),
        ("HALLUCINATION_ON_UNANSWERABLE", "HALLUC_UNANS\n(Ảo giác câu bẫy)"),
    ]
    present = [(k, lbl) for k, lbl in label_order if dist_a.get(k, 0) > 0 or dist_b.get(k, 0) > 0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0), gridspec_kw={"width_ratios": [1.45, 1.0]})

    x = np.arange(len(present))
    w = 0.35
    va = [dist_a.get(k, 0) for k, _ in present]
    vb = [dist_b.get(k, 0) for k, _ in present]

    b1 = ax1.bar(x - w / 2, va, w, label="A_baseline", color="#5975A4")
    b2 = ax1.bar(x + w / 2, vb, w, label="B_improved", color="#2E8B57")
    for grp in (b1, b2):
        for b in grp:
            h = int(b.get_height())
            if h > 0:
                ax1.text(b.get_x() + b.get_width() / 2, h + 0.25, str(h), ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in present], fontsize=8.5)
    ax1.set_ylabel("Số lượng câu hỏi", fontsize=10)
    ax1.set_ylim(0, max(max(va, default=1), max(vb, default=1)) + 4)
    ax1.set_title(f"(a) Phân bố Nhãn Chẩn đoán Nguyên nhân gốc (N={s['n_questions_evaluated']} câu)", fontsize=10.8, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel phải: Chỉ số vận hành HTTT (Ngữ cảnh ký tự & Prompt Tokens)
    op = s["operational_efficiency"]
    op_labels = ["Độ dài ngữ cảnh TB\n(Ký tự)", "Token đầu vào TB\n(Prompt Tokens)"]
    op_a = [op["A_mean_context_chars"], op["A_mean_prompt_tokens"]]
    op_b = [op["B_mean_context_chars"], op["B_mean_prompt_tokens"]]

    x2 = np.arange(2)
    ba2 = ax2.bar(x2 - w / 2, op_a, w, label="A_baseline", color="#CD5C5C", alpha=0.88)
    bb2 = ax2.bar(x2 + w / 2, op_b, w, label="B_improved", color="#20B2AA", alpha=0.9)
    for grp in (ba2, bb2):
        for b in grp:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + max(op_a) * 0.02, f"{h:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(op_labels, fontsize=9.5)
    ax2.set_ylim(0, max(op_a) * 1.24)
    ax2.set_ylabel("Chi phí ngữ cảnh mỗi câu hỏi", fontsize=10)
    ax2.set_title(
        f"(b) Hiệu quả Vận hành HTTT\n(Tiết kiệm {op['prompt_token_saving_pct']:.1f}% Prompt Tokens)",
        fontsize=10.8,
        fontweight="bold",
    )
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    out_path = out_dir / "fig4_3_root_cause_and_operational.png"
    fig.savefig(str(out_path), bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def generate_all_block2_plots() -> list[str]:
    paths = [
        str(plot_config_metrics_comparison()),
        str(plot_root_cause_and_operational()),
    ]
    for p in paths:
        print(f"Generated chart: {p}")
    return paths


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    generate_all_block2_plots()
