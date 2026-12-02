"""
Sinh toàn bộ biểu đồ học thuật độ phân giải cao (300 DPI) cho Chương 3 (Khối 1):
1. fig3_1_table4_comparison.png: So sánh độ chính xác Bảng 4 (Bài báo gốc vs Tái lập trên RAGAS, GPT Score, GPT Ranking kèm KTC Bootstrap 95%)
2. fig3_2_figure1_json_vs_native.png: Đồ thị phân tán (Scatter) tính nhất quán giữa 2 lượt chạy (JSON vs Native ở temp=0.3) + MAE & lỗi parse
3. fig3_3_embedding_ablation.png: Đối chứng 3 mô hình Embedding cục bộ trên đủ 50 mẫu WikiEval (Phân bố điểm High vs Low + Độ chính xác)
4. fig3_4_ar_prompt_and_library_compare.png: Tác động thiết kế Prompt AR (n=3 độc lập vs gộp 'different') & Đối chiếu thư viện ragas 0.4.4.

Đảm bảo hiển thị tiếng Việt hoàn chỉnh (font Arial / DejaVu Sans), không chồng chữ, bbox_inches='tight'.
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

from src.config import BLOCK1_DIR, FIGURES_DIR


def _setup_style() -> None:
    plt.rcParams["font.sans-serif"] = ["Arial", "Segoe UI", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def plot_table4_comparison(out_dir: Path = FIGURES_DIR) -> Path:
    _setup_style()
    t4 = json.loads((BLOCK1_DIR / "table4_summary.json").read_text(encoding="utf-8"))
    judge = t4["judge_model"]
    n = t4["n_completed"]

    dims = [
        ("faithfulness", "Faithfulness\n(Tính trung thực)"),
        ("answer_relevance", "Answer Relevance\n(Độ liên quan câu trả lời)"),
        ("context_relevance", "Context Relevance\n(Độ tập trung ngữ cảnh)"),
    ]
    methods = ["RAGAS", "GPT Score", "GPT Ranking"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), sharey=True)
    x = np.arange(len(methods))
    width = 0.25

    c_paper = "#4C72B0"
    c_rand = "#DD8452"
    c_half = "#55A868"

    for ax_idx, (d_key, d_label) in enumerate(dims):
        ax = axes[ax_idx]
        paper_vals = [t4["methods"][m][d_key]["paper_original_acc"] for m in methods]
        rand_vals = [t4["methods"][m][d_key]["acc_random_tie"] for m in methods]
        half_vals = [t4["methods"][m][d_key]["acc_half_tie"] for m in methods]

        rand_err_low = [
            rand_vals[i] - t4["methods"][methods[i]][d_key]["acc_random_ci95"][0]
            for i in range(len(methods))
        ]
        rand_err_high = [
            t4["methods"][methods[i]][d_key]["acc_random_ci95"][1] - rand_vals[i]
            for i in range(len(methods))
        ]

        b1 = ax.bar(x - width, paper_vals, width, label="Bài báo gốc (gpt-3.5-turbo-16k)", color=c_paper, alpha=0.9)
        b2 = ax.bar(
            x,
            rand_vals,
            width,
            yerr=[rand_err_low, rand_err_high],
            capsize=3.5,
            error_kw={"elinewidth": 1.1, "ecolor": "#333333"},
            label=f"Tái lập - Phá hòa ngẫu nhiên ({judge})",
            color=c_rand,
            alpha=0.92,
        )
        b3 = ax.bar(x + width, half_vals, width, label="Tái lập - Tính hòa = 0,5", color=c_half, alpha=0.9)

        for grp_idx, bars in enumerate((b1, b2, b3)):
            for b_i, bar in enumerate(bars):
                h = bar.get_height()
                top_anchor = (h + rand_err_high[b_i] + 0.018) if grp_idx == 1 else (h + 0.018)
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    min(1.08, top_anchor),
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    fontweight="bold",
                )

        ax.set_title(d_label, fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, fontsize=9.5)
        ax.set_ylim(0.0, 1.14)
        ax.axhline(0.5, color="#999999", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        if ax_idx == 0:
            ax.set_ylabel("Độ đồng thuận với người chấm (Accuracy)", fontsize=10.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, fontsize=9.5, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle(
        f"Đối chiếu Bảng 4 trên WikiEval (N={n}): Bài báo gốc EACL 2024 vs. Tái lập thực nghiệm (KTC Bootstrap 95%)",
        fontsize=12,
        fontweight="bold",
        y=1.10,
    )
    plt.tight_layout()
    out_path = out_dir / "fig3_1_table4_comparison.png"
    fig.savefig(str(out_path), bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def plot_figure1_consistency(out_dir: Path = FIGURES_DIR) -> Path:
    _setup_style()
    df = pd.read_csv(BLOCK1_DIR / "figure1_consistency.csv", encoding="utf-8-sig")
    s = json.loads((BLOCK1_DIR / "figure1_consistency_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.2), sharex=True, sharey=True)
    rng = np.random.default_rng(42)

    configs = [
        ("json_run1", "json_run2", "json_mode", "Chế độ JSON có cấu trúc (Structured JSON)", "#1f77b4"),
        ("native_run1", "native_run2", "native_mode", "Chế độ Văn bản tự do (Native Text)", "#d62728"),
    ]

    for ax, (c1, c2, key, title, color) in zip(axes, configs):
        sub = df[[c1, c2]].apply(pd.to_numeric, errors="coerce").dropna()
        # Jitter rất nhỏ (0.008) để hiển thị mật độ điểm trùng nhau mà không làm lệch trực quan
        jx = sub[c1].to_numpy() + rng.normal(0, 0.007, size=len(sub))
        jy = sub[c2].to_numpy() + rng.normal(0, 0.007, size=len(sub))

        ax.plot([0, 1], [0, 1], linestyle="--", color="#666666", linewidth=1.1, label="Đường lý tưởng y = x")
        ax.scatter(jx, jy, c=color, alpha=0.68, s=46, edgecolors="white", linewidth=0.6)

        st = s[key]
        info = (
            f"Pearson r = {st['pearson_r']:.3f}\n"
            f"MAE = {st['mae']:.3f}\n"
            f"Khớp tuyệt đối = {st['exact_match_rate']*100:.1f}%\n"
            f"Lỗi parse = {st['parse_error_count']}/{s['total_runs_per_mode']}"
        )
        ax.text(
            0.04,
            0.95,
            info,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9.5,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f8f9fa", "edgecolor": color, "alpha": 0.92},
        )
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Điểm Faithfulness - Lượt chạy 1 (Run 1)", fontsize=10)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle=":", alpha=0.5)

    axes[0].set_ylabel("Điểm Faithfulness - Lượt chạy 2 (Run 2)", fontsize=10)
    fig.suptitle(
        f"Tái lập Hình 1: Độ ổn định điểm Faithfulness giữa 2 lượt chạy độc lập\n"
        f"(Giám khảo: {s['judge_model']}, N={s['n_evaluated_answers']} câu trả lời từ {s['n_samples_wikieval']} mẫu WikiEval, temperature={s['temperature']})",
        fontsize=11.5,
        fontweight="bold",
        y=1.04,
    )
    plt.tight_layout()
    out_path = out_dir / "fig3_2_figure1_json_vs_native.png"
    fig.savefig(str(out_path), bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def plot_embedding_ablation(out_dir: Path = FIGURES_DIR) -> Path:
    _setup_style()
    df = pd.read_csv(BLOCK1_DIR / "embedding_ablation_50.csv", encoding="utf-8-sig")
    s = json.loads((BLOCK1_DIR / "embedding_ablation_summary.json").read_text(encoding="utf-8"))

    models = list(s["models"].keys())
    short_labels = [
        "all-MiniLM-L6-v2\n(384d, EN)",
        "all-mpnet-base-v2\n(768d, EN)",
        "paraphrase-multilingual-\nMiniLM-L12-v2 (384d, Multi)",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # Panel trái: Độ chính xác bắt cặp so với chuẩn ada-002 bài báo gốc
    accs = [s["models"][m]["acc_random_tie"] for m in models]
    ci_low = [accs[i] - s["models"][models[i]]["acc_random_ci95"][0] for i in range(len(models))]
    ci_high = [s["models"][models[i]]["acc_random_ci95"][1] - accs[i] for i in range(len(models))]

    x = np.arange(len(models))
    bars = ax1.bar(
        x,
        accs,
        width=0.48,
        yerr=[ci_low, ci_high],
        capsize=5,
        color=["#2b5c8f", "#388e3c", "#8e44ad"],
        alpha=0.88,
    )
    ax1.axhline(
        s["paper_ada002_reference_acc"],
        color="#d9534f",
        linestyle="--",
        linewidth=1.4,
        label=f"Bài báo gốc (text-embedding-ada-002): {s['paper_ada002_reference_acc']:.2f}",
    )
    for b_i, b in enumerate(bars):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, min(1.04, h + ci_high[b_i] + 0.02), f"{h:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=9)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("Độ đồng thuận bắt cặp (Accuracy)", fontsize=10)
    ax1.set_title(f"(a) Độ đồng thuận Answer Relevance theo Embedding (N={s['n_samples']})", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.8)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel phải: Điểm trung bình High vs Low AR và biên phân tách (Margin)
    high_means = [s["models"][m]["mean_high"] for m in models]
    low_means = [s["models"][m]["mean_low"] for m in models]
    w = 0.32
    b_h = ax2.bar(x - w / 2, high_means, w, label="Câu trả lời đầy đủ (Standard Answer)", color="#2ca02c", alpha=0.88)
    b_l = ax2.bar(x + w / 2, low_means, w, label="Câu trả lời thiếu ý (Poor Answer)", color="#ff7f0e", alpha=0.88)
    for bars_grp in (b_h, b_l):
        for b in bars_grp:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=9)
    ax2.set_ylim(0.0, 1.18)
    ax2.set_ylabel("Điểm tương đồng Cosine trung bình", fontsize=10)
    ax2.set_title("(b) Phân bố điểm Cosine trên tập câu hỏi sinh ngược cố định", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.8)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    out_path = out_dir / "fig3_3_embedding_ablation.png"
    fig.savefig(str(out_path), bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def plot_prompt_and_library_ablation(out_dir: Path = FIGURES_DIR) -> Path:
    _setup_style()
    ar_ab = json.loads((BLOCK1_DIR / "ar_prompt_ablation_summary.json").read_text(encoding="utf-8"))
    lib_s = json.loads((BLOCK1_DIR / "ragas_library_compare_summary.json").read_text(encoding="utf-8"))
    t4_s = json.loads((BLOCK1_DIR / "table4_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # Panel trái: Ablation thiết kế prompt AR (N=20)
    labels_p = ["Gọi độc lập n=3 lần\n(Chuẩn công thức bài báo)", "Gộp 1 lần có chữ 'different'\n(Biến thể gây trôi chủ đề)"]
    acc_p = [ar_ab["independent_3_calls"]["acc_random_tie"], ar_ab["bundled_different_prompt"]["acc_random_tie"]]
    margins = [ar_ab["independent_3_calls"]["mean_margin"], ar_ab["bundled_different_prompt"]["mean_margin"]]
    high_p = [ar_ab["independent_3_calls"]["mean_high"], ar_ab["bundled_different_prompt"]["mean_high"]]

    x1 = np.arange(2)
    w = 0.25
    b1 = ax1.bar(x1 - w, acc_p, w, label="Accuracy bắt cặp", color="#1f77b4")
    b2 = ax1.bar(x1, high_p, w, label="AR trung bình (Câu chuẩn)", color="#2ca02c")
    b3 = ax1.bar(x1 + w, margins, w, label="Biên phân tách (High - Low)", color="#ff7f0e")
    for grp in (b1, b2, b3):
        for b in grp:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, max(0.01, h + 0.018), f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels_p, fontsize=9.2)
    ax1.set_ylim(-0.08, 1.12)
    ax1.axhline(0.0, color="#666666", linewidth=0.8)
    ax1.set_ylabel("Giá trị chỉ số", fontsize=10)
    ax1.set_title(f"(a) Thực nghiệm đối chứng Prompt AR (N={ar_ab['n_samples']})", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel phải: Cài đặt bài báo gốc vs Thư viện ragas hiện hành (N=50)
    x2 = np.arange(2)
    w2 = 0.32
    paper_impl_vals = [
        t4_s["methods"]["RAGAS"]["faithfulness"]["acc_random_tie"],
        t4_s["methods"]["RAGAS"]["answer_relevance"]["acc_random_tie"],
    ]
    lib_vals = [
        lib_s["faithfulness"]["acc_random_tie"],
        lib_s["answer_relevancy"]["acc_random_tie"],
    ]
    bl1 = ax2.bar(x2 - w2 / 2, paper_impl_vals, w2, label="Cài đặt chuẩn bài báo EACL 2024", color="#4C72B0")
    bl2 = ax2.bar(x2 + w2 / 2, lib_vals, w2, label=f"Thư viện ragas=={lib_s['ragas_version']} (strictness=1)", color="#C44E52")
    for grp in (bl1, bl2):
        for b in grp:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Faithfulness", "Answer Relevance"], fontsize=10)
    ax2.set_ylim(0.0, 1.12)
    ax2.set_ylabel("Độ đồng thuận với người chấm (Accuracy)", fontsize=10)
    ax2.set_title(f"(b) Bài báo gốc vs. Thư viện ragas=={lib_s['ragas_version']} (N={lib_s['n_samples']})", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.8)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    out_path = out_dir / "fig3_4_ar_prompt_and_library_compare.png"
    fig.savefig(str(out_path), bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def generate_all_block1_plots() -> list[str]:
    paths = [
        str(plot_table4_comparison()),
        str(plot_figure1_consistency()),
        str(plot_embedding_ablation()),
        str(plot_prompt_and_library_ablation()),
    ]
    for p in paths:
        print(f"Generated chart: {p}")
    return paths


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    generate_all_block1_plots()
