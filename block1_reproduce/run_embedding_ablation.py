"""
Kiểm chứng ảnh hưởng của mô hình Embedding cục bộ (CPU) trên ĐỦ 50 mẫu WikiEval (Mục 5.4).
Giữ cố định 100% bộ câu hỏi sinh ngược (n=3) từ table4_traces.jsonl -> tốn 0 API request!
Đối chiếu 3 mô hình:
1. sentence-transformers/all-MiniLM-L6-v2 (384 chiều, tiếng Anh gọn nhẹ)
2. sentence-transformers/all-mpnet-base-v2 (768 chiều, tiếng Anh chuẩn MTEB)
3. sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (384 chiều, đa ngôn ngữ 50+ thứ tiếng)
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from block1_reproduce.preprocess_wikieval import load_cleaned_wikieval
from src.config import BLOCK1_ABLATION_EMBEDS, BLOCK1_DIR, RANDOM_SEED
from src.embeddings import mean_question_similarity
from src.stats_utils import compute_pairwise_outcomes, consistency_metrics


def run_embedding_ablation() -> dict:
    trace_path = BLOCK1_DIR / "table4_traces.jsonl"
    if not trace_path.exists():
        raise FileNotFoundError(f"Missing {trace_path}. Run block1_reproduce/run_table4.py first.")

    records = {int(r["sample_id"]): r for r in load_cleaned_wikieval(BLOCK1_DIR)}
    traces = {}
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            traces[int(obj["sample_id"])] = obj

    sids = sorted(traces.keys())
    rows = []
    for sid in sids:
        q = records[sid]["question"]
        high_qs = traces[sid]["ar_high_gen_questions"]
        low_qs = traces[sid]["ar_low_gen_questions"]
        row = {"sample_id": sid, "source": records[sid]["source"]}
        for emb_name in BLOCK1_ABLATION_EMBEDS:
            short = emb_name.split("/")[-1]
            sh, _ = mean_question_similarity(q, high_qs, model_name=emb_name)
            sl, _ = mean_question_similarity(q, low_qs, model_name=emb_name)
            row[f"{short}_high"] = round(sh, 6)
            row[f"{short}_low"] = round(sl, 6)
            row[f"{short}_margin"] = round(sh - sl, 6)
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = BLOCK1_DIR / "embedding_ablation_50.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    models_summary = {}
    for emb_name in BLOCK1_ABLATION_EMBEDS:
        short = emb_name.split("/")[-1]
        out = compute_pairwise_outcomes(
            df[f"{short}_high"].tolist(),
            df[f"{short}_low"].tolist(),
            seed=RANDOM_SEED,
        )
        out["mean_high"] = float(df[f"{short}_high"].mean())
        out["std_high"] = float(df[f"{short}_high"].std())
        out["mean_low"] = float(df[f"{short}_low"].mean())
        out["std_low"] = float(df[f"{short}_low"].std())
        out["mean_margin"] = float(df[f"{short}_margin"].mean())
        models_summary[emb_name] = out

    # Tương quan chéo giữa các mô hình embedding trên hiệu số (margin)
    s0 = BLOCK1_ABLATION_EMBEDS[0].split("/")[-1]
    s1 = BLOCK1_ABLATION_EMBEDS[1].split("/")[-1]
    s2 = BLOCK1_ABLATION_EMBEDS[2].split("/")[-1]
    cross_corr = {
        f"{s0}_vs_{s1}": consistency_metrics(df[f"{s0}_margin"], df[f"{s1}_margin"]),
        f"{s0}_vs_{s2}": consistency_metrics(df[f"{s0}_margin"], df[f"{s2}_margin"]),
        f"{s1}_vs_{s2}": consistency_metrics(df[f"{s1}_margin"], df[f"{s2}_margin"]),
    }

    summary = {
        "n_samples": len(df),
        "api_requests_used": 0,
        "paper_ada002_reference_acc": 0.78,
        "models": models_summary,
        "margin_correlations": cross_corr,
    }
    out_json = BLOCK1_DIR / "embedding_ablation_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    res = run_embedding_ablation()
    print(json.dumps(res, ensure_ascii=False, indent=2))
