"""
Tiền xử lý và kiểm định chất lượng dữ liệu gốc explodinggradients/WikiEval (N=50).
Phát hiện và làm sạch lỗi bất đối xứng tiền tố hệ thống:
- 'Question:' xuất hiện ở 50/50 mẫu cột question
- 'Answer:' xuất hiện ở 50/50 mẫu cột answer chuẩn, nhưng chỉ 1/50 ở ungrounded_answer và 0/50 ở poor_answer
- context_v1 và context_v2 được lưu dạng list[str] 1 phần tử.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset

from src.config import BLOCK1_DIR


def _strip_prefix(text: str, prefix: str) -> tuple[str, bool]:
    s = text.strip()
    m = re.match(rf"^{prefix}\s*:\s*(.*)$", s, flags=re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip(), True
    return s, False


def _norm_context(val: Any) -> str:
    if isinstance(val, list):
        return "\n".join(str(x).strip() for x in val if str(x).strip())
    s = str(val).strip()
    if (s.startswith('["') and s.endswith('"]')) or (s.startswith("['") and s.endswith("']")):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return "\n".join(str(x).strip() for x in parsed if str(x).strip())
        except Exception:
            pass
    return s


def prepare_wikieval(out_dir: Path = BLOCK1_DIR) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "wikieval_cleaned.jsonl"
    audit_path = out_dir / "wikieval_audit_summary.json"

    ds = load_dataset("explodinggradients/WikiEval")["train"]
    n_total = len(ds)

    q_pref_cnt = 0
    ans_pref_cnt = 0
    ung_pref_cnt = 0
    poor_pref_cnt = 0
    ctx1_list_cnt = 0
    ctx2_list_cnt = 0

    records: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        q_clean, has_q = _strip_prefix(str(row["question"]), "Question")
        a_clean, has_a = _strip_prefix(str(row["answer"]), "Answer")
        u_clean, has_u = _strip_prefix(str(row["ungrounded_answer"]), "Answer")
        p_clean, has_p = _strip_prefix(str(row["poor_answer"]), "Answer")

        q_pref_cnt += int(has_q)
        ans_pref_cnt += int(has_a)
        ung_pref_cnt += int(has_u)
        poor_pref_cnt += int(has_p)
        ctx1_list_cnt += int(isinstance(row["context_v1"], list))
        ctx2_list_cnt += int(isinstance(row["context_v2"], list))

        c1 = _norm_context(row["context_v1"])
        c2 = _norm_context(row["context_v2"])

        records.append(
            {
                "sample_id": idx,
                "source": str(row.get("source", "")).strip(),
                "question": q_clean,
                "answer": a_clean,
                "ungrounded_answer": u_clean,
                "poor_answer": p_clean,
                "context_v1": c1,
                "context_v2": c2,
                "raw_has_question_prefix": has_q,
                "raw_has_answer_prefix": has_a,
                "raw_has_ungrounded_prefix": has_u,
                "raw_has_poor_prefix": has_p,
            }
        )

    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    audit = {
        "dataset": "explodinggradients/WikiEval",
        "split": "train",
        "num_samples": n_total,
        "prefix_anomalies": {
            "question_has_Question_prefix": q_pref_cnt,
            "answer_has_Answer_prefix": ans_pref_cnt,
            "ungrounded_answer_has_Answer_prefix": ung_pref_cnt,
            "poor_answer_has_Answer_prefix": poor_pref_cnt,
            "context_v1_stored_as_list": ctx1_list_cnt,
            "context_v2_stored_as_list": ctx2_list_cnt,
        },
        "avg_char_lengths_cleaned": {
            "question": round(sum(len(r["question"]) for r in records) / n_total, 1),
            "answer": round(sum(len(r["answer"]) for r in records) / n_total, 1),
            "ungrounded_answer": round(sum(len(r["ungrounded_answer"]) for r in records) / n_total, 1),
            "poor_answer": round(sum(len(r["poor_answer"]) for r in records) / n_total, 1),
            "context_v1": round(sum(len(r["context_v1"]) for r in records) / n_total, 1),
            "context_v2": round(sum(len(r["context_v2"]) for r in records) / n_total, 1),
        },
        "context_length_identical_pairs": sum(
            1 for r in records if r["context_v1"].strip() == r["context_v2"].strip()
        ),
        "context_v2_longer_than_v1_pairs": sum(
            1 for r in records if len(r["context_v2"]) > len(r["context_v1"])
        ),
    }
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return records, audit


def load_cleaned_wikieval(out_dir: Path = BLOCK1_DIR) -> list[dict[str, Any]]:
    jsonl_path = out_dir / "wikieval_cleaned.jsonl"
    if not jsonl_path.exists():
        records, _ = prepare_wikieval(out_dir)
        return records
    return [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    _, summary = prepare_wikieval()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
