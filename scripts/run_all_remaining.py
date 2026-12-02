"""
Kịch bản tự động chạy nối tiếp (Resume) toàn bộ phần thực nghiệm còn lại từ Checkpoint CSV/JSONL:
- Tự động đọc tiếp từ đúng dòng đã lưu ở:
  1) block1_reproduce/run_table4.py (--limit 50)
  2) block1_reproduce/run_embedding_ablation.py (N=50, tốn 0 API call)
  3) block1_reproduce/run_ar_prompt_ablation.py (--limit 20)
  4) block1_reproduce/run_ragas_library_compare.py (--limit 50)
  5) block1_reproduce/run_figure1_consistency.py (--samples 30 --temperature 0.3)
  6) block1_reproduce/plot_block1.py
  7) block2_pipeline/run_block2.py (25 câu hỏi x 2 cấu hình = 50 lượt đánh giá)
  8) block2_pipeline/plot_block2.py
- Nếu tiếp tục chạm hạn mức token ngày (TPD/RPD) của Groq Free Tier (200.000 token/ngày),
  hệ thống tự động lưu sạch dòng vừa xong và dừng an toàn với mã thoát 42 (không làm hỏng dữ liệu).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")

STEPS = [
    ("Khối 1 - Bảng 4 (Đủ 50 mẫu WikiEval)", [PY, "block1_reproduce/run_table4.py", "--limit", "50"]),
    ("Khối 1 - Đối chứng 3 Embedding cục bộ (50 mẫu, 0 API)", [PY, "block1_reproduce/run_embedding_ablation.py"]),
    ("Khối 1 - Ablation Prompt AR (20 mẫu)", [PY, "block1_reproduce/run_ar_prompt_ablation.py", "--limit", "20"]),
    ("Khối 1 - Đối chiếu thư viện ragas==0.4.4 (50 mẫu)", [PY, "block1_reproduce/run_ragas_library_compare.py", "--limit", "50"]),
    ("Khối 1 - Tái lập Hình 1 JSON vs Native (25 mẫu = 50 câu @ temp=0.3)", [PY, "block1_reproduce/run_figure1_consistency.py", "--samples", "25", "--temperature", "0.3"]),
    ("Khối 1 - Xuất biểu đồ Chương 3 (300 DPI)", [PY, "block1_reproduce/plot_block1.py"]),
    ("Khối 2 - Chạy Pipeline Quy chế ĐHQGHN (25 câu hỏi x 2 cấu hình)", [PY, "block2_pipeline/run_block2.py"]),
    ("Khối 2 - Xuất biểu đồ Chương 4 (300 DPI)", [PY, "block2_pipeline/plot_block2.py"]),
]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"

    for name, cmd in STEPS:
        print(f"\n==================================================================")
        print(f">>> ĐANG CHẠY: {name}")
        print(f"==================================================================")
        rc = subprocess.call(cmd, cwd=str(ROOT), env=env)
        if rc == 42:
            print(f"\n[TẠM DỪNG AN TOÀN - MÃ 42] Đã chạm trần hạn mức token ngày (TPD) tại bước: {name}.")
            print("Toàn bộ các mẫu hoàn thành đã được flush xuống đĩa an toàn. Chạy lại script này sau khi hạn mức reset hoặc cập nhật key mới.")
            sys.exit(42)
        elif rc != 0:
            print(f"\n[LỖI MÃ {rc}] Dừng tại bước: {name}")
            sys.exit(rc)

    print("\n[HOÀN TẤT 100%] Toàn bộ thực nghiệm Khối 1 và Khối 2 đã chạy xong trọn vẹn!")


if __name__ == "__main__":
    main()
