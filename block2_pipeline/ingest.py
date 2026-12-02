"""
Khối 1 của Pipeline mở rộng (Ingest & Chunk):
- Đọc đa định dạng tài liệu nghiệp vụ (.pdf, .docx, .txt) với encoding='utf-8'.
- Tự động phát hiện PDF scan ("Sao y" hành chính thiếu lớp text) và kích hoạt OCR cục bộ
  bằng Tesseract 5 LSTM tiếng Việt (-l vie), lưu cache JSON tất định.
- Tách riêng phần Nội dung Điều khoản chính (từ Chương I / Điều 1 đến hết Điều cuối),
  loại bỏ trang Quyết định ban hành (trang bìa), mục lục và khối chữ ký/nơi nhận.
- Cắt đoạn (chunking) tôn trọng ranh giới câu và điều khoản với tham số (chunk_size, overlap).
"""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from docx import Document as DocxDocument
from PIL import Image

from src.config import find_tesseract_cmd, QUY_CHE_PDF, QUY_CHE_OCR_CACHE, QUY_CHE_CLEAN_TXT


@dataclass
class ClauseUnit:
    chapter: str
    article_num: int
    article_title: str
    page_start: int
    text: str


@dataclass
class TextChunk:
    chunk_id: str
    text: str
    char_len: int
    page_num: int
    article_ref: str


def clean_vietnamese_text(raw: str) -> str:
    """Làm sạch văn bản tiếng Việt sau trích xuất / OCR mà không làm biến dạng câu chữ."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "\n")
    lines = []
    for line in text.split("\n"):
        s = line.strip()
        # Bỏ dòng chỉ chứa số trang đơn lẻ ở đầu/cuối trang in (ví dụ "2", "51")
        if re.fullmatch(r"\d{1,3}", s):
            continue
        # Chuẩn hóa khoảng trắng thừa bên trong dòng
        s = re.sub(r"[ \t]{2,}", " ", s)
        lines.append(s)

    # Nối các dòng bị ngắt giữa chừng trong đoạn văn bản in, giữ nguyên dòng tiêu đề/khoản mục
    merged: list[str] = []
    structural_pat = re.compile(
        r"^(Chương\s+[IVXLCDM0-9]+|Mục\s+\d+|Đi[ềêểèé]u\s+\d+[\.,:;]?|"
        r"\d+[\.,]\s|[lI]\.\s|[a-zđ]\)\s|[-–•]\s|QUY CHẾ|QUYẾT ĐỊNH|Nơi nhận)",
        re.IGNORECASE,
    )
    for s in lines:
        if not s:
            if merged and merged[-1] != "":
                merged.append("")
            continue
        if (
            merged
            and merged[-1] != ""
            and not structural_pat.match(s)
            and not re.search(r"[.:;!?]$", merged[-1])
            and not merged[-1].isupper()
        ):
            merged[-1] = merged[-1] + " " + s
        else:
            merged.append(s)

    cleaned = "\n".join(merged)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def _remove_red_stamp_png(png_bytes: bytes) -> bytes:
    """
    Khử nhiễu con dấu đỏ hành chính ('Sao y' / dấu giáp lai) trên văn bản hành chính Việt Nam:
    Các pixel có thành phần Đỏ vượt trội so với Lục/Lam (R > 130 và R - G > 30) được đưa về nền trắng (255),
    giữ nguyên chữ in màu đen/xám đậm để mô hình LSTM OCR không sinh ký tự rác.
    """
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    arr = np.array(img, dtype=np.int16)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    red_mask = (r > 130) & ((r - g) > 28) & ((r - b) > 20)
    arr[red_mask] = 255
    # Dùng kênh Đỏ làm ảnh xám giúp tăng tương phản tối đa chữ đen trên nền dấu đỏ nhạt
    gray = np.clip(arr[:, :, 0], 0, 255).astype(np.uint8)
    out = io.BytesIO()
    Image.fromarray(gray, mode="L").save(out, format="PNG")
    return out.getvalue()


def _ocr_single_page(args: tuple[int, bytes, str, str | None]) -> tuple[int, str]:
    page_idx, png_bytes, tesseract_cmd, tessdata_dir = args
    tess_dir = str(Path(tesseract_cmd).parent)
    env = os.environ.copy()
    env["PATH"] = tess_dir + os.pathsep + env.get("PATH", "")

    clean_png = _remove_red_stamp_png(png_bytes)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        tmp.write(clean_png)

    cmd = [tesseract_cmd, str(tmp_path), "stdout", "-l", "vie", "--psm", "6"]
    if tessdata_dir:
        cmd.extend(["--tessdata-dir", tessdata_dir])

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            env=env,
            check=True,
        )
        txt = proc.stdout.decode("utf-8", errors="replace")
        return page_idx, clean_vietnamese_text(txt)
    finally:
        tmp_path.unlink(missing_ok=True)


def load_document_pages(
    file_path: Path,
    ocr_cache_path: Path | None = None,
    dpi: int = 300,
    max_workers: int = 4,
) -> dict[str, Any]:
    """
    Đọc tài liệu .pdf / .docx / .txt và trả về danh sách trang + thống kê chất lượng trích xuất.
    """
    suffix = file_path.suffix.lower()
    if suffix == ".txt":
        raw = file_path.read_text(encoding="utf-8")
        cleaned = clean_vietnamese_text(raw)
        return {
            "source_file": file_path.name,
            "num_pages": 1,
            "extraction_method": "native_txt",
            "native_total_chars": len(raw),
            "pages": [{"page_num": 1, "text": cleaned, "char_len": len(cleaned)}],
        }

    if suffix == ".docx":
        doc = DocxDocument(str(file_path))
        paras = [p.text for p in doc.paragraphs if p.text.strip()]
        cleaned = clean_vietnamese_text("\n".join(paras))
        return {
            "source_file": file_path.name,
            "num_pages": 1,
            "extraction_method": "native_docx",
            "native_total_chars": len(cleaned),
            "pages": [{"page_num": 1, "text": cleaned, "char_len": len(cleaned)}],
        }

    if suffix != ".pdf":
        raise ValueError(f"Unsupported file format: {suffix}")

    pdf = pymupdf.open(str(file_path))
    num_pages = len(pdf)
    native_pages = [pdf[i].get_text("text") for i in range(num_pages)]
    native_total_chars = sum(len(t.strip()) for t in native_pages)
    avg_native_chars = native_total_chars / max(1, num_pages)

    # Nếu PDF có sẵn lớp text đầy đủ (>= 150 ký tự/trang)
    if avg_native_chars >= 150:
        pages = []
        for i, raw_p in enumerate(native_pages):
            c = clean_vietnamese_text(raw_p)
            pages.append({"page_num": i + 1, "text": c, "char_len": len(c)})
        return {
            "source_file": file_path.name,
            "num_pages": num_pages,
            "extraction_method": "pymupdf_native",
            "native_total_chars": native_total_chars,
            "pages": pages,
        }

    # PDF dạng ảnh quét (scanned "Sao y"): kiểm tra cache OCR trước
    if ocr_cache_path is None:
        ocr_cache_path = file_path.with_name(f"{file_path.stem}_ocr_cache.json")

    if ocr_cache_path.exists():
        cached = json.loads(ocr_cache_path.read_text(encoding="utf-8"))
        if cached.get("num_pages") == num_pages and len(cached.get("pages", [])) == num_pages:
            return cached

    tesseract_cmd = find_tesseract_cmd()
    if not tesseract_cmd:
        raise RuntimeError(
            "PDF là bản scan thiếu lớp văn bản nhưng không tìm thấy Tesseract OCR trên hệ thống."
        )

    best_tessdata = file_path.parent / "tessdata_best"
    tessdata_arg = str(best_tessdata) if (best_tessdata / "vie.traineddata").exists() else None

    tasks = []
    for i in range(num_pages):
        pix = pdf[i].get_pixmap(dpi=dpi)
        tasks.append((i, pix.tobytes("png"), tesseract_cmd, tessdata_arg))

    ocr_results: dict[int, str] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_ocr_single_page, t) for t in tasks]
        for fut in as_completed(futures):
            idx, txt = fut.result()
            ocr_results[idx] = txt

    pages = []
    for i in range(num_pages):
        txt = ocr_results[i]
        pages.append({"page_num": i + 1, "text": txt, "char_len": len(txt)})

    method_name = f"tesseract_ocr_vie_{'best' if tessdata_arg else 'std'}_dpi{dpi}"
    payload = {
        "source_file": file_path.name,
        "num_pages": num_pages,
        "extraction_method": method_name,
        "native_total_chars": native_total_chars,
        "pages": pages,
    }
    ocr_cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def extract_main_articles(doc_data: dict[str, Any]) -> tuple[str, list[ClauseUnit]]:
    """
    Trích xuất riêng phần Nội dung Điều khoản chính (từ Điều 1 của Quy chế đến hết Điều cuối),
    bỏ qua trang Quyết định hành chính ban hành (trang bìa), mục lục và phần chữ ký cuối.
    """
    pages = doc_data["pages"]
    # Bắt đầu từ trang xuất hiện "Chương I" (bỏ qua trang Quyết định hành chính ban hành / trang bìa / mục lục)
    start_page_idx = 0
    for idx_p, p_obj in enumerate(pages):
        if re.search(r"(?m)^\s*Chương\s+I\b", p_obj["text"], re.IGNORECASE):
            # Bỏ qua nếu đây là trang Mục lục (có nhiều dòng dấu chấm '.....')
            if len(re.findall(r"\.{4,}", p_obj["text"])) < 3:
                start_page_idx = idx_p
                break

    # Gộp văn bản có đánh dấu trang để truy vết số trang của từng Điều
    tagged_lines: list[tuple[int, str]] = []
    for p in pages[start_page_idx:]:
        pno = p["page_num"]
        for line in p["text"].split("\n"):
            tagged_lines.append((pno, line))

    current_chapter = "Chương I"
    clauses: list[ClauseUnit] = []
    cur_num: int | None = None
    cur_title = ""
    cur_page = 1
    cur_lines: list[str] = []

    chapter_pat = re.compile(r"^(Chương\s+[IVXLCDM0-9]+)\b\s*(.*)$", re.IGNORECASE)
    article_pat = re.compile(r"^Đi[ềêểèé]u\s+(\d+)[\.,:;]?\s*(.*)$")
    admin_tail_pat = re.compile(r"^(Nơi nhận\s*:|KT\.\s*GIÁM ĐỐC|GIÁM ĐỐC\s*$)", re.IGNORECASE)

    clauses_out: list[ClauseUnit] = []
    cur_chap = "Chương I"
    cur_num: int | None = None
    cur_title = ""
    cur_page = 1
    cur_chap_at_start = "Chương I"
    cur_lines: list[str] = []

    i = 0
    while i < len(tagged_lines):
        pno, line = tagged_lines[i]
        s = line.strip()

        m_ch = chapter_pat.match(s)
        if m_ch:
            chap_code = m_ch.group(1).strip()
            chap_rest = m_ch.group(2).strip(" -:")
            if not chap_rest:
                for j in range(i + 1, min(i + 4, len(tagged_lines))):
                    cand = tagged_lines[j][1].strip()
                    if cand and not article_pat.match(cand) and not chapter_pat.match(cand):
                        chap_rest = cand
                        i = j  # Bỏ qua dòng tiêu đề chương để không nối nhầm vào Điều trước đó
                        break
            cur_chap = f"{chap_code} - {chap_rest}".strip(" -")
            i += 1
            continue

        m_art = article_pat.match(s)
        cand_num = int(m_art.group(1)) if m_art else None
        cand_title = m_art.group(2).strip() if m_art else ""
        # Chặn dương tính giả khi câu bị ngắt dòng bắt đầu bằng 'Điều X của Quy chế...'
        is_valid_heading = (
            m_art is not None
            and cand_title != ""
            and not re.match(r"^(của|quy định|tại|này|trên|và|hoặc)\b", cand_title, re.IGNORECASE)
            and (cur_num is None or (cand_num > cur_num and cand_num <= cur_num + 3))
        )
        if is_valid_heading:
            if cur_num is not None and cur_lines:
                body = re.sub(r"(\./\.)\s*[^\n]*$", r"\1", "\n".join(cur_lines).strip()).strip()
                clauses_out.append(
                    ClauseUnit(
                        chapter=cur_chap_at_start,
                        article_num=cur_num,
                        article_title=cur_title,
                        page_start=cur_page,
                        text=body,
                    )
                )
            cur_num = int(m_art.group(1))
            cur_title = m_art.group(2).strip()
            cur_page = pno
            cur_chap_at_start = cur_chap
            # Chuẩn hóa chữ "Điều" nếu OCR rơi dấu nhẹ
            norm_head = f"Điều {cur_num}. {cur_title}".strip()
            cur_lines = [norm_head]
            i += 1
            continue

        if cur_num is not None:
            if admin_tail_pat.match(s):
                break
            cur_lines.append(line)
        i += 1

    if cur_num is not None and cur_lines:
        body = re.sub(r"(\./\.)\s*[^\n]*$", r"\1", "\n".join(cur_lines).strip()).strip()
        clauses_out.append(
            ClauseUnit(
                chapter=cur_chap_at_start,
                article_num=cur_num,
                article_title=cur_title,
                page_start=cur_page,
                text=body,
            )
        )

    if clauses_out:
        main_text = "\n\n".join(c.text for c in clauses_out)
    else:
        main_text = "\n\n".join(p["text"] for p in pages if p["text"].strip())

    return main_text, clauses_out


def split_into_sentences(text: str) -> list[str]:
    """Tách câu tiếng Việt/tiếng Anh giữ nguyên cấu trúc khoản mục."""
    blocks = re.split(r"\n+", text.strip())
    sentences: list[str] = []
    for blk in blocks:
        blk = blk.strip()
        if not blk:
            continue
        # Không tách sau viết tắt số thứ tự kiểu "1.", "Điều 5."
        parts = re.split(r"(?<=[.!?;])\s+(?=[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ\"\(])", blk)
        for p in parts:
            s = p.strip()
            if s:
                sentences.append(s)
    return sentences


def chunk_document(
    doc_data: dict[str, Any],
    chunk_size: int = 1200,
    overlap: int = 150,
    use_main_articles_only: bool = False,
) -> list[TextChunk]:
    """
    Cắt tài liệu thành các TextChunk tôn trọng ranh giới câu với (chunk_size, overlap).
    Gắn kèm page_num và article_ref để truy vết nguồn minh bạch.
    """
    main_text, clauses = extract_main_articles(doc_data)
    chunks: list[TextChunk] = []

    if clauses and use_main_articles_only:
        units = [(c.page_start, f"Điều {c.article_num}", c.text) for c in clauses]
    elif clauses:
        # Đưa cả phần mở đầu (nếu cần) + toàn bộ các Điều có gắn nhãn Điều
        units = []
        if doc_data["pages"]:
            p1 = doc_data["pages"][0]["text"].strip()
            if p1 and len(doc_data["pages"]) > 1:
                units.append((1, "Quyết định ban hành", p1))
        for c in clauses:
            units.append((c.page_start, f"Điều {c.article_num}", c.text))
    else:
        units = [(p["page_num"], f"Trang {p['page_num']}", p["text"]) for p in doc_data["pages"] if p["text"].strip()]

    # Gom các câu liên tiếp theo cửa sổ trượt chunk_size / overlap
    stream: list[tuple[int, str, str]] = []
    for page_num, art_ref, utext in units:
        sents = split_into_sentences(utext)
        for idx, s in enumerate(sents):
            # Đảm bảo câu con của một Điều vẫn mang ngữ cảnh tên Điều nếu đứng đầu chunk
            stream.append((page_num, art_ref, s))

    cur_sents: list[tuple[int, str, str]] = []
    cur_len = 0
    chunk_idx = 0

    for item in stream:
        s_len = len(item[2]) + 1
        if cur_sents and (cur_len + s_len > chunk_size):
            first_page = cur_sents[0][0]
            refs = list(dict.fromkeys(x[1] for x in cur_sents))
            ref_label = ", ".join(refs)
            body = "\n".join(x[2] for x in cur_sents).strip()
            if refs and not body.startswith(refs[0]) and refs[0].startswith("Điều "):
                body = f"[{refs[0]}] " + body
            chunk_idx += 1
            chunks.append(
                TextChunk(
                    chunk_id=f"chunk_{chunk_idx:04d}",
                    text=body,
                    char_len=len(body),
                    page_num=first_page,
                    article_ref=ref_label,
                )
            )
            # Giữ lại phần đuôi xấp xỉ overlap ký tự
            back_sents: list[tuple[int, str, str]] = []
            back_len = 0
            for prev in reversed(cur_sents):
                if back_len + len(prev[2]) + 1 > overlap and back_sents:
                    break
                back_sents.insert(0, prev)
                back_len += len(prev[2]) + 1
            cur_sents = back_sents
            cur_len = back_len

        cur_sents.append(item)
        cur_len += s_len

    if cur_sents:
        first_page = cur_sents[0][0]
        refs = list(dict.fromkeys(x[1] for x in cur_sents))
        ref_label = ", ".join(refs)
        body = "\n".join(x[2] for x in cur_sents).strip()
        if refs and not body.startswith(refs[0]) and refs[0].startswith("Điều "):
            body = f"[{refs[0]}] " + body
        chunk_idx += 1
        chunks.append(
            TextChunk(
                chunk_id=f"chunk_{chunk_idx:04d}",
                text=body,
                char_len=len(body),
                page_num=first_page,
                article_ref=ref_label,
            )
        )

    return chunks


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Loading and OCR-ing {QUY_CHE_PDF} ...")
    data = load_document_pages(QUY_CHE_PDF, ocr_cache_path=QUY_CHE_OCR_CACHE)
    full_chars = sum(p["char_len"] for p in data["pages"])
    main_text, clauses = extract_main_articles(data)
    QUY_CHE_CLEAN_TXT.write_text(main_text, encoding="utf-8")

    chunks_a = chunk_document(data, chunk_size=1200, overlap=150)
    chunks_b = chunk_document(data, chunk_size=500, overlap=100)

    print(f"Source file: {data['source_file']}")
    print(f"Pages: {data['num_pages']} | Method: {data['extraction_method']} | Native chars: {data['native_total_chars']}")
    print(f"Total OCR cleaned chars (all 53 pages): {full_chars}")
    print(f"Main regulation text chars (Dieu 1..{clauses[-1].article_num if clauses else 0}): {len(main_text)}")
    print(f"Extracted articles count: {len(clauses)} (first={clauses[0].article_num if clauses else None}, last={clauses[-1].article_num if clauses else None})")
    print(f"Chunks A_baseline (1200/150): {len(chunks_a)} | Chunks B_improved (500/100): {len(chunks_b)}")
    print("\n--- Sample Dieu 1 ---")
    if clauses:
        print(clauses[0].chapter)
        print(clauses[0].text[:450])
    print("\n--- Sample Last Dieu ---")
    if clauses:
        print(clauses[-1].chapter)
        print(clauses[-1].text[:450])
