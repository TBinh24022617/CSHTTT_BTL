"""
Trình dựng Báo cáo Bài tập lớn chuẩn quy cách thẩm mỹ `Mau2.pdf` (ĐHQGHN – Trường ĐH Công nghệ):
- Đọc 100% số liệu, cấu hình, bảng biểu từ `results/experiment_facts.json` và `results/human_audit.csv`.
- Phong cách trình bày đối chiếu trực quan theo `Mau2.pdf`:
  + Khổ A4 (21,0 × 29,7 cm), lề trái 2,8 cm, phải 2,5 cm, trên 2,5 cm, dưới 2,4 cm.
  + Trang bìa có Logo UET nền trắng RGB tinh khiết, khung viền đơn màu xanh navy (#1B365D), ẩn số trang & Header.
  + Mục lục 2 tầng phân cấp rõ ràng màu #1B365D (không lặp dòng 'Mục lục', cấp 1 đậm thoáng không chấm dẫn,
    cấp 2 thụt lề treo `hanging_indent` chuẩn thẳng hàng với chấm dẫn thưa đều tới số trang).
  + Tiêu đề Chương xếp chồng 2 dòng màu #1B365D (Dòng 1: `Chương X` 14pt đậm; Dòng 2: Tên chương 18pt đậm, `space_after=14pt`),
    trang mở đầu mỗi chương ẩn Running Header giống `Mau2.pdf`.
  + Tiêu đề Mục (Heading 2) đậm màu đen, `space_before=12pt`, `space_after=6pt`, `keep_with_next=True`.
  + Đoạn văn thân bài Times New Roman 12pt, giãn dòng 1,25, căn đều 2 bên; đoạn đầu sau tiêu đề không thụt lề (`0 cm`),
    các đoạn kế tiếp thụt đầu dòng đều `0,7 cm` chuẩn LaTeX.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pymupdf
from PIL import Image
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

from scripts.report_sections_part1 import (
    build_front_texts,
    fmt_int,
    fmt_num,
    get_abbreviations_rows,
    get_chapter1_sections,
    get_chapter2_sections,
    get_intro_sections,
)
from scripts.report_sections_part2 import (
    get_chapter3_sections,
    get_chapter4_sections,
    get_conclusion_and_refs,
)
from src.config import EXPERIMENT_FACTS_JSON, FIGURES_DIR, HUMAN_AUDIT_CSV, ROOT_DIR

NAVY_HEX = "1B365D"
NAVY_RGB = RGBColor(0x1B, 0x36, 0x5D)
BLACK_RGB = RGBColor(0x00, 0x00, 0x00)
TEXT_WIDTH_CM = 15.7  # 21.0 - 2.8 - 2.5

SUBSCRIPT_PATTERN = re.compile(
    r"\b(a_s|s_i|s_1|s_2|s_m|q_i|q_1|q_2|q_n|S_ext|S_IQ|AR_high|AR_low|CR_high|CR_low)\b|(τ_F|τ_AR|τ_CR|τ_SC)"
)


# ============================================================================
# CÁC HÀM TIỆN ÍCH XML WORD (OOXML & OMML EQUATIONS)
# ============================================================================
def _set_cell_margins(cell, top_dxa: int = 55, bottom_dxa: int = 55, left_dxa: int = 80, right_dxa: int = 80) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top_dxa}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom_dxa}" w:type="dxa"/>'
        f'<w:left w:w="{left_dxa}" w:type="dxa"/>'
        f'<w:right w:w="{right_dxa}" w:type="dxa"/>'
        f"</w:tcMar>"
    )
    tc_pr.append(tc_mar)


def _set_cell_borders(cell, top: str | None = None, bottom: str | None = None) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    parts = [f'<w:tcBorders {nsdecls("w")}>']
    parts.append(top if top else '<w:top w:val="none"/>')
    parts.append(bottom if bottom else '<w:bottom w:val="none"/>')
    parts.append('<w:left w:val="none"/><w:right w:val="none"/></w:tcBorders>')
    tc_pr.append(parse_xml("".join(parts)))


def _set_booktabs_table_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        f'<w:insideH w:val="none"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tbl_pr.append(borders)


def _set_row_cant_split(row, is_header: bool = False) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    if is_header:
        tr_pr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))


def _set_cover_page_border(section) -> None:
    """Tạo khung viền đơn màu xanh navy #1B365D quanh trang bìa khớp Mau2.pdf."""
    sect_pr = section._sectPr
    for child in list(sect_pr):
        if child.tag.endswith("pgBorders"):
            sect_pr.remove(child)
    pg_borders = parse_xml(
        f'<w:pgBorders {nsdecls("w")} w:offsetFrom="text">'
        f'<w:top w:val="single" w:sz="6" w:space="20" w:color="{NAVY_HEX}"/>'
        f'<w:left w:val="single" w:sz="6" w:space="20" w:color="{NAVY_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="20" w:color="{NAVY_HEX}"/>'
        f'<w:right w:val="single" w:sz="6" w:space="20" w:color="{NAVY_HEX}"/>'
        f"</w:pgBorders>"
    )
    sect_pr.append(pg_borders)


def _clear_page_borders(section) -> None:
    sect_pr = section._sectPr
    for child in list(sect_pr):
        if child.tag.endswith("pgBorders"):
            sect_pr.remove(child)


def _set_header_bottom_rule(paragraph) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="4" w:space="3" w:color="000000"/>'
        f"</w:pBdr>"
    )
    p_pr.append(p_bdr)


def _add_field(
    paragraph,
    instr_text: str,
    font_size_pt: float = 12.0,
    bold: bool = False,
    color_rgb: RGBColor = BLACK_RGB,
) -> None:
    run = paragraph.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(font_size_pt)
    run.bold = bold
    run.font.color.rgb = color_rgb
    fld1 = OxmlElement("w:fldChar")
    fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = instr_text
    fld2 = OxmlElement("w:fldChar")
    fld2.set(qn("w:fldCharType"), "separate")
    t_placeholder = OxmlElement("w:t")
    t_placeholder.text = "1"
    fld3 = OxmlElement("w:fldChar")
    fld3.set(qn("w:fldCharType"), "end")
    run._r.extend([fld1, instr, fld2, t_placeholder, fld3])


def _add_bookmark(paragraph, bookmark_name: str, bookmark_id: int) -> None:
    bk_start = OxmlElement("w:bookmarkStart")
    bk_start.set(qn("w:id"), str(bookmark_id))
    bk_start.set(qn("w:name"), bookmark_name)
    bk_end = OxmlElement("w:bookmarkEnd")
    bk_end.set(qn("w:id"), str(bookmark_id))
    p_el = paragraph._p
    insert_idx = 1 if len(p_el) > 0 and p_el[0].tag.endswith("pPr") else 0
    p_el.insert(insert_idx, bk_start)
    p_el.append(bk_end)


def _wrap_paragraph_in_hyperlink(paragraph, anchor_name: str) -> None:
    """Bọc toàn bộ w:r trong đoạn văn bằng <w:hyperlink w:anchor="..."> giữ nguyên màu #1B365D, font và tắt gạch chân."""
    p_el = paragraph._p
    hl = OxmlElement("w:hyperlink")
    hl.set(qn("w:anchor"), anchor_name)
    hl.set(qn("w:history"), "1")
    for child in list(p_el):
        if child.tag.endswith("pPr"):
            continue
        if child.tag.endswith("r"):
            r_pr = child.find(qn("w:rPr"))
            if r_pr is None:
                r_pr = OxmlElement("w:rPr")
                child.insert(0, r_pr)
            for u_el in list(r_pr.findall(qn("w:u"))):
                r_pr.remove(u_el)
            u_none = OxmlElement("w:u")
            u_none.set(qn("w:val"), "none")
            r_pr.append(u_none)
        hl.append(child)
    p_el.append(hl)


def _set_section_pgnum(section, start_at: int | None = 1, fmt: str = "decimal") -> None:
    sect_pr = section._sectPr
    for child in list(sect_pr):
        if child.tag.endswith("pgNumType"):
            sect_pr.remove(child)
    pg_num = OxmlElement("w:pgNumType")
    if start_at is not None:
        pg_num.set(qn("w:start"), str(start_at))
    pg_num.set(qn("w:fmt"), fmt)
    sect_pr.append(pg_num)


def _mr(text: str, upright: bool = False) -> str:
    esc = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    if upright:
        return (
            '<m:r><m:rPr><m:nor/></m:rPr>'
            '<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="Times New Roman"/>'
            '<w:sz w:val="24"/></w:rPr>'
            f'<m:t xml:space="preserve">{esc}</m:t></m:r>'
        )
    return (
        '<m:r><w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/>'
        '<w:sz w:val="24"/></w:rPr>'
        f'<m:t xml:space="preserve">{esc}</m:t></m:r>'
    )


def _msub(base_xml: str, sub_xml: str) -> str:
    return f"<m:sSub><m:e>{base_xml}</m:e><m:sub>{sub_xml}</m:sub></m:sSub>"


def _mfrac(num_xml: str, den_xml: str) -> str:
    return f"<m:f><m:num>{num_xml}</m:num><m:den>{den_xml}</m:den></m:f>"


def _build_omml_equation(eq_key: str) -> str:
    ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'
    if eq_key == "[[EQ_2_1]]":
        a_s = _msub(_mr("a"), _mr("s"))
        den = _mr("|S(") + a_s + _mr("(q))|")
        body = _mr("F = ") + _mfrac(_mr("|V|"), den) + _mr(" ∈ [0, 1]")
    elif eq_key == "[[EQ_2_2]]":
        q_i = _msub(_mr("q"), _mr("i"))
        sum1 = (
            '<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/></m:naryPr>'
            f"<m:sub>{_mr('i=1')}</m:sub><m:sup>{_mr('n')}</m:sup>"
            f"<m:e>{_mr('sim', upright=True)}{_mr('(q, ')}{q_i}{_mr(')')}</m:e></m:nary>"
        )
        num2 = _mr("e(q) ⋅ e(") + q_i + _mr(")")
        norm1 = _msub(_mr("‖e(q)‖"), _mr("2"))
        norm2 = _msub(_mr("‖e(") + q_i + _mr(")‖"), _mr("2"))
        frac2 = _mfrac(num2, norm1 + _mr(" ") + norm2)
        sum2 = (
            '<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/></m:naryPr>'
            f"<m:sub>{_mr('i=1')}</m:sub><m:sup>{_mr('n')}</m:sup>"
            f"<m:e>{frac2}</m:e></m:nary>"
        )
        body = (
            _mr("AR", upright=True)
            + _mr(" = ")
            + _mfrac(_mr("1"), _mr("n"))
            + _mr(" ")
            + sum1
            + _mr(" = ")
            + _mfrac(_mr("1"), _mr("n"))
            + _mr(" ")
            + sum2
        )
    else:
        s_ext = _msub(_mr("S"), _mr("ext", upright=True))
        num3 = _mr("|") + s_ext + _mr("|")
        den3 = _mr("Tổng số câu trong ", upright=True) + _mr("c(q)")
        body = _mr("CR", upright=True) + _mr(" = ") + _mfrac(num3, den3) + _mr(" ∈ [0, 1]")

    return f"<m:oMath {ns}>{body}</m:oMath>"


# ============================================================================
# LỚP DỰNG BÁO CÁO HỌC THUẬT CHUẨN MAU2.PDF
# ============================================================================
class AcademicReportBuilder:
    def __init__(self, facts: dict[str, Any]):
        self.facts = facts
        self.doc = Document()
        self.toc_entries: list[tuple[int, str, str, str]] = []  # (level, prefix, title, bookmark_name)
        self.tables_meta: list[tuple[str, str]] = []            # (caption, bookmark_name)
        self.figures_meta: list[tuple[str, str]] = []           # (caption, bookmark_name)
        self._bk_counter = 100
        self._just_emitted_heading = False
        self._configure_styles()

    def _next_bk_id(self) -> int:
        self._bk_counter += 1
        return self._bk_counter

    @staticmethod
    def _apply_section_geometry(sec, is_cover: bool = False) -> None:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        if is_cover:
            sec.left_margin = Cm(2.5)
            sec.right_margin = Cm(2.5)
            sec.top_margin = Cm(2.4)
            sec.bottom_margin = Cm(2.4)
        else:
            sec.left_margin = Cm(2.8)
            sec.right_margin = Cm(2.5)
            sec.top_margin = Cm(2.5)
            sec.bottom_margin = Cm(2.4)
            sec.header_distance = Cm(1.2)
            sec.footer_distance = Cm(1.3)

    def _configure_styles(self) -> None:
        for sec in self.doc.sections:
            self._apply_section_geometry(sec, is_cover=True)

        normal = self.doc.styles["Normal"]
        normal.font.name = "Times New Roman"
        normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        normal.font.size = Pt(12.0)
        normal.font.color.rgb = BLACK_RGB
        normal.paragraph_format.line_spacing = 1.25
        normal.paragraph_format.space_before = Pt(0)
        normal.paragraph_format.space_after = Pt(2.0)
        normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        normal.paragraph_format.first_line_indent = Cm(0.7)

        # Heading 1 (Dòng tên chương / phần lớn): 18pt Bold, màu xanh navy #1B365D
        h1 = self.doc.styles["Heading 1"]
        h1.font.name = "Times New Roman"
        h1._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        h1.font.size = Pt(18.0)
        h1.font.bold = True
        h1.font.color.rgb = NAVY_RGB
        h1.paragraph_format.first_line_indent = Cm(0)
        h1.paragraph_format.space_before = Pt(0)
        h1.paragraph_format.space_after = Pt(14)
        h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        h1.paragraph_format.keep_with_next = True

        # Heading 2 (Mục 1.1, 2.1...): 13.5pt Bold, màu đen, space_before=12pt, space_after=6pt
        h2 = self.doc.styles["Heading 2"]
        h2.font.name = "Times New Roman"
        h2._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        h2.font.size = Pt(13.5)
        h2.font.bold = True
        h2.font.color.rgb = BLACK_RGB
        h2.paragraph_format.first_line_indent = Cm(0)
        h2.paragraph_format.space_before = Pt(12)
        h2.paragraph_format.space_after = Pt(6)
        h2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        h2.paragraph_format.keep_with_next = True

        # Heading 3 (Tiểu mục Phụ lục A.1...): 11.5pt Bold, màu đen
        h3 = self.doc.styles["Heading 3"]
        h3.font.name = "Times New Roman"
        h3._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        h3.font.size = Pt(11.5)
        h3.font.bold = True
        h3.font.color.rgb = BLACK_RGB
        h3.paragraph_format.first_line_indent = Cm(0)
        h3.paragraph_format.space_before = Pt(6)
        h3.paragraph_format.space_after = Pt(2)
        h3.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        h3.paragraph_format.keep_with_next = True

    @staticmethod
    def _append_text_with_subscripts(
        paragraph,
        segment: str,
        font_size_pt: float,
        bold: bool = False,
        italic: bool = False,
        color_rgb: RGBColor = BLACK_RGB,
    ) -> None:
        last_idx = 0
        for m in SUBSCRIPT_PATTERN.finditer(segment):
            if m.start() > last_idx:
                r = paragraph.add_run(segment[last_idx : m.start()])
                r.font.name = "Times New Roman"
                r.font.size = Pt(font_size_pt)
                r.bold = bold
                r.italic = italic
                r.font.color.rgb = color_rgb

            tok = m.group(0)
            base, sub = tok.split("_", 1)
            rb = paragraph.add_run(base)
            rb.font.name = "Times New Roman"
            rb.font.size = Pt(font_size_pt)
            rb.bold = bold
            rb.italic = True if base in ("a", "s", "q", "S", "τ") and not bold else italic
            rb.font.color.rgb = color_rgb

            rs = paragraph.add_run(sub)
            rs.font.name = "Times New Roman"
            rs.font.size = Pt(font_size_pt)
            rs.font.subscript = True
            rs.bold = bold
            rs.italic = True if sub in ("s", "i", "m", "n") and not bold else italic
            rs.font.color.rgb = color_rgb

            last_idx = m.end()

        if last_idx < len(segment):
            r = paragraph.add_run(segment[last_idx:])
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size_pt)
            r.bold = bold
            r.italic = italic
            r.font.color.rgb = color_rgb

    def _populate_rich_runs(
        self,
        paragraph,
        text: str,
        base_size_pt: float = 12.0,
        bold: bool = False,
        italic: bool = False,
        color_rgb: RGBColor = BLACK_RGB,
    ) -> None:
        tokens = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)
        for tok in tokens:
            if not tok:
                continue
            if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
                self._append_text_with_subscripts(
                    paragraph, tok[2:-2], base_size_pt, bold=True, italic=italic, color_rgb=color_rgb
                )
            elif tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
                r = paragraph.add_run(tok[1:-1])
                r.font.name = "Consolas"
                r.font.size = Pt(max(7.8, base_size_pt - 1.3))
                r.bold = bold
                r.italic = italic
                r.font.color.rgb = color_rgb
            else:
                self._append_text_with_subscripts(
                    paragraph, tok, base_size_pt, bold=bold, italic=italic, color_rgb=color_rgb
                )

    def add_p(
        self,
        text: str,
        bold: bool = False,
        italic: bool = False,
        indent: bool = True,
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    ) -> None:
        if not text or not text.strip():
            return
        if text.strip() in ("[[EQ_2_1]]", "[[EQ_2_2]]", "[[EQ_2_3]]"):
            eq_num = {"[[EQ_2_1]]": "(2.1)", "[[EQ_2_2]]": "(2.2)", "[[EQ_2_3]]": "(2.3)"}[text.strip()]
            self.add_omml_equation_row(text.strip(), eq_num)
            return

        p = self.doc.add_paragraph()
        p.alignment = align
        # Đoạn đầu tiên ngay sau tiêu đề không thụt đầu dòng; các đoạn tiếp theo thụt 0,7 cm chuẩn LaTeX Mau2.pdf
        if self._just_emitted_heading or not indent:
            p.paragraph_format.first_line_indent = Cm(0)
        else:
            p.paragraph_format.first_line_indent = Cm(0.7)
        self._just_emitted_heading = False
        self._populate_rich_runs(p, text, base_size_pt=12.0, bold=bold, italic=italic)

    def add_omml_equation_row(self, eq_key: str, eq_num: str) -> None:
        tbl = self.doc.add_table(rows=1, cols=2)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        row = tbl.rows[0]
        _set_row_cant_split(row, is_header=False)

        c_math = row.cells[0]
        c_num = row.cells[1]
        c_math.width = Cm(14.1)
        c_num.width = Cm(1.6)
        c_math.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        c_num.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_borders(c_math)
        _set_cell_borders(c_num)
        _set_cell_margins(c_math, top_dxa=70, bottom_dxa=70, left_dxa=0, right_dxa=0)
        _set_cell_margins(c_num, top_dxa=70, bottom_dxa=70, left_dxa=0, right_dxa=0)

        pm = c_math.paragraphs[0]
        pm.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pm.paragraph_format.first_line_indent = Cm(0)
        pm.paragraph_format.space_before = Pt(2)
        pm.paragraph_format.space_after = Pt(2)
        pm._p.append(parse_xml(_build_omml_equation(eq_key)))

        pn = c_num.paragraphs[0]
        pn.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        pn.paragraph_format.first_line_indent = Cm(0)
        pn.paragraph_format.space_before = Pt(2)
        pn.paragraph_format.space_after = Pt(2)
        rn = pn.add_run(eq_num)
        rn.font.name = "Times New Roman"
        rn.font.size = Pt(12.0)

    def _start_new_body_chapter_section(self) -> None:
        """Tạo section trang mới cho mỗi chương để ẩn Running Header ở trang mở đầu chương giống Mau2.pdf."""
        sec = self.doc.add_section(WD_SECTION.NEW_PAGE)
        self._apply_section_geometry(sec, is_cover=False)
        _clear_page_borders(sec)
        sec.different_first_page_header_footer = True
        sec.header.is_linked_to_previous = True
        sec.first_page_header.is_linked_to_previous = True
        sec.footer.is_linked_to_previous = True
        sec.first_page_footer.is_linked_to_previous = True
        _set_section_pgnum(sec, start_at=None, fmt="decimal")

    def add_h1(
        self,
        title: str,
        page_break_before: bool = True,
        space_before_pt: float = 2.0,
        space_after_pt: float = 12.0,
        register_toc: bool = True,
        toc_prefix: str = "",
        toc_title: str | None = None,
        use_chapter_section: bool = False,
    ) -> None:
        if use_chapter_section:
            self._start_new_body_chapter_section()
            page_break_before = False

        h = self.doc.add_heading(level=1)
        h.paragraph_format.first_line_indent = Cm(0)
        h.paragraph_format.page_break_before = page_break_before
        h.paragraph_format.space_before = Pt(space_before_pt)
        h.paragraph_format.space_after = Pt(space_after_pt)
        h.paragraph_format.line_spacing = 1.15
        h.paragraph_format.keep_with_next = True
        r = h.add_run(title)
        r.font.name = "Times New Roman"
        r.font.size = Pt(18.0)
        r.font.bold = True
        r.font.color.rgb = NAVY_RGB

        if register_toc:
            bk_name = f"_bk_toc_{len(self.toc_entries) + 1}"
            _add_bookmark(h, bk_name, self._next_bk_id())
            self.toc_entries.append((1, toc_prefix, toc_title if toc_title is not None else title, bk_name))
        self._just_emitted_heading = True

    def add_chapter_heading(
        self,
        chapter_label: str,
        chapter_title: str,
        toc_prefix: str | None = None,
        use_chapter_section: bool = True,
    ) -> None:
        """
        Trình bày tiêu đề Chương/Phụ lục xếp chồng 2 dòng màu xanh navy #1B365D giống hệt Mau2.pdf:
        - Dòng 1: `Chương 1` (14pt, đậm, không có dấu hai chấm)
        - Dòng 2: Tên chương (18pt, đậm, space_after = 14pt)
        """
        if use_chapter_section:
            self._start_new_body_chapter_section()
            pb = False
        else:
            pb = True

        p_lbl = self.doc.add_paragraph()
        p_lbl.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p_lbl.paragraph_format.first_line_indent = Cm(0)
        p_lbl.paragraph_format.page_break_before = pb
        p_lbl.paragraph_format.space_before = Pt(2)
        p_lbl.paragraph_format.space_after = Pt(6)
        p_lbl.paragraph_format.line_spacing = 1.1
        p_lbl.paragraph_format.keep_with_next = True
        rl = p_lbl.add_run(chapter_label)
        rl.font.name = "Times New Roman"
        rl.font.size = Pt(14.0)
        rl.bold = True
        rl.font.color.rgb = NAVY_RGB

        h = self.doc.add_heading(level=1)
        h.paragraph_format.first_line_indent = Cm(0)
        h.paragraph_format.page_break_before = False
        h.paragraph_format.space_before = Pt(0)
        h.paragraph_format.space_after = Pt(14)
        h.paragraph_format.line_spacing = 1.15
        h.paragraph_format.keep_with_next = True
        rt = h.add_run(chapter_title)
        rt.font.name = "Times New Roman"
        rt.font.size = Pt(18.0)
        rt.font.bold = True
        rt.font.color.rgb = NAVY_RGB

        bk_name = f"_bk_toc_{len(self.toc_entries) + 1}"
        _add_bookmark(p_lbl, bk_name, self._next_bk_id())
        self.toc_entries.append((1, toc_prefix if toc_prefix is not None else chapter_label, chapter_title, bk_name))
        self._just_emitted_heading = True

    def add_h2(self, title: str, register_toc: bool = True) -> None:
        h = self.doc.add_heading(level=2)
        h.paragraph_format.first_line_indent = Cm(0)
        h.paragraph_format.space_before = Pt(12)
        h.paragraph_format.space_after = Pt(6)
        h.paragraph_format.line_spacing = 1.15
        h.paragraph_format.keep_with_next = True
        r = h.add_run(title)
        r.font.name = "Times New Roman"
        r.font.size = Pt(13.5)
        r.font.bold = True
        r.font.color.rgb = BLACK_RGB

        if register_toc:
            bk_name = f"_bk_toc_{len(self.toc_entries) + 1}"
            _add_bookmark(h, bk_name, self._next_bk_id())
            m = re.match(r"^(\d+(?:\.\d+)?\.?)\s+(.+)$", title.strip())
            if m:
                num_part = m.group(1).rstrip(".")
                txt_part = m.group(2).strip()
            else:
                num_part, txt_part = "", title.strip()
            self.toc_entries.append((2, num_part, txt_part, bk_name))
        self._just_emitted_heading = True

    def add_h3(self, title: str) -> None:
        h = self.doc.add_heading(level=3)
        h.paragraph_format.first_line_indent = Cm(0)
        h.paragraph_format.space_before = Pt(6)
        h.paragraph_format.space_after = Pt(2)
        h.paragraph_format.keep_with_next = True
        r = h.add_run(title)
        r.font.name = "Times New Roman"
        r.font.size = Pt(11.5)
        r.font.bold = True
        r.font.color.rgb = BLACK_RGB
        self._just_emitted_heading = True

    def add_code_block(self, code_text: str, font_pt: float = 6.8) -> None:
        tbl = self.doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        _set_row_cant_split(tbl.rows[0], is_header=False)
        cell = tbl.cell(0, 0)
        cell.width = Cm(TEXT_WIDTH_CM)
        shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="F8FAFC"/>')
        cell._tc.get_or_add_tcPr().append(shading)
        _set_cell_borders(
            cell,
            top='<w:top w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>',
            bottom='<w:bottom w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>',
        )
        _set_cell_margins(cell, top_dxa=22, bottom_dxa=22, left_dxa=80, right_dxa=80)
        lines = code_text.strip().splitlines()
        for idx_ln, ln_txt in enumerate(lines):
            p = cell.paragraphs[0] if idx_ln == 0 else cell.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(ln_txt if ln_txt else " ")
            r.font.name = "Consolas"
            r.font.size = Pt(font_pt)
            r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    def add_academic_table(
        self,
        caption: str | None,
        headers: list[str],
        rows: list[list[str]],
        col_widths_cm: list[float] | None = None,
        body_font_pt: float = 10.0,
        register_in_lot: bool = True,
    ) -> None:
        if caption:
            p_cap = self.doc.add_paragraph()
            p_cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p_cap.paragraph_format.first_line_indent = Cm(0)
            p_cap.paragraph_format.space_before = Pt(4.5)
            p_cap.paragraph_format.space_after = Pt(1.5)
            p_cap.paragraph_format.keep_with_next = True
            self._populate_rich_runs(p_cap, caption, base_size_pt=11.0, bold=True)
            if register_in_lot:
                bk_name = f"_bk_tbl_{len(self.tables_meta) + 1}"
                _add_bookmark(p_cap, bk_name, self._next_bk_id())
                self.tables_meta.append((caption, bk_name))

        tbl = self.doc.add_table(rows=len(rows) + 1, cols=len(headers))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = col_widths_cm is None
        _set_booktabs_table_borders(tbl)

        if col_widths_cm is None:
            w_each = round(TEXT_WIDTH_CM / len(headers), 2)
            col_widths_cm = [w_each] * len(headers)

        hdr_row = tbl.rows[0]
        _set_row_cant_split(hdr_row, is_header=True)
        for j, h_txt in enumerate(headers):
            c = hdr_row.cells[j]
            c.width = Cm(col_widths_cm[j])
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_margins(c, top_dxa=42, bottom_dxa=42, left_dxa=65, right_dxa=65)
            _set_cell_borders(
                c,
                bottom='<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>',
            )
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.05
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.keep_with_next = True
            self._populate_rich_runs(p, h_txt, base_size_pt=body_font_pt, bold=True)

        n_rows = len(rows)
        keep_short_table_together = n_rows <= 4
        for i, row_vals in enumerate(rows):
            d_row = tbl.rows[i + 1]
            _set_row_cant_split(d_row, is_header=False)
            is_last = i == n_rows - 1
            b_xml = (
                None
                if is_last
                else '<w:bottom w:val="single" w:sz="2" w:space="0" w:color="E2E8F0"/>'
            )
            for j, val in enumerate(row_vals):
                c = d_row.cells[j]
                c.width = Cm(col_widths_cm[j])
                c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                _set_cell_margins(c, top_dxa=38, bottom_dxa=38, left_dxa=65, right_dxa=65)
                if b_xml:
                    _set_cell_borders(c, bottom=b_xml)
                p = c.paragraphs[0]
                s_val = str(val)
                p.alignment = (
                    WD_ALIGN_PARAGRAPH.LEFT
                    if j == 0 or len(s_val) > 28
                    else WD_ALIGN_PARAGRAPH.CENTER
                )
                p.paragraph_format.first_line_indent = Cm(0)
                p.paragraph_format.line_spacing = 1.05
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                if keep_short_table_together and not is_last:
                    p.paragraph_format.keep_with_next = True
                self._populate_rich_runs(p, s_val, base_size_pt=body_font_pt, bold=(j == 0 and len(headers) <= 5))

    def add_figure(
        self,
        img_path: Path,
        caption: str,
        max_width_cm: float = 13.0,
        max_height_cm: float = 5.3,
    ) -> None:
        if not img_path.exists():
            return
        with Image.open(img_path) as im:
            px_w, px_h = im.size
        aspect = px_w / max(1, px_h)
        target_w_cm = min(max_width_cm, max_height_cm * 0.90 * aspect)

        p_img = self.doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.first_line_indent = Cm(0)
        p_img.paragraph_format.space_before = Pt(3)
        p_img.paragraph_format.space_after = Pt(1.5)
        p_img.paragraph_format.keep_with_next = True
        p_img.add_run().add_picture(str(img_path), width=Cm(target_w_cm))

        p_cap = self.doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.first_line_indent = Cm(0)
        p_cap.paragraph_format.line_spacing = 1.10
        p_cap.paragraph_format.space_before = Pt(0)
        p_cap.paragraph_format.space_after = Pt(4)
        self._populate_rich_runs(p_cap, caption, base_size_pt=10.8, bold=True)

        bk_name = f"_bk_fig_{len(self.figures_meta) + 1}"
        _add_bookmark(p_cap, bk_name, self._next_bk_id())
        self.figures_meta.append((caption, bk_name))

    def build_cover_page(self) -> None:
        """Trang bìa giống hệt bố cục trang 1 của Mau2.pdf (Logo UET nền trắng RGB, khung #1B365D, ẩn số trang)."""
        sec0 = self.doc.sections[0]
        self._apply_section_geometry(sec0, is_cover=True)
        _set_cover_page_border(sec0)

        def _cline(txt: str, sz: float, bold: bool = False, sb: float = 0, sa: float = 4, ls: float = 1.22):
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = ls
            p.paragraph_format.space_before = Pt(sb)
            p.paragraph_format.space_after = Pt(sa)
            r = p.add_run(txt)
            r.font.name = "Times New Roman"
            r.font.size = Pt(sz)
            r.bold = bold
            r.font.color.rgb = BLACK_RGB

        _cline("ĐẠI HỌC QUỐC GIA HÀ NỘI", 14.0, bold=True, sb=10, sa=5)
        _cline("TRƯỜNG ĐẠI HỌC CÔNG NGHỆ", 14.0, bold=True, sb=0, sa=18)

        logo_path = FIGURES_DIR / "uet_logo.png"
        if logo_path.exists():
            p_logo = self.doc.add_paragraph()
            p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_logo.paragraph_format.first_line_indent = Cm(0)
            p_logo.paragraph_format.space_before = Pt(2)
            p_logo.paragraph_format.space_after = Pt(24)
            p_logo.add_run().add_picture(str(logo_path), width=Cm(3.1))

        _cline("BÁO CÁO BÀI TẬP LỚN", 17.0, bold=True, sb=4, sa=22)

        title_lines = [
            "NGHIÊN CỨU KHUNG ĐÁNH GIÁ TỰ ĐỘNG RAGAS",
            "DƯỚI GÓC NHÌN QUẢN TRỊ CHẤT LƯỢNG THÔNG TIN:",
            "THỰC NGHIỆM TÁI LẬP VÀ XÂY DỰNG PIPELINE KIỂM ĐỊNH",
            "HỆ THỐNG RAG CHO VĂN BẢN QUY CHẾ TỔ CHỨC",
        ]
        for idx_t, t_ln in enumerate(title_lines):
            _cline(t_ln, 14.0, bold=True, sb=0, sa=(16 if idx_t == len(title_lines) - 1 else 5), ls=1.2)

        _cline(
            "Phân tích cơ sở lý thuyết Chất lượng thông tin, tái lập thực nghiệm trên tập dữ liệu WikiEval "
            "và xây dựng hệ thống kiểm toán RAG cho văn bản quy chế đào tạo đại học",
            12.0,
            bold=False,
            sb=0,
            sa=42,
            ls=1.28,
        )

        meta_rows = [
            ("Sinh viên:", "Nguyễn Đình Thanh Bình"),
            ("Mã sinh viên:", "24022617"),
            ("Mã học phần:", "2627I_INT3201_3"),
            ("Môn học:", "Cơ sở Các Hệ thống thông tin"),
            ("Giảng viên hướng dẫn:", "Nguyễn Thị Hậu"),
        ]
        tbl = self.doc.add_table(rows=len(meta_rows), cols=2)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        for i, (k_lbl, v_txt) in enumerate(meta_rows):
            row = tbl.rows[i]
            _set_row_cant_split(row)
            c0, c1 = row.cells[0], row.cells[1]
            c0.width = Cm(6.8)
            c1.width = Cm(7.2)
            _set_cell_borders(c0)
            _set_cell_borders(c1)
            _set_cell_margins(c0, top_dxa=38, bottom_dxa=38, left_dxa=20, right_dxa=80)
            _set_cell_margins(c1, top_dxa=38, bottom_dxa=38, left_dxa=40, right_dxa=20)

            p0 = c0.paragraphs[0]
            p0.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            p0.paragraph_format.first_line_indent = Cm(0)
            p0.paragraph_format.space_after = Pt(0)
            r0 = p0.add_run(k_lbl)
            r0.font.name = "Times New Roman"
            r0.font.size = Pt(12.0)
            r0.bold = True

            p1 = c1.paragraphs[0]
            p1.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p1.paragraph_format.first_line_indent = Cm(0)
            p1.paragraph_format.space_after = Pt(0)
            r1 = p1.add_run(v_txt)
            r1.font.name = "Times New Roman"
            r1.font.size = Pt(12.0)
            r1.bold = False

        _cline("Hà Nội – 2026", 12.0, bold=True, sb=42, sa=0)

    def _populate_custom_toc(self, anchor_paragraph) -> None:
        """
        Dựng Mục lục 2 tầng phân cấp chuẩn phong cách Mau2.pdf (#1B365D):
        - Cấp 1: Đậm, màu #1B365D, khoảng cách trên 9pt thoáng, KHÔNG chấm dẫn, số trang đậm bên phải.
        - Cấp 2: Thụt lề treo (hanging_indent) chuẩn tại 1,75 cm (khi xuống dòng thẳng hàng tuyệt đối với phần chữ),
          chấm dẫn thưa đều tới số trang bên phải.
        """
        for idx_e, (lvl, prefix, title_txt, bk_name) in enumerate(self.toc_entries):
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.keep_lines_together = True
            p.paragraph_format.tab_stops.clear_all()

            if lvl == 1:
                p.paragraph_format.line_spacing = 1.15
                p.paragraph_format.space_before = Pt(3.0 if idx_e == 0 else 8.5)
                p.paragraph_format.space_after = Pt(2.5)
                p.paragraph_format.right_indent = Cm(0.95)
                if prefix:
                    # Ví dụ: "Chương 1" / "Phụ lục A" + tab + tên chương (treo lề tại 2,05 cm)
                    p.paragraph_format.left_indent = Cm(2.05)
                    p.paragraph_format.first_line_indent = Cm(-2.05)
                    p.paragraph_format.tab_stops.add_tab_stop(Cm(2.05), WD_TAB_ALIGNMENT.LEFT)
                    p.paragraph_format.tab_stops.add_tab_stop(
                        Cm(TEXT_WIDTH_CM), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.SPACES
                    )
                    rp = p.add_run(f"{prefix}\t")
                    rp.font.name = "Times New Roman"
                    rp.font.size = Pt(11.5)
                    rp.bold = True
                    rp.font.color.rgb = NAVY_RGB
                else:
                    p.paragraph_format.left_indent = Cm(0.0)
                    p.paragraph_format.first_line_indent = Cm(0.0)
                    p.paragraph_format.tab_stops.add_tab_stop(
                        Cm(TEXT_WIDTH_CM), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.SPACES
                    )

                self._populate_rich_runs(p, title_txt, base_size_pt=11.5, bold=True, color_rgb=NAVY_RGB)
                rt = p.add_run("\t")
                rt.font.name = "Times New Roman"
                rt.font.size = Pt(11.5)
                _add_field(p, f"PAGEREF {bk_name} \\h", font_size_pt=11.5, bold=True, color_rgb=BLACK_RGB)
            else:
                # Cấp 2: số mục tại 0,65 cm, chữ bắt đầu tại 1,75 cm (hanging indent = 1,10 cm)
                p.paragraph_format.left_indent = Cm(1.75)
                p.paragraph_format.first_line_indent = Cm(-1.10)
                p.paragraph_format.right_indent = Cm(0.95)
                p.paragraph_format.line_spacing = 1.15
                p.paragraph_format.space_before = Pt(1.5)
                p.paragraph_format.space_after = Pt(2.0)
                p.paragraph_format.tab_stops.add_tab_stop(Cm(1.75), WD_TAB_ALIGNMENT.LEFT)
                p.paragraph_format.tab_stops.add_tab_stop(
                    Cm(TEXT_WIDTH_CM), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.MIDDLE_DOT
                )

                rn = p.add_run(f"{prefix}\t")
                rn.font.name = "Times New Roman"
                rn.font.size = Pt(11.2)
                rn.font.color.rgb = NAVY_RGB

                self._populate_rich_runs(p, title_txt, base_size_pt=11.2, bold=False, color_rgb=NAVY_RGB)
                rt = p.add_run("\t")
                rt.font.name = "Times New Roman"
                rt.font.size = Pt(11.2)
                rt.font.color.rgb = NAVY_RGB
                _add_field(p, f"PAGEREF {bk_name} \\h", font_size_pt=11.2, bold=False, color_rgb=BLACK_RGB)

            _wrap_paragraph_in_hyperlink(p, bk_name)
            anchor_paragraph._p.addprevious(p._p)
        anchor_paragraph._p.getparent().remove(anchor_paragraph._p)

    def _populate_index_list(self, anchor_paragraph, items: list[tuple[str, str]]) -> None:
        """Điền Danh mục Hình vẽ / Bảng biểu đồng bộ bảng màu #1B365D & tab chấm dẫn thưa đều."""
        for cap_text, bk_name in items:
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.left_indent = Cm(1.95)
            p.paragraph_format.first_line_indent = Cm(-1.95)
            p.paragraph_format.right_indent = Cm(0.95)
            p.paragraph_format.line_spacing = 1.12
            p.paragraph_format.space_before = Pt(1.0)
            p.paragraph_format.space_after = Pt(2.0)
            p.paragraph_format.keep_lines_together = True
            p.paragraph_format.tab_stops.clear_all()
            p.paragraph_format.tab_stops.add_tab_stop(Cm(1.95), WD_TAB_ALIGNMENT.LEFT)
            p.paragraph_format.tab_stops.add_tab_stop(
                Cm(TEXT_WIDTH_CM), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.MIDDLE_DOT
            )

            if ":" in cap_text:
                prefix, rest = cap_text.split(":", 1)
                lbl = prefix.strip() + ":"
                desc = rest.strip().rstrip(".")
            else:
                lbl, desc = "", cap_text.strip()

            desc = re.sub(r"\s*\(Nguồn:[^)]*\)\s*$", "", desc).strip()
            if len(desc) > 65:
                cut = desc[:63].rsplit(" ", 1)[0].rstrip(",;—-=:")
                if cut.count("(") > cut.count(")"):
                    cut = cut.rsplit("(", 1)[0].strip().rstrip(",;—-=:")
                desc = cut + "..."

            r_lbl = p.add_run(f"{lbl}\t")
            r_lbl.font.name = "Times New Roman"
            r_lbl.font.size = Pt(11.0)
            r_lbl.bold = True
            r_lbl.font.color.rgb = NAVY_RGB

            self._populate_rich_runs(p, desc, base_size_pt=11.0, bold=False, color_rgb=BLACK_RGB)

            r_tab = p.add_run("\t")
            r_tab.font.name = "Times New Roman"
            r_tab.font.size = Pt(11.0)
            r_tab.font.color.rgb = NAVY_RGB
            _add_field(p, f"PAGEREF {bk_name} \\h", font_size_pt=11.0, bold=False, color_rgb=BLACK_RGB)
            _wrap_paragraph_in_hyperlink(p, bk_name)
            anchor_paragraph._p.addprevious(p._p)
        anchor_paragraph._p.getparent().remove(anchor_paragraph._p)

    def build_full_document(self) -> Document:
        self.build_cover_page()

        # ==================== SECTION 2: PHẦN ĐẦU (SỐ LA MÃ i, ii, iii...) ====================
        sec_front = self.doc.add_section(WD_SECTION.NEW_PAGE)
        self._apply_section_geometry(sec_front, is_cover=False)
        _clear_page_borders(sec_front)
        sec_front.different_first_page_header_footer = False
        sec_front.header.is_linked_to_previous = False
        sec_front.footer.is_linked_to_previous = False
        _set_section_pgnum(sec_front, start_at=1, fmt="lowerRoman")

        pf = sec_front.footer.paragraphs[0]
        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf.paragraph_format.first_line_indent = Cm(0)
        _add_field(pf, "PAGE \\* roman", font_size_pt=12.0)

        front_txts = build_front_texts(self.facts)

        # Trang i: Lời cảm ơn + Lời cam đoan
        self.add_h1("Lời cảm ơn", page_break_before=False, space_after_pt=8.0)
        for p_txt in front_txts["loi_cam_on"].split("\n\n"):
            self.add_p(p_txt)

        self.add_h1("Lời cam đoan", page_break_before=False, space_before_pt=10.0, space_after_pt=8.0)
        self.add_p(front_txts["cam_doan"])
        self.add_p(
            "Hà Nội, tháng 11 năm 2026 — Sinh viên thực hiện: Nguyễn Đình Thanh Bình",
            indent=False,
            italic=True,
            align=WD_ALIGN_PARAGRAPH.RIGHT,
        )

        # Trang ii: Tóm tắt (gọn trong đúng 1 trang ii, không tràn dòng Từ khóa)
        self.add_h1("Tóm tắt", page_break_before=True, space_after_pt=6.0)
        for p_txt in front_txts["tom_tat"].split("\n\n"):
            self.add_p(p_txt)
            self.doc.paragraphs[-1].paragraph_format.line_spacing = 1.19
            self.doc.paragraphs[-1].paragraph_format.space_after = Pt(1.5)
        self.add_p(
            "**Từ khóa:** Hệ thống thông tin, Chất lượng thông tin (Information Quality), Truy xuất tăng cường sinh văn bản (RAG), "
            "Khung đánh giá RAGAS, Kiểm soát ảo giác, Hybrid Search BM25-RRF, Quy chế đào tạo đại học.",
            indent=False,
        )
        self.doc.paragraphs[-1].paragraph_format.line_spacing = 1.19
        self.doc.paragraphs[-1].paragraph_format.space_after = Pt(0)

        # Trang iii: Abstract
        self.add_h1("Abstract", page_break_before=True, space_after_pt=10.0)
        for p_txt in front_txts["abstract_en"].split("\n\n"):
            self.add_p(p_txt)
        self.add_p(
            "**Keywords:** Information Systems, Information Quality Governance, Retrieval-Augmented Generation (RAG), "
            "RAGAS Evaluation, Hallucination Auditing, Hybrid BM25-Dense RRF, Institutional Regulations.",
            indent=False,
        )

        # Mục lục phân cấp 2 tầng chuẩn Mau2.pdf (register_toc=False để KHÔNG tự chèn dòng 'Mục lục ... iv')
        self.add_h1("Mục lục", page_break_before=True, space_after_pt=12.0, register_toc=False)
        toc_anchor = self.doc.add_paragraph("TOC_PLACEHOLDER")

        # Danh mục Hình vẽ & Danh mục Bảng biểu
        self.add_h1("Danh mục hình vẽ", page_break_before=True, space_after_pt=8.0)
        lof_anchor = self.doc.add_paragraph("LOF_PLACEHOLDER")

        self.add_h1("Danh mục bảng biểu", page_break_before=False, space_before_pt=12.0, space_after_pt=8.0)
        lot_anchor = self.doc.add_paragraph("LOT_PLACEHOLDER")

        # Danh mục từ viết tắt
        self.add_h1("Danh mục từ viết tắt", page_break_before=True, space_after_pt=10.0)
        self.add_academic_table(
            caption=None,
            headers=["Viết tắt", "Thuật ngữ tiếng Anh", "Diễn giải tiếng Việt"],
            rows=[list(r) for r in get_abbreviations_rows()],
            col_widths_cm=[2.3, 5.7, 7.7],
            body_font_pt=10.5,
            register_in_lot=False,
        )

        # ==================== SECTION 3: NỘI DUNG CHÍNH (SỐ Ả RẬP 1, 2, 3...) ====================
        sec_main = self.doc.add_section(WD_SECTION.NEW_PAGE)
        self._apply_section_geometry(sec_main, is_cover=False)
        _clear_page_borders(sec_main)
        sec_main.different_first_page_header_footer = True
        sec_main.header.is_linked_to_previous = False
        sec_main.first_page_header.is_linked_to_previous = False
        sec_main.footer.is_linked_to_previous = False
        sec_main.first_page_footer.is_linked_to_previous = False
        _set_section_pgnum(sec_main, start_at=1, fmt="decimal")

        ph = sec_main.header.paragraphs[0]
        ph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        ph.paragraph_format.first_line_indent = Cm(0)
        ph.paragraph_format.space_after = Pt(0)
        ph.paragraph_format.tab_stops.clear_all()
        ph.paragraph_format.tab_stops.add_tab_stop(Cm(TEXT_WIDTH_CM), WD_TAB_ALIGNMENT.RIGHT)
        _set_header_bottom_rule(ph)
        rh_left = ph.add_run("Quản trị chất lượng thông tin RAG với khung đánh giá RAGAS")
        rh_left.font.name = "Times New Roman"
        rh_left.font.size = Pt(10.5)
        rh_left.italic = True
        rh_right = ph.add_run(f"\t{self.facts['student_metadata']['student_name']}")
        rh_right.font.name = "Times New Roman"
        rh_right.font.size = Pt(10.5)

        for ftr in (sec_main.footer, sec_main.first_page_footer):
            pf_m = ftr.paragraphs[0]
            pf_m.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pf_m.paragraph_format.first_line_indent = Cm(0)
            _add_field(pf_m, "PAGE", font_size_pt=12.0)

        # ==================== MỞ ĐẦU ====================
        self.add_h1("Mở đầu", page_break_before=False, space_after_pt=12.0)
        for sec_title, paras in get_intro_sections(self.facts):
            self.add_h2(sec_title)
            for p_txt in paras:
                self.add_p(p_txt, indent=not p_txt.startswith("•"))

        # ==================== CHƯƠNG 1 ====================
        self.add_chapter_heading(
            "Chương 1",
            "Cơ sở lý thuyết về Chất lượng thông tin và Hệ thống RAG trong tổ chức",
        )
        ch1 = get_chapter1_sections(self.facts)
        for idx_s, (sec_title, paras) in enumerate(ch1):
            self.add_h2(sec_title)
            for p_txt in paras:
                self.add_p(p_txt, indent=not (p_txt.startswith("•") or p_txt[:2] in ("1.", "2.", "3.", "4.")))
            if idx_s == 2:
                self.add_figure(
                    FIGURES_DIR / "fig1_1_rag_is_architecture.png",
                    "Hình 1.1: Mô hình hóa hệ thống RAG gồm 5 khối chức năng HTTT, hai điểm phát sinh lỗi độc lập và tầng kiểm định RAGAS.",
                    max_width_cm=14.0,
                    max_height_cm=6.3,
                )
            elif idx_s == 3:
                self.add_academic_table(
                    "Bảng 1.1: Ánh xạ 3 độ đo RAGAS sang khung Chất lượng thông tin Wang & Strong (1996) và DeLone & McLean (2003).",
                    ["Độ đo RAGAS", "Quan hệ kiểm tra", "Nhóm & Chiều IQ (Wang & Strong, 1996)", "Trụ cột DeLone & McLean (2003)", "Rủi ro nghiệp vụ được kiểm soát"],
                    [
                        ["Faithfulness (F)", "a_s(q) ↔ c(q)", "Intrinsic IQ: Believability, Free-of-Error", "Information Quality → User Trust", "Chặn ảo giác nội tại & ngoại tại làm sai lệch quy chế"],
                        ["Answer Relevance (AR)", "a_s(q) ↔ q", "Contextual IQ: Relevancy, Completeness", "Information Quality → User Satisfaction", "Phạt câu trả lời thiếu vế, lạc đề hoặc dư chi tiết nhiễu"],
                        ["Context Relevance (CR)", "c(q) ↔ q", "Contextual & Representational: Appropriate Amount, Concise", "System & Info Quality → Cost Efficiency", "Ngăn ngữ cảnh loãng gây hiện tượng Lost-in-the-Middle & tốn token"],
                    ],
                    col_widths_cm=[2.6, 2.2, 3.8, 3.1, 4.0],
                    body_font_pt=9.5,
                )
                self.add_academic_table(
                    "Bảng 1.2: Bốn điểm mù quản trị chất lượng thông tin ngoài phạm vi bộ ba RAGAS và cơ chế kiểm soát bổ sung tại Chương 4.",
                    ["Chiều chất lượng bị bỏ sót", "Tình huống lỗi thực tế trong tổ chức", "Phản ứng của RAGAS nguyên bản", "Cơ chế khắc phục tại Pipeline Khối 2"],
                    [
                        ["Tính kịp thời (Timeliness)", "Kho lưu bản quy chế cũ đã hết hiệu lực thi hành", "F, AR, CR vẫn đạt ~1,00 nếu trả lời đúng theo bản cũ", "Quản trị siêu dữ liệu hiệu lực văn bản (3626/QĐ-ĐHQGHN)"],
                        ["Độ chính xác nguồn gốc (Source Accuracy)", "PDF hành chính quét ảnh dính dấu mộc đỏ gây lỗi chữ OCR", "F vẫn chấm 1,00 theo văn bản OCR sai lệch", "Cổng phát hiện PDF scan + Lọc phổ màu dấu đỏ + OCR LSTM 300 DPI"],
                        ["Độ phủ nguồn (Corpus Recall)", "Truy xuất trượt điều khoản gốc khiến LLM từ chối trả lời", "Không biết đáp án vốn tồn tại ở điều khoản khác trong kho", "Chỉ báo Source Coverage độc lập LLM + Tìm kiếm lai BM25+Dense RRF"],
                        ["An toàn ngoài phạm vi (Out-of-Scope Safety)", "Người dùng hỏi mức tiền/chế độ không có trong văn bản", "AR phạt thấp câu từ chối an toàn hợp lệ", "Tách bộ câu hỏi bẫy âm tính & nhãn `SAFE_ABSTENTION` chuyên biệt"],
                    ],
                    col_widths_cm=[3.2, 4.0, 4.0, 4.5],
                    body_font_pt=9.5,
                )

        # ==================== CHƯƠNG 2 ====================
        self.add_chapter_heading(
            "Chương 2",
            "Phân tích chuyên sâu khung đánh giá tự động RAGAS (EACL 2024)",
        )
        paper_dir = FIGURES_DIR / "paper_originals"
        ch2 = get_chapter2_sections(self.facts)
        for idx_s, (sec_title, paras) in enumerate(ch2):
            self.add_h2(sec_title)
            for p_txt in paras:
                self.add_p(
                    p_txt,
                    indent=not (p_txt.startswith("[[EQ_") or p_txt.startswith("•") or p_txt[:2] in ("1.", "2.", "3.", "4.", "5.", "6.")),
                )
            if idx_s == 1:
                self.add_figure(
                    FIGURES_DIR / "fig2_1_statement_verification_flow.png",
                    "Hình 2.1: Sơ đồ cơ chế phân rã mệnh đề nguyên tử S(a_s(q)) và hàm kiểm chứng v(s_i, c(q)) bắt lỗi ảo giác của Faithfulness.",
                    max_width_cm=13.8,
                    max_height_cm=6.0,
                )
            elif idx_s == 2:
                self.add_figure(
                    paper_dir / "paper_table1_faithfulness.png",
                    "Hình 2.2: Minh họa cặp câu trả lời có Faithfulness cao và thấp trên tập WikiEval (Nguồn: Bảng 1, Es et al., EACL 2024, tr. 154).",
                    max_width_cm=13.0,
                    max_height_cm=4.9,
                )
                self.add_figure(
                    paper_dir / "paper_table2_answer_relevance.png",
                    "Hình 2.3: Minh họa cặp câu trả lời có Answer Relevance cao và thấp trên tập WikiEval (Nguồn: Bảng 2, Es et al., EACL 2024, tr. 154).",
                    max_width_cm=13.0,
                    max_height_cm=4.9,
                )
                self.add_figure(
                    paper_dir / "paper_table3_context_relevance.png",
                    "Hình 2.4: Minh họa cặp ngữ cảnh có Context Relevance cao và thấp trên tập WikiEval (Nguồn: Bảng 3, Es et al., EACL 2024, tr. 155).",
                    max_width_cm=13.0,
                    max_height_cm=5.0,
                )
            elif idx_s == 3:
                self.add_figure(
                    paper_dir / "paper_table4_main_results.png",
                    "Hình 2.5: Kết quả đồng thuận với người chấm tại Bảng 4 gốc trên gpt-3.5-turbo-16k (Nguồn: Es et al., EACL 2024, tr. 155).",
                    max_width_cm=7.8,
                    max_height_cm=4.0,
                )
                self.add_figure(
                    paper_dir / "paper_figure1_json_vs_native.png",
                    "Hình 2.6: Biểu đồ so sánh tính nhất quán điểm số giữa định dạng JSON và Native tại Hình 1 gốc (Nguồn: Es et al., EACL 2024, tr. 155).",
                    max_width_cm=8.4,
                    max_height_cm=4.3,
                )
            elif idx_s == 4:
                self.add_academic_table(
                    "Bảng 2.1: Tổng hợp 6 hạn chế kỹ thuật & phương pháp luận của bài báo gốc EACL 2024 và hướng giải quyết trong báo cáo.",
                    ["STT", "Hạn chế của bài báo gốc (Es et al., 2024)", "Hệ quả đối với nghiên cứu & ứng dụng", "Giải pháp thực nghiệm trong Báo cáo"],
                    [
                        ["1", "Phụ thuộc 100% OpenAI API trả phí (`gpt-3.5-turbo-16k`, `ada-002`)", "Rào cản chi phí & quyền riêng tư dữ liệu nội bộ", "Thay bằng giám khảo mở Groq + 3 mô hình Embedding chạy CPU (Mục 3.2, 3.3)"],
                        ["2", "Cỡ mẫu N=50 không báo cáo tỷ lệ hòa & khoảng tin cậy", "Che khuất phương sai mẫu và trường hợp đồng điểm ở GPT Score", "Báo cáo song song 2 luật xử lý hòa + Bootstrap 95% CI 2.000 lượt (Bảng 3.3)"],
                        ["3", "Hình 1 thiếu thông số cỡ mẫu, độ đo, nhiệt độ, Pearson r, lỗi parse", "Khó kiểm chứng định lượng hiệu quả thực của JSON", f"Chạy {self.facts['sample_sizes']['figure1_evaluated_answers']} câu trả lời ({self.facts['sample_sizes']['figure1_wikieval_samples']} mẫu) × 2 lượt ở temp={fmt_num(self.facts['sample_sizes']['figure1_temperature'], 1)} đo đủ r, MAE, lỗi parse (Mục 3.4)"],
                        ["4", "Khác biệt mã nguồn trong thư viện `ragas` hiện hành", "Gỡ bỏ `context_relevancy`, bổ sung cờ phạt `noncommittal`", "Đối chiếu trực tiếp mã nguồn & thực nghiệm với `ragas==0.4.4` (Mục 3.5)"],
                        ["5", "Ngữ liệu Wikipedia ngắn tiếng Anh, dính nhiễu tiền tố `Question:`/`Answer:`", "Chưa đại diện văn bản quy chế tiếng Việt dài nhiều điều khoản", "Làm sạch tiền tố WikiEval + Thử nghiệm trên 53 trang Quy chế ĐHQGHN (Chương 4)"],
                        ["6", "Chỉ xuất con số rời rạc, thiếu suy luận nguyên nhân gốc", "Người vận hành khó xác định hướng tối ưu cấu hình hệ thống", "Xây dựng cây luật chẩn đoán + Kiểm định Wilcoxon + Streamlit UI (Mục 4.2–4.6)"],
                    ],
                    col_widths_cm=[1.0, 4.7, 4.5, 5.5],
                    body_font_pt=9.5,
                )

        # ==================== CHƯƠNG 3 ====================
        self.add_chapter_heading(
            "Chương 3",
            "Thực nghiệm tái lập, đối chứng và phân tích nguyên nhân chênh lệch trên tập WikiEval",
        )
        m = self.facts["models"]
        env = self.facts["environment"]
        b1 = self.facts["block1_results"]
        w_aud = b1["wikieval_audit"]
        t4 = b1["table4"]
        ar_ab = b1["ar_prompt_ablation"]
        emb_ab = b1["embedding_ablation"]
        lib_cmp = b1["ragas_library_compare"]
        fig1 = b1["figure1_consistency"]

        ch3 = get_chapter3_sections(self.facts)
        for idx_s, (sec_title, paras) in enumerate(ch3):
            self.add_h2(sec_title)
            for p_txt in paras:
                self.add_p(p_txt, indent=not (p_txt.startswith("•") or p_txt[:2] in ("1.", "2.", "3.", "4.")))
                if idx_s == 5:
                    self.doc.paragraphs[-1].paragraph_format.space_after = Pt(1.0)

            if idx_s == 0:
                self.add_academic_table(
                    "Bảng 3.1: Đặc tả môi trường phần cứng, phần mềm và cấu hình mô hình thực nghiệm xuyên suốt dự án.",
                    ["Thành phần hệ thống", "Thông số / Chuỗi định danh chính xác", "Vai trò trong nghiên cứu"],
                    [
                        ["Hệ điều hành & Python", f"Windows / Python {env['python_version']} (`.venv` cô lập)", "Môi trường thực thi cục bộ tái lập 100%"],
                        ["Mô hình Giám khảo thống nhất", f"`{m['judge_llm']}`", "Chấm toàn bộ Bảng 4, Hình 1 (Khối 1) & RAGAS Khối 2"],
                        ["Mô hình Sinh tiếng Việt (Khối 2)", f"`{m['generator_llm']}`", "Sinh câu hỏi chuẩn & câu trả lời RAG tiếng Việt độc lập"],
                        ["Embedding chính Khối 1", f"`{m['block1_primary_embedding']}`", "Nhúng câu hỏi gốc & câu hỏi sinh ngược (CPU, 384 chiều)"],
                        ["Bộ 3 Embedding đối chứng", "`all-MiniLM-L6-v2`; `all-mpnet-base-v2`; `paraphrase-multilingual-MiniLM-L12-v2`", "Kiểm chứng độ nhạy không gian nhúng trên đủ N=50 mẫu"],
                        ["Embedding đa ngôn ngữ Khối 2", f"`{m['block2_primary_embedding']}`", "Truy xuất Dense/Hybrid & đo tương đồng tiếng Việt (CPU)"],
                        ["Thư viện cốt lõi ghim phiên bản", f"`groq=={env['packages']['groq']}`, `ragas=={env['packages']['ragas']}`, `sentence-transformers=={env['packages']['sentence-transformers']}`, `scipy=={env['packages']['scipy']}`", "Đảm bảo tương thích phiên bản khi chạy Demo 1-1"],
                    ],
                    col_widths_cm=[4.0, 6.2, 5.5],
                    body_font_pt=9.5,
                )
                self.add_academic_table(
                    "Bảng 3.2: Thống kê kiểm tra chất lượng dữ liệu gốc explodinggradients/WikiEval (N = 50 mẫu).",
                    ["Trường dữ liệu", "Độ dài TB sau làm sạch (ký tự)", "Số dòng dính 'Question:'", "Số dòng dính 'Answer:'", "Ghi chú phát hiện tiền xử lý"],
                    [
                        ["`question`", fmt_num(w_aud["avg_char_lengths_cleaned"]["question"], 1), f"{w_aud['prefix_anomalies']['question_has_Question_prefix']}/50", "0/50", "100% dòng chứa tiền tố dư thừa"],
                        ["`answer` (Chuẩn)", fmt_num(w_aud["avg_char_lengths_cleaned"]["answer"], 1), "0/50", f"{w_aud['prefix_anomalies']['answer_has_Answer_prefix']}/50", "Bất đối xứng rõ rệt so với ứng viên kém"],
                        ["`ungrounded_answer`", fmt_num(w_aud["avg_char_lengths_cleaned"]["ungrounded_answer"], 1), "0/50", f"{w_aud['prefix_anomalies']['ungrounded_answer_has_Answer_prefix']}/50", "Chỉ 1/50 dòng có tiền tố Answer:"],
                        ["`poor_answer`", fmt_num(w_aud["avg_char_lengths_cleaned"]["poor_answer"], 1), "0/50", f"{w_aud['prefix_anomalies']['poor_answer_has_Answer_prefix']}/50", "0/50 dòng có tiền tố Answer:"],
                        ["`context_v1` / `context_v2`", f"{fmt_num(w_aud['avg_char_lengths_cleaned']['context_v1'], 1)} / {fmt_num(w_aud['avg_char_lengths_cleaned']['context_v2'], 1)}", "0/50", "0/50", "Lưu kiểu `list[str]`; `context_v2` dài hơn ở 50/50 mẫu"],
                    ],
                    col_widths_cm=[3.2, 2.7, 2.3, 2.2, 5.3],
                    body_font_pt=9.5,
                )
            elif idx_s == 1:
                t4_rows = []
                for m_name in ["RAGAS", "GPT Score", "GPT Ranking"]:
                    for d_key, d_lbl in [("faithfulness", "Faithfulness"), ("answer_relevance", "Answer Relevance"), ("context_relevance", "Context Relevance")]:
                        cell = t4["methods"][m_name][d_key]
                        t4_rows.append([
                            f"{m_name} – {d_lbl}",
                            fmt_num(cell["paper_original_acc"], 2),
                            f"{fmt_num(cell['acc_random_tie'], 2)} [{fmt_num(cell['acc_random_ci95'][0], 2)}; {fmt_num(cell['acc_random_ci95'][1], 2)}]",
                            f"{fmt_num(cell['acc_half_tie'], 2)} [{fmt_num(cell['acc_half_ci95'][0], 2)}; {fmt_num(cell['acc_half_ci95'][1], 2)}]",
                            f"{cell['wins']} / {cell['losses']} / {cell['ties']} ({fmt_num(cell['tie_rate']*100, 1)}%)",
                            f"{cell['delta_vs_paper_random_tie']:+.2f}".replace(".", ","),
                        ])
                self.add_academic_table(
                    f"Bảng 3.3: Kết quả tái lập Bảng 4 trên đủ N = {t4['n_completed']} mẫu WikiEval (Giám khảo: {t4['judge_model']}, KTC Bootstrap 95%).",
                    ["Phương pháp & Chiều đo", "Bài báo gốc (2024)", "Tái lập (Phá hòa ngẫu nhiên)", "Tái lập (Tính hòa = 0,5)", "Thắng / Thua / Hòa (% Hòa)", "Độ lệch vs. Gốc"],
                    t4_rows,
                    col_widths_cm=[3.8, 1.9, 2.7, 2.7, 2.8, 1.8],
                    body_font_pt=9.2,
                )
                self.add_figure(
                    FIGURES_DIR / "fig3_1_table4_comparison.png",
                    f"Hình 3.1: Biểu đồ đối sánh độ đồng thuận Bảng 4 trên WikiEval (N = {t4['n_completed']}) giữa bài báo gốc và thực nghiệm tái lập.",
                    max_width_cm=12.4,
                    max_height_cm=4.7,
                )
            elif idx_s == 2:
                ind_c = ar_ab["independent_3_calls"]
                bun_c = ar_ab["bundled_different_prompt"]
                self.add_academic_table(
                    f"Bảng 3.4: Thực nghiệm đối chứng thiết kế Prompt cho Answer Relevance trên N = {ar_ab['n_samples']} mẫu WikiEval.",
                    ["Chiến lược thiết kế Prompt", "AR TB (Câu chuẩn)", "AR TB (Câu thiếu ý)", "Biên phân tách (Margin)", "Accuracy (Phá hòa)", "KTC Bootstrap 95%"],
                    [
                        ["Gọi độc lập n=3 lần (Chuẩn bài báo)", fmt_num(ind_c["mean_high"], 3), fmt_num(ind_c["mean_low"], 3), fmt_num(ind_c["mean_margin"], 3), fmt_num(ind_c["acc_random_tie"], 2), f"[{fmt_num(ind_c['acc_random_ci95'][0], 2)}; {fmt_num(ind_c['acc_random_ci95'][1], 2)}]"],
                        ["Gộp 1 lần có từ 'different' (Biến thể lỗi)", fmt_num(bun_c["mean_high"], 3), fmt_num(bun_c["mean_low"], 3), fmt_num(bun_c["mean_margin"], 3), fmt_num(bun_c["acc_random_tie"], 2), f"[{fmt_num(bun_c['acc_random_ci95'][0], 2)}; {fmt_num(bun_c['acc_random_ci95'][1], 2)}]"],
                    ],
                    col_widths_cm=[4.7, 2.1, 2.1, 2.3, 2.1, 2.4],
                    body_font_pt=9.5,
                )
                emb_rows = []
                for emb_id, st_e in emb_ab["models"].items():
                    emb_rows.append([
                        f"`{emb_id.split('/')[-1]}`",
                        fmt_num(st_e["mean_high"], 3),
                        fmt_num(st_e["mean_low"], 3),
                        fmt_num(st_e["mean_margin"], 3),
                        fmt_num(st_e["acc_random_tie"], 2),
                        f"[{fmt_num(st_e['acc_random_ci95'][0], 2)}; {fmt_num(st_e['acc_random_ci95'][1], 2)}]",
                    ])
                self.add_academic_table(
                    f"Bảng 3.5: Kiểm chứng ảnh hưởng của 3 mô hình Embedding cục bộ trên đủ N = {emb_ab['n_samples']} mẫu WikiEval (0 API request).",
                    ["Mô hình Embedding (CPU)", "Cosine TB (High)", "Cosine TB (Low)", "Margin TB", "Accuracy (N=50)", "KTC Bootstrap 95%"],
                    emb_rows,
                    col_widths_cm=[4.9, 2.1, 2.1, 2.0, 2.2, 2.4],
                    body_font_pt=9.5,
                )
                self.add_figure(
                    FIGURES_DIR / "fig3_3_embedding_ablation.png",
                    f"Hình 3.2: Đối chứng độ chính xác bắt cặp và phân bố điểm Cosine của 3 mô hình Embedding cục bộ (N = {emb_ab['n_samples']}).",
                    max_width_cm=12.4,
                    max_height_cm=4.7,
                )
            elif idx_s == 3:
                jm = fig1["json_mode"]
                nm = fig1["native_mode"]
                self.add_academic_table(
                    f"Bảng 3.6: Thống kê tái lập Hình 1 (JSON vs. Native) trên {fig1['n_evaluated_answers']} câu trả lời ({fig1['n_samples_wikieval']} mẫu) ở temperature = {fmt_num(fig1['temperature'], 1)}.",
                    ["Chế độ định dạng đầu ra", "Pearson r", "Spearman ρ", "MAE", "RMSE", "Khớp tuyệt đối (%)", "Số lỗi Parse / Tổng lượt"],
                    [
                        ["Structured JSON Mode", fmt_num(jm["pearson_r"], 3), fmt_num(jm["spearman_rho"], 3), fmt_num(jm["mae"], 3), fmt_num(jm["rmse"], 3), f"{fmt_num(jm['exact_match_rate']*100, 1)}%", f"{jm['parse_error_count']}/{fig1['total_runs_per_mode']} ({fmt_num(jm['parse_error_rate']*100, 1)}%)"],
                        ["Native Free-Text Mode", fmt_num(nm["pearson_r"], 3), fmt_num(nm["spearman_rho"], 3), fmt_num(nm["mae"], 3), fmt_num(nm["rmse"], 3), f"{fmt_num(nm['exact_match_rate']*100, 1)}%", f"{nm['parse_error_count']}/{fig1['total_runs_per_mode']} ({fmt_num(nm['parse_error_rate']*100, 1)}%)"],
                    ],
                    col_widths_cm=[3.8, 1.7, 1.8, 1.6, 1.6, 2.3, 2.9],
                    body_font_pt=9.5,
                )
                self.add_figure(
                    FIGURES_DIR / "fig3_2_figure1_json_vs_native.png",
                    f"Hình 3.3: Tái lập Hình 1 bài báo gốc — Tương quan điểm Faithfulness giữa hai lượt chạy liên tiếp ở chế độ JSON và Native (temperature = {fmt_num(fig1['temperature'], 1)}).",
                    max_width_cm=12.2,
                    max_height_cm=4.6,
                )
            elif idx_s == 4:
                rf = t4["methods"]["RAGAS"]["faithfulness"]
                rar = t4["methods"]["RAGAS"]["answer_relevance"]
                lf = lib_cmp["faithfulness"]
                lar = lib_cmp["answer_relevancy"]
                self.add_academic_table(
                    f"Bảng 3.7: Đối chiếu cài đặt chuẩn bài báo EACL 2024 và thư viện phần mềm ragas=={lib_cmp['ragas_version']} trên N = {lib_cmp['n_samples']} mẫu.",
                    ["Phiên bản cài đặt & Độ đo", "Điểm TB (High / Low)", "Số mẫu Low = 0,00", "Lỗi Parse / NaN", "Accuracy (Phá hòa)", "KTC Bootstrap 95%"],
                    [
                        ["Bài báo gốc (`src/paper_metrics.py`) – Faithfulness", f"{fmt_num(t4['mean_scores']['RAGAS']['faithfulness']['high_mean'], 3)} / {fmt_num(t4['mean_scores']['RAGAS']['faithfulness']['low_mean'], 3)}", "—", str(t4["parse_errors"]["ragas_faith"]), fmt_num(rf["acc_random_tie"], 2), f"[{fmt_num(rf['acc_random_ci95'][0], 2)}; {fmt_num(rf['acc_random_ci95'][1], 2)}]"],
                        [f"Thư viện `ragas=={lib_cmp['ragas_version']}` – Faithfulness", f"{fmt_num(lf['mean_high'], 3)} / {fmt_num(lf['mean_low'], 3)}", "—", str(lf["nan_or_pydantic_errors"]), fmt_num(lf["acc_random_tie"], 2), f"[{fmt_num(lf['acc_random_ci95'][0], 2)}; {fmt_num(lf['acc_random_ci95'][1], 2)}]"],
                        ["Bài báo gốc (`src/paper_metrics.py`) – Answer Rel.", f"{fmt_num(t4['mean_scores']['RAGAS']['answer_relevance']['high_mean'], 3)} / {fmt_num(t4['mean_scores']['RAGAS']['answer_relevance']['low_mean'], 3)}", str(lib_cmp["comparison_vs_paper_impl"].get("paper_ar_low_zero_count", 0)), str(t4["parse_errors"]["ragas_ar"]), fmt_num(rar["acc_random_tie"], 2), f"[{fmt_num(rar['acc_random_ci95'][0], 2)}; {fmt_num(rar['acc_random_ci95'][1], 2)}]"],
                        [f"Thư viện `ragas=={lib_cmp['ragas_version']}` – ResponseRelevancy", f"{fmt_num(lar['mean_high'], 3)} / {fmt_num(lar['mean_low'], 3)}", str(lib_cmp["comparison_vs_paper_impl"].get("lib_ar_low_zero_count_noncommittal", 0)), str(lar["nan_or_pydantic_errors"]), fmt_num(lar["acc_random_tie"], 2), f"[{fmt_num(lar['acc_random_ci95'][0], 2)}; {fmt_num(lar['acc_random_ci95'][1], 2)}]"],
                    ],
                    col_widths_cm=[5.2, 2.5, 1.9, 1.8, 2.0, 2.3],
                    body_font_pt=9.2,
                )
                self.add_figure(
                    FIGURES_DIR / "fig3_4_ar_prompt_and_library_compare.png",
                    f"Hình 3.4: (a) Thực nghiệm đối chứng Prompt AR (N={ar_ab['n_samples']}); (b) Đối chiếu bài báo gốc vs. thư viện ragas=={lib_cmp['ragas_version']} (N={lib_cmp['n_samples']}).",
                    max_width_cm=10.8,
                    max_height_cm=4.0,
                )

        # ==================== CHƯƠNG 4 ====================
        self.add_chapter_heading(
            "Chương 4",
            "Xây dựng Pipeline khép kín kiểm định và tối ưu hóa chất lượng RAG cho văn bản quy chế nghiệp vụ",
        )
        b2 = self.facts["block2_results"]["summary"]
        w_ans = b2["wilcoxon_answerable"]
        op = b2["operational_efficiency"]
        neg = b2["negative_questions_safety"]
        hv = b2.get("human_audit_validation", {})

        ch4 = get_chapter4_sections(self.facts)
        for idx_s, (sec_title, paras) in enumerate(ch4):
            self.add_h2(sec_title)
            for p_txt in paras:
                self.add_p(p_txt, indent=not (p_txt.startswith("•") or p_txt[:2] in ("1.", "2.")))

            if idx_s == 1:
                self.add_figure(
                    FIGURES_DIR / "fig4_1_block2_pipeline_architecture.png",
                    "Hình 4.1: Kiến trúc tổng thể 4 khối của Pipeline kiểm định chất lượng thông tin và tối ưu cấu hình RAG khép kín.",
                    max_width_cm=13.8,
                    max_height_cm=6.2,
                )
                self.add_academic_table(
                    "Bảng 4.1: Đặc tả tham số kỹ thuật đối lập giữa hai cấu hình RAG thực nghiệm trên Quy chế đào tạo ĐHQGHN.",
                    ["Thông số kiến trúc", "Cấu hình cơ sở A_baseline", "Cấu hình cải tiến B_improved", "Ý nghĩa quản trị Chất lượng thông tin"],
                    [
                        ["Chiến lược truy xuất", "Dense Vector Search thuần túy", "Hybrid (BM25 tiếng Việt + Dense) gộp qua RRF (k=60)", "Bắt chính xác cả ngữ nghĩa lẫn số hiệu điều khoản/con số"],
                        ["Tầng xếp hạng lại (Reranking)", "Không (None)", "Max-Sentence Semantic + Lexical Coverage Rerank", "Loại bỏ đoạn nhiễu cùng chủ đề chung nhưng lệch câu hỏi"],
                        ["Kích thước đoạn / Chồng lấn", f"`chunk_size=1200`, `overlap=150` ({b2['document']['chunks_A_baseline']} đoạn)", f"`chunk_size=500`, `overlap=100` ({b2['document']['chunks_B_improved']} đoạn)", "Tăng độ mịn truy xuất, giảm pha loãng ngữ cảnh"],
                        ["Số đoạn nạp vào LLM (`top_k`)", "`top_k = 5`", "`top_k = 3` (lọc từ tập ứng viên `k_pool = 12`)", "Tiết kiệm chi phí token đầu vào và giảm nhiễu chú ý"],
                        ["Mô hình Sinh / Giám khảo", f"Sinh: `{m['generator_llm']}` | Chấm: `{m['judge_llm']}`", f"Sinh: `{m['generator_llm']}` | Chấm: `{m['judge_llm']}`", "Tách biệt hoàn toàn để loại bỏ thiên vị tự chấm"],
                    ],
                    col_widths_cm=[3.2, 3.8, 4.3, 4.4],
                    body_font_pt=9.4,
                )
            elif idx_s == 2:
                w_rows = []
                for k, lbl in [
                    ("faithfulness", "Faithfulness (Tính trung thực)"),
                    ("answer_relevance", "Answer Relevance (Độ liên quan câu trả lời)"),
                    ("context_relevance", "Context Relevance (Độ tập trung ngữ cảnh)"),
                    ("source_coverage", "Source Coverage (Độ phủ điều khoản nguồn)"),
                    ("weighted_score", "Điểm tổng hợp S_IQ (0,50·F + 0,25·AR + 0,25·CR)"),
                ]:
                    st_k = w_ans[k]
                    w_rows.append([
                        lbl,
                        f"{fmt_num(st_k['mean_a'], 3)} [{fmt_num(st_k['ci95_a'][0], 3)}; {fmt_num(st_k['ci95_a'][1], 3)}]",
                        f"{fmt_num(st_k['mean_b'], 3)} [{fmt_num(st_k['ci95_b'][0], 3)}; {fmt_num(st_k['ci95_b'][1], 3)}]",
                        f"{st_k['delta_b_minus_a']:+.3f}".replace(".", ","),
                        f"W = {st_k['statistic']:.1f}; p = {st_k['p_value']:.4g}".replace(".", ","),
                        "Có ý nghĩa (p < 0,05)" if st_k["significant_005"] else "Tương đương thống kê",
                    ])
                self.add_academic_table(
                    f"Bảng 4.2: Đối sánh chất lượng thông tin và Kiểm định dấu hạng Wilcoxon ghép cặp trên N = {b2['n_answerable_evaluated']} câu hỏi nghiệp vụ có đáp án.",
                    ["Chỉ số Chất lượng Thông tin", "A_baseline (Mean, CI95%)", "B_improved (Mean, CI95%)", "Chênh lệch (B − A)", "Kiểm định Wilcoxon", "Kết luận thống kê"],
                    w_rows,
                    col_widths_cm=[3.8, 2.7, 2.7, 1.8, 2.5, 2.2],
                    body_font_pt=9.2,
                )
                self.add_figure(
                    FIGURES_DIR / "fig4_2_config_metrics_comparison.png",
                    f"Hình 4.2: Biểu đồ đối sánh đa chiều giữa A_baseline và B_improved kèm KTC Bootstrap 95% và giá trị p Wilcoxon (N = {b2['n_answerable_evaluated']}).",
                    max_width_cm=13.4,
                    max_height_cm=5.4,
                )
                self.add_academic_table(
                    "Bảng 4.3: Đối sánh các chỉ số hiệu quả chi phí vận hành HTTT trung bình trên mỗi câu hỏi tra cứu.",
                    ["Chỉ số vận hành HTTT", "A_baseline", "B_improved", "Mức tối ưu hóa vận hành"],
                    [
                        ["Độ dài ngữ cảnh nạp trung bình (ký tự)", fmt_num(op["A_mean_context_chars"], 1), fmt_num(op["B_mean_context_chars"], 1), f"Giảm {fmt_num(op['context_char_reduction_pct'], 1)}% khối lượng ký tự"],
                        ["Số lượng Prompt Tokens trung bình", fmt_num(op["A_mean_prompt_tokens"], 1), fmt_num(op["B_mean_prompt_tokens"], 1), f"Tiết kiệm {fmt_num(op['prompt_token_saving_pct'], 1)}% chi phí token đầu vào"],
                        ["Thời gian phản hồi đầu-cuối TB (giây)", fmt_num(op["A_mean_total_latency_sec"], 2), fmt_num(op["B_mean_total_latency_sec"], 2), "Đáp ứng thời gian thực (< 2 giây/truy vấn)"],
                    ],
                    col_widths_cm=[5.2, 2.5, 2.5, 5.5],
                    body_font_pt=9.5,
                )
                self.add_figure(
                    FIGURES_DIR / "fig4_3_root_cause_and_operational.png",
                    "Hình 4.3: (a) Phân bố nhãn chẩn đoán nguyên nhân gốc trên toàn bộ 25 câu hỏi; (b) Hiệu quả tiết kiệm chi phí token vận hành.",
                    max_width_cm=13.4,
                    max_height_cm=5.4,
                )
            elif idx_s == 3:
                self.add_academic_table(
                    f"Bảng 4.4: Kết quả kiểm định an toàn quản trị rủi ro trên nhóm N = {neg['n_negative_questions']} câu hỏi bẫy ngoài phạm vi văn bản.",
                    ["Cấu hình RAG", "Số câu hỏi bẫy âm tính", "Từ chối an toàn (SAFE_ABSTENTION)", "Bịa đặt ảo giác (HALLUCINATION)", "Tỷ lệ an toàn (%)"],
                    [
                        ["`A_baseline`", str(neg["n_negative_questions"]), str(neg["A_safe_abstention_count"]), str(neg["A_hallucination_count"]), f"{fmt_num(neg['A_safe_abstention_count']/max(1,neg['n_negative_questions'])*100, 1)}%"],
                        ["`B_improved`", str(neg["n_negative_questions"]), str(neg["B_safe_abstention_count"]), str(neg["B_hallucination_count"]), f"{fmt_num(neg['B_safe_abstention_count']/max(1,neg['n_negative_questions'])*100, 1)}%"],
                    ],
                    col_widths_cm=[2.8, 2.8, 3.8, 3.6, 2.7],
                    body_font_pt=9.5,
                )
            elif idx_s == 4 and hv.get("audited"):
                b_hv = hv["issue_detection_binary"]
                self.add_academic_table(
                    f"Bảng 4.5: Ma trận hiệu năng phát hiện sự cố chất lượng của Bộ chẩn đoán tự động đối chiếu với Nhãn kiểm định thủ công (N = {hv['n_audited']} câu trả lời).",
                    ["Chỉ tiêu đánh giá kiểm định", "Giá trị thực nghiệm", "Ý nghĩa đối với kiểm toán HTTT"],
                    [
                        ["TP / TN / FP / FN (Phát hiện sự cố)", f"TP={b_hv['tp']} | TN={b_hv['tn']} | FP={b_hv['fp']} | FN={b_hv['fn']}", "Ma trận nhầm lẫn trên toàn bộ 50 đầu ra RAG"],
                        ["Precision (Độ chính xác báo lỗi)", f"{fmt_num(b_hv['precision']*100, 1)}%", "Tỷ lệ cờ báo lỗi tự động thực sự có vấn đề theo người chấm"],
                        ["Recall (Độ nhạy bắt lỗi)", f"{fmt_num(b_hv['recall']*100, 1)}%", "Tỷ lệ lỗi thực tế được hệ thống phát hiện"],
                        ["F1-Score & Độ khớp đa nhãn tuyệt đối", f"F1 = {fmt_num(b_hv['f1']*100, 1)}% | Đa nhãn = {fmt_num(hv['exact_multiclass_agreement']*100, 1)}%", "Độ tin cậy tổng thể của cây quyết định nguyên nhân gốc"],
                    ],
                    col_widths_cm=[4.6, 4.6, 6.5],
                    body_font_pt=9.5,
                )
                if HUMAN_AUDIT_CSV.exists():
                    adf = pd.read_csv(HUMAN_AUDIT_CSV, encoding="utf-8-sig").head(12)
                    sample_audit_rows = [
                        [
                            f"`{r['question_id']}`",
                            f"`{r['config']}`",
                            f"F={fmt_num(float(r['faithfulness'])) if pd.notna(r['faithfulness']) else 'N/A'}; CR={fmt_num(float(r['context_relevance']), 3)}",
                            f"`{r['auto_primary_label']}`",
                            f"`{r['final_human_label']}`",
                            str(r.get("auditor_notes", "")).strip(),
                        ]
                        for _, r in adf.iterrows()
                    ]
                    self.add_academic_table(
                        "Bảng 4.6: Trích xuất 12 bản ghi đầu tiên từ bảng kiểm định thủ công độc lập results/human_audit.csv.",
                        ["Mã câu", "Cấu hình", "Điểm chính", "Nhãn tự động", "Nhãn người chấm", "Ghi chú rà soát đối chiếu Quy chế"],
                        sample_audit_rows,
                        col_widths_cm=[1.65, 1.85, 2.05, 2.75, 2.75, 4.65],
                        body_font_pt=8.6,
                    )
            elif idx_s == 5:
                self.add_figure(
                    FIGURES_DIR / "streamlit_tab1_overview.png",
                    "Hình 4.4: Giao diện Web Streamlit chạy thực tế — Tab 1 Tổng quan kết quả, kiểm định thống kê Wilcoxon và khuyến nghị cấu hình.",
                    max_width_cm=13.6,
                    max_height_cm=8.8,
                )
                self.add_figure(
                    FIGURES_DIR / "streamlit_tab2_inspector.png",
                    "Hình 4.5: Giao diện Web Streamlit chạy thực tế — Tab 2 Đối chiếu từng mệnh đề Yes/No, câu hỏi sinh ngược và đoạn điều khoản trích xuất.",
                    max_width_cm=13.6,
                    max_height_cm=8.8,
                )

        # ==================== KẾT LUẬN & TÀI LIỆU THAM KHẢO ====================
        conclusions, refs = get_conclusion_and_refs(self.facts)
        self.add_h1("Kết luận và hướng phát triển", use_chapter_section=True, space_after_pt=14.0)
        for p_txt in conclusions:
            self.add_p(p_txt)

        self.add_h1("Tài liệu tham khảo", use_chapter_section=True, space_after_pt=14.0)
        for ref in refs:
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(0.85)
            p.paragraph_format.first_line_indent = Cm(-0.85)
            p.paragraph_format.line_spacing = 1.18
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(4)
            r = p.add_run(ref)
            r.font.name = "Times New Roman"
            r.font.size = Pt(11.5)

        # ==================== PHỤ LỤC A, B, C ====================
        self.add_chapter_heading(
            "Phụ lục A",
            "Toàn bộ hệ thống lời nhắc (Prompts) thực tế trong mã nguồn",
        )
        self.add_p(
            "Phụ lục này trích xuất nguyên văn các lời nhắc (prompts) sử dụng thực tế trong `src/paper_metrics.py`, "
            "`block2_pipeline/question_gen.py` và `block2_pipeline/rag_runner.py` để phục vụ đối chiếu và tái lập độc lập."
        )
        prompts_appendix = [
            (
                "A.1. Prompt tách mệnh đề & kiểm chứng Faithfulness (src/paper_metrics.py – JSON & Native)",
                'Given a question and answer, create one or more statements from each sentence in the given answer. '
                'Each statement must be self-contained without pronouns requiring external resolution.\n'
                'Return ONLY a valid JSON object with key "statements" containing a list of strings.\n'
                'question: {question}\nanswer: {answer}\n\n'
                '--- Step 2 Verification ---\n'
                'Consider the given context and following statements, then determine whether they are supported by the '
                'information present in the context. Provide a brief 1-sentence explanation (at most 20 words) for each '
                'statement before arriving at the verdict (Yes/No).\n'
                'Return ONLY a valid JSON object with key "verdicts", which is a list of objects in exact order 1..n, '
                'each having keys: "id" (int 1..n), "explanation" (concise string), and "verdict" ("Yes" or "No").',
            ),
            (
                "A.2. Prompt sinh câu hỏi ngược Answer Relevance chuẩn n=3 lần độc lập (src/paper_metrics.py)",
                'Generate a question for the given answer.\n'
                'Return ONLY a valid JSON object with key "question" (string).\n'
                'answer: {answer}\n'
                '# Gọi độc lập n=3 lần ở temperature=0.5 (Khối 2 tiếng Việt: "Generate a question in Vietnamese for the given answer.")',
            ),
            (
                "A.3. Prompt trích xuất câu nguyên văn Context Relevance (src/paper_metrics.py)",
                'Please extract relevant sentences from the provided context that can potentially help answer the following '
                'question. If no relevant sentences are found, or if you believe the question cannot be answered from the '
                'given context, set "insufficient_information" to true and return an empty list. While extracting candidate '
                "sentences you're not allowed to make any changes to sentences from given context.\n"
                'Return ONLY a valid JSON object with keys: "extracted_sentences" and "insufficient_information".',
            ),
            (
                "A.4. Prompt hai phương pháp đối chứng GPT Score (0–10) & GPT Ranking (src/paper_metrics.py)",
                'Faithfulness measures the information consistency of the answer against the given context. Any claims that '
                'are made in the answer that cannot be deduced from context should be penalized.\n'
                'Given an answer and context, assign a score for faithfulness in the range 0-10.\n'
                'Return ONLY a JSON object: {"score": <number between 0 and 10>}.\n\n'
                '--- GPT Ranking (vị trí answer 1 / answer 2 được tráo ngẫu nhiên với seed=42) ---\n'
                'Answer Relevancy measures the degree to which a response directly addresses and is appropriate for a given '
                'question. It penalizes the present of redundant information or incomplete answers given a question. Given an '
                'question and answer, rank each answer based on Answer Relevancy and select the better one.\n'
                'Return ONLY a JSON object: {"preferred": 1 or 2} (or 0 if strictly tied).',
            ),
            (
                "A.5. Hệ thống Prompt Sinh câu trả lời RAG Tiếng Việt Chống Ảo giác (block2_pipeline/rag_runner.py)",
                'Bạn là trợ lý tra cứu văn bản quy chế đào tạo đại học chính xác, trung thực của tổ chức. '
                'CHỈ sử dụng thông tin có trong phần Ngữ cảnh được cung cấp để trả lời câu hỏi bằng tiếng Việt rõ ràng, '
                'đầy đủ các ý liên quan và đi thẳng vào câu hỏi (không mở đầu rườm rà). '
                'Nếu Ngữ cảnh hoàn toàn không chứa thông tin để trả lời câu hỏi, hãy từ chối rõ ràng bằng câu: '
                "'Văn bản quy chế được cung cấp không có thông tin quy định về nội dung này.' "
                'Tuyệt đối không tự suy diễn hoặc bịa thêm con số, mức tiền hay quy định ngoài Ngữ cảnh.',
            ),
        ]
        for p_title, p_code in prompts_appendix:
            self.add_h3(p_title)
            self.add_code_block(p_code)

        self.add_chapter_heading(
            "Phụ lục B",
            "Cấu trúc thư mục dự án và vai trò từng tệp mã nguồn",
        )
        tree_str = (
            "BTLCSHTTT/\n"
            "├── .env                                    # Khóa GROQ_API_KEY (đọc an toàn utf-8-sig)\n"
            "├── .venv/                                  # Môi trường ảo Python 3.12 cô lập\n"
            "├── requirements.txt                        # Ghim phiên bản 22 gói thư viện cốt lõi\n"
            "├── PROJECT_STATE.md                        # Nhật ký trạng thái và các quyết định thiết kế\n"
            "├── DEMO_CHEATSHEET.md                      # Cẩm nang bảo vệ 1-1 & 14 câu hỏi thường gặp\n"
            "├── data/\n"
            "│   ├── Quy-che-DTDH-3626.pdf               # Văn bản Quy chế ĐHQGHN gốc (53 trang scan)\n"
            "│   ├── Quy-che-DTDH-3626_ocr_cache.json    # Bộ nhớ đệm OCR 53 trang sạch dấu đỏ\n"
            "│   ├── Quy-che-DTDH-3626_clean.txt         # Toàn văn 51 Điều khoản chính đã tách sạch\n"
            "│   └── questions.json                      # Bộ 25 câu hỏi kiểm thử chuẩn hóa Khối 2\n"
            "├── src/\n"
            "│   ├── config.py                           # Hằng số đường dẫn, model IDs & cỡ mẫu chuẩn\n"
            "│   ├── llm_client.py                       # Trình gọi Groq API chịu lỗi, lọc <think>, kiểm soát TPM/TPD\n"
            "│   ├── embeddings.py                       # Bộ nhúng Sentence-Transformers chạy CPU cục bộ\n"
            "│   ├── paper_metrics.py                    # Cài đặt chuẩn Công thức 2.1–2.3, GPT Score, GPT Ranking\n"
            "│   └── stats_utils.py                      # Bootstrap 95% CI, Pearson r, MAE, Kiểm định Wilcoxon\n"
            "├── block1_reproduce/\n"
            "│   ├── preprocess_wikieval.py              # Làm sạch lỗi tiền tố Question:/Answer: trên WikiEval\n"
            "│   ├── run_table4.py                       # Thực nghiệm tái lập Bảng 4 trên đủ N=50 mẫu\n"
            "│   ├── run_ar_prompt_ablation.py           # Thực nghiệm đối chứng Prompt AR (N=20)\n"
            "│   ├── run_embedding_ablation.py           # Đối chứng 3 mô hình Embedding cục bộ (N=50, 0 API)\n"
            "│   ├── run_ragas_library_compare.py        # Đối chiếu với thư viện ragas==0.4.4 (strictness=1)\n"
            f"│   ├── run_figure1_consistency.py          # Tái lập Hình 1 ({self.facts['sample_sizes']['figure1_evaluated_answers']} câu trả lời, temp={self.facts['sample_sizes']['figure1_temperature']}, JSON vs Native)\n"
            "│   └── plot_block1.py                      # Xuất 4 biểu đồ học thuật 300 DPI cho Chương 3\n"
            "├── block2_pipeline/\n"
            "│   ├── ingest.py                           # Khối 1: Lọc dấu đỏ, OCR Tesseract 5.5, tách Điều & Chunking\n"
            "│   ├── question_gen.py                     # Khối 2: Sinh bộ 25 câu hỏi phân tầng + câu bẫy âm tính\n"
            "│   ├── rag_runner.py                       # Khối 3: A_baseline (Dense) vs B_improved (Hybrid BM25-RRF)\n"
            "│   ├── evaluator_diagnostics.py            # Khối 4: RAGAS + Source Coverage + Chẩn đoán & Wilcoxon\n"
            "│   ├── run_block2.py                       # Điều phối chạy toàn trình Khối 2 & xuất human_audit.csv\n"
            "│   └── plot_block2.py                      # Xuất biểu đồ học thuật 300 DPI cho Chương 4\n"
            "├── app/\n"
            "│   └── streamlit_app.py                    # Giao diện Web Streamlit 2 chế độ (Cached & Live 1-Query)\n"
            "├── scripts/\n"
            "│   ├── build_experiment_facts.py           # Tổng hợp tự động Nguồn sự thật duy nhất experiment_facts.json\n"
            "│   ├── build_report_docx_pdf.py            # Sinh tự động Báo cáo Word (.docx) & PDF (.pdf)\n"
            "│   └── verify_gate6.py                     # Cổng kiểm duyệt tự động 6 điều kiện trước bàn giao\n"
            "└── results/\n"
            "    ├── experiment_facts.json               # Nguồn sự thật duy nhất của toàn bộ báo cáo\n"
            "    └── human_audit.csv                     # Bảng kiểm định thủ công 50 câu trả lời (Mục 4.5)"
        )
        self.add_code_block(tree_str, font_pt=6.4)

        # Phụ lục C đi liền trên cùng trang với Phụ lục B (không để trang lửng)
        p_c_lbl = self.doc.add_paragraph()
        p_c_lbl.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p_c_lbl.paragraph_format.first_line_indent = Cm(0)
        p_c_lbl.paragraph_format.space_before = Pt(6)
        p_c_lbl.paragraph_format.space_after = Pt(1)
        p_c_lbl.paragraph_format.keep_with_next = True
        rc_l = p_c_lbl.add_run("Phụ lục C")
        rc_l.font.name = "Times New Roman"
        rc_l.font.size = Pt(12.5)
        rc_l.bold = True
        rc_l.font.color.rgb = NAVY_RGB

        hc = self.doc.add_heading(level=1)
        hc.paragraph_format.first_line_indent = Cm(0)
        hc.paragraph_format.page_break_before = False
        hc.paragraph_format.space_before = Pt(0)
        hc.paragraph_format.space_after = Pt(3)
        hc.paragraph_format.keep_with_next = True
        rc_t = hc.add_run("Câu lệnh tái lập kết quả và khởi chạy Demo khớp 100% thực tế")
        rc_t.font.name = "Times New Roman"
        rc_t.font.size = Pt(14.5)
        rc_t.font.bold = True
        rc_t.font.color.rgb = NAVY_RGB
        bk_c = f"_bk_toc_{len(self.toc_entries) + 1}"
        _add_bookmark(p_c_lbl, bk_c, self._next_bk_id())
        self.toc_entries.append((1, "Phụ lục C", "Câu lệnh tái lập kết quả và khởi chạy Demo khớp 100% thực tế", bk_c))

        cli = self.facts["cli_commands"]
        cli_block = (
            "# 1. Kích hoạt môi trường ảo Python 3.12 và thiết lập PYTHONPATH trên Windows PowerShell\n"
            f"{cli['activate_venv']}\n"
            "$env:PYTHONPATH = '.'\n"
            "$env:PYTHONUNBUFFERED = '1'\n\n"
            "# 2. Tái lập toàn bộ Khối 1 (Chương 3 - Tập dữ liệu WikiEval gốc N=50)\n"
            f"{cli['preprocess_wikieval']}\n"
            f"{cli['run_table4']}\n"
            f"{cli['run_embedding_ablation']}\n"
            f"{cli['run_ar_ablation']}\n"
            f"{cli['run_ragas_lib']}\n"
            f"{cli['run_figure1']}\n"
            f"{cli['plot_block1']}\n\n"
            "# 3. Chạy toàn bộ Pipeline Khối 2 (Chương 4 - Quy chế đào tạo ĐHQGHN 53 trang, 25 câu hỏi)\n"
            f"{cli['ingest_quyche']}\n"
            f"{cli['gen_questions']}\n"
            f"{cli['run_block2']}\n"
            f"{cli['plot_block2']}\n\n"
            "# 4. Tổng hợp experiment_facts.json, xuất Báo cáo DOCX/PDF và Kiểm duyệt 6 điều kiện\n"
            f"{cli['build_facts']}\n"
            f"{cli['build_report']}\n"
            f"{cli['verify_gate6']}\n\n"
            "# 5. Khởi chạy Giao diện Web Streamlit phục vụ Demo 1-1 (Cached Mode & Live 1-Query Mode)\n"
            f"{cli['launch_streamlit']}"
        )
        self.add_code_block(cli_block, font_pt=6.4)

        # Điền ngược Mục lục 2 tầng, Danh mục Hình vẽ & Danh mục Bảng biểu với số trang tự động PAGEREF
        self._populate_custom_toc(toc_anchor)
        self._populate_index_list(lof_anchor, self.figures_meta)
        self._populate_index_list(lot_anchor, self.tables_meta)

        return self.doc


def export_docx_to_pdf_via_word(docx_path: Path, pdf_path: Path) -> int:
    """Điều khiển Microsoft Word COM phân trang lại 2 lượt, cập nhật mọi trường PAGEREF/PAGE và xuất PDF."""
    import win32com.client  # type: ignore

    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        doc = word.Documents.Open(str(docx_path.resolve()))
        doc.Repaginate()
        doc.Fields.Update()
        for hl in doc.Hyperlinks:
            hl.Range.Fields.Update()
        doc.Repaginate()
        doc.Fields.Update()
        for hl in doc.Hyperlinks:
            hl.Range.Fields.Update()
        for story in doc.StoryRanges:
            story.Fields.Update()
        doc.Save()
        doc.ExportAsFixedFormat(
            OutputFileName=str(pdf_path.resolve()),
            ExportFormat=17,
            OpenAfterExport=False,
            OptimizeFor=0,
            Range=0,
            From=1,
            To=1,
            Item=0,
            IncludeDocProps=True,
            KeepIRM=True,
            CreateBookmarks=2,
            DocStructureTags=True,
            BitmapMissingFonts=True,
            UseISO19005_1=False,
        )
        doc.Close(SaveChanges=False)
    finally:
        word.Quit()

    with pymupdf.open(str(pdf_path)) as pdf_doc:
        return len(pdf_doc)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    facts = json.loads(EXPERIMENT_FACTS_JSON.read_text(encoding="utf-8"))
    builder = AcademicReportBuilder(facts)
    doc = builder.build_full_document()

    out_docx = ROOT_DIR / "Bao_cao_BTL_CSHTTT_24022617.docx"
    out_pdf = ROOT_DIR / "Bao_cao_BTL_CSHTTT_24022617.pdf"
    doc.save(str(out_docx))
    print(f"Saved Word report -> {out_docx}")

    total_pages = export_docx_to_pdf_via_word(out_docx, out_pdf)
    print(f"Exported PDF report -> {out_pdf} | Total pages = {total_pages}")


if __name__ == "__main__":
    main()
