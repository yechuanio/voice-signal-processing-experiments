# -*- coding: utf-8 -*-
"""Build the Word lab report with consistent academic formatting."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Sequence

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

CITE_RE = re.compile(r"(\[\d+(?:[-,]\d+)*\])")
BLACK = RGBColor(0, 0, 0)
HEADER_FILL = "F2F2F2"


def _get_or_add_rfonts(rpr):
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    return rfonts


def set_run_font(run, east="宋体", ascii_font="Times New Roman", size=12,
                 bold=False, italic=False, color=BLACK):
    run.font.name = ascii_font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = _get_or_add_rfonts(rpr)
    rfonts.set(qn("w:ascii"), ascii_font)
    rfonts.set(qn("w:hAnsi"), ascii_font)
    rfonts.set(qn("w:eastAsia"), east)
    rfonts.set(qn("w:cs"), ascii_font)


def force_style_font(style, east="宋体", ascii_font="Times New Roman", size=12,
                     bold=False, italic=False):
    style.font.name = ascii_font
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = italic
    style.font.color.rgb = BLACK
    rpr = style.element.get_or_add_rPr()
    rfonts = _get_or_add_rfonts(rpr)
    rfonts.set(qn("w:ascii"), ascii_font)
    rfonts.set(qn("w:hAnsi"), ascii_font)
    rfonts.set(qn("w:eastAsia"), east)
    rfonts.set(qn("w:cs"), ascii_font)
    color = rpr.find(qn("w:color"))
    if color is None:
        color = OxmlElement("w:color")
        rpr.append(color)
    color.set(qn("w:val"), "000000")
    for attr in ("w:themeColor", "w:themeShade", "w:themeTint"):
        if color.get(qn(attr)) is not None:
            del color.attrib[qn(attr)]


def setup_document() -> Document:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)
    section.header_distance = Cm(1.5)
    section.footer_distance = Cm(1.5)

    styles = doc.styles

    normal = styles["Normal"]
    force_style_font(normal, "宋体", "Times New Roman", 12, bold=False)
    pf = normal.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.line_spacing = 1.5
    pf.first_line_indent = Pt(24)
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)

    title = styles["Title"]
    force_style_font(title, "黑体", "Times New Roman", 18, bold=True)
    tpf = title.paragraph_format
    tpf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tpf.first_line_indent = Pt(0)
    tpf.line_spacing = 1.2
    tpf.space_before = Pt(0)
    tpf.space_after = Pt(4)
    # Remove any decorative bottom border inherited from the template.
    tp_pr = title.element.get_or_add_pPr()
    for border in tp_pr.findall(qn("w:pBdr")):
        tp_pr.remove(border)

    for name, size in (("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12)):
        st = styles[name]
        force_style_font(st, "黑体", "Times New Roman", size, bold=True)
        hpf = st.paragraph_format
        hpf.first_line_indent = Pt(0)
        hpf.line_spacing = 1.2
        hpf.keep_with_next = True
        hpf.space_before = Pt({16: 14, 14: 11, 12: 9}[size])
        hpf.space_after = Pt({16: 6, 14: 4, 12: 3}[size])

    caption = styles["Caption"]
    force_style_font(caption, "宋体", "Times New Roman", 10.5, bold=True)
    cpf = caption.paragraph_format
    cpf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cpf.first_line_indent = Pt(0)
    cpf.line_spacing = 1.0
    cpf.space_before = Pt(3)
    cpf.space_after = Pt(6)

    add_page_number(section)
    return doc


def add_page_number(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run()
    set_run_font(run, "宋体", "Times New Roman", 9)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_end)


def add_heading(doc: Document, text: str, level: int = 1):
    p = doc.add_heading(level=level)
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    size = {1: 16, 2: 14, 3: 12}.get(level, 12)
    set_run_font(run, "黑体", "Times New Roman", size, bold=True)
    return p


def add_body(doc: Document, text: str, size=12, indent=True, first_line_pt=None,
             align=WD_ALIGN_PARAGRAPH.JUSTIFY, line_spacing=1.5,
             space_before=0, space_after=0):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = align
    pf.line_spacing = line_spacing
    pf.first_line_indent = Pt(first_line_pt if first_line_pt is not None else (24 if indent else 0))
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    for part in CITE_RE.split(text):
        if not part:
            continue
        run = p.add_run(part)
        set_run_font(run, "宋体", "Times New Roman", size)
        if CITE_RE.fullmatch(part):
            run.font.superscript = True
    return p


def add_caption(doc: Document, text: str, keep_next=False):
    p = doc.add_paragraph(style="Caption")
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.first_line_indent = Pt(0)
    pf.line_spacing = 1.0
    pf.space_before = Pt(3)
    pf.space_after = Pt(6)
    pf.keep_with_next = keep_next
    run = p.add_run(text)
    set_run_font(run, "宋体", "Times New Roman", 10.5, bold=True)
    return p


def add_figure(doc: Document, path: str, caption: str, width_cm=15.5):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.first_line_indent = Pt(0)
    pf.line_spacing = 1.0
    pf.space_before = Pt(6)
    pf.space_after = Pt(2)
    pf.keep_with_next = True
    run = p.add_run()
    run.add_picture(str(path), width=Cm(width_cm))
    add_caption(doc, caption, keep_next=False)


def add_formula(doc: Document, equation: str, number: str):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf.first_line_indent = Pt(0)
    pf.line_spacing = 1.2
    pf.space_before = Pt(3)
    pf.space_after = Pt(3)
    pf.tab_stops.add_tab_stop(Cm(8.0), WD_TAB_ALIGNMENT.CENTER)
    pf.tab_stops.add_tab_stop(Cm(15.8), WD_TAB_ALIGNMENT.RIGHT)
    run = p.add_run("\t" + equation + "\t(" + number + ")")
    set_run_font(run, "宋体", "Cambria Math", 10.5)
    return p


def _shade(cell, fill=HEADER_FILL):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def _set_cell_borders(cell, top=None, bottom=None):
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = "w:" + edge
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        if edge == "top" and top is not None:
            element.set(qn("w:val"), "single")
            element.set(qn("w:sz"), str(top))
            element.set(qn("w:space"), "0")
            element.set(qn("w:color"), "000000")
        elif edge == "bottom" and bottom is not None:
            element.set(qn("w:val"), "single")
            element.set(qn("w:sz"), str(bottom))
            element.set(qn("w:space"), "0")
            element.set(qn("w:color"), "000000")
        else:
            element.set(qn("w:val"), "none")
            element.set(qn("w:sz"), "0")
            element.set(qn("w:space"), "0")
            element.set(qn("w:color"), "auto")


def _repeat_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def _cant_split(row):
    tr_pr = row._tr.get_or_add_trPr()
    cant = OxmlElement("w:cantSplit")
    cant.set(qn("w:val"), "true")
    tr_pr.append(cant)


def _set_table_width(table, widths_cm: Sequence[float]):
    tbl_pr = table._tbl.tblPr
    tbl_w = OxmlElement("w:tblW")
    tbl_w.set(qn("w:w"), str(int(sum(widths_cm) * 567)))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_pr.append(tbl_w)
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)
    margins = OxmlElement("w:tblCellMar")
    for side, width in (("top", 30), ("left", 60), ("bottom", 30), ("right", 60)):
        el = OxmlElement("w:" + side)
        el.set(qn("w:w"), str(width))
        el.set(qn("w:type"), "dxa")
        margins.append(el)
    tbl_pr.append(margins)


def _set_cell_text(cell, text, size=10.5, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER,
                   east="宋体", ascii_font="Times New Roman"):
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    cell.text = ""
    p = cell.paragraphs[0]
    pf = p.paragraph_format
    pf.alignment = align
    pf.first_line_indent = Pt(0)
    pf.line_spacing = 1.0
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    run = p.add_run(str(text))
    set_run_font(run, east, ascii_font, size, bold=bold)


def add_table(doc: Document, headers: Sequence[str], rows: Iterable[Sequence], widths_cm: Sequence[float],
              caption: str | None = None, font_size=10.5, header_size=10.5,
              first_col_left=False, left_cols=None, bold_diagonal=False,
              keep_together=False):
    if caption:
        add_caption(doc, caption, keep_next=True)
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.allow_autofit = False
    _set_table_width(table, widths_cm)
    for idx, width in enumerate(widths_cm):
        table.columns[idx].width = Cm(width)

    header_row = table.rows[0]
    _cant_split(header_row)
    _repeat_header(header_row)
    for idx, text in enumerate(headers):
        cell = header_row.cells[idx]
        cell.width = Cm(widths_cm[idx])
        _set_cell_text(cell, text, header_size, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
        _shade(cell)
        _set_cell_borders(cell, top=8, bottom=4)

    for row_values in rows:
        row = table.add_row()
        _cant_split(row)
        for idx, value in enumerate(row_values):
            cell = row.cells[idx]
            cell.width = Cm(widths_cm[idx])
            is_left = (left_cols is not None and idx in left_cols) or (first_col_left and idx == 0)
            align = WD_ALIGN_PARAGRAPH.LEFT if is_left else WD_ALIGN_PARAGRAPH.CENTER
            _set_cell_text(cell, value, font_size, bold=False, align=align)
            _set_cell_borders(cell)

    for cell in table.rows[-1].cells:
        _set_cell_borders(cell, bottom=8)

    if bold_diagonal:
        for i in range(min(len(rows), len(headers) - 1)):
            cell = table.rows[i + 1].cells[i + 1]
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.bold = True

    if keep_together:
        for row in table.rows[:-1]:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(0)
    spacer.paragraph_format.line_spacing = Pt(6)
    return table


def add_code_block(doc: Document, code: str, size=8.5):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf.first_line_indent = Pt(0)
    pf.left_indent = Pt(0)
    pf.line_spacing = 1.0
    pf.space_before = Pt(3)
    pf.space_after = Pt(3)
    p_pr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), "F7F7F7")
    p_pr.append(shd)
    run = p.add_run(code)
    set_run_font(run, "宋体", "Consolas", size)
    return p


def add_page_break(doc: Document):
    doc.add_page_break()


def add_title_block(doc: Document, title: str, subtitle: str, author_line: str, date_line: str):
    p = doc.add_paragraph(style="Title")
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(title)
    set_run_font(run, "黑体", "Times New Roman", 18, bold=True)

    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(10)
    run = p.add_run(subtitle)
    set_run_font(run, "楷体", "Times New Roman", 14, bold=False)

    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(author_line)
    set_run_font(run, "宋体", "Times New Roman", 12)

    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(16)
    run = p.add_run(date_line)
    set_run_font(run, "宋体", "Times New Roman", 12)


def add_abstract(doc: Document, abstract: str, keywords: str):
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run("摘  要")
    set_run_font(run, "黑体", "Times New Roman", 12, bold=True)

    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.first_line_indent = Pt(21)
    pf.line_spacing = 1.4
    pf.space_before = Pt(0)
    pf.space_after = Pt(4)
    run = p.add_run(abstract)
    set_run_font(run, "宋体", "Times New Roman", 10.5)

    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.first_line_indent = Pt(21)
    pf.line_spacing = 1.4
    pf.space_before = Pt(0)
    pf.space_after = Pt(10)
    run = p.add_run("关键词：")
    set_run_font(run, "黑体", "Times New Roman", 10.5, bold=True)
    run = p.add_run(keywords)
    set_run_font(run, "宋体", "Times New Roman", 10.5)
