# -*- coding: utf-8 -*-
"""Build the HybPath-KGQA course manuscript with python-docx.

The manuscript source is versioned so the DOCX can be regenerated.  Bespoke
styles (cover, captions, three-line tables and numbered displays) are applied
programmatically; original course materials are never modified.
"""
from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper"
FIG = ROOT / "artifacts" / "figures"
SHOT = ROOT / "artifacts" / "screenshots"
OUT = OUT_DIR / "HybPath_KGQA_课程论文.docx"

TITLE = "语义引导的启发式—进化混合搜索：面向知识图谱多跳问答的可验证推理"
AUTHOR = "张嘉鹏"
STUDENT_ID = "202425310225"
COVER_FIELD = "人工智能"
REPO = "https://github.com/Kakaa2004/hyppath-kgqa"
COVER_DATE = "2026年12月19日"
BLACK = RGBColor(0, 0, 0)
TEAL = RGBColor(9, 76, 68)
DEEP_BLUE = RGBColor(18, 49, 115)
GREY = RGBColor(95, 105, 110)

SONG = "宋体"
HEI = "黑体"
KAI = "楷体"
TNR = "Times New Roman"
WEST = "Cambria Math"


def set_run_font(run, east=SONG, west=TNR, size=10.5, bold=False, italic=False, color=None):
    run.font.name = west
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), east)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    return run


def set_cell_shading(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def set_cell_width(cell, cm):
    cell.width = Cm(cm)
    tcPr = cell._tc.get_or_add_tcPr()
    tcW = tcPr.find(qn("w:tcW"))
    if tcW is None:
        tcW = OxmlElement("w:tcW")
        tcPr.append(tcW)
    tcW.set(qn("w:w"), str(int(cm * 567)))
    tcW.set(qn("w:type"), "dxa")


def set_cell_margins(cell, top=55, bottom=55, left=75, right=75):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        tcMar.append(el)
    tcPr.append(tcMar)


def set_cell_border(cell, edge, sz=8, val="single"):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    el = OxmlElement(f"w:{edge}")
    el.set(qn("w:val"), val)
    el.set(qn("w:sz"), str(sz))
    el.set(qn("w:space"), "0")
    el.set(qn("w:color"), "222222")
    borders.append(el)


def keep_row_together(row):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:cantSplit")
    trPr.append(el)


def row_header_repeat(row):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    trPr.append(el)


def add_field(run, instr):
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    run._r.append(fld_begin)
    run2 = OxmlElement("w:r")
    instr_el = OxmlElement("w:instrText")
    instr_el.set(qn("xml:space"), "preserve")
    instr_el.text = " " + instr + " "
    run2.append(instr_el)
    run._r.addnext(run2)
    r3 = OxmlElement("w:r")
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    r3.append(fld_sep)
    run2.addnext(r3)
    r4 = OxmlElement("w:r")
    text = OxmlElement("w:t")
    text.text = "1"
    r4.append(text)
    r3.addnext(r4)
    r5 = OxmlElement("w:r")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    r5.append(fld_end)
    r4.addnext(r5)


def setup_document():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.left_margin = Cm(2.55)
    sec.right_margin = Cm(2.55)
    sec.top_margin = Cm(2.45)
    sec.bottom_margin = Cm(2.25)
    sec.header_distance = Cm(1.25)
    sec.footer_distance = Cm(1.15)
    sec.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    normal.font.name = TNR
    normal.font.size = Pt(10.5)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), SONG)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.widow_control = True

    for name in ["Heading 1", "Heading 2", "Heading 3"]:
        st = doc.styles[name]
        st.font.color.rgb = BLACK
        st.font.name = TNR
        st._element.rPr.rFonts.set(qn("w:eastAsia"), HEI)
        st.paragraph_format.keep_with_next = True

    # Page number in the footer; title page has its own empty first-page footer.
    footer = sec.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run("— ")
    set_run_font(r, SONG, TNR, 9, color=GREY)
    r1 = fp.add_run()
    set_run_font(r1, SONG, TNR, 9, color=GREY)
    add_field(r1, "PAGE")
    r2 = fp.add_run(" —")
    set_run_font(r2, SONG, TNR, 9, color=GREY)
    # Make the field text inherit the paragraph's font when Word updates it.
    for rr in fp.runs:
        rr.font.size = Pt(9)
    pg = OxmlElement("w:pgNumType")
    pg.set(qn("w:start"), "0")
    # CT_SectPr is a sequence: pgNumType must precede cols/docGrid.
    # Appending after docGrid makes Word repair the package and can block COM.
    cols_el = sec._sectPr.find(qn("w:cols"))
    sec._sectPr.insert(list(sec._sectPr).index(cols_el), pg)

    header = sec.header
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hp.add_run("华南农业大学 · 《人工智能》期末课程论文")
    set_run_font(hr, HEI, TNR, 8.5, color=GREY)
    pPr = hp._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "4")
    bottom.set(qn("w:space"), "4")
    bottom.set(qn("w:color"), "B7C7C3")
    pBdr.append(bottom)
    # CT_PPr is ordered: pBdr precedes jc.  python-docx already added jc.
    jc_el = pPr.find(qn("w:jc"))
    pPr.insert(list(pPr).index(jc_el), pBdr)

    # Explicit empty first-page parts: LibreOffice otherwise inherits the
    # default header/footer on the cover even with a titlePg section.
    for holder in (sec.first_page_header, sec.first_page_footer):
        holder.is_linked_to_previous = False
        holder.paragraphs[0].text = ""
    return doc


def add_cover(doc):
    def blank(pt=12):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = Pt(pt)
        return p

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(18)
    run = p.add_run()
    run.add_picture(str(ROOT / "assets" / "scau_emblem.png"), width=Cm(12.6))

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(20)
    r = p.add_run("《人工智能》期末课程论文")
    set_run_font(r, SONG, TNR, 24, bold=False)

    # Slightly larger leading makes the long scientific title breathe on cover.
    for line in ["语义引导的启发式—进化混合搜索：", "面向知识图谱多跳问答的可验证推理"]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.line_spacing = Pt(36)
        r = p.add_run(line)
        set_run_font(r, HEI, TNR, 22, bold=True, color=DEEP_BLUE)

    blank(40)
    blank(35)

    rows = [
        ("学    院", "数学与信息学院（软件学院）"),
        ("专    业", "2024级计算机科学与技术2班"),
        ("姓    名", AUTHOR),
        ("学    号", STUDENT_ID),
        ("指导教师", "王美华　职称　副教授"),
        ("Github 网址", REPO),
        ("拟投稿期刊", ""),
        ("提交日期", COVER_DATE),
    ]
    table = doc.add_table(rows=len(rows), cols=3)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    widths = [2.6, 0.55, 12.2]
    for i, (label, value) in enumerate(rows):
        cells = table.rows[i].cells
        for j, w in enumerate(widths):
            set_cell_width(cells[j], w)
            set_cell_margins(cells[j], top=75, bottom=55, left=40, right=40)
        lp = cells[0].paragraphs[0]
        lp.paragraph_format.line_spacing = 1.0
        lp.paragraph_format.space_after = Pt(0)
        # Spread four-character labels across the column in the template's style.
        la = lp.add_run(label)
        set_run_font(la, SONG, TNR, 12.5, bold=True)
        mid = cells[1].paragraphs[0]
        mid.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        mid.paragraph_format.line_spacing = 1.0
        mr = mid.add_run("：")
        set_run_font(mr, SONG, TNR, 12.5, bold=True)
        vp = cells[2].paragraphs[0]
        vp.paragraph_format.line_spacing = 1.2
        vp.paragraph_format.space_after = Pt(0)
        vp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        # Underlines are real bottom borders so empty fields remain visible.
        set_cell_border(cells[2], "bottom", sz=8, val="single")
        if value:
            vr = vp.add_run(value)
            set_run_font(vr, SONG if label in ["指导教师", "Github 网址"] else HEI, TNR, 11.5 if label == "Github 网址" else 12, bold=False)
    for j, w in enumerate(widths):
        table.columns[j].width = Cm(w)
    # A very small layout note, kept unobtrusive below the metadata block.
    p = blank(15)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(36)
    r = p.add_run("华南农业大学 · 数学与信息学院（软件学院） · 2026")
    set_run_font(r, SONG, TNR, 9, color=GREY)
    # The cover fills its page already.  page_break_before on the following
    # title avoids the blank paragraph that add_page_break() would leave here.


def body_par(doc, text, first_indent=True, size=10.5, leading=1.5, before=0, after=0, bold_prefix=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing = leading
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    if first_indent:
        pf.first_line_indent = Pt(size * 2)
    if bold_prefix:
        r = p.add_run(bold_prefix)
        set_run_font(r, HEI, TNR, size, bold=True)
    r = p.add_run(text)
    set_run_font(r, SONG, TNR, size)
    return p


def h1(doc, text, no=None):
    p = doc.add_paragraph(style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(15)
    p.paragraph_format.space_after = Pt(7)
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, HEI, TNR, 14, bold=True)
    return p


def h2(doc, text):
    p = doc.add_paragraph(style="Heading 2")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, HEI, TNR, 11.5, bold=True)
    return p


def h3(doc, text):
    p = doc.add_paragraph(style="Heading 3")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, HEI, TNR, 10.5, bold=False)
    return p


def equation(doc, formula, number):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    tabs = p.paragraph_format.tab_stops
    tabs.add_tab_stop(Cm(7.95), WD_TAB_ALIGNMENT.CENTER)
    tabs.add_tab_stop(Cm(15.86), WD_TAB_ALIGNMENT.RIGHT)
    r = p.add_run("\t" + formula + "\t(" + str(number) + ")")
    set_run_font(r, SONG, WEST, 10.5)
    return p


def caption(doc, text, source=None, above=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(3 if not above else 3)
    p.paragraph_format.space_after = Pt(6 if not above else 3)
    p.paragraph_format.keep_with_next = bool(above)
    p.paragraph_format.keep_together = True
    r = p.add_run(text)
    set_run_font(r, HEI, TNR, 9, bold=False)
    if source:
        r2 = p.add_run("　" + source)
        set_run_font(r2, SONG, TNR, 8.5, color=GREY)
    return p


def add_figure(doc, filename, width_cm, cap, source="本文绘制"):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(filename), width=Cm(width_cm))
    caption(doc, cap, source=source, above=False)


def add_table(doc, headers, rows, widths, cap, note=None, font_size=8.6, first_col_left=True, header_size=None):
    caption(doc, cap, above=True)
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.allow_autofit = False
    # Write the requested widths into tblGrid as well as into each tcW;
    # otherwise LibreOffice sizes the columns equally and wraps table cells.
    for j, w in enumerate(widths):
        table.columns[j].width = Cm(w)
    tblPr = table._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    # Remove inherited borders; only three typographic rules remain.
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "nil")
        borders.append(e)
    tblPr.append(borders)

    h = table.rows[0]
    row_header_repeat(h)
    keep_row_together(h)
    for j, (txt, w) in enumerate(zip(headers, widths)):
        c = h.cells[j]
        set_cell_width(c, w)
        set_cell_margins(c, top=70, bottom=65, left=65, right=65)
        set_cell_shading(c, "E9F2EF")
        set_cell_border(c, "top", sz=12)
        set_cell_border(c, "bottom", sz=8)
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 or not first_col_left else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.12
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(str(txt))
        set_run_font(r, HEI, TNR, header_size or font_size, bold=True)
    last_row_idx = len(rows) - 1
    for i, rowdata in enumerate(rows):
        row = table.add_row()
        keep_row_together(row)
        for j, (txt, w) in enumerate(zip(rowdata, widths)):
            c = row.cells[j]
            set_cell_width(c, w)
            set_cell_margins(c, top=48, bottom=48, left=65, right=65)
            if i == last_row_idx:
                set_cell_border(c, "bottom", sz=12)
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (j == 0 and first_col_left) else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.1
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(txt))
            is_ours = "HybPath" in str(rowdata[0])
            set_run_font(r, SONG, TNR, font_size, bold=is_ours)
            if is_ours:
                # Bold only the results row; leave header tint already applied.
                pass
    # Keep every table on one page together with its caption and note.
    for ri, row in enumerate(table.rows):
        for cell in row.cells:
            for para in cell.paragraphs:
                para.paragraph_format.keep_with_next = (ri < len(table.rows) - 1) or bool(note)
    if note:
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.keep_together = True
        r = p.add_run(note)
        set_run_font(r, SONG, TNR, 8.3, color=GREY)
    else:
        # Keep following body paragraph from sticking to the table.
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1
        p.paragraph_format.space_after = Pt(1)
        r = p.add_run("")
        r.font.size = Pt(2)
    return table


def add_bullet(doc, label, text, size=10.5):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Pt(21)
    pf.first_line_indent = Pt(-21)
    pf.line_spacing = 1.5
    pf.space_after = Pt(1)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = p.add_run(label)
    set_run_font(r, HEI, TNR, size, bold=True)
    r2 = p.add_run(text)
    set_run_font(r2, SONG, TNR, size)
    return p


# ---------------------------------------------------------------------------
# Manuscript content
# ---------------------------------------------------------------------------
doc = setup_document()
add_cover(doc)

# Title and abstracts ---------------------------------------------------------
p = doc.add_paragraph()
p.paragraph_format.page_break_before = True
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(8)
p.paragraph_format.space_after = Pt(10)
p.paragraph_format.line_spacing = 1.25
r = p.add_run("语义引导的启发式—进化混合搜索：")
set_run_font(r, HEI, TNR, 17, bold=True)
r.add_break()
r2 = p.add_run("面向知识图谱多跳问答的可验证推理")
set_run_font(r2, HEI, TNR, 17, bold=True)
p2 = doc.add_paragraph()
p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
p2.paragraph_format.space_after = Pt(13)
r = p2.add_run(AUTHOR + "　｜　华南农业大学 数学与信息学院（软件学院）　｜　" + STUDENT_ID)
set_run_font(r, SONG, TNR, 10)

abstract_cn = (
    "知识图谱多跳问答要求系统沿关系边组合证据，并返回完整的答案实体集合。大语言模型为路径规划提供了新的语义接口，"
    "但直接信任其生成的推理路径会带来方向错误、跳数遗漏与不可执行的幻觉。本文提出 HybPath-KGQA：将带方向的关系动作序列作为可搜索对象，"
    "以 Qwen2.5-3B-Instruct 的四示例受约束规划作为软先验，以 BGE-small-en-v1.5 对 6,174 条路径模板的余弦相似度作为语义势能，"
    "以语义引导的蒙特卡洛树搜索（MCTS）与带前缀—后缀交叉的遗传算法（GA）寻找高分候选；所有答案最终由知识图谱（KG）执行验证，大模型不直接生成答案。"
    "为避免语义相似度被误当作答案正确率，本文在 270 道开发集问题上训练逐跳 L2 逻辑回归重排器，并以交叉拟合的置信度模型实现选择性回答。"
    "在严格留出的 360 道 MetaQA vanilla 测试题上，完整方法取得 69.44% 的精确匹配率（EM）与 79.46% 的集合 F1；"
    "相对 BGE 稠密检索 top-1 的 EM 提升 21.67 个百分点，相对仅 Qwen 规划提升 45.27 个百分点；与完整基座评分器相比，重排带来 +11.94 个百分点"
    "（McNemar 双侧 p=6.03×10⁻⁸）。置信度校准将期望校准误差（ECE）由 35.87% 降至 5.37%；在 10% 的目标选择性风险下，"
    "系统对 57.78% 的问题作答，接受答案的准确率为 90.38%。消融同时表明：去掉 Qwen 提案使基座 EM 降至 43.89%，去掉 MCTS 降至 54.72%，"
    "而单独去掉遗传搜索的差异为 0 个百分点，因此本文不声称进化模块已带来自主增益；三跳问题（35.83% EM）与候选截断仍是主要瓶颈。"
)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
p.paragraph_format.line_spacing = 1.38
p.paragraph_format.space_after = Pt(5)
r = p.add_run("摘　要：")
set_run_font(r, HEI, TNR, 10.5, bold=True)
r = p.add_run(abstract_cn)
set_run_font(r, SONG, TNR, 10.5)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
p.paragraph_format.line_spacing = 1.38
p.paragraph_format.space_after = Pt(10)
r = p.add_run("关键词：")
set_run_font(r, HEI, TNR, 10.5, bold=True)
r = p.add_run("知识图谱问答；多跳推理；大语言模型；蒙特卡洛树搜索；遗传算法；置信度校准；选择性回答")
set_run_font(r, SONG, TNR, 10.5)

# English front matter on the same first body page --------------------------
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(12)
p.paragraph_format.space_after = Pt(5)
r = p.add_run("Semantic-Guided Heuristic–Evolutionary Hybrid Search for Verifiable Multi-Hop Question Answering over Knowledge Graphs")
set_run_font(r, HEI, TNR, 12, bold=True)

abstract_en = (
    "Multi-hop knowledge graph question answering (KGQA) requires composing relations and returning the complete answer set. "
    "Large language models can propose reasoning paths, but small open models often mis-orient relations, omit hops, or emit unrealisable plans. "
    "We present HybPath-KGQA, which searches over directed relation-action sequences. Qwen2.5-3B-Instruct supplies a constrained few-shot plan proposal; "
    "BGE-small-en-v1.5 supplies a depth-calibrated cosine potential over 6,174 relation templates. Semantic-guided MCTS and a genetic algorithm with prefix–suffix recombination explore candidate paths, "
    "while every answer is obtained by executing and verifying the selected path in the knowledge graph. A hop-wise regularised logistic reranker and a cross-fitted reliability model are fitted on 270 development questions only. "
    "On 360 held-out MetaQA vanilla questions (120 per hop), the full method reaches 69.44% exact match (EM) and 79.46% set F1. "
    "It improves over BGE top-1 dense retrieval by 21.67 EM points and over Qwen-only planning by 45.27 points; the learned reranker adds 11.94 points over the base scorer (two-sided McNemar p=6.03×10⁻⁸). "
    "Confidence calibration reduces expected calibration error from 35.87% to 5.37%. At a 10% target selective risk, the system answers 57.78% of questions with 90.38% accuracy on accepted predictions. "
    "Ablations show a clear contribution of LLM proposals and MCTS, but no statistically significant incremental gain from the GA component alone; three-hop reasoning remains difficult."
)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
p.paragraph_format.line_spacing = 1.25
p.paragraph_format.space_after = Pt(3)
r = p.add_run("Abstract: ")
set_run_font(r, TNR, TNR, 9.5, bold=True)
r = p.add_run(abstract_en)
set_run_font(r, TNR, TNR, 9.5)
p = doc.add_paragraph()
p.paragraph_format.line_spacing = 1.25
p.paragraph_format.space_after = Pt(2)
r = p.add_run("Index Terms: ")
set_run_font(r, TNR, TNR, 9.5, bold=True)
r = p.add_run("knowledge graph question answering; multi-hop reasoning; large language models; Monte Carlo tree search; genetic algorithms; calibration; selective prediction")
set_run_font(r, TNR, TNR, 9.5)

# 1 --------------------------------------------------------------------------
p = h1(doc, "一、背景与目标")
body_par(doc,
    "知识图谱（Knowledge Graph, KG）以“头实体—关系—尾实体”三元组组织事实，具有显式结构、可追溯证据和可计算的查询语义，是符号人工智能的重要知识表示[1]。"
    "知识图谱问答（KGQA）试图把自然语言问题映射为图谱上的实体、关系或逻辑程序，再从图谱中检索答案[2]。"
    "单跳问题往往只需匹配一个关系；真实问题却经常包含多个实体、多个关系以及“执导了某编剧作品的导演”这类嵌套语义。"
    "MetaQA 是此类多跳问答的代表性基准[3]：问题序列中仅给出主题实体与自然语言谓语，系统须预测长度为 1 至 3 的关系路径，并返回该路径到达的全部答案实体。"
)
body_par(doc,
    "这一任务的核心困难不是单纯的语言建模，而是语义组合与证据定位之间的错位。一方面，传统语义解析和图检索方法通过候选子图或结构化表示约束推理，答案精确，却容易受关系词汇多样性与组合泛化能力限制[2,4]。"
    "另一方面，稠密检索以 Bi-Encoder 等方式学习问题和文本的语义相似度，能够跨越词面差异[5]，但“听起来最像问题”的模板不一定能沿真实图谱边到达正确实体，更不等价于答案正确。"
    "近年来，检索增强生成[6]、上下文学习[7]与思维链提示[8]展示了语言模型的语义潜力；Graph 上的 ToG、RoG 等工作也开始让大模型参与图谱推理[9,10]。"
    "然而，大模型仍可能产生与事实不符的幻觉[11]，小参数开源模型在受约束路径规划上尤其容易输出合法格式却错误方向的计划。"
)
body_par(doc,
    "本文的基本立场是：语言模型适合提出假设，图谱适合裁决事实，统计校准适合决定何时相信。围绕这一分工，本文提出面向 MetaQA vanilla 的 HybPath-KGQA 原型，研究语义先验、符号搜索、候选重排和可靠性控制如何协同。"
    "本文关注三个研究问题：（RQ1）在存在方向、重复与跳数错误的情况下，如何把大模型提案转化为对搜索有用而不喧宾夺主的软证据？"
    "（RQ2）语义引导的 MCTS 与遗传搜索在多大程度上改善候选路径，其收益能否被严格的留出实验和消融支持？（RQ3）仅用少量开发集样本，能否将路径得分转化为较可靠的逐题置信度，并在受控风险下作出“回答或拒答”的决策？"
)
body_par(doc, "围绕上述问题，本文的工作和贡献如下。", first_indent=True)
for label, txt in [
    ("（1）可验证的动作空间与语义先验。", "将 9 类关系扩展为 18 个带方向动作，穷举深度不超过 3 的 6,174 条关系路径，并为每一路径构造递归自然语言模板。以 BGE-small-en-v1.5 的问题—模板余弦相似度作为稠密先验，并用开发集诊断得到的深度惩罚 λ=0.02 抑制“模板越长越相似”的偏差。所有答案都由确定的图谱执行产生，不让大模型自由生成答案实体。"),
    ("（2）语义引导的启发式—进化混合搜索。", "以 Qwen2.5-3B-Instruct 的受限 few-shot JSON 规划作为软先验；MCTS 用全路径语义势能预热带动前缀扩展，遗传算法将有效提案与 MCTS 精英作为种子，在前缀—后缀重组、替换/插入/删除变异和锦标赛选择中扩展候选。两类搜索共享一个可执行性约束的路径评估器。"),
    ("（3）逐跳小样本重排与可靠性校准。", "在 270 道开发题上构造按精确答案集聚合的候选簇，用 17 个诊断特征训练逐跳的 L2 逻辑回归重排器；以按题分组、分层的 5 折交叉拟合产生可靠性和拒绝阈值，再只在留出测试集上评估一次。这个统计层显式承认“语义分高不等于答对”。"),
    ("（4）真实可复现实验、诚实消融与可操作原型。", "报告全部 8 个基线与消融、参数自助法置信区间、配对 McNemar 检验、错误与局限；同时给出本地标准库后端与响应式中文前端。需要预先说明的是：本文的增益主要来自 Qwen 提案、MCTS 与逐跳重排，GA 的独立增量在基座上为零、在事后重排分析中也很小且不显著；我们保留这一负面结果，而不把“混合”二字包装成已被证实的算法优越性。"),
]:
    add_bullet(doc, label, txt)

# 2 --------------------------------------------------------------------------
h1(doc, "二、相关技术与工具准备")
h2(doc, "2.1 知识图谱问答与多跳推理")
body_par(doc,
    "语义解析路线把自然语言转化为逻辑形式，再在知识库上执行。Berant 等提出从问答对学习语义解析器，为 Freebase 问答建立经典框架[2]；Zhang 等发布 MetaQA 并给出变分推理模型，为多跳路径学习提供基准[3]。"
    "随着神经方法发展，研究者开始关注可微检索与子图建模：例如子图检索增强方法先定位与问题相关的小图，再在其上推理[4]。这些工作说明，保留结构化候选与执行器是抑制错误事实的有效手段。"
    "MetaQA vanilla 的独特之处在于关系路径事先受控、答案集可能有多个实体，因此适合定量解剖“提案—搜索—重排—校准”各环节；但其模板化语言也意味着结论不能直接外推至开放域。"
)
h2(doc, "2.2 大模型、检索增强与图推理")
body_par(doc,
    "Decoder-only 大模型通过规模化预训练和少量示例即可完成多种任务[7]。思维链提示说明，显式的中间步骤可以促进复杂推理[8]；检索增强生成则将外部证据注入生成过程[6]。"
    "在图谱场景中，Think-on-Graph 让模型动态探索图谱路径[9]，Reasoning on Graphs 学习可解释的图证据检索与推理[10]。这些方法证明了神经语义与符号结构耦合的价值，但也对更大的模型、端到端训练或较昂贵的在线调用有依赖。"
    "本文有意采用较小的 Qwen2.5-3B-Instruct[12]，并只把它当作有限调用预算下的路径提案器，而不是答案生成器或事实裁判。这样既能以单张 RTX 3090 完成全部推理，也能清楚区分大模型语义能力与搜索/校准的贡献。"
)
h2(doc, "2.3 启发式树搜索与遗传算法")
body_par(doc,
    "蒙特卡洛树搜索（MCTS）用选择、扩展与回传在巨大决策树中分配模拟预算，UCT 以经验回报与探索项平衡利用和探索[15]；AlphaZero 等工作把策略先验和值估计引入搜索后展现出强大的启发能力[16]。"
    "在本题中，动作前缀树的每个节点都可由问题主题实体执行到一组中间实体或最终实体；MCTS 的先验并非另一个昂贵训练网络，而是稠密语义势能以及对大模型提案的一致性计数。"
    "遗传算法受生物进化启发，以种群并行、选择、交叉和变异搜索离散结构[17]。路径动作序列很适合作为染色体：交叉可能把一个有效前缀与另一个有效后缀组合成更长的推理链，而随机变异则维持多样性。本文分别实例化 PUCT 版 MCTS 与精英保留遗传搜索，并比较它们作为整体混合系统的实际贡献，而不是假定二者必然互补。"
)
h2(doc, "2.4 幻觉、置信度校准与选择性预测")
body_par(doc,
    "大模型幻觉指生成看似流畅但不符合事实或输入的内容，其来源包括数据、训练目标及推理过程的不确定性[11]。在问答系统中，强制答案由图谱执行器给出可以消除“自由编造实体”的直接路径，但无法消除“选错路径”的风险：一条合法但不符合问题的路径仍会得到确定的错误答案。"
    "因此，不确定性应建模在假设选择层。Guo 等指出现代神经网络的置信度往往过度自信，并系统使用温度缩放与期望校准误差（ECE）评估校准[18]；选择性预测允许模型在低置信时弃权，以 coverage–risk 折衷衡量可靠回答的比例与风险[19]。"
    "本文借鉴这一评价框架：重排器先区分候选，可靠性模型再给出逐题正确概率，阈值只由开发集交叉拟合预测选取，留出测试集不参与任何拟合或选模。"
)
h2(doc, "2.5 模型、数据与工具准备")
body_par(doc,
    "语义编码器采用 BAAI/bge-small-en-v1.5[14]，其设计源于 C-Pack 的通用文本嵌入训练[13]，输出 384 维归一化向量；问题与模板编码后以余弦相似度比较。路径提案器为 Qwen2.5-3B-Instruct[12]，以 bfloat16 加载，生成时采用贪心解码。"
    "实验代码用 Python 3.12 与 PyTorch、Transformers 实现；路径搜索、评分、逻辑回归重排器只使用本地 CPU 与 NumPy，问答计划与模板嵌入在单张 NVIDIA RTX 3090 24 GB 上生成。"
    "系统以单个本地 Python 标准库 HTTP 服务提供 API，并以原生 HTML、CSS 与 JavaScript 渲染无外部前端框架的中文界面。所有实验配置、随机种子与生成的轨迹文件保存在公开仓库，便于逐表复现。"
)
add_table(doc,
    ["数据资源", "规模或来源", "在本研究中的用途"],
    [
        ["知识图谱", "133,582 条三元组；43,234 个实体；9 类关系", "全量用于路径执行与候选验证"],
        ["MetaQA 官方开发集", "1/2/3-hop：9,992 / 14,872 / 14,274 题", "按跳分层的校准集、试跑集来源"],
        ["MetaQA 官方测试集", "1/2/3-hop：9,947 / 14,872 / 14,274 题", "留出 360 题的抽样来源，不参与调参"],
        ["校准集（dev）", "270 题：每跳 90 题，分层均匀无放回抽样", "深度先验诊断、重排器训练、交叉拟合与阈值选择"],
        ["提示试跑集（dev）", "18 题：每跳 6 题，与校准集不重叠", "仅用于提示格式与解析冒烟比较，不计入最终指标"],
        ["留出测试集（test）", "360 题：每跳 120 题，分层均匀无放回抽样", "冻结配置后的一次性最终评估"],
    ], [3.0, 6.15, 6.7],
    "表 1　MetaQA vanilla 知识图谱、问答数据与本文划分",
    note="注：抽样随机种子为 20261219；所用问答集来自 MetaQA 官方划分[3]。知识图谱平均无向度为 6.233。",
    font_size=8.4)

# 3 --------------------------------------------------------------------------
h1(doc, "三、算法设计与实现")
h2(doc, "3.1 任务形式化与带方向的路径动作")
body_par(doc,
    "给定知识图谱 G=(E,R,T)，其中 E 为实体集、R 为关系集、T⊆E×R×E 为三元组集。问题 q 形如“who are the actors of the screenwriter [e₀]”，方括号内为主题实体 e₀；金标准答案 A* 是 E 的一个子集。"
    "对于关系 r，定义正向动作 r+ 表示由头实体沿 r 到尾实体，反向动作 r− 表示由尾实体沿同一关系指向头实体。于是动作空间大小为 |A|=2|R|=18，路径是动作的有序序列："
)
equation(doc, "π = (a₁, …, a_d)，  aᵢ = rᵢ^σ ∈ A，  σ∈{+,−}，  1≤d≤3", 1)
body_par(doc,
    "定义 E(π)=execute_G(e₀,π)∖{e₀} 为从 e₀ 执行动作序列所到达的实体集，并排除可能经反向边或复合环路回到的主题实体本身，以与 MetaQA 金标准口径一致。若 E(π)≠∅ 则路径可执行。"
    "需要强调，带方向动作比只选择 9 个关系更贴近图谱查询：例如问“编剧还写过哪些电影”应使用 written_by−，而问“谁写了这部电影”才使用 written_by+。深度不超过 3 的全路径数为"
)
equation(doc, "|Π≤3| = Σ(d=1…3) 18^d = 18 + 324 + 5,832 = 6,174", 2)
body_par(doc,
    "这一空间既大到穷举全部自然语言计划不现实，又小到可以把每个关系路径模板当作离散动作串处理，便于进行受控的候选与消融分析。路径长度 d=1/2/3 已知作为问题的跳数层；校准与重排均以层为条件，但不把测试题跳数用于作弊式硬约束，搜索本身仍允许任意合法深度。"
)
h2(doc, "3.2 BGE 模板语义先验与深度校准")
body_par(doc,
    "对每条路径 π，利用关系短语模板递归构造英文描述 T(π)。例如 directed_by+ 对应“the director of the topic entity”，written_by− 对应“the movies written by the topic entity”，"
    "两个动作 written_by−、starred_actors+ 组合为“the actors who starred in the movies written by the topic entity”，而 directed_by+、directed_by−、in_language+ 组合为“the language of the movies directed by the director of the topic entity”。"
    "记问题 q 与模板 t 的 BGE 归一化句向量为 h_q 与 h_t（由同一个编码器得到），原始语义分为"
)
equation(doc, "s_raw(π) = cos(h_q, h_T(π)) = h_qᵀ h_T(π)", 3)
body_par(doc,
    "直接在 6,174 条模板中按 s_raw 排序并选语义最高者并不等于检索正确路径。开发集诊断发现，较长的复合模板包含更多与问句相同的实词，余弦相似度存在随路径长度上升的系统偏差；原始稠密检索还常选择带关系回路的冗余模式（如 r+、r−、r+），其答案往往是原答案的超集。"
    "为此，本文给长度施加线性简单性惩罚，得到搜索和基座评分实际使用的校准语义势能："
)
equation(doc, "s_λ(π) = s_raw(π) − λ·|π|，  λ = 0.02", 4)
body_par(doc,
    "λ 是在校准集 270 题上仅作开发诊断时从若干候选值中固定的，未在测试集上调整。消融前的校准集诊断显示，原始语义 top-1 的 EM 约 27.8%，加惩罚后简单稠密检索可到 45.9%（该数值是开发集探索记录，不作为最终结果；正式数据见第四节）。这说明深度校准先验本身已强于原始相似度，但也仍远非可靠答案判据。"
)
h2(doc, "3.3 Qwen 受约束路径提案")
body_par(doc,
    "给定问题 q，构造包含系统指令与 4 个合成少样本示例的聊天提示。示例说明正反方向约定、1 至 3 步组合方式与 JSON 输出格式，全部为手工构造，不取自评测问题。模型被要求输出最多 4 条合法动作序列，不输出答案实体；生成采用确定性贪心、每批 6 题、最大生成 160 个新 token。"
    "解析器容忍代码块、嵌入 JSON、字符串或对象格式的动作列表，并对动作名、方向符号、深度和数量进行严格校验；重复路径去重，非法计划记录为拒绝而非进入图谱查询。"
    "提示的简短版本 legacy_v1 在开发试跑中比加入“主题实体可用动作剖面”的长提示更稳定：后者虽提供了合法邻接信息，却使 3B 模型产生重复提示尾部、输出计划数减少且精确路径命中变差，因此最终实验统一采用 legacy_v1。"
    "这一选择只依据开发试跑，不依据测试反馈。对最终测试集 360 题，模型解析并产生至少一条合法计划的比例为 91.39%（329/360），平均有效计划数为 2.033；但仅使用其 top-1 计划执行时端到端 EM 仅 24.17%，三跳更低至 0.83%。这直接说明：3B 模型足够充当“提议者”，却远不足以充当可靠规划器，需要后续搜索与验证。"
)
h2(doc, "3.4 语义引导的蒙特卡洛树搜索")
body_par(doc,
    "MCTS 在动作前缀树中搜索。节点 u=(a₁,…,a_k) 代表从主题实体执行前缀后的部分路径；每扩展一条边 a 就得到子节点 u·a。对每个前缀预计算其所有完整延伸的校准语义势能上界："
)
equation(doc, "V(u) = max { s_λ(π) : π∈Π≤3，u 是 π 的前缀 }", 5)
body_par(doc,
    "设 c(u·a) 为有效 Qwen 提案经过前缀 u·a 的次数，则可用动作 a∈A(u) 的先验概率为"
)
equation(doc, "p(a|u) = softmax_a [ V(u·a)/τ + α·c(u·a) ]，  τ=0.05，α=0.35", 6)
body_par(doc,
    "τ 越小则先验越集中于高语义势能分支；α 使语言模型多次支持的路径片段得到额外信任，但不会推翻图中可执行性。搜索按 PUCT 准则在利用与探索间选择子节点："
)
equation(doc, "PUCT(u,a) = Q(u·a) + c_puct·p(a|u)·sqrt(ln N(u)) / (1 + N(u·a))，  c_puct=1.25", 7)
body_par(doc,
    "其中 Q(v)=W(v)/N(v) 为累计回报均值。一次模拟从未展开且先验最高的动作进入，直到到达深度 3 或走至死端；随后计算叶节点路径的奖励并沿访问链回传。"
    "奖励依赖路径评估器 g(π)（下一小节给出）：可执行路径的奖励为 max(0,g(π))，不可执行或到达死端的路径为零。"
    "每次模拟只扩展一个节点，共设 120 次模拟；所有实际访问并执行过的路径进入档案作为候选。由此，语义势能提供全局方向，LLM 计数提供局部偏好，PUCT 的探索项避免只盯住语义最高但可能不可执行的路径。"
)
h2(doc, "3.5 知识引导的遗传路径搜索")
body_par(doc,
    "遗传搜索直接在动作序列空间中维护一个大小为 36 的种群，运行 16 代。为保证进化不是从噪声起步，初始种群由四类种子去重组合：（i）通过格式校验的 Qwen 提案；（ii）若本次方法包含 MCTS，则加入 MCTS 档案中按 g 分数排序的前 10 条路径；（iii）全模板库中校准语义分最高的前 18 条模板；（iv）按深度权重 1:2:3-hop = 2:4:5 抽取的随机动作序列。后两类使无 LLM 的消融也可以在有意义的结构空间中搜索。"
)
body_par(doc,
    "每个染色体的适应度为 f(π)=g(π) 若 E(π)≠∅，否则 g(π)−1.5；不可执行路径的额外惩罚推动种群远离只在词面上相似、却无法在图上走通的序列。每代先保留最优的 4 个精英，再通过 3 元锦标赛选择亲本。"
    "以概率 0.75 进行前缀—后缀交叉：若父路径 p₁ 长度至少为 2，随机取切点 cut₁∈[1,|p₁|−1] 与 cut₂∈[0,|p₂|−1]，生成 child = p₁[:cut₁] ⊕ p₂[cut₂:] 并截断至长度 3，长度为 0 时退化为 p₁。该操作允许把 MCTS/LLM 的有效首段与另一个有效尾段重新拼成多跳链。"
    "每个子代以概率 0.35 变异，操作依权重 6:2:2 从替换一个动作、在未满 3 时插入一个动作、长度大于 1 时删除一个动作中抽取。随机数种子固定为 2027（MCTS 为 2026），所有评估路径被缓存并计入候选档案，保证报告的平均候选数可复现。"
)
h2(doc, "3.6 共享路径评分器与答案集聚类")
body_par(doc,
    "候选路径 π 的基座质量分定义为"
)
equation(doc, "g(π)= s_λ(π) + 0.75·I[π∈Π_Q] + 0.20·soft(π,Π_Q) + 0.10·I[E(π)≠∅] + 0.0·log(1+|E(π)|)", 8)
body_par(doc,
    "其中 Π_Q 为有效 Qwen 规划集合；I[π∈Π_Q] 是精确匹配指示，soft(π,Π_Q)=max_{p∈Π_Q} SequenceMatcher(π,p) 是动作序列与提案的最大软重合度。没有有效计划时后两种规划项为零。"
    "可执行性加 0.10 区分“图上存在该路径的结局”与空结果。我们曾在开发诊断中试验过给 |E(π)| 正基数奖励，但发现它会偏好答案集异常宽泛的冗余路径，最终将权重固定为 0；该设计选择在见到测试数据前已冻结。"
)
body_par(doc,
    "多条不同路径可能到达完全相同的答案集，这是图谱查询的正常现象，也提供了路径间相互印证的证据。将所有可执行候选按精确答案集 C=E(π) 分组为答案簇，簇的基座得分为"
)
equation(doc, "G(C) = max_{π: E(π)=C} g(π) + 0.025·log(1 + |{π: E(π)=C}| − 1)", 9)
body_par(doc,
    "式（9）第二项只对独立路径的汇聚给予极小奖励，不会让数量压过语义质量。系统取基座 G(C) 最高的簇为假设，并同时记录：与第二名不同答案簇的间隔、top-10 路径对首选簇的共识比例、校准语义 runner-up gap、答案数对数、簇数对数、路径支持度、提案精确命中、平均跳数和首选路径深度等诊断。"
    "注意，这里的答案簇才是重排与校准的基本单位；直接让路径投票或对答案实体投票会让多路径覆盖的宽泛答案集获得不当优势。"
)
h2(doc, "3.7 逐跳小样本候选重排器")
body_par(doc,
    "基座 g 是为搜索设计的启发式分数，而不是经过概率训练的排序目标。为更直接地优化“哪个候选簇等于金标准答案集”，对每个问题先按 G(C) 保留 top-32 个候选簇（记为假设池），再提取 17 维特征："
    "（a）基础分数与间隔：base_cluster_score、base_g_top、sem_cal_top、sem_raw_top；（b）深度形态：depth_top、depth_min、depth_span；（c）语言模型一致性：plan_exact_any、plan_rank_best、plan_soft_best、plan_answer_support、plan_first_action_support、plan_depth_support；"
    "（d）答案结构：log_answer_count、log_support、action_diversity、single_answer，以及该簇最高路径的动作序列与提案软重合。其标签为“候选簇的答案集与金标准完全相等”。"
)
body_par(doc,
    "如果跨跳共享一个逻辑回归模型，大量简单的单跳正例会主导参数，三跳候选的排序显著退化。因此本文采用 HopwiseReranker：对跳数 h∈{1,2,3} 分别训练标准化后的 L2 正则逻辑回归："
)
equation(doc, "P(y=1 | x,h) = sigmoid( b_h + w_hᵀ (x−μ_h)/σ_h )", 10)
body_par(doc,
    "其中 μ_h、σ_h 为该跳训练折的特征均值与标准差。候选级配对在 270 道校准题上共 5,585 个（1/2/3-hop 分别 2,007、1,353、2,225 个），正例 220 个（分别 87、90、43 个）。"
    "用按题分组、按跳分层的 5 折交叉验证，从 L2∈{0.3,1,3,10} 中选择并固定 10；交叉拟合预测不参与自身的参数拟合。最终模型在全部 270 题上重新拟合后冻结，用于测试时，重排分数只决定 top-32 候选簇中的排序。"
    "交叉验证的 top-1 EM 为 69.26%（1/2/3-hop 分别 94.44%、77.78%、35.56%），用来选择设计而非报告测试结果。"
)
body_par(doc,
    "需要严格区分“重排正确率”和“最终置信度”：重排概率是给定候选簇相对排序的二元逻辑分；它经过可靠性校准后才作为系统对“当前最终答案是否完全正确”的逐题置信度。两个模型都在开发集上拟合，但前者以候选（题—答案集）为单位，后者以最终题为单位并引入重排边际、熵与基座间隔等其他特征。"
)
h2(doc, "3.8 置信度校准与选择性回答")
body_par(doc,
    "仅看最高的重排分数仍可能过度自信。本文为每个最终题构造 17 维可靠性向量：原始 12 项为 g_top、g_margin、sem_top、plan_exact_top、sem_runner_gap、consensus_top10、log_cardinality、num_clusters_log、raw_posterior、support_log、path_depth、no_evidence；再加入选中簇的 rerank_score、rerank_margin、rerank_entropy_top10、base_g_selected、plan_answer_support_selected。"
    "其中 raw_posterior 是候选簇分数在温度 0.15 下的 softmax，作为一个未校准的对比基线，而不是最终置信度。可靠性模型仍为标准化的 L2 正则逻辑回归（惩罚 1.0），以开发集 5 折交叉拟合所得重排特征训练并预测，使每个开发题的概率都来自未见过该题的模型。"
)
body_par(doc,
    "在交叉拟合的开发预测上，以“接受答案中错误比例不超过 10%，并尽量提高覆盖率”为准则选择概率阈值 τ*：仅当最终答案的校准置信度 p≥τ* 时回答，否则返回无承诺的“证据不足，建议人工复核或暂缓作答”。"
    "阈值由开发集交叉拟合预测固定为 τ*=0.7018048792808617，之后保持冻结并应用于留出测试。测试时同时报告 ECE、Brier 分数、负对数似然（NLL）与风险—覆盖曲线；校准指标不参与模型或阈值的再选择。"
)
h2(doc, "3.9 系统结构、离线证据回放与演示")
body_par(doc,
    "HybPath-KGQA 的后端由模块化 Python 包实现：schema 定义动作和语言模板，kg 构造带方向索引的知识图谱与执行器，semantic 负责 BGE 编码与模板银行，scoring 实现路径评估与聚类，search 实现 MCTS 与 GA，planner 执行受约束提案和解析，rerank/calibrate 分别实现逐跳重排与可靠性层，pipeline 将各方法组装为可重复调用的八个配置。"
    "前端是零框架的单页中文研究台：左侧可以选择留出测试中的四条示例轨迹，右侧显示“证据充分·可以回答”或“低置信·建议拒答”、校准置信度环、逐跳证据路径、候选答案及其独立正确概率、Qwen 原始提案和可审计轨迹编号。"
    "后端 HTTP 接口包括 GET /api/health、GET /api/examples、POST /api/query 与静态资源。为保证答辩演示的确定性，演示模式明确标注为“离线证据回放·真实留出轨迹”：它通过 build_demo_cache.py 从真实测试输出和冻结可靠性模型构建缓存，不连接 GPU 实时生成，也不声称是实时推理。教学演示视频以 1440×900、25 fps 录制并配有中文旁白与字幕，时长约 52.6 秒，包含单跳、两跳、三跳与主动拒答四个案例。"
)
add_figure(doc, FIG / "fig1_architecture.png", 15.6,
           "图 1　HybPath-KGQA 的语义先验、混合搜索与验证校准总览")
body_par(doc,
    "图 1 给出端到端数据流。左侧 Qwen 与 BGE 分别提供离散提案和连续势能；二者在中间以“共享路径评估器”相连，MCTS 和 GA 交换精英种子并共享执行缓存；右侧按精确答案集团队、逐跳重排，最终由校准器决定返回答案还是暂缓。图中的 Qwen 与 BGE 都在开发/测试题上离线运行，演示界面的证据则来自这一完整过程的固定留出轨迹。"
)

# 4 --------------------------------------------------------------------------
h1(doc, "四、测试结果与分析")
h2(doc, "4.1 实验设置与评价指标")
body_par(doc,
    "全部正式测试使用 360 道留出 MetaQA vanilla 问题，每跳恰有 120 道；校准 270 道与试跑 18 道均来自官方 dev，测试 360 道只来自官方 test。除答案集聚合、搜索与重排外，方法不使用测试金标准、不使用测试题进行早停、特征选择或阈值训练。所有基线与完整方法共享相同的官方测试问题与同一套有效 Qwen 计划文件，以保证消融差异只来自所移除的模块。"
)
body_par(doc,
    "对预测答案集合 P 与金标准集合 A*，精确匹配定义为 EM=1[P=A*]，答案集 F1=2|P∩A*|/(|P|+|A*|)（双方均为空时约定为0，但本实验无此情况）。总体指标是题级宏平均；另分 1/2/3-hop 报告。覆盖率 coverage=|{i:P_i≠∅}|/N 衡量系统给出非空答案的比例，拒答率 abstention=1−coverage。"
    "为解剖搜索瓶颈，还定义候选池精确召回率 candidate_exact_recall：在重排前实际评估过的可执行路径中，是否存在答案集恰等于 A* 的路径。它是该候选池“若出现完美排序器”的上界诊断，不等价于精确匹配；正文一律明确区分二者。"
)
body_par(doc,
    "统计方面，对每个方法的 EM 与 F1 采用按跳分层的配对自助法（2,000 次重采样）给出 95% 百分位置信区间[20]；对方法间题级正确/错误配对采用精确双侧 McNemar 检验[21]，并同时报告不一致对的个数和自助法差值区间。主分析中的假设比较未经多重性校正，因此消融 p 值仅作描述性证据，不将边缘显著夸大为强结论。"
)
add_table(doc,
    ["阶段 / 模块", "关键设置", "作用"],
    [
        ["动作与模板", "9 关系 × 2 方向 = 18 动作；最大深度 3；共 6,174 个模板", "约束搜索空间与语义模板库"],
        ["BGE 语义势能", "bge-small-en-v1.5；余弦相似度；深度惩罚 λ=0.02", "稠密先验与 MCTS 势能 V(u)"],
        ["Qwen 规划", "Qwen2.5-3B-Instruct，bfloat16，贪心；legacy_v1 四示例提示；最多 4 个计划，max_new_tokens=160", "受约束路径提案；不生成答案"],
        ["MCTS", "120 次模拟；c_puct=1.25；τ=0.05；α=0.35；随机种子 2026", "以前缀势能加 LLM 计数为 PUCT 先验"],
        ["GA", "种群36；16代；精英4；锦标赛3；交叉率0.75；变异率0.35；不可执行惩罚1.5；种子2027", "前缀—后缀重组与合法动作变异"],
        ["基座评分", "w_sem=1.0；w_plan_exact=0.75；w_plan_soft=0.20；w_exec=0.10；w_card=0；聚类支持奖0.025", "共享路径质量与答案簇分数"],
        ["逐跳重排器", "top-32 簇；17 特征；每跳标准化 L2 逻辑回归；5 折 CV 选 L2=10；候选对5585、正例220", "开发集拟合的候选答案集重排"],
        ["可靠性与拒绝", "17 维题级向量；L2=1.0；交叉拟合开发概率；目标风险10%；阈值τ*=0.701805", "逐题正确概率与选择性回答"],
    ], [2.55, 8.55, 4.75],
    "表 2　HybPath-KGQA 的关键实验设置与模块职责",
    note="注：配置详见仓库 src/hyppath 与 scripts/；表中数值为最终冻结配置。",
    font_size=8.15)

h2(doc, "4.2 总体性能与消融")
body_par(doc,
    "表 3 汇总最终留出测试的 8 个基线与消融、未重排的完整基座以及加入逐跳重排后的完整方法。为避免读者只看“完整方法最后一行”的直觉偏差，我们同时列出 EM、集合 F1、各跳 EM 与候选池精确召回率。"
)
rows = [
    ["Dense-BGE top-1 [5]", "47.78", "55.44", "52.50", "68.33", "22.50", "—"],
    ["仅 Qwen 规划（top-1）", "24.17", "26.65", "46.67", "25.00", "0.83", "—"],
    ["MCTS-BGE（无语义提案先验）", "45.00", "52.29", "50.00", "58.33", "26.67", "84.44"],
    ["GA-BGE（无语义提案先验）", "40.83", "47.44", "54.17", "55.83", "12.50", "75.00"],
    ["混合，去 Qwen（MCTS+GA）", "43.89", "51.41", "52.50", "52.50", "26.67", "84.72"],
    ["混合，去 MCTS（Qwen+GA）", "54.72", "63.65", "68.33", "69.17", "26.67", "77.78"],
    ["混合，去 GA（Qwen+MCTS）", "57.50", "67.28", "65.00", "70.83", "36.67", "84.44"],
    ["HybPath 基座（完整，未重排）", "57.50", "67.34", "67.50", "69.17", "35.83", "84.72"],
    ["HybPath 完整方法（逐跳重排，本文主方法）", "69.44", "79.46", "91.67", "80.83", "35.83", "84.72"],
]
add_table(doc,
    ["方法（均为真实测试结果）", "EM/%", "F1/%", "1-hop/%", "2-hop/%", "3-hop/%", "候选精确召回/%"],
    rows, [5.05, 1.62, 1.62, 1.75, 1.75, 1.75, 2.3],
    "表 3　留出测试集（N=360，每跳120）总体性能与深度分解",
    note="注：EM/F1 为三个跳层的题级宏平均；候选精确召回率统计重排前实际评估过的全部路径中是否存在金标准答案集。Dense-BGE 与仅 Qwen 为端到端预测基线，不构成统一的多候选池，故以“—”表示不适用。完整方法的候选池与未重排基座相同；F1 的小数舍入可能产生±0.01个百分点误差。",
    font_size=8.0, header_size=8.0)
body_par(doc,
    "第一，单靠任一神经组件都不足以解决多跳问答。BGE 稠密检索 top-1 的 EM 为 47.78%，说明深度校准的语义检索是强基线；仅 Qwen 规划的 EM 为 24.17%，尽管解析得到合法计划的题占 91.39%，其合法计划很多方向或跳数错误，三跳端到端仅 1/120 正确。用强语义检索直接替代 3B 模型的自由路径预测，在当前设定下反而更准。第二，搜索机制能把正确候选纳入答案池：MCTS-BGE 的候选精确召回率为 84.44%，但最终选对仅 45.00%，表明“pool 里有正确答案”与“排序器选对”之间仍有明显鸿沟；GA-BGE 召回 75.00%、EM 40.83%，未显示优于 MCTS。"
)
body_par(doc,
    "第三，Qwen 提案作为软先验与 MCTS 结合时出现最有意义的基座提升。完整未重排基座的 EM 为 57.50%、F1 为 67.34%，比 Dense-BGE 高 9.72 个百分点；去 Qwen 去重排后 EM 43.89%，下降 13.61 个百分点，说明有效提案的方向/结构信息可以引导树搜索，而不是让模型直接作答。去掉 MCTS 后基座 EM 为 54.72%，下降 2.78 个百分点；在加入重排后差异更明显（见表 4 的事后分析）。然而去掉 GA 的基座 EM 仍为 57.50%、F1 67.28%，与完整基座仅差 0.06 个百分点 F1，说明当前搜索空间中 GA 的边际贡献很弱；虽然完整基座的答案池比去 MCTS 更广，但增益并不能归因于 GA。"
)
body_par(doc,
    "第四，本文完整方法在基座候选池之上加入逐跳重排后，EM 从 57.50% 提升到 69.44%，F1 从 67.34% 提升到 79.46%，在每跳 120 题上分别达到 91.67%、80.83% 和 35.83%。提升一方面来自单跳强先验被更恰当地排序，另一方面源于重排器学会利用开发集上“语义分—深度—提案一致性—答案集支持”的小样本统计关系。需要克制解读：三跳 EM 与未重排基座相同（35.83%），说明校准统计层并未修复三跳的根本语义障碍；完整方法也不是对官方全量测试或其它数据集的 SOTA 声明。"
)
h2(doc, "4.3 逐跳表现、候选上限与统计显著性")
add_figure(doc, FIG / "fig2_overall.png", 14.8,
           "图 2　留出测试集上代表性方法的 EM 与集合 F1 对比（n=360）", "数据来源：本节实验输出")
body_par(doc,
    "图 2 把代表性方法放在同一尺度上比较。完整方法的相对优势在 F1 上同样成立，且集合 F1 的增益（+12.12 个百分点相对基座）说明它并非只提升了一小部分题的精确命中。图 3 按推理深度分解，可以更直观地看到三跳瓶颈：Dense-BGE 的三跳 EM 只有 22.50%，完整方法为 35.83%，比稠密检索高 13.33 个百分点，但与前两跳相比仍有很大差距。"
)
add_figure(doc, FIG / "fig3_hopwise.png", 14.8,
           "图 3　不同推理深度的精确匹配率：单跳较高，三跳仍是瓶颈", "数据来源：表 3 同批测试轨迹")
body_par(doc,
    "候选池为理解上限提供了直接证据。完整方法实际评估路径的平均候选簇数（按答案集计）约 252.29 个，虽宽于平均 24.52 个候选簇的 Qwen+MCTS 去 GA 变体，但并未自动带来更高 EM。逐跳来看，重排所用的 top-32 基座候选簇对金标准答案集的覆盖率在 1-hop 为 95.00%、2-hop 为 100.00%、3-hop 仅为 58.33%（总体 84.44%）；完整候选池的精确召回率总体为 84.72%。"
    "这意味着三跳首先就是候选发现问题：即使有完美选择器，在截断后的重排池上界也只有 58.33%；其次还有排序误差，最终 35.83% 与 58.33% 之间仍有 22.5 个百分点的差距。对单、两跳，池覆盖率已接近饱和，故排序与概率校准是主要战场。"
)
comp_rows = [
    ["重排后完整方法 − 未重排完整基座（主分析）", "+11.94", "[+7.78, +16.11]", "11 / 54", "6.03×10⁻⁸"],
    ["未重排完整 − Dense-BGE top-1（主分析）", "+9.72", "[+4.17, +15.28]", "39 / 74", "1.28×10⁻³"],
    ["未重排完整 − 去 Qwen 基座", "+13.61", "[+7.78, +19.44]", "35 / 84", "8.18×10⁻⁶"],
    ["未重排完整 − 去 MCTS 基座", "+2.78", "[+0.56, +5.00]", "4 / 14", "0.0309"],
    ["未重排完整 − 去 GA 基座", "0.00", "[−1.39, +1.39]", "3 / 3", "1.000"],
    ["重排后完整 − 重排后去 MCTS（事后）", "+3.06", "[+1.11, +5.28]", "2 / 13", "0.00739"],
    ["重排后完整 − 重排后去 GA（事后）", "+0.56", "[−0.56, +1.67]", "1 / 3", "0.625"],
]
add_table(doc,
    ["配对比较（前者 − 后者）", "ΔEM/pp", "分层自助法95%CI", "前者独对/后者独对", "McNemar双侧p"],
    comp_rows, [6.2, 1.4, 3.15, 2.35, 2.3],
    "表 4　题级精确匹配的配对比较与统计检验（n=360）",
    note="注：“前者独对/后者独对”为两种方法正确性不一致的题数；“事后”表示将开发集拟合的同一重排器应用于两个候选池的诊断性比较，不参与主方法选型。p 值未作多重比较校正，宜结合效应量与置信区间解读。",
    font_size=8.05, header_size=8.0)
body_par(doc,
    "表 4 给出效应量、区间和配对检验的完整视图。重排器相对基座净增 43 道正确题（后者独对54、前者独对11），ΔEM=+11.94 个百分点，自助法 95% CI 为 [+7.78,+16.11]，McNemar 精确双侧 p=6.03×10⁻⁸，是本文最稳健的改进。完整基座相对 Dense-BGE 的 +9.72 个百分点也达到显著（p=1.28×10⁻³）。"
    "Qwen 软先验的移除造成 −13.61 个百分点且 p<10⁻⁵，在当前消融中证据较强；移除 MCTS 为 −2.78 个百分点、区间仅略高于 0（p=0.0309），属于边缘证据。移除 GA 的基座差为 0.00、p=1.000，明确不支持“GA 带来显著增益”。"
)
body_par(doc,
    "我们进一步在同一开发集训练的重排器下检查各候选池的排序上界（严格说属事后机制分析）：将同一重排器分别用于 MCTS-BGE、GA-BGE、去 Qwen、去 MCTS、去 GA 与完整候选池，其 EM 分别为 48.89%、48.33%、52.22%、66.39%、68.89% 和 69.44%（其余为已报告的主结果）。重排不仅对完整池有效，也能提升较弱的池，尤其单跳；但在重排条件下完整对去 GA 仅 +0.56 个百分点（p=0.625），差异不显著；完整对去 MCTS +3.06 个百分点（p=0.00739）提示两者组合有小幅互补。由于这些比较是事后探索，不能替代预先冻结的基座消融，也不宜作为结构贡献的唯一证据。"
)
h2(doc, "4.4 置信度校准与选择性回答")
body_par(doc,
    "对最终完整方法的逐题校准置信度，我们在开发集上用 5 折交叉拟合训练并验证可靠性模型：270 道开发题 OOF 的 ECE 为 5.48%、Brier 0.1419、NLL 0.4358，准确率 69.26%。开发集回放所选阈值 τ*=0.7018 对应覆盖 156/270=57.78%、选择性风险 9.615%，这正是预设的目标——在约 10% 的错误率预算下尽可能多回答。测试集完全不重新选阈值。"
)
add_table(doc,
    ["指标", "校准前：基座 softmax 概率", "校准后：逐题可靠性概率", "测试集含义"],
    [
        ["准确率 / EM", "69.44%", "69.44%", "重排排序不变，故判别能力相同"],
        ["平均置信度", "39.70%", "69.07%", "校准后与实际正确率接近"],
        ["ECE↓（等频10箱）", "35.87%", "5.37%", "主校准误差显著降低"],
        ["Brier↓", "0.3442", "0.1355", "概率预测均方误差降低"],
        ["NLL↓", "0.9632", "0.4105", "对数损失降低"],
    ], [3.0, 4.05, 4.15, 4.65],
    "表 5　完整方法在留出测试集上的概率质量（n=360）",
    note="注：校准前基线是基座候选簇得分在温度0.15下的softmax，其均值偏低。ECE为按预测概率等频10箱的期望校准误差；箭头↓表示越低越好。",
    font_size=8.45)
body_par(doc,
    "表 5 显示，校准前软最大输出的平均置信度仅 39.70%，远低于实际准确率 69.44%，ECE 35.87%；可靠性层把它校准到平均 69.07%、ECE 5.37%，Brier 与 NLL 也大幅下降。这里的“校准”不是提高准确率——任何单调变换都不改变排序——而是把某个分数转换成解释为“答对概率”的更可信标尺，使后续拒答规则具有可操作的统计意义。"
)
add_figure(doc, FIG / "fig4_reliability.png", 15.35,
           "图 4　完整方法的可靠性图（a）与风险—覆盖曲线（b）", "数据来源：冻结模型在留出测试集的一次性评估")
body_par(doc,
    "图 4(a) 中校准前的橙线大幅偏离完美对角线，校准后的绿点整体更贴近对角线；各跳 ECE 分别为 4.61%、10.29%、12.12%，两跳与三跳仍存在一定过度或不足自信。图 4(b) 的风险—覆盖曲线按置信度降序逐题计算；排序质量由 AUROC=0.868、AURC=0.0974 概括。在覆盖率 25%、50%、60% 时，选择性风险分别为 2.22%、6.11%、10.19%；阈值工作点（实心点）位于覆盖 57.78%、风险约 9.6% 处。"
)
sel_rows = [
    ["总体", "360", "57.78%（208/360）", "90.38%", "9.62%", "52.22%", "5.37%"],
    ["1-hop", "120", "92.50%（111/120）", "96.40%", "3.60%", "89.17%", "4.61%"],
    ["2-hop", "120", "67.50%（81/120）", "87.65%", "12.35%", "59.17%", "10.29%"],
    ["3-hop", "120", "13.33%（16/120）", "62.50%", "37.50%", "8.33%", "12.12%"],
]
add_table(doc,
    ["子集", "n", "覆盖率（接受题数/n）", "接受题准确率", "选择性风险", "选择性EM（全部）", "ECE"],
    sel_rows, [1.45, 1.05, 3.75, 2.2, 1.9, 2.3, 1.5],
    "表 6　开发集阈值 τ*=0.701805 下的选择性回答（测试集，不重调）",
    note="注：接受题准确率=接受且正确/接受；选择性EM=接受且正确/该子集全部题，因此低覆盖时远小于接受题准确率；选择性风险=1−接受题准确率。开发集 OOF 的覆盖率57.78%、选择性风险9.62%。",
    font_size=8.05, header_size=8.0)
body_par(doc,
    "表 6 报告同一冻结阈值作用于测试题的结果：总体接受 208/360=57.78%，这些回答中 188/208 完全正确（90.38%），风险 9.62% 略低于 10% 的目标，对应选择性 EM 52.22%（因为其余题虽然可能被判对也被弃答）。与此同时，360 题中有 62 道原本正确的题低于阈值而被错误拒答，157 道错误题被拒答，仍有 20 道错误题得到较高置信度而被接受——置信度不是正确性的证明。分跳看，阈值对单跳接受率92.5%、接受准确率96.40%，对两跳接受率67.5%、准确率87.65%；三跳仅接受13.33%且其中准确率仅62.50%、风险高达37.50%。这说明全局ECE良好并不保证每个深度子群都同样安全，实际部署至少应对三跳进行更强回收、增加证据或直接转人工。"
)
h2(doc, "4.5 案例分析、系统界面与错误来源")
body_par(doc,
    "真实留出轨迹能帮助理解数字背后的机制。以下案例均来自 artifacts/runs/final/test_hyb_full_calibrated.jsonl 与由它生成的离线回放缓存，未经改写："
)
for label, txt in [
    ("成功·单跳。", "问题“who are the actors in [Circumstance]”对应 starred_actors+，路径一步到达3个演员实体，校准置信度约99.20%，超过阈值而回答；候选池中的其他答案簇重排分数低于首选。单跳关系方向语义较直接，完整方法 EM 达91.67%。"),
    ("成功·两跳。", "问题“who are the actors of the screenwriter [Alison Nisselle]”由 written_by− 从编剧走到其作品，再以 starred_actors+ 到演员，返回 Hugo Weaving 与 Xavier Samuel，校准置信度约98.68%。该路径与 Qwen 提案完全一致，说明当小模型给出正确结构时，BGE与重排能将其稳定保留。"),
    ("成功·搜索补全三跳。", "问题询问“由 [The Last King of Scotland] 的导演所执导电影的主要语言”。Qwen 的三条提案均为两步（如 directed_by+、in_language+），缺少“回到同导演其它作品”的关键反向步，因而本身不能得到金标准 English。MCTS/GA 在这一先验基础上搜索到 directed_by+、directed_by−、in_language+ 的三步路径，经 KG 执行与重排后返回 English，置信度约94.24%。这个案例展示了语义先验不完美时，搜索仍可能通过合法动作组合补全证据。"),
    ("拒答·三跳错误。", "对 [Jack-Jack Attack]，系统首选的 written_by+、directed_by− 返回 Ratatouille、The Incredibles、The Iron Giant（作品），而金标准是导演 Brad Bird、Jan Pinkava。最终置信度仅约9.45%，明显低于0.7018，因此界面显示“低置信·建议拒答”，三候选仅标为“TOP CANDIDATE · NOT ENDORSED”，不作为已背书答案呈现。此例说明概念单位混淆（电影作品 vs 导演）在三跳仍常见，校准层至少能拦截其中一部分。"),
]:
    add_bullet(doc, label, txt)
body_par(doc,
    "图 5 是系统在无头 Microsoft Edge 中真实渲染的首屏截图：左侧为可点击的四条留出轨迹，右侧可见主题 Circumstance 的三个答案、置信环、带中间实体计数的证据路径、TOP-3 候选的独立校准正确率与 Qwen 计划列表。页面上方的 133,582、6,174、69.4%、5.4% 分别来自固定知识图谱统计、动作空间大小、测试 EM 与测试 ECE。界面全部由真实后端 API 返回数据，已用脚本检查控制台无错误、无水平溢出。"
)
add_figure(doc, SHOT / "ui_1.png", 15.35,
           "图 5　HybPath-KGQA 前后端演示界面（离线回放真实留出轨迹的首屏）", "数据来源：本地系统实测截图")
body_par(doc,
    "错误来源可归纳为三类。其一是深度组合与方向错误：3B模型在三跳测试上的端到端 EM 仅0.83%，即使给出多候选也少有命中，搜索虽扩大候选池，三跳 top-32 重排池覆盖仍只58.33%。其二是检索与排序的语义混淆：例如对“电影由谁执导”与“电影属于哪些类型”两类问题，关系词汇接近不等于图谱路径正确，冗余往返路径在原始BGE分数中可高于真实路径；深度惩罚和逐跳重排只部分缓解。其三是答案集口径：某些问题有大量金标准实体（训练数据中最多可达上百），相似但不完全相等的答案集仍被判错，基数与多路径支持既是线索也可能放大宽泛答案；因此我们没有让答案数量正奖励进入最终目标。"
)

# 5 --------------------------------------------------------------------------
h1(doc, "五、问题与改进思路")
h2(doc, "5.1 开发中遇到的关键问题与处理")
body_par(doc,
    "其一是“语言相似不等于路径正确”的目标错位。最初直接把 BGE 得分最高的 top-1 路径作为答案，校准集 EM 只有约27.8%，且常选带往返环路的长路径。我们尝试按长度设惩罚，并通过开发集观察不同λ的权衡，最终选0.02；把正基数奖励置零也避免了偏向大答案集。这一经验提示：稠密相似度适合作为先验特征，不应单独充当搜索目标或置信度。"
)
body_par(doc,
    "其二是小模型的结构化规划不稳定。首版提示能产生JSON，但模型时常混淆正反向、把三跳拆成两跳或输出嵌套对象；尝试加入每个主题可用动作与计数的图剖面提示后，输入变长反而导致重复提示尾、只输出一条计划，试跑精确路径命中从3/18降到5/18虽略高但有效计划均值下降，无法作为稳定主线。最终保留更简洁的legacy_v1并对输出作容忍解析与动作合法性校验，不把未校验文本送入执行器。"
)
body_par(doc,
    "其三是训练信号稀疏与跳数异质。跨跳全局重排器在开发集5折OOF的EM只有约53.7%，三跳尤其被简单题淹没；改成每跳独立模型并交叉验证选正则强度后 OOF EM 升到69.26%，说明分层建模比盲目增加模型容量更有效。另一个工程问题是测试集绝不能被用来“看哪版好”：我们固定所有配置、保存轨迹与随机种子，在运行最终测试前就冻结阈值与模型；最终表只引用一次正式输出。"
)
h2(doc, "5.2 局限性与后续方向")
for label, txt in [
    ("样本与外部效度有限。", "测试仅360道MetaQA vanilla题（每跳120），来自单张知识图谱、英语模板式问句和9类固定关系。结论不能直接外推到WebQSP、CWQ、开放域中文或多模态图谱；需要更多数据集、更大样本及跨域校准验证。模型规模也仅3B，不能据此评价更大推理模型。"),
    ("搜索的计算意义有限。", "在6174条路径的小空间中，BGE模板嵌入可以一次性预计算，穷举在CPU上也很便宜；本文MCTS/GA并非为了证明比穷举更快，而是作为受先验引导、部分展开的候选生成与消融框架。真实大型KG的动作空间呈组合爆炸且边动态稀疏，预计算全路径势能不可行，届时需要子图检索、按需嵌入、神经引导MCTS或分层规划。"),
    ("GA的增益未被证实。", "基座中完整与去GA的EM相同，重排后差距也只有0.56个百分点且不显著；虽然GA档案平均比纯MCTS覆盖更多候选簇，但多不等于准。可能原因是二元锦标赛与随机大改动作破坏有效子路径、最优解多样性不足、或空间太小语义top种子已足够。未来可尝试基于前缀有效性的交叉、稳定岛模型、LLM引导变异或用强化学习代替人工适应度；在此之前不应在结论中夸大进化模块。"),
    ("校准仍非安全保证。", "ECE改善不等于所有子群可靠：三跳接受准确率仅62.50%，仍有20/208的接受答案是错的。阈值只在同分布开发交叉拟合上选，部署到新图、新模板或数据漂移下可能失效。应引入按跳/问题类型的分群风险控制、保形预测或分布外检测，并在高风险领域保持人工复核。"),
    ("系统当前是离线证据回放。", "演示前后端真实执行HTTP交互与渲染，但问题集限定于缓存中的四条留出轨迹，后台不加载Qwen/BGE权重以实时处理任意输入。这保证了视频与答辩的可复现性，却不等同于在线产品。下一步将把Frozen pipeline封装为GPU推理服务、加入队列与缓存、任意自由输入与流式证据展示，并补充权限、限流、审计日志与数据许可说明。"),
]:
    add_bullet(doc, "• " + label, txt)

# 6 --------------------------------------------------------------------------
h1(doc, "六、结论")
body_par(doc,
    "本文面向知识图谱多跳问答，设计并实现了 HybPath-KGQA：以带方向关系动作空间统一语义检索、大模型路径提案、MCTS、遗传搜索与图谱执行。系统的关键不是让语言模型“说出答案”，而是把它限制为提出可检验的结构假设；答案实体只来自确定的知识图谱查询，因此在机制上阻断了模型自由编造实体名的通道。深度校准的BGE模板势能与Qwen提案通过先验进入MCTS，精英种子进入遗传搜索，候选按精确答案集聚合后由开发集小样本逐跳重排；可靠性层再把重排分数转换为可理解的题级置信度并支持选择性拒答。"
)
body_par(doc,
    "在360道严格留出的MetaQA vanilla问题上，完整方法达到69.44% EM与79.46%集合F1，相对稠密检索 top-1提升21.67 EM个百分点，相对仅Qwen规划提升45.27个百分点；相对完整未重排基座，逐跳重排贡献+11.94个百分点，配对检验显著。ECE从35.87%降到5.37%，冻结阈值下覆盖57.78%、接受准确率90.38%。同时，消融证据明确指出LLM先验与MCTS的贡献，以及GA自主增量的不足；三跳（35.83%）仍受候选召回与排序双重制约，全局校准不意味着每个深度都安全。"
)
body_par(doc,
    "这项课程实践的主要收获是：可靠的AI系统不能仅由一个更强的生成模型构成，而要把语义先验、符号约束、概率校准与诚实评价组合成可审核的流程。后续工作将围绕更大规模与跨领域KGQA、真正有增益的神经引导进化算子、风险分层的校准、实时前后端服务与数据合规继续展开。所有代码、实验配置、真实结果轨迹、论文与演示视频均公开在 GitHub 仓库："
)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.LEFT
p.paragraph_format.left_indent = Pt(21)
p.paragraph_format.space_before = Pt(3)
p.paragraph_format.space_after = Pt(4)
r = p.add_run(REPO)
set_run_font(r, TNR, TNR, 10.5, bold=True, color=DEEP_BLUE)
body_par(doc,
    "代码与数据可用性：仓库包含可复现实验的源代码、测试、开发集划分清单、模型生成的计划与推理轨迹、汇总指标、图表、论文源码以及 ≤60 秒演示视频。MetaQA 原始数据遵循其原始发布条款，本仓库的实验配置与脚本仅用于学术研究和课程教学。演示视频为离线回放真实留出轨迹。"
)

# References -----------------------------------------------------------------
h1(doc, "参考文献")
references = [
    "Ji S, Pan S, Cambria E, et al. A Survey on Knowledge Graphs: Representation, Acquisition, and Applications[J]. IEEE Transactions on Neural Networks and Learning Systems, 2022, 33(2): 494–514. DOI: 10.1109/TNNLS.2021.3070843.",
    "Berant J, Chou A, Frostig R, et al. Semantic Parsing on Freebase from Question-Answer Pairs[C]// Proceedings of the 2013 Conference on Empirical Methods in Natural Language Processing (EMNLP). 2013: 1533–1544. DOI: 10.18653/v1/D13-1160.",
    "Zhang Y, Dai H, Kozareva Z, et al. Variational Reasoning for Question Answering With Knowledge Graph[C]// Proceedings of the AAAI Conference on Artificial Intelligence. 2018, 32(1). DOI: 10.1609/aaai.v32i1.12057.",
    "Zhang J, Zhang X, Yu J, et al. Subgraph Retrieval Enhanced Model for Multi-hop Knowledge Base Question Answering[C]// Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (ACL). 2022: 5773–5784. DOI: 10.18653/v1/2022.acl-long.396.",
    "Karpukhin V, Oğuz B, Min S, et al. Dense Passage Retrieval for Open-Domain Question Answering[C]// Proceedings of EMNLP. 2020: 6769–6781. DOI: 10.18653/v1/2020.emnlp-main.550.",
    "Lewis P, Perez E, Piktus A, et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks[C]// Advances in Neural Information Processing Systems (NeurIPS). 2020. arXiv:2005.11401.",
    "Brown T B, Mann B, Ryder N, et al. Language Models are Few-Shot Learners[C]// Advances in Neural Information Processing Systems (NeurIPS). 2020. arXiv:2005.14165.",
    "Wei J, Wang X, Schuurmans D, et al. Chain-of-Thought Prompting Elicits Reasoning in Large Language Models[C]// Advances in Neural Information Processing Systems (NeurIPS). 2022. arXiv:2201.11903.",
    "Sun J, Xu C, Tang L, et al. Think-on-Graph: Deep and Responsible Reasoning of Large Language Model on Knowledge Graph[C]// International Conference on Learning Representations (ICLR). 2024. arXiv:2307.07697.",
    "Luo L, Li Y F, Haffari G, et al. Reasoning on Graphs: Faithful and Interpretable Large Language Model Reasoning[C]// International Conference on Learning Representations (ICLR). 2024. arXiv:2310.01061.",
    "Ji Z, Lee N, Frieske R, et al. Survey of Hallucination in Natural Language Generation[J]. ACM Computing Surveys, 2023, 55(12): 1–38. DOI: 10.1145/3571730.",
    "Qwen Team. Qwen2.5 Technical Report[R/OL]. arXiv:2412.15115, 2024. https://arxiv.org/abs/2412.15115.",
    "Xiao S, Liu Z, Zhang P, et al. C-Pack: Packed Resources for General Chinese Embeddings[C]// Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval. 2024. arXiv:2309.07597.",
    "BAAI. bge-small-en-v1.5 Model Card[EB/OL]. Hugging Face, 2023. https://huggingface.co/BAAI/bge-small-en-v1.5.",
    "Kocsis L, Szepesvári C. Bandit Based Monte-Carlo Planning[C]// Machine Learning: ECML 2006, Lecture Notes in Computer Science. Springer, 2006: 282–293. DOI: 10.1007/11871842_29.",
    "Silver D, Hubert T, Schrittwieser J, et al. A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play[J]. Science, 2018, 362(6419): 1140–1144. DOI: 10.1126/science.aar6404.",
    "Holland J H. Adaptation in Natural and Artificial Systems[M]. Ann Arbor: University of Michigan Press, 1975.",
    "Guo C, Pleiss G, Sun Y, et al. On Calibration of Modern Neural Networks[C]// Proceedings of the 34th International Conference on Machine Learning (ICML). PMLR, 2017, 70: 1321–1330. arXiv:1706.04599.",
    "Geifman Y, El-Yaniv R. Selective Classification for Deep Neural Networks[C]// Advances in Neural Information Processing Systems (NeurIPS). 2017. arXiv:1705.08500.",
    "Efron B. Bootstrap Methods: Another Look at the Jackknife[J]. The Annals of Statistics, 1979, 7(1): 1–26. DOI: 10.1214/aos/1176344552.",
    "McNemar Q. Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages[J]. Psychometrika, 1947, 12(2): 153–157. DOI: 10.1007/BF02295996.",
]
for i, ref in enumerate(references, 1):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Cm(0.74)
    p.paragraph_format.first_line_indent = Cm(-0.74)
    p.paragraph_format.line_spacing = 1.22
    p.paragraph_format.space_after = Pt(2.2)
    r = p.add_run(f"[{i}]　")
    set_run_font(r, TNR, TNR, 9.2)
    r = p.add_run(ref)
    set_run_font(r, TNR, TNR, 9.2)

# Data availability note in references style already in conclusion. Set properties.
props = doc.core_properties
props.title = TITLE
props.author = AUTHOR
props.subject = "人工智能课程论文：HybPath-KGQA"
props.keywords = "知识图谱问答, 多跳推理, MCTS, 遗传算法, 置信度校准"
props.comments = "Manuscript source generated by paper/build_manuscript.py; real held-out experimental results."

OUT_DIR.mkdir(exist_ok=True)
doc.save(OUT)
print(f"saved {OUT} ({OUT.stat().st_size:,} bytes)")
