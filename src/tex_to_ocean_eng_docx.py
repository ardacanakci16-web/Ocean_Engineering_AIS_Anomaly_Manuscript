"""Convert the locked Ocean Engineering LaTeX manuscript (read-only) to a single-column Word (.docx).

Reads (strictly read-only):
  - manuscript_ocean_engineering.tex
  - manuscript_ocean_engineering.aux (exact section/table/figure/equation labels)
  - manuscript_ocean_engineering.bbl (exact 43 Elsevier author-year references)
  - 300-dpi PNGs rendered from Figure_1.pdf .. Figure_10.pdf

Writes:
  - Ocean_Engineering_AIS_Anomaly_Manuscript.docx (single-column Elsevier Word layout)
"""
from __future__ import annotations

import pathlib
import re
from typing import Dict, List, Tuple

import docx
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor


DESK = pathlib.Path(r"C:\Users\Ardac\OneDrive\Desktop\DenizcilikMakale")
FIG_PNG_DIR = pathlib.Path(
    r"C:\Users\Ardac\.gemini\antigravity-cli\brain\6403b0a6-719f-435d-8e2e-c8d9ff3a9970\scratch\docx_figs"
)


# ---------------------------------------------------------------------------
# 1. Balanced-brace helper & LaTeX diacritics / symbols
# ---------------------------------------------------------------------------
def extract_brace_arg(s: str, start_idx: int) -> Tuple[str, int]:
    """Given s[start_idx] == '{', return (inner_text, next_idx_after_closing_brace)."""
    assert s[start_idx] == "{"
    depth = 1
    i = start_idx + 1
    n = len(s)
    while i < n and depth > 0:
        if s[i] == "\\" and i + 1 < n:
            i += 2
            continue
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
        i += 1
    return s[start_idx + 1 : i - 1], i


DIACRITICS = [
    (r'\{\\"O\}', "Ö"), (r'\\"\{O\}', "Ö"), (r'\\"O', "Ö"),
    (r'\{\\"o\}', "ö"), (r'\\"\{o\}', "ö"), (r'\\"o', "ö"),
    (r'\{\\"U\}', "Ü"), (r'\\"\{U\}', "Ü"), (r'\\"U', "Ü"),
    (r'\{\\"u\}', "ü"), (r'\\"\{u\}', "ü"), (r'\\"u', "ü"),
    (r'\{\\"A\}', "Ä"), (r'\\"\{A\}', "Ä"), (r'\\"A', "Ä"),
    (r'\{\\"a\}', "ä"), (r'\\"\{a\}', "ä"), (r'\\"a', "ä"),
    (r'\\c\{C\}', "Ç"), (r'\\c\{c\}', "ç"),
    (r'\\c\{S\}', "Ş"), (r'\\c\{s\}', "ş"),
    (r'\\u\{G\}', "Ğ"), (r'\\u\{g\}', "ğ"),
    (r'\{\\i\}', "ı"), (r'\\i(?![a-zA-Z])', "ı"),
    (r'\{\\o\}', "ø"), (r'\{\\O\}', "Ø"),
    (r'\\o\s+', "ø"), (r'\\o(?![a-zA-Z])', "ø"),
    (r'\{\\aa\}', "å"), (r'\\aa\s+', "å"), (r'\\aa(?![a-zA-Z])', "å"),
    (r'\{\\ae\}', "æ"), (r'\\ae\s+', "æ"), (r'\\ae(?![a-zA-Z])', "æ"),
    (r'\{\\AE\}', "Æ"), (r'\\AE(?![a-zA-Z])', "Æ"),
    (r"\\'\{e\}", "é"), (r"\\'e", "é"), (r"\\`e", "è"),
    (r"\\'\{a\}", "á"), (r"\\'a", "á"), (r"\\'o", "ó"), (r"\\'i", "í"), (r"\\~n", "ñ"),
    (r'\\S~?', "§ "), (r'\\&', "&"), (r'\\%', "%"), (r'\\_', "_"),
    (r'\\#', "#"), (r'\\\$', "$"),
]

MATH_SYMBOLS = [
    (r'\\operatorname\{atan2\}', "atan2"),
    (r'\\mathbb\{I\}', "I"),
    (r'\\mathbf\{x\}', "x"),
    (r'\\tilde\{\\mu\}', "μ̃"),
    (r'\\tilde\{\\sigma\}', "σ̃"),
    (r'\\tilde\{d\}', "d̃"),
    (r'\\hat\{v\}', "v̂"),
    (r'\\hat\{\\sigma\}', "σ̂"),
    (r'\\bar\{d\}', "d̄"),
    (r'\\bar\{v\}', "v̄"),
    (r'\\bar\{\\omega\}', "ω̄"),
    (r'\\bar\{z\}', "z̄"),
    (r'\\bar\{N\}', "N̄"),
    (r'\\mathrm\{d\}', "d"),
    (r'\\Delta(?![a-zA-Z])', "Δ"), (r'\\alpha(?![a-zA-Z])', "α"), (r'\\beta(?![a-zA-Z])', "β"),
    (r'\\gamma(?![a-zA-Z])', "γ"), (r'\\epsilon(?![a-zA-Z])', "ε"), (r'\\theta(?![a-zA-Z])', "θ"),
    (r'\\lambda(?![a-zA-Z])', "λ"), (r'\\mu(?![a-zA-Z])', "μ"), (r'\\pi(?![a-zA-Z])', "π"),
    (r'\\sigma(?![a-zA-Z])', "σ"), (r'\\tau(?![a-zA-Z])', "τ"), (r'\\phi(?![a-zA-Z])', "φ"),
    (r'\\psi(?![a-zA-Z])', "ψ"), (r'\\omega(?![a-zA-Z])', "ω"),
    (r'\\times(?![a-zA-Z])', "×"), (r'\\cdot(?![a-zA-Z])', "·"), (r'\\pm(?![a-zA-Z])', "±"),
    (r'\\leq?(?![a-zA-Z])', "≤"), (r'\\geq?(?![a-zA-Z])', "≥"), (r'\\neq(?![a-zA-Z])', "≠"),
    (r'\\approx(?![a-zA-Z])', "≈"), (r'\\rightarrow(?![a-zA-Z])', "→"), (r'\\to(?![a-zA-Z])', "→"),
    (r'\\in(?![a-zA-Z])', "∈"), (r'\\wedge(?![a-zA-Z])', "∧"), (r'\\ldots(?![a-zA-Z])', "…"),
    (r'\\dots(?![a-zA-Z])', "…"), (r'\\infty(?![a-zA-Z])', "∞"), (r'\\sum(?![a-zA-Z])', "∑"),
    (r'\\bmod(?![a-zA-Z])', " mod "), (r'\\min(?![a-zA-Z])', "min"), (r'\\max(?![a-zA-Z])', "max"),
    (r'\\cos(?![a-zA-Z])', "cos "), (r'\\sin(?![a-zA-Z])', "sin "), (r'\\log(?![a-zA-Z])', "log "),
    (r'\\dagger(?![a-zA-Z])', "†"), (r'\\circ(?![a-zA-Z])', "°"),
    (r'\\left\(', "("), (r'\\right\)', ")"),
    (r'\\left\[', "["), (r'\\right\]', "]"),
    (r'\\left\\\{', "{"), (r'\\right\\\}', "}"),
    (r'\\\{', "{"), (r'\\\}', "}"),
    (r'\\!', ""), (r'\\,', " "), (r'\\;', " "), (r'\\:', " "), (r'\\quad(?![a-zA-Z])', " "),
]


def clean_diacritics(s: str) -> str:
    for pat, rep in DIACRITICS:
        s = re.sub(pat, rep, s)
    s = s.replace("---", "—").replace("--", "–").replace("``", "“").replace("''", "”")
    s = s.replace("~", " ").replace(r"\ ", " ")
    return s


def parse_aux_labels(aux_path: pathlib.Path) -> Dict[str, str]:
    txt = aux_path.read_text(encoding="utf-8", errors="replace")
    labels: Dict[str, str] = {}
    for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^}]+)\}", txt):
        labels[m.group(1)] = m.group(2)
    return labels


def parse_bbl(bbl_path: pathlib.Path) -> Tuple[Dict[str, Tuple[str, str]], List[str]]:
    """Return (cite_map[key]=(authors, year), formatted_reference_strings)."""
    txt = bbl_path.read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"(?=\\bibitem\[)", txt)[1:]
    cite_map: Dict[str, Tuple[str, str]] = {}
    ref_list: List[str] = []

    for blk in blocks:
        blk = re.sub(r"\\end\{thebibliography\}.*", "", blk, flags=re.S)
        blk = re.sub(r"%[^\n]*", "", blk)
        m = re.match(r"\\bibitem\[\{([^\]]+)\}\]\{([^}]+)\}(.*)", blk, flags=re.S)
        if not m:
            continue
        opt, key, body = m.group(1), m.group(2).strip(), m.group(3).strip()

        opt_clean = re.sub(r"\{\\natexlab\{([^}]+)\}\}", r"\1", opt)
        opt_clean = clean_diacritics(opt_clean)
        m_ay = re.match(r"^(.*?)\((\d{4}[a-z]?)\)", opt_clean)
        if m_ay:
            short_auth = m_ay.group(1).strip()
            year = m_ay.group(2).strip()
        else:
            short_auth, year = key, ""
        cite_map[key] = (short_auth, year)

        r = body
        r = re.sub(r"\\natexlab\{([^}]+)\}", r"\1", r)
        r = re.sub(r"\\newblock\s*", " ", r)
        for _ in range(4):
            r = re.sub(r"\\bibinfo\{[^}]+\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", r)
        r = re.sub(r"\\DOIprefix\s*\\doi\{([^}]+)\}", r"https://doi.org/\1", r)
        r = re.sub(r"\\URLprefix\s*\\url\{([^}]+)\}", r"\1", r)
        r = re.sub(r"\\URLprefix\s*", "", r)
        r = re.sub(r"\\url\{([^}]+)\}", r"\1", r)
        r = re.sub(r"\\href\{[^}]+\}\{([^}]+)\}", r"\1", r)
        r = re.sub(r"\\path\{([^}]+)\}", r"\1", r)
        r = re.sub(r"\\textit\{([^}]+)\}", r"\1", r)
        r = clean_diacritics(r)
        r = r.replace("{", "").replace("}", "")
        r = re.sub(r"\s+", " ", r).strip()
        r = re.sub(r"\.\.", ".", r)
        ref_list.append(r)

    return cite_map, ref_list


def resolve_citations_and_refs(
    text: str, cite_map: Dict[str, Tuple[str, str]], labels: Dict[str, str]
) -> str:
    text = re.sub(r"\\eqref\{([^}]+)\}", lambda m: f"({labels.get(m.group(1), '?')})", text)
    text = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels.get(m.group(1), "?"), text)

    def fmt_cite(cmd: str, keys_str: str) -> str:
        keys = [k.strip() for k in keys_str.split(",") if k.strip()]
        if cmd == "citet":
            parts = []
            for k in keys:
                a, y = cite_map.get(k, (k, ""))
                parts.append(f"{a} ({y})")
            return ", ".join(parts)
        grouped: List[Tuple[str, List[str]]] = []
        for k in keys:
            a, y = cite_map.get(k, (k, ""))
            if grouped and grouped[-1][0] == a:
                grouped[-1][1].append(y)
            else:
                grouped.append((a, [y]))
        inner = "; ".join(f"{a}, {', '.join(ys)}" for a, ys in grouped)
        return f"({inner})" if cmd == "citep" else inner

    text = re.sub(
        r"\\(citep|citet|citealp)\{([^}]+)\}",
        lambda m: fmt_cite(m.group(1), m.group(2)),
        text,
    )
    text = re.sub(r"\\url\{([^}]+)\}", r"\1", text)
    return text


# ---------------------------------------------------------------------------
# 2. Rich inline renderer (balanced-brace parser for nested bold/italic/math)
# ---------------------------------------------------------------------------
def _simplify_math_expr(expr: str) -> str:
    s = expr.strip()
    s = s.replace(r"\overline{|z_{\text{loc,sog}}|}", "mean(|z_{loc,sog}|)")
    s = s.replace(r"^\circ", "°")
    for pat, rep in MATH_SYMBOLS:
        s = re.sub(pat, rep, s)
    s = re.sub(r"\\text\{([^}]*)\}", r" \1 ", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    for _ in range(3):
        s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\sqrt\{([^}]+)\}", r"√(\1)", s)
    s = re.sub(r"(\d)\{,\}(\d)", r"\1,\2", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.replace("cos (", "cos(").replace("sin (", "sin(").replace("log (", "log(")
    s = s.replace("( ", "(").replace(" )", ")").replace(" ,", ",")
    return s


def add_math_runs(p, math_str: str, base_pt: float = 11.0, bold: bool = False, italic: bool = False) -> None:
    s = _simplify_math_expr(math_str)
    i = 0
    n = len(s)
    buf = []

    def flush(txt: str, sub: bool = False, sup: bool = False):
        if not txt:
            return
        r = p.add_run(txt)
        r.font.name = "Times New Roman"
        r.font.size = Pt(base_pt)
        r.bold = bold
        r.italic = italic
        if sub:
            r.font.subscript = True
        if sup:
            r.font.superscript = True

    while i < n:
        ch = s[i]
        if ch in ("_", "^") and i + 1 < n:
            if buf:
                flush("".join(buf))
                buf = []
            is_sub = (ch == "_")
            i += 1
            if s[i] == "{":
                inner, i = extract_brace_arg(s, i)
            else:
                inner = s[i]
                i += 1
            flush(inner, sub=is_sub, sup=not is_sub)
        elif ch in ("{", "}"):
            i += 1
        else:
            buf.append(ch)
            i += 1
    if buf:
        flush("".join(buf))


def add_rich_text(
    p,
    raw: str,
    cite_map: Dict[str, Tuple[str, str]],
    labels: Dict[str, str],
    base_pt: float = 11.0,
    default_bold: bool = False,
    default_italic: bool = False,
) -> None:
    """Balanced-brace inline parser for $math$, \\emph{}, \\textit{}, \\textbf{}."""
    s = resolve_citations_and_refs(raw, cite_map, labels)
    s = clean_diacritics(s)
    s = re.sub(r"\\label\{[^}]+\}", "", s)
    s = re.sub(r"\\quad(?![a-zA-Z])", "  ", s)
    s = re.sub(r"\s+", " ", s)

    i = 0
    n = len(s)
    buf = []

    def flush_buf():
        if not buf:
            return
        plain = "".join(buf).replace("{", "").replace("}", "")
        buf.clear()
        if plain:
            r = p.add_run(plain)
            r.font.name = "Times New Roman"
            r.font.size = Pt(base_pt)
            r.bold = default_bold
            r.italic = default_italic

    while i < n:
        if s[i] == "$":
            j = s.find("$", i + 1)
            if j != -1:
                flush_buf()
                inner = s[i + 1 : j]
                is_mb = inner.startswith(r"\mathbf{") and inner.endswith("}")
                if is_mb:
                    inner = inner[len(r"\mathbf{") : -1]
                add_math_runs(p, inner, base_pt=base_pt, bold=(default_bold or is_mb), italic=default_italic)
                i = j + 1
                continue
        if s.startswith(r"\textbf{", i):
            flush_buf()
            inner, i = extract_brace_arg(s, i + len(r"\textbf"))
            add_rich_text(p, inner, cite_map, labels, base_pt=base_pt, default_bold=True, default_italic=default_italic)
            continue
        if s.startswith(r"\textit{", i) or s.startswith(r"\emph{", i):
            flush_buf()
            cmd_len = len(r"\textit") if s.startswith(r"\textit{", i) else len(r"\emph")
            inner, i = extract_brace_arg(s, i + cmd_len)
            add_rich_text(p, inner, cite_map, labels, base_pt=base_pt, default_bold=default_bold, default_italic=True)
            continue
        buf.append(s[i])
        i += 1
    flush_buf()


# ---------------------------------------------------------------------------
# 3. Word XML styling helpers
# ---------------------------------------------------------------------------
def set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for side, spec in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        el = tcBorders.find(qn(f"w:{side}"))
        if el is not None:
            tcBorders.remove(el)
        if spec is None:
            el = parse_xml(f'<w:{side} {nsdecls("w")} w:val="none" w:sz="0" w:space="0" w:color="auto"/>')
        else:
            sz, color = spec
            el = parse_xml(f'<w:{side} {nsdecls("w")} w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>')
        tcBorders.append(el)


def set_cell_margins(cell, top=40, bottom=40, left=65, right=65):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def prevent_row_split(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def repeat_header_row(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r1 = p.add_run("Page ")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(9.5)
    r1.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    fld1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instr = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fld2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fld3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    r_pg = p.add_run()
    r_pg.font.name = "Times New Roman"
    r_pg.font.size = Pt(9.5)
    r_pg.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    r_pg._r.append(fld1)
    r_pg._r.append(instr)
    r_pg._r.append(fld2)
    r_pg._r.append(fld3)


# ---------------------------------------------------------------------------
# 4. Equations, Tables, Figures builders
# ---------------------------------------------------------------------------
EQUATION_DISPLAY = {
    "eq:proj": (
        "x_{t} = (λ_{t} − λ_{0}) · 111.32 cos(φ_{0}),    y_{t} = (φ_{t} − φ_{0}) · 111.32",
        "(1)",
    ),
    "eq:course": (
        "θ_{t} = ( (180° / π) atan2(dx/dt, dy/dt) ) mod 360°",
        "(2)",
    ),
    "eq:zones": (
        "z_{t} = 0 (Z1: Inner, d_{gate} < 3.5 km);  1 (Z2: Pilot, 3.5 ≤ d_{gate} < 8.0 km);  "
        "2 (Z3: Precaut., 8.0 ≤ d_{gate} < 16.0 km);  3 (Z4: Outer TSS, d_{gate} ≥ 16.0 km)",
        "(3)",
    ),
    "eq:radvel": (
        "b_{t} = I(d d̃_{gate}(t)/dt > 0),    s_{t} = 2 z_{t} + b_{t} ∈ {0, 1, …, 7}",
        "(4)",
    ),
    "eq:resid": (
        "z_{route}(t) = max(0, (d_{route}(p_{t}) − μ̃_{d,s_t}) / σ̃_{d,s_t});    "
        "z_{loc,sog}(t) = (v_{t} − v̂_{loc}(p_{t})) / σ̂_{loc}(p_{t});    "
        "z_{v}(t) = (v_{t} − μ̃_{v,s_t}) / σ̃_{v,s_t}",
        "(5)",
    ),
    "eq:gst": (
        "S_{GST}(x^{glob}_{w}) = √( (1/D) ∑_{j=1}^{D} min(20, r_{w,j})^{2} )",
        "(6)",
    ),
}


def add_display_equation(doc, eq_label: str):
    expr, num = EQUATION_DISPLAY[eq_label]
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    widths = [Inches(5.55), Inches(0.72)]
    row = tbl.rows[0]
    prevent_row_split(row)
    for idx, cell in enumerate(row.cells):
        cell.width = widths[idx]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_borders(cell)
        set_cell_margins(cell, top=50, bottom=50, left=40, right=40)

    p_eq = row.cells[0].paragraphs[0]
    p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_eq.paragraph_format.space_before = Pt(2)
    p_eq.paragraph_format.space_after = Pt(2)
    add_math_runs(p_eq, expr, base_pt=10.5)

    p_num = row.cells[1].paragraphs[0]
    p_num.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_num.paragraph_format.space_before = Pt(2)
    p_num.paragraph_format.space_after = Pt(2)
    rn = p_num.add_run(num)
    rn.font.name = "Times New Roman"
    rn.font.size = Pt(10.5)


def split_latex_row(row_str: str) -> List[str]:
    cells, cur, depth = [], [], 0
    i = 0
    while i < len(row_str):
        c = row_str[i]
        if c == "\\" and i + 1 < len(row_str) and row_str[i + 1] == "&":
            cur.append(r"\&")
            i += 2
            continue
        if c == "{":
            depth += 1
            cur.append(c)
        elif c == "}":
            depth = max(0, depth - 1)
            cur.append(c)
        elif c == "&" and depth == 0:
            cells.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
        i += 1
    cells.append("".join(cur).strip())
    return cells


def extract_tabular(tbl_block: str) -> Tuple[str, str]:
    """Properly extract balanced col_spec and body from \\begin{tabular} or \\begin{tabular*}."""
    m = re.search(r"\\begin\{tabular(\*?)\}", tbl_block)
    if not m:
        return "", ""
    idx = m.end()
    # If tabular*, skip width argument {\textwidth}
    if m.group(1) == "*":
        while idx < len(tbl_block) and tbl_block[idx].isspace():
            idx += 1
        _, idx = extract_brace_arg(tbl_block, idx)
    while idx < len(tbl_block) and tbl_block[idx].isspace():
        idx += 1
    col_spec, idx = extract_brace_arg(tbl_block, idx)
    end_idx = tbl_block.find(r"\end{tabular", idx)
    return col_spec, tbl_block[idx:end_idx]


def count_cols_from_spec(col_spec: str) -> int:
    # Strip @{...}, >{...}, <{...}, p{...}, m{...}, b{...} using balanced braces
    i = 0
    n = len(col_spec)
    cols = 0
    while i < n:
        ch = col_spec[i]
        if ch in ("@", ">", "<"):
            i += 1
            if i < n and col_spec[i] == "{":
                _, i = extract_brace_arg(col_spec, i)
            continue
        if ch in ("p", "m", "b"):
            cols += 1
            i += 1
            if i < n and col_spec[i] == "{":
                _, i = extract_brace_arg(col_spec, i)
            continue
        if ch in ("l", "c", "r", "X"):
            cols += 1
        i += 1
    return cols


def parse_mc_or_mr(cell_raw: str) -> Tuple[int, int, str]:
    """Return (col_span, row_span, inner_content) handling nested \\multicolumn / \\multirow."""
    s = cell_raw.strip()
    col_span = 1
    row_span = 1
    if s.startswith(r"\multicolumn{"):
        sp_str, idx = extract_brace_arg(s, len(r"\multicolumn"))
        col_span = int(sp_str)
        _, idx = extract_brace_arg(s, idx)  # alignment
        s, _ = extract_brace_arg(s, idx)
        s = s.strip()
    if s.startswith(r"\multirow{"):
        rs_str, idx = extract_brace_arg(s, len(r"\multirow"))
        row_span = int(rs_str)
        _, idx = extract_brace_arg(s, idx)  # width *
        s, _ = extract_brace_arg(s, idx)
        s = s.strip()
    return col_span, row_span, s


def add_latex_table(
    doc,
    tbl_block: str,
    table_num: int,
    cite_map: Dict[str, Tuple[str, str]],
    labels: Dict[str, str],
):
    m_cap = re.search(r"\\caption\{", tbl_block)
    cap_txt = extract_brace_arg(tbl_block, m_cap.end() - 1)[0].strip() if m_cap else ""

    m_note = re.search(r"\\end\{tabular\*?\}.*?(Note:.*?)\\end\{table\*?\}", tbl_block, re.S)
    note_txt = m_note.group(1).strip() if m_note else ""
    note_txt = re.sub(r"^[\}\s%]+", "", note_txt)

    col_spec, tab_body = extract_tabular(tbl_block)
    if not tab_body:
        return
    ncols = count_cols_from_spec(col_spec)

    # Caption above table
    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(10)
    p_cap.paragraph_format.space_after = Pt(4)
    p_cap.paragraph_format.keep_with_next = True
    r_tn = p_cap.add_run(f"Table {table_num}. ")
    r_tn.font.name = "Times New Roman"
    r_tn.font.size = Pt(9.5)
    r_tn.bold = True
    add_rich_text(p_cap, cap_txt, cite_map, labels, base_pt=9.5)

    body_clean = re.sub(r"(?<!\\)%[^\n]*", "", tab_body)
    body_clean = re.sub(r"\\cmidrule(?:\([^)]*\))?\{[^}]*\}", "", body_clean)
    raw_rows = re.split(r"\\\\(?:\[[^\]]*\])?", body_clean)

    parsed_rows = []
    for rr in raw_rows:
        chunk = rr.strip()
        if not chunk:
            continue
        rule_before = None
        if r"\toprule" in chunk:
            rule_before = "top"
            chunk = chunk.replace(r"\toprule", "").strip()
        if r"\midrule" in chunk:
            rule_before = "mid"
            chunk = chunk.replace(r"\midrule", "").strip()
        if r"\bottomrule" in chunk:
            chunk = chunk.replace(r"\bottomrule", "").strip()
            if not chunk:
                continue
        if not chunk:
            continue
        parsed_rows.append((rule_before, split_latex_row(chunk)))

    if not parsed_rows:
        return

    wtbl = doc.add_table(rows=len(parsed_rows), cols=ncols)
    wtbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    wtbl.autofit = True

    vmerge_rem: Dict[int, int] = {}
    base_pt = 8.0 if ncols >= 9 else 8.5

    header_end = 1
    for r_idx in range(1, len(parsed_rows)):
        if parsed_rows[r_idx][0] == "mid":
            header_end = r_idx
            break

    for r_idx, (rule_before, cells) in enumerate(parsed_rows):
        wrow = wtbl.rows[r_idx]
        prevent_row_split(wrow)
        if r_idx < header_end:
            repeat_header_row(wrow)

        col_cursor = 0
        for cell_raw in cells:
            if col_cursor >= ncols:
                break
            span, row_span, content = parse_mc_or_mr(cell_raw)
            if row_span > 1:
                vmerge_rem[col_cursor] = row_span - 1
                tcPr = wrow.cells[col_cursor]._tc.get_or_add_tcPr()
                tcPr.append(parse_xml(f'<w:vMerge {nsdecls("w")} w:val="restart"/>'))
            elif vmerge_rem.get(col_cursor, 0) > 0 and not content:
                tcPr = wrow.cells[col_cursor]._tc.get_or_add_tcPr()
                tcPr.append(parse_xml(f'<w:vMerge {nsdecls("w")}/>'))
                vmerge_rem[col_cursor] -= 1
                col_cursor += 1
                continue

            target_cell = wrow.cells[col_cursor]
            if span > 1 and col_cursor + span - 1 < ncols:
                target_cell = target_cell.merge(wrow.cells[col_cursor + span - 1])

            target_cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(target_cell, top=30, bottom=30, left=45, right=45)

            p = target_cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.05
            if span > 1 and r_idx < header_end:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            elif col_cursor == 0 or span == ncols:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if ncols >= 7 else WD_ALIGN_PARAGRAPH.LEFT

            add_rich_text(p, content, cite_map, labels, base_pt=base_pt)
            col_cursor += span

        is_first = (r_idx == 0)
        is_last = (r_idx == len(parsed_rows) - 1)
        top_b = (12, "000000") if is_first else ((6, "000000") if rule_before == "mid" else None)
        bot_b = (12, "000000") if is_last else None
        for c in wrow.cells:
            set_cell_borders(c, top=top_b, bottom=bot_b, left=None, right=None)

    if note_txt:
        p_nt = doc.add_paragraph()
        p_nt.paragraph_format.space_before = Pt(3)
        p_nt.paragraph_format.space_after = Pt(8)
        p_nt.paragraph_format.line_spacing = 1.05
        add_rich_text(p_nt, note_txt, cite_map, labels, base_pt=8.5)
    else:
        p_sp = doc.add_paragraph()
        p_sp.paragraph_format.space_before = Pt(0)
        p_sp.paragraph_format.space_after = Pt(6)


def add_latex_figure(
    doc,
    fig_block: str,
    fig_num: int,
    cite_map: Dict[str, Tuple[str, str]],
    labels: Dict[str, str],
):
    m_inc = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", fig_block)
    m_cap = re.search(r"\\caption\{", fig_block)
    if not m_inc:
        return
    fname = pathlib.Path(m_inc.group(1)).stem + ".png"
    img_path = FIG_PNG_DIR / fname
    cap_txt = extract_brace_arg(fig_block, m_cap.end() - 1)[0].strip() if m_cap else ""

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(10)
    p_img.paragraph_format.space_after = Pt(4)
    p_img.paragraph_format.keep_with_next = True
    width_in = Inches(4.6) if r"\columnwidth" in fig_block else Inches(6.2)
    p_img.add_run().add_picture(str(img_path), width=width_in)

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_cap.paragraph_format.space_before = Pt(2)
    p_cap.paragraph_format.space_after = Pt(10)
    p_cap.paragraph_format.line_spacing = 1.08
    r_fn = p_cap.add_run(f"Figure {fig_num}. ")
    r_fn.font.name = "Times New Roman"
    r_fn.font.size = Pt(9.5)
    r_fn.bold = True
    add_rich_text(p_cap, cap_txt, cite_map, labels, base_pt=9.5)


# ---------------------------------------------------------------------------
# 5. Parse authors & affiliations with balanced braces (handles Turkish diacritics!)
# ---------------------------------------------------------------------------
def parse_authors_and_affiliations(tex: str):
    aff_letters = {1: "a", 2: "b", 3: "c", 4: "d"}
    authors = []
    idx = 0
    while True:
        m = re.search(r"\\author\[(\d+)\]\{", tex[idx:])
        if not m:
            break
        aff_id = int(m.group(1))
        name_raw, next_i = extract_brace_arg(tex, idx + m.end() - 1)
        name = clean_diacritics(name_raw).replace("{", "").replace("}", "").strip()
        # Scan ahead until next \author or \affiliation
        stop_m = re.search(r"\\(?:author\[|affiliation\[)", tex[next_i:])
        chunk = tex[next_i : next_i + stop_m.start()] if stop_m else tex[next_i : next_i + 600]
        is_cor = r"\cormark[1]" in chunk
        m_e = re.search(r"\\ead\{([^}]+)\}", chunk)
        email = m_e.group(1).strip() if m_e else ""
        m_cr = re.search(r"\\credit\{", chunk)
        credit = clean_diacritics(extract_brace_arg(chunk, m_cr.end() - 1)[0]) if m_cr else ""
        authors.append((name, aff_letters[aff_id], is_cor, email, credit))
        idx = next_i

    affiliations = []
    idx = 0
    while True:
        m = re.search(r"\\affiliation\[(\d+)\]\{", tex[idx:])
        if not m:
            break
        aid = int(m.group(1))
        body, next_i = extract_brace_arg(tex, idx + m.end() - 1)
        fields = {}
        for k in ("organization", "city", "postcode", "country"):
            km = re.search(rf"{k}=\{{", body)
            if km:
                val, _ = extract_brace_arg(body, km.end() - 1)
                fields[k] = clean_diacritics(val).replace("{", "").replace("}", "").strip()
        affiliations.append((aff_letters[aid], fields))
        idx = next_i

    return authors, affiliations


# ---------------------------------------------------------------------------
# 6. Main Document Assembly
# ---------------------------------------------------------------------------
def build_docx():
    tex_path = DESK / "manuscript_ocean_engineering.tex"
    aux_path = DESK / "manuscript_ocean_engineering.aux"
    bbl_path = DESK / "manuscript_ocean_engineering.bbl"

    tex = tex_path.read_text(encoding="utf-8")
    labels = parse_aux_labels(aux_path)
    cite_map, ref_list = parse_bbl(bbl_path)
    authors, affiliations = parse_authors_and_affiliations(tex)

    doc = docx.Document()

    sec = doc.sections[0]
    sec.page_width = Inches(8.27)
    sec.page_height = Inches(11.69)
    sec.top_margin = Inches(1.0)
    sec.bottom_margin = Inches(1.0)
    sec.left_margin = Inches(1.0)
    sec.right_margin = Inches(1.0)
    sec.different_first_page_header_footer = True

    hdr = sec.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    rh = hdr.add_run("Isolating Port-Approach Spatial Context in AIS Anomaly Detection")
    rh.font.name = "Times New Roman"
    rh.font.size = Pt(9.0)
    rh.italic = True
    rh.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    add_page_number_footer(sec)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(6)

    # ---- TITLE PAGE ----
    m_title = re.search(r"\\title\s*\[[^\]]*\]\{", tex)
    title_str = clean_diacritics(extract_brace_arg(tex, m_title.end() - 1)[0].strip())
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(10)
    rt = p_title.add_run(title_str)
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(15)
    rt.bold = True

    p_auth = doc.add_paragraph()
    p_auth.paragraph_format.space_after = Pt(6)
    for idx, (name, let, is_cor, _, _) in enumerate(authors):
        if idx > 0:
            r_sep = p_auth.add_run(", " if idx < len(authors) - 1 else ", and ")
            r_sep.font.name = "Times New Roman"
            r_sep.font.size = Pt(11.5)
        rn = p_auth.add_run(name)
        rn.font.name = "Times New Roman"
        rn.font.size = Pt(11.5)
        rsup = p_auth.add_run(f"{let},*" if is_cor else let)
        rsup.font.name = "Times New Roman"
        rsup.font.size = Pt(11.5)
        rsup.font.superscript = True

    for let, flds in affiliations:
        p_af = doc.add_paragraph()
        p_af.paragraph_format.space_before = Pt(0)
        p_af.paragraph_format.space_after = Pt(2)
        p_af.paragraph_format.line_spacing = 1.05
        rl = p_af.add_run(let)
        rl.font.name = "Times New Roman"
        rl.font.size = Pt(9.5)
        rl.font.superscript = True
        rl.italic = True
        addr = f" {flds['organization']}, {flds['city']}, {flds['postcode']}, {flds['country']}"
        ra = p_af.add_run(addr)
        ra.font.name = "Times New Roman"
        ra.font.size = Pt(9.5)
        ra.italic = True

    p_cor = doc.add_paragraph()
    p_cor.paragraph_format.space_before = Pt(4)
    p_cor.paragraph_format.space_after = Pt(10)
    p_cor.paragraph_format.line_spacing = 1.05
    r_c1 = p_cor.add_run("* Corresponding author. ")
    r_c1.font.name = "Times New Roman"
    r_c1.font.size = Pt(9.5)
    r_c1.bold = True
    emails_str = "; ".join(f"{em} ({nm})" for nm, _, _, em, _ in authors)
    r_c2 = p_cor.add_run(f"E-mail addresses: {emails_str}.")
    r_c2.font.name = "Times New Roman"
    r_c2.font.size = Pt(9.5)

    # ---- ABSTRACT ----
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    p_ah = doc.add_paragraph()
    p_ah.paragraph_format.space_before = Pt(6)
    p_ah.paragraph_format.space_after = Pt(3)
    p_ah.paragraph_format.keep_with_next = True
    rah = p_ah.add_run("Abstract")
    rah.font.name = "Times New Roman"
    rah.font.size = Pt(12)
    rah.bold = True

    p_ab = doc.add_paragraph()
    p_ab.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_ab.paragraph_format.space_after = Pt(8)
    add_rich_text(p_ab, m_abs.group(1).strip(), cite_map, labels, base_pt=10.5)

    # ---- KEYWORDS ----
    m_kw = re.search(r"\\begin\{keywords\}(.*?)\\end\{keywords\}", tex, re.S)
    kws = [clean_diacritics(k.strip()) for k in m_kw.group(1).split(r"\sep") if k.strip()]
    p_kw = doc.add_paragraph()
    p_kw.paragraph_format.space_after = Pt(8)
    rkh = p_kw.add_run("Keywords: ")
    rkh.font.name = "Times New Roman"
    rkh.font.size = Pt(10.5)
    rkh.bold = True
    rk = p_kw.add_run("; ".join(kws))
    rk.font.name = "Times New Roman"
    rk.font.size = Pt(10.5)

    # ---- HIGHLIGHTS ----
    m_hl = re.search(r"\\begin\{highlights\}(.*?)\\end\{highlights\}", tex, re.S)
    hls = [clean_diacritics(x.strip()) for x in re.split(r"\\item", m_hl.group(1)) if x.strip()]
    p_hh = doc.add_paragraph()
    p_hh.paragraph_format.space_before = Pt(4)
    p_hh.paragraph_format.space_after = Pt(3)
    p_hh.paragraph_format.keep_with_next = True
    rhh = p_hh.add_run("Highlights")
    rhh.font.name = "Times New Roman"
    rhh.font.size = Pt(12)
    rhh.bold = True
    for h in hls:
        ph = doc.add_paragraph(style="List Bullet")
        ph.paragraph_format.space_before = Pt(0)
        ph.paragraph_format.space_after = Pt(2)
        ph.paragraph_format.line_spacing = 1.1
        add_rich_text(ph, h, cite_map, labels, base_pt=10.5)

    doc.add_page_break()

    # ---- BODY SECTIONS ----
    body = tex[tex.find(r"\section{Introduction}") : tex.find(r"\bibliographystyle")]
    body = "\n".join(l for l in body.splitlines() if not l.strip().startswith("%"))

    block_re = re.compile(
        r"(\\begin\{table\*?\}.*?\\end\{table\*?\}|"
        r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}|"
        r"\\begin\{align\}.*?\\end\{align\}|"
        r"\\begin\{equation\}.*?\\end\{equation\}|"
        r"\\begin\{quote\}.*?\\end\{quote\}|"
        r"\\section\*?\{[^}]+\}|"
        r"\\subsection\{[^}]+\}|"
        r"\\printcredits)",
        re.S,
    )

    sec_num = 0
    sub_num = 0
    table_num = 0
    fig_num = 0

    def emit_prose(chunk: str):
        paras = [p.strip() for p in re.split(r"\n\s*\n", chunk) if p.strip()]
        for para in paras:
            para_clean = re.sub(r"\\label\{[^}]+\}", "", para).strip()
            if not para_clean:
                continue
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.15
            add_rich_text(p, para_clean, cite_map, labels, base_pt=11.0)

    pos = 0
    for m in block_re.finditer(body):
        if m.start() > pos:
            emit_prose(body[pos : m.start()])
        blk = m.group(0)

        if blk.startswith(r"\section*{"):
            title = clean_diacritics(blk[len(r"\section*{") : -1])
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(title)
            r.font.name = "Times New Roman"
            r.font.size = Pt(12.5)
            r.bold = True
        elif blk.startswith(r"\section{"):
            sec_num += 1
            sub_num = 0
            title = clean_diacritics(blk[len(r"\section{") : -1])
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(14)
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(f"{sec_num}. {title}")
            r.font.name = "Times New Roman"
            r.font.size = Pt(13)
            r.bold = True
        elif blk.startswith(r"\subsection{"):
            sub_num += 1
            title = clean_diacritics(blk[len(r"\subsection{") : -1])
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(f"{sec_num}.{sub_num}. {title}")
            r.font.name = "Times New Roman"
            r.font.size = Pt(11.5)
            r.bold = True
        elif blk.startswith(r"\begin{quote}"):
            inner = blk[len(r"\begin{quote}") : -len(r"\end{quote}")].strip()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.35)
            p.paragraph_format.right_indent = Inches(0.35)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.12
            add_rich_text(p, inner, cite_map, labels, base_pt=10.5)
        elif blk.startswith(r"\begin{table"):
            table_num += 1
            add_latex_table(doc, blk, table_num, cite_map, labels)
        elif blk.startswith(r"\begin{figure"):
            fig_num += 1
            add_latex_figure(doc, blk, fig_num, cite_map, labels)
        elif blk.startswith(r"\begin{align") or blk.startswith(r"\begin{equation"):
            ml = re.search(r"\\label\{([^}]+)\}", blk)
            if ml and ml.group(1) in EQUATION_DISPLAY:
                add_display_equation(doc, ml.group(1))
        elif blk == r"\printcredits":
            p_ch = doc.add_paragraph()
            p_ch.paragraph_format.space_before = Pt(12)
            p_ch.paragraph_format.space_after = Pt(4)
            p_ch.paragraph_format.keep_with_next = True
            rch = p_ch.add_run("CRediT authorship contribution statement")
            rch.font.name = "Times New Roman"
            rch.font.size = Pt(12.5)
            rch.bold = True

            p_cb = doc.add_paragraph()
            p_cb.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p_cb.paragraph_format.space_after = Pt(6)
            for idx, (nm, _, _, _, cr) in enumerate(authors):
                if idx > 0:
                    rs = p_cb.add_run(" ")
                    rs.font.name = "Times New Roman"
                    rs.font.size = Pt(11.0)
                rn = p_cb.add_run(f"{nm}: ")
                rn.font.name = "Times New Roman"
                rn.font.size = Pt(11.0)
                rn.bold = True
                rc = p_cb.add_run(f"{cr}.")
                rc.font.name = "Times New Roman"
                rc.font.size = Pt(11.0)

        pos = m.end()

    if pos < len(body):
        emit_prose(body[pos:])

    # ---- REFERENCES ----
    p_rh = doc.add_paragraph()
    p_rh.paragraph_format.space_before = Pt(14)
    p_rh.paragraph_format.space_after = Pt(6)
    p_rh.paragraph_format.keep_with_next = True
    rrh = p_rh.add_run("References")
    rrh.font.name = "Times New Roman"
    rrh.font.size = Pt(13)
    rrh.bold = True

    for ref in ref_list:
        p_r = doc.add_paragraph()
        p_r.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_r.paragraph_format.left_indent = Inches(0.30)
        p_r.paragraph_format.first_line_indent = Inches(-0.30)
        p_r.paragraph_format.space_before = Pt(0)
        p_r.paragraph_format.space_after = Pt(4)
        p_r.paragraph_format.line_spacing = 1.08
        rr = p_r.add_run(ref)
        rr.font.name = "Times New Roman"
        rr.font.size = Pt(9.5)

    out_desk = DESK / "Ocean_Engineering_AIS_Anomaly_Manuscript.docx"
    doc.save(out_desk)
    print(f"Saved: {out_desk} ({out_desk.stat().st_size:,} bytes)")
    print(f"Authors: {len(authors)}, Affiliations: {len(affiliations)}, Sections: {sec_num}, Tables: {table_num}, Figures: {fig_num}, References: {len(ref_list)}")


if __name__ == "__main__":
    build_docx()
