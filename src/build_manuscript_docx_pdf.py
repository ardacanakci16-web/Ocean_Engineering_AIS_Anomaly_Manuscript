#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Builds the Ocean Engineering (Elsevier) Guide-for-Authors-compliant deliverables:
  1. Single-column editable Word manuscript (.docx) + PDF preview (.pdf)
     - Title page with superscript affiliation letter 'a', postal address, corresponding email
     - Standalone Abstract (<= 200 words, verified programmatically)
     - 6 Keywords (1-7 English keywords, no 'and'/'of')
     - 7 numbered sections (unabridged 1:1 mirror of manuscript_ocean_engineering.tex)
     - Editable italicized equations with true subscripts/superscripts, cited in order Eq. (1)-(6)
     - 11 three-line booktabs tables with ZERO vertical rules, ZERO cell shading, notes below table
     - 8 sequentially numbered figures (Figure_1..Figure_8) with mandatory Elsevier map disclaimers
     - SI units throughout (m/s, km, s, mrad/s) alongside customary maritime units
     - Required back-matter: CRediT, Competing interests, Funding (exact sentence),
       Generative AI declaration, Data availability (Option C), Acknowledgments
     - 40 verified Harvard references with LTWA abbreviated journal names + [dataset] reference
  2. Separate editable Highlights file: Ocean_Engineering_Highlights.docx (5 bullets, each <= 85 chars)
  3. Overleaf / Elsevier LaTeX submission bundle: Ocean_Engineering_AIS_Anomaly_LaTeX_Bundle.zip
"""

import os
import re
import zipfile
import subprocess
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

BASE = "/home/arda/AIS-Port-Approach-Anomaly-OE"
FIG_DIR = os.path.join(BASE, "manuscript", "figures")
MS_DIR = os.path.join(BASE, "manuscript")
DESKTOP = "/home/arda/Masaüstü"

ABSTRACT_TEXT = (
    "Context-agnostic anomaly detectors applied to Automatic Identification System (AIS) trajectories "
    "frequently misclassify routine port-approach maneuvers—such as pilot-boarding deceleration and "
    "harbor-entrance turns—causing alarm fatigue in Vessel Traffic Services (VTS). To isolate the "
    "causal contribution of port-approach spatial context without algorithmic confounding, this study "
    "conducts a controlled ablation using an identical Isolation Forest architecture evaluated with "
    "global features versus segment-conditioned residuals (SC-IF), alongside a Global Statistical "
    "Threshold and a recurrent autoencoder. Using October 2024 public AccessAIS data for cargo vessels "
    "in San Pedro Bay (651 passages across 280 vessels), directional lane centerlines and eight approach "
    "segments (four radial zones by radial-velocity inbound/outbound direction) are learned exclusively "
    "on October 1–20 training vessels, with thresholds frozen on a vessel-disjoint validation set. On "
    "held-out controlled perturbations across four anomaly types and three severities, SC-IF increases "
    "Precision–Recall Area Under the Curve (PR-AUC) from 0.4026 to 0.6343 (+0.2317; paired bootstrap "
    "p < 0.001) and cuts clean-passage false alarms by 56.4% with 1.0 min (60 s) median latency. On "
    "157 real unperturbed passages from 79 unseen vessels (October 21–31), SC-IF reduces sustained alarm "
    "episodes by 59.2%, inner-harbor/pilot-zone alarms by 92.5%, and routine pilot-deceleration false "
    "alarms by 96.3%, while explicit AIS-gap flagging isolates reception blackouts."
)

HIGHLIGHTS = [
    "Controlled ablation isolates port-approach context on identical Isolation Forest.",
    "Radial-velocity inbound/outbound segmentation removes westbound TSS wrap errors.",
    "Segment context raises controlled PR-AUC by +0.232 (0.403 to 0.634, p < 0.001).",
    "On 79 unseen vessels in real AIS, inner/pilot-zone alarms fall 92.5% (53 to 4).",
    "VSR speed-cap extension boosts inner-overspeed PR-AUC 38.2% at 0.01 ms/window.",
]


def verify_limits():
    wc = len(ABSTRACT_TEXT.split())
    assert wc <= 200, f"Abstract exceeds 200 words: {wc}"
    assert 3 <= len(HIGHLIGHTS) <= 5, f"Highlights count must be 3-5: {len(HIGHLIGHTS)}"
    for i, h in enumerate(HIGHLIGHTS, 1):
        assert len(h) <= 85, f"Highlight {i} exceeds 85 chars ({len(h)}): {h}"
    print(f"Verified Abstract word count = {wc} (<=200) and all {len(HIGHLIGHTS)} Highlights <= 85 chars.")


def set_three_line_booktabs(table):
    """Elsevier-compliant table borders: NO vertical rules, NO cell shading, top/bottom horizontal rules."""
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="none"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def set_cell_bottom_rule(cell, sz="6", color="000000"):
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            '</w:tcBorders>'
        )
    )


def add_table(doc, caption, headers, rows, bold_rows=None, midrules_after=None, note=None, font_sz=None):
    """Three-line booktabs table with ZERO vertical rules and ZERO cell shading, plus note below table."""
    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(8)
    p_cap.paragraph_format.space_after = Pt(3)
    p_cap.paragraph_format.keep_with_next = True
    p_cap.paragraph_format.line_spacing = 1.15
    rc = p_cap.add_run(caption)
    rc.bold = True
    rc.font.name = "Liberation Serif"
    rc.font.size = Pt(9.5)
    rc.font.color.rgb = RGBColor(0, 0, 0)

    if font_sz is None:
        font_sz = 7.4 if len(headers) >= 10 else (8.0 if len(headers) >= 7 else 8.5)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    set_three_line_booktabs(table)

    hdr_row = table.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))

    for j, h in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.05
        r = p.add_run(str(h))
        r.bold = True
        r.font.name = "Liberation Serif"
        r.font.size = Pt(font_sz)
        r.font.color.rgb = RGBColor(0, 0, 0)
        set_cell_bottom_rule(cell, sz="6", color="000000")

    for i, rdata in enumerate(rows):
        row = table.rows[i + 1]
        row._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        is_bold = bold_rows and (i in bold_rows)
        add_mid = midrules_after and (i in midrules_after)
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.05
            r = p.add_run(str(val))
            r.font.name = "Liberation Serif"
            r.font.size = Pt(font_sz)
            r.font.color.rgb = RGBColor(0, 0, 0)
            if is_bold:
                r.bold = True
            if add_mid:
                set_cell_bottom_rule(cell, sz="4", color="666666")

    if note:
        pn = doc.add_paragraph()
        pn.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pn.paragraph_format.space_before = Pt(2)
        pn.paragraph_format.space_after = Pt(8)
        pn.paragraph_format.line_spacing = 1.15
        rn = pn.add_run(note)
        rn.italic = True
        rn.font.name = "Liberation Serif"
        rn.font.size = Pt(8.5)
        rn.font.color.rgb = RGBColor(35, 35, 35)
    else:
        p_sp = doc.add_paragraph()
        p_sp.paragraph_format.space_after = Pt(4)


def add_h(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    h.paragraph_format.keep_with_next = True
    h.paragraph_format.space_before = Pt(11 if level == 1 else 8)
    h.paragraph_format.space_after = Pt(4)
    for r in h.runs:
        r.font.name = "Liberation Serif"
        r.font.color.rgb = RGBColor(0, 0, 0)
        r.font.size = Pt(12.5 if level == 1 else 11.0)
        r.bold = True
    return h


def add_p(doc, text, bold_prefix=None, italic=False, justify=True, space_after=6, left_indent=0.0, line_spacing=1.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if justify else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    if left_indent > 0:
        p.paragraph_format.left_indent = Inches(left_indent)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Liberation Serif"
        rb.font.size = Pt(11.0)
    r = p.add_run(text)
    r.italic = italic
    r.font.name = "Liberation Serif"
    r.font.size = Pt(11.0)
    return p


def add_bullet(doc, bold_prefix, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Inches(0.30)
    p.paragraph_format.first_line_indent = Inches(-0.15)
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.45
    rb0 = p.add_run("• ")
    rb0.font.name = "Liberation Serif"
    rb0.font.size = Pt(11.0)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Liberation Serif"
        rb.font.size = Pt(11.0)
    r = p.add_run(text)
    r.font.name = "Liberation Serif"
    r.font.size = Pt(11.0)
    return p


def add_rich_eq(doc, parts, eq_num):
    """
    Editable math equation with italicized variables and true Word subscripts/superscripts.
    parts: list of tuples (text, style) where style in {'var', 'sub', 'sup', 'op'}
    """
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.2
    for txt, st in parts:
        r = p.add_run(txt)
        r.font.name = "Liberation Serif"
        r.font.size = Pt(10.5)
        if st == "var":
            r.italic = True
        elif st == "sub":
            r.italic = True
            r.font.subscript = True
        elif st == "sub_op":
            r.italic = False
            r.font.subscript = True
        elif st == "sup":
            r.italic = True
            r.font.superscript = True
        elif st == "sup_op":
            r.italic = False
            r.font.superscript = True
    rn = p.add_run(f"        ({eq_num})")
    rn.font.name = "Liberation Serif"
    rn.font.size = Pt(10.5)
    return p


def add_fig(doc, fname, caption, width_in=6.35):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(os.path.join(FIG_DIR, fname), width=Inches(width_in))

    pc = doc.add_paragraph()
    pc.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pc.paragraph_format.space_before = Pt(1)
    pc.paragraph_format.space_after = Pt(9)
    pc.paragraph_format.line_spacing = 1.2
    rc = pc.add_run(caption)
    rc.font.name = "Liberation Serif"
    rc.font.size = Pt(9.2)
    rc.font.color.rgb = RGBColor(25, 25, 25)


def build_highlights_docx():
    """Creates standalone Highlights editable Word file required by Ocean Engineering Guide for Authors."""
    hdoc = Document()
    for sec in hdoc.sections:
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)
    add_h(hdoc, "Highlights", level=1)
    p_sub = hdoc.add_paragraph()
    r_sub = p_sub.add_run(
        "Quantifying the Contribution of Port-Approach Segment Context to AIS-Based Maritime Anomaly Detection: "
        "A Controlled Isolation Forest Ablation in San Pedro Bay"
    )
    r_sub.italic = True
    r_sub.font.name = "Liberation Serif"
    r_sub.font.size = Pt(10.5)
    p_sub.paragraph_format.space_after = Pt(10)

    for item in HIGHLIGHTS:
        p = hdoc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.15)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.4
        r = p.add_run(f"• {item}")
        r.font.name = "Liberation Serif"
        r.font.size = Pt(11.0)

    out1 = os.path.join(MS_DIR, "Ocean_Engineering_Highlights.docx")
    out2 = os.path.join(DESKTOP, "Ocean_Engineering_Highlights.docx")
    hdoc.save(out1)
    hdoc.save(out2)

    # Also write standalone highlights.tex for the LaTeX ZIP bundle
    htex = os.path.join(MS_DIR, "highlights.tex")
    with open(htex, "w", encoding="utf-8") as f:
        f.write("% Highlights for Ocean Engineering (3-5 bullets, max 85 chars each including spaces)\n")
        f.write("\\begin{itemize}\n")
        for item in HIGHLIGHTS:
            esc = item.replace("%", "\\%")
            f.write(f"  \\item {esc}\n")
        f.write("\\end{itemize}\n")
    print(f"Saved standalone Highlights files: {out1}, {out2}, {htex}")


def main():
    verify_limits()
    build_highlights_docx()

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.95)
        sec.bottom_margin = Inches(0.95)
        sec.left_margin = Inches(0.95)
        sec.right_margin = Inches(0.95)

    # -----------------------------------------------------------------------
    # TITLE PAGE (Strictly per Ocean Engineering Guide for Authors, p. 8)
    # -----------------------------------------------------------------------
    pb = doc.add_paragraph()
    pb.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    rb = pb.add_run("Manuscript Submitted to Ocean Engineering (Original Research Article)")
    rb.italic = True
    rb.font.name = "Liberation Serif"
    rb.font.size = Pt(9.0)
    rb.font.color.rgb = RGBColor(80, 80, 80)

    pt = doc.add_paragraph()
    pt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pt.paragraph_format.space_before = Pt(10)
    pt.paragraph_format.space_after = Pt(10)
    pt.paragraph_format.line_spacing = 1.25
    rt = pt.add_run(
        "Quantifying the Contribution of Port-Approach Segment Context to AIS-Based Maritime Anomaly Detection: "
        "A Controlled Isolation Forest Ablation in San Pedro Bay"
    )
    rt.bold = True
    rt.font.name = "Liberation Serif"
    rt.font.size = Pt(14.5)

    # Author name with lowercase superscript affiliation 'a' and corresponding '*'
    pa = doc.add_paragraph()
    pa.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pa.paragraph_format.space_after = Pt(6)
    r_name = pa.add_run("Arda Çanakçı")
    r_name.font.name = "Liberation Serif"
    r_name.font.size = Pt(11.5)
    r_sup = pa.add_run("a,*")
    r_sup.font.name = "Liberation Serif"
    r_sup.font.size = Pt(11.5)
    r_sup.font.superscript = True

    paff = doc.add_paragraph()
    paff.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paff.paragraph_format.space_after = Pt(4)
    paff.paragraph_format.line_spacing = 1.2
    ra_sup = paff.add_run("a")
    ra_sup.font.name = "Liberation Serif"
    ra_sup.font.size = Pt(9.5)
    ra_sup.font.superscript = True
    ra_txt = paff.add_run(" Department of Marine and Ocean Engineering, Artificial Intelligence Research Center, Esentepe Campus, Kemalpaşa, 54050 Sakarya, Türkiye")
    ra_txt.italic = True
    ra_txt.font.name = "Liberation Serif"
    ra_txt.font.size = Pt(9.8)

    pcor = doc.add_paragraph()
    pcor.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pcor.paragraph_format.space_after = Pt(12)
    rcor = pcor.add_run("* Corresponding author. E-mail address: arda.canakci@example.edu (A. Çanakçı).")
    rcor.font.name = "Liberation Serif"
    rcor.font.size = Pt(9.5)

    # Abstract (unnumbered, <= 200 words)
    add_h(doc, "Abstract", level=1)
    add_p(doc, ABSTRACT_TEXT, line_spacing=1.45)

    add_p(
        doc,
        "Maritime anomaly detection; Automatic Identification System (AIS); Port approach waters; Isolation Forest; Trajectory segmentation; Vessel Traffic Services (VTS).",
        bold_prefix="Keywords: ",
        justify=False,
        space_after=10,
        line_spacing=1.35,
    )

    # -----------------------------------------------------------------------
    # SECTION 1: INTRODUCTION
    # -----------------------------------------------------------------------
    add_h(doc, "1. Introduction", level=1)
    add_p(
        doc,
        "Commercial port approaches represent some of the most navigationally complex and high-consequence confined waters in global maritime "
        "transportation. Within a few tens of kilometers of major port entrances, deep-draft merchant vessels transition from steady open-ocean "
        "steaming through designated Traffic Separation Schemes (TSS), converging precautionary areas, pilot boarding grounds, and narrow breakwater "
        "fairways (Liu et al., 2023; Wei et al., 2022). In these restricted harbor approaches, unexpected deviations from customary lanes, abnormal "
        "speed variations, or unplanned drifting can precede grounding, contact with port infrastructure, or close-quarters collision encounters "
        "(Hörteborn and Ringsberg, 2021; Rong et al., 2021, 2022b; Zhao and Fu, 2022). Because the International Maritime Organization mandates "
        "Class A Automatic Identification System (AIS) transceivers on commercial merchant ships, continuous streams of position, speed over ground "
        "(SOG), course over ground (COG), and static vessel metadata have become the primary civilian observational backbone for digital port "
        "operations, maritime situational awareness, and Vessel Traffic Services (VTS) decision support (Pallotta et al., 2013; Tu et al., 2018; "
        "Riveiro et al., 2018).",
    )
    add_p(
        doc,
        "Despite rapid methodological advances in AIS-based trajectory mining and anomaly detection—spanning density-based spatial clustering, "
        "statistical motion processes, probabilistic neural networks, and self-explainable deep autoencoders (Bai et al., 2023; Zhang et al., 2023; "
        "Nguyen et al., 2022; Zaman et al., 2024; Skat-Rørdam et al., 2025)—practical VTS deployment remains hindered by alarm fatigue caused by "
        "high false-alarm rates in port approaches (Li et al., 2020; Riveiro et al., 2018). A fundamental physical driver of these false alarms is "
        "spatial kinematic non-stationarity. Throughout this study, International System of Units (SI) values are reported alongside customary "
        "maritime navigation units (1 kn = 0.5144 m/s, 1 nm = 1.852 km, and 1°/min = 0.291 mrad/s). Consider cargo vessels approaching the Ports of "
        "Los Angeles and Long Beach (San Pedro Bay): in the outer offshore TSS corridor (≥16.0 km from the breakwater gates), departing cargo ships "
        "cruise at a tight median speed of 4.89 m/s (9.50 kn; interquartile range 0.62 m/s or 1.20 kn) with minimal heading variation (95th-percentile "
        "turn rate 1.53°/min or 0.45 mrad/s). Yet within 3.5–8.0 km of the breakwater, inbound ships routinely decelerate to 3.13 m/s (6.08 kn) to "
        "embark harbor pilots, and inside the breakwater gates (<3.5 km), routine fairway alignment maneuvers produce turn rates exceeding 15°/min "
        "(4.36 mrad/s)—nearly an order of magnitude higher than offshore transit. When a context-agnostic anomaly detector applies uniform waterway-wide "
        "distributions across the entire port approach, routine pilot-boarding deceleration and harbor-entrance turns are repeatedly flagged as false "
        "anomalies, whereas moderate off-track drifts or speed drops in tightly regulated offshore lanes can escape detection.",
    )
    add_p(
        doc,
        "Equally important, evaluating whether port-approach spatial context truly improves anomaly detection requires methodological discipline that "
        "is frequently absent in applied maritime studies. First, when a study simultaneously introduces domain-specific spatial features and switches "
        "from a classical baseline (e.g., DBSCAN or Isolation Forest) to a complex neural architecture, it becomes impossible to separate the effect "
        "of the model from that of the navigational context. Second, because historical public AIS archives rarely carry verified ground-truth incident "
        "labels, controlled synthetic perturbation benchmarks are indispensable for measuring Precision, Recall, F1, Precision–Recall Area Under the "
        "Curve (PR-AUC), and detection latency (Davis and Goadrich, 2006; Saito and Rehmsmeier, 2015)—yet synthetic accuracy must never be conflated "
        "with verified incident detection on real operational traffic. Third, raw AIS broadcasts suffer from coverage blackouts, duplicate messages, "
        "and missing heading fields (Tu et al., 2018; Liang et al., 2024); failing to explicitly flag reception gaps causes linear interpolation "
        "artifacts to masquerade as vessel anomalies.",
    )
    add_p(
        doc,
        "Addressing civilian port safety and human-factors situational awareness in confined harbor waters, this paper designs and executes a "
        "controlled ablation study using real October 2024 NOAA AccessAIS trajectories of cargo vessels in San Pedro Bay (NOAA Office for Coastal "
        "Management and Bureau of Ocean Energy Management, 2024). Holding the Isolation Forest algorithm (Liu et al., 2008) and all of its "
        "hyperparameters strictly fixed, we compare a Global Isolation Forest (G-IF) against a Segment-Contextual Isolation Forest (SC-IF) driven "
        "by residuals conditioned on learned directional shipping-lane centerlines and eight port-approach navigation segments, alongside a Global "
        "Statistical Threshold (GST) and a Contextual Long Short-Term Memory Autoencoder (C-LSTM-AE). The primary contributions of this work are:",
    )
    add_bullet(doc, "Causal Isolation of Port-Approach Segment Context: ",
               "By keeping the Isolation Forest detector identical between G-IF and SC-IF and conducting five-seed feature-group ablations "
               "(route context only, speed/kinematic context only, full segment context, and an explicit inner-zone speed-cap hybrid), we quantify "
               "exactly how each contextual component improves detection accuracy and suppresses real-world false alarms.")
    add_bullet(doc, "Radially Consistent Inbound/Outbound Segmentation: ",
               "We show empirically that compass-bearing heuristics fail in westbound TSS corridors (where departing vessels steer 270°–300°) and "
               "introduce smoothed radial velocity relative to the harbor breakwater entrances to construct physically consistent directional lanes "
               "and approach segments.")
    add_bullet(doc, "Strict Leakage-Free Dual Validation: ",
               "Reference corridors, segment norms, and detectors are learned exclusively on October 1–20 training vessels; operating thresholds are "
               "frozen on a vessel-disjoint validation set across multiple clean false-positive rate (FPR) budgets (α ∈ {1.0%, 2.5%, 5.0%}); "
               "controlled perturbations (four anomaly types × three severities) are evaluated separately from 157 real unperturbed passages of 79 "
               "completely unseen cargo vessels in October 21–31.")
    add_bullet(doc, "Actionable VTS Error Attribution and AIS-Gap Auditing: ",
               "Real-data alarm episodes are decomposed by approach zone and operational cause (pilot deceleration, sharp fairway turns, "
               "off-corridor/anchorage holding, and AIS gaps >300 s), reinforced by four concrete vessel case studies and explicit guidance against "
               "equating statistical anomalies with unlawful behavior.")
    add_p(
        doc,
        "The remainder of this paper is organized as follows. Section 2 reviews related literature in Ocean Engineering and companion maritime "
        "journals and states our testable hypothesis. Section 3 details the San Pedro Bay pilot region, NOAA AccessAIS data audit, and strict "
        "vessel-disjoint partitioning. Section 4 presents the trajectory reconstruction pipeline, radial-velocity segmentation, feature spaces, "
        "compared models, and perturbation protocol. Section 5 reports controlled benchmark results, feature ablations, operating-point and "
        "window-length sensitivity analyses, and unseen-vessel real-data error analysis. Section 6 discusses implications for VTS operations and "
        "study limitations, and Section 7 concludes the study.",
    )

    # -----------------------------------------------------------------------
    # SECTION 2: LITERATURE REVIEW AND RESEARCH HYPOTHESIS
    # -----------------------------------------------------------------------
    add_h(doc, "2. Literature Review and Research Hypothesis", level=1)

    add_h(doc, "2.1. Spatial Route Modeling and Corridor Extraction in Port Approaches", level=2)
    add_p(
        doc,
        "Extracting normative maritime traffic structure from raw AIS point clouds is a foundational step for port safety analysis, collision risk "
        "assessment, and anomaly detection (Pallotta et al., 2013; Fernandez Arguedas et al., 2018; Tu et al., 2018). Early knowledge-discovery "
        "frameworks such as TREAD (Pallotta et al., 2013) identified waypoints, ports, and shipping lanes incrementally from historical tracks to "
        "establish baseline behavioral profiles. Subsequent graph-based maritime traffic network representations (Fernandez Arguedas et al., 2018) "
        "formalized coastal waterways into directed route segments and junction nodes, enabling unsupervised traffic monitoring across multi-corridor basins.",
    )
    add_p(
        doc,
        "Within Ocean Engineering and harbor-engineering literature, increasing attention has focused specifically on the geometric complexity of port "
        "approaches and restricted fairways. Zhou et al. (2019) demonstrated at the Port of Rotterdam approach that ship movement behavior clusters "
        "strongly by vessel class and waterway geometry. Gao and Shi (2020) applied t-SNE and spectral clustering to AIS sub-trajectories to "
        "distinguish distinct ship-handling maneuvers in coastal waters. Meyers et al. (2020) and Kim (2021) quantified semi-continuous spatial "
        "distributions of vessel speeds and lateral positions across estuarine fairways, confirming that traffic density and kinematic variance shift "
        "markedly along the approach axis. Focusing directly on port approaches, Liu et al. (2023) modeled shipping route centerlines and lateral "
        "corridor boundaries from AIS data, while Wei et al. (2022) identified vessel maneuvering hot zones near port entrances where turn rates and "
        "speed changes concentrate. Complementary probabilistic studies by Rong et al. (2021, 2022a) and Silveira et al. (2022) linked local fairway "
        "traffic characteristics and ship-domain parameters to near-collision hotspots, and Liu et al. (2026) recently emphasized multi-phase trajectory "
        "decomposition across port arrival, anchorage, and berthing stages. Similarly, AIS-based analyses of Vessel Speed Reduction (VSR) zones "
        "(Woo and Im, 2022) confirm that regulatory or voluntary speed policies create sharp spatial speed gradients near commercial ports.",
    )
    add_p(
        doc,
        "For spatial clustering of AIS trajectories, density-based algorithms rooted in DBSCAN (Schubert et al., 2017) remain widely used because "
        "they naturally separate dense shipping lanes from sparse outliers. Recent Ocean Engineering adaptations—such as adaptive-threshold fast "
        "DBSCAN preserving trajectory feature points (Bai et al., 2023) and co-clustering spatio-temporal pattern extraction (Wang et al., 2017)—improve "
        "computational efficiency and shape preservation. However, single-threshold density clustering can inadvertently discard legitimate lower-density "
        "offshore TSS lanes when point density decays with radial distance from the port, motivating directional arc-length clustering of complete "
        "approach passages.",
    )

    add_h(doc, "2.2. Unsupervised, Probabilistic, and Deep AIS Anomaly Detection", level=2)
    add_p(
        doc,
        "Maritime anomaly detection methods broadly fall into four families (Riveiro et al., 2018): (i) rule-based and statistical threshold detectors, "
        "(ii) trajectory clustering and density outlier detectors, (iii) tree-based isolation and stochastic-process models, and (iv) deep representation "
        "and reconstruction networks. Among clustering-based detectors in Ocean Engineering, Liu et al. (2022) combined immune genetic optimization with "
        "spectral clustering to detect abnormal course and speed trajectories in port waters, while Zhang et al. (2023) paired trajectory clustering "
        "with multi-attribute deviation scoring to flag route and kinematic outliers. Xie et al. (2024) modeled ship behavior trajectories to detect "
        "combined spatial and velocity anomalies along coastal waterways, and Chang and Kao (2026) introduced a chaos-based two-stage abnormal behavior "
        "framework. On the stochastic-process side, Zaman et al. (2024) modeled AIS kinematics as an online Ornstein–Uhlenbeck process to detect drift, "
        "speed, and course excursions continuously, while Yu et al. (2021) integrated Bayesian networks and evidential reasoning for dynamic ship risk "
        "evaluation. Supervised kinematic anomaly classification has also been explored when labeled behavior classes exist (Liu et al., 2024).",
    )
    add_p(
        doc,
        "Deep learning architectures have gained prominence for capturing nonlinear spatio-temporal dependencies. Murray and Perera (2020) introduced "
        "a dual linear autoencoder for historical AIS trajectory prediction, and Nguyen et al. (2022) proposed GeoTrackNet, combining a variational "
        "recurrent neural network over discrete spatial-kinematic embeddings with a contrario statistical detection to flag abnormal tracks across large "
        "maritime domains. In Ocean Engineering, Qi et al. (2026) developed a multi-scale convolutional autoencoder for trajectory anomaly detection, "
        "and Skat-Rørdam et al. (2025) proposed SEAuAIS, a self-explainable physics-informed autoencoder evaluated in both sparse Arctic waters and "
        "dense maritime corridors. Meanwhile, Isolation Forest (Liu et al., 2008) offers a compelling non-parametric alternative: by recursively "
        "partitioning feature space with random axis-aligned splits, it isolates rare anomalous windows with short path lengths in O(n log ψ) time "
        "without assuming Gaussianity or requiring GPU training. Yet in maritime applications, Isolation Forest is almost always applied to global "
        "raw kinematic features as a weak baseline rather than paired with port-approach segment residuals.",
    )

    add_h(doc, "2.3. Validation Protocols, Imbalanced Metrics, and AIS Data-Quality Confounders", level=2)
    add_p(
        doc,
        "Evaluating maritime anomaly detectors poses well-documented methodological challenges (Riveiro et al., 2018). Because genuine maritime "
        "anomalies are rare (typically <1–5% of windows), Receiver Operating Characteristic (ROC) curves can appear overly optimistic under severe "
        "class imbalance; Precision–Recall (PR) curves and PR-AUC provide far more informative discrimination of operational false-alarm trade-offs "
        "(Davis and Goadrich, 2006; Saito and Rehmsmeier, 2015). Equally critical for VTS deployment is human-factors impact: Li et al. (2020) "
        "demonstrated that excessive false alerts directly elevate cognitive workload and operator fatigue in traffic control centers.",
    )
    add_p(
        doc,
        "Data quality introduces an additional confounder rarely quantified in detection tables. Raw terrestrial and satellite AIS feeds contain "
        "reception gaps, VHF message collisions, spoofing/multipath jumps, and incomplete static or gyro-heading fields (Tu et al., 2018; Sun et al., "
        "2023). Liang et al. (2024) highlighted in Ocean Engineering (AISClean) that unmitigated AIS uncertainty degrades downstream trajectory "
        "reconstruction and analysis. When uniform resampling linearly interpolates across multi-minute blackouts without retaining gap metadata, "
        "detectors can raise false kinematic alarms purely due to missing messages. Finally, Xu et al. (2019) and Riveiro et al. (2018) caution that "
        "statistical trajectory deviations frequently reflect benign operational realities—weather routing, berth congestion, or anchorage holding—and "
        "must not be conflated with illegal conduct or security threats without corroborating domain evidence.",
    )

    add_h(doc, "2.4. Research Gap and Testable Hypothesis", level=2)
    add_p(
        doc,
        "Table 1 synthesizes 17 closely related peer-reviewed studies across data, methodology, anomaly focus, and validation design. Three concrete "
        "gaps emerge: (1) confounded context evaluation, where prior studies seldom isolate the incremental contribution of port-approach navigation "
        "segments on an identical anomaly detector architecture; (2) threshold and vessel leakage, where validation thresholds are rarely frozen on "
        "strictly vessel-disjoint splits prior to testing and unseen-vessel real-world alarm rates are seldom decomposed by approach zone and "
        "operational cause; and (3) under-reported AIS gap confounders, where multi-minute AIS reception blackouts are infrequently flagged alongside "
        "alarm logs to distinguish sensor artifacts from ship maneuvers.",
    )
    add_table(
        doc,
        "Table 1. Comparative synthesis of closely related AIS trajectory modeling and maritime anomaly detection studies in Ocean Engineering and companion journals.",
        ["Study", "Data & Region", "Method", "Anomaly / Task Focus", "Validation & Port-Context Role"],
        [
            ["Pallotta et al. (2013)", "Coastal / Mediterranean AIS", "TREAD incremental waypoints", "Route dev. & prediction", "Visual cases + synthetic checks; no IF ablation"],
            ["Fernandez Arguedas et al. (2018)", "European coastal AIS", "Directed traffic network graphs", "Off-network route anomalies", "Network-level alerting; coarse coastal scale"],
            ["Zhou et al. (2019)", "Rotterdam approach AIS", "Behavioral clustering", "Vessel class & behavior", "Real traffic clustering; no anomaly ablation"],
            ["Gao and Shi (2020)", "Coastal / port AIS", "t-SNE + spectral clustering", "Sub-trajectory maneuvers", "Qualitative pattern check; no alarm metrics"],
            ["Murray and Perera (2020)", "Coastal AIS (Tromsø)", "Dual linear autoencoder", "Trajectory prediction", "Prediction RMSE; global latent model"],
            ["Nguyen et al. (2022)", "Brittany / Ushant AIS", "GeoTrackNet (VRNN + a contrario)", "Route/speed anomalies", "Real + synthetic cases; deep probabilistic model"],
            ["Liu et al. (2022)", "Port waters AIS", "Immune genetic spectral clust.", "Course/speed abnormal tracks", "Synthetic + visual cases; no fixed-model ablation"],
            ["Wei et al. (2022)", "Port approach AIS", "Hot-zone spatial clustering", "Maneuvering hot zones", "Traffic risk characterization; no detector test"],
            ["Bai et al. (2023)", "Coastal fairway AIS", "Adaptive fast DBSCAN", "Trajectory clustering", "Clustering validity indices; spatial density only"],
            ["Liu et al. (2023)", "Port approach AIS", "Shipping route modeling", "Fairway centerlines & widths", "Port geometry modeled; not ablated in IF"],
            ["Zhang et al. (2023)", "Multi-vessel AIS", "Clustering + anomaly scoring", "Route & kinematic outliers", "Real + synthetic tracks; mixed architecture"],
            ["Liang et al. (2024)", "Uncertain coastal AIS", "AISClean reconstruction", "Gap/noise restoration", "Reconstruction RMSE; highlights gap artifacts"],
            ["Liu et al. (2024)", "Maritime surveillance AIS", "Kinematic anomaly classifier", "Kinematic anomaly classes", "Supervised classification on labeled tracks"],
            ["Xie et al. (2024)", "Coastal waterway AIS", "Ship behavior trajectory model", "Route/speed anomalies", "Test precision/recall; no segment ablation"],
            ["Zaman et al. (2024)", "Maritime AIS streams", "Online Ornstein–Uhlenbeck", "Drift/speed/course anomalies", "Online likelihood scoring; continuous process"],
            ["Skat-Rørdam et al. (2025)", "Svalbard & dense AIS", "SEAuAIS (physics-informed AE)", "Interpretable anomalies", "Controlled + real evaluation; deep AE model"],
            ["Qi et al. (2026)", "Coastal AIS tracks", "Multi-scale Conv-AE", "Spatio-temporal anomalies", "Deep reconstruction benchmark; no IF ablation"],
            ["This study", "San Pedro Bay (AccessAIS, Cargo 70–79)", "GST, G-IF, SC-IF (ablated), C-LSTM-AE", "Route dev., speed drop, inner overspeed, loitering", "Vessel-disjoint split; frozen Val thresholds (α sweep); controlled benchmark + unseen-vessel real error audit"],
        ],
        bold_rows=[17],
        midrules_after=[16],
        note="Note: AE = autoencoder; IF = Isolation Forest; RMSE = root-mean-square error; VRNN = variational recurrent neural network.",
        font_sz=7.4,
    )
    add_p(
        doc,
        "Conditioning sliding-window AIS features on port-approach navigation segments (radial approach zone × radially defined inbound/outbound "
        "transit direction relative to learned directional lane centerlines) within an identical Isolation Forest architecture (SC-IF) yields "
        "statistically significant improvements in controlled anomaly detection performance (PR-AUC, F1, and clean false-positive rate) over both "
        "a Global Statistical Threshold (GST) and a Global Isolation Forest (G-IF), while substantially reducing sustained false-alarm episodes "
        "caused by routine pilot-boarding deceleration and harbor-entrance turns on unseen vessels in real AIS traffic.",
        bold_prefix="Hypothesis (H1): ",
        italic=True,
        left_indent=0.25,
    )

    # -----------------------------------------------------------------------
    # SECTION 3: STUDY AREA AND AIS DATASET
    # -----------------------------------------------------------------------
    add_h(doc, "3. Study Area and AIS Dataset", level=1)
    add_h(doc, "3.1. Pilot Region: San Pedro Bay Port Approach", level=2)
    add_p(
        doc,
        "The pilot study region covers the maritime approach to the Ports of Los Angeles (POLA) and Long Beach (POLB) in San Pedro Bay, California, "
        "bounded by 33.45°N–33.80°N and 118.50°W–118.05°W (approximately 39 km × 42 km). Together, POLA and POLB constitute the highest-volume "
        "container port complex in the United States. Incoming and outgoing deep-draft vessels navigate two primary Traffic Separation Scheme (TSS) "
        "corridors—the Western TSS (linking Santa Barbara Channel and trans-Pacific routes) and the Southern TSS (linking southern coastal and Panama "
        "routes)—which converge in the San Pedro Bay Precautionary Area immediately south of the Federal Breakwater. Vessels enter and exit the inner "
        "harbor through two narrow breakwater gates: Angel's Gate (33.7083°N, 118.2508°W, serving POLA) and Queen's Gate (33.7230°N, 118.1830°W, serving POLB).",
    )
    add_p(
        doc,
        "Operationally, San Pedro Bay enforces two well-defined spatial kinematic regimes relevant to contextual anomaly detection: (i) a Voluntary "
        "Vessel Speed Reduction (VSR) zone encouraging commercial ships to steam at ≤6.17 m/s (12.0 kn) within 37.0–74.1 km (20–40 nm) of Point "
        "Fermin (Woo and Im, 2022), producing tightly regulated offshore speeds around 4.6–5.1 m/s (9–10 kn); and (ii) mandatory pilot boarding and "
        "breakwater alignment within 3.0–8.0 km of the gates, where vessels decelerate sharply to 2.1–3.6 m/s (4–7 kn) and execute high-curvature "
        "turns into the harbor channels.",
    )
    add_h(doc, "3.2. NOAA AccessAIS Data Audit and Strict Vessel-Disjoint Partitioning", level=2)
    add_p(
        doc,
        "One full calendar month of terrestrial AIS records (October 1–31, 2024) was retrieved from the NOAA MarineCadastre AccessAIS portal "
        "(NOAA Office for Coastal Management and Bureau of Ocean Energy Management, 2024). Table 2 documents the complete data audit and partitioning "
        "pipeline. The raw archive comprises 4,449,920 records across 1,605 unique vessels spanning pleasure craft, tugs, passenger ferries, tankers, "
        "and cargo ships. To isolate spatial port-approach context from cross-class behavioral heterogeneity in this pilot investigation, we focus on "
        "a single commercial vessel class: Cargo vessels (AIS vessel types 70–79), which represent 460,541 raw records across 286 unique vessels, "
        "100% equipped with Class A AIS transceivers (186 general cargo/container type 70; 57 hazard-A type 71; 19 hazard-D type 74; 11 type 79; and "
        "13 across types 72, 73, and 77).",
    )
    add_table(
        doc,
        "Table 2. Audit of the October 2024 NOAA AccessAIS dataset for San Pedro Bay and strict temporal, vessel-disjoint partitioning of valid cargo port-approach passages.",
        ["Data Processing Stage / Partition", "Records / Windows", "Passages", "Unique Vessels"],
        [
            ["Panel A: Raw AIS audit and cleaning (Oct 1–31, 2024)", "", "", ""],
            ["All raw AIS records (33.45°–33.80°N, 118.50°–118.05°W)", "4,449,920", "—", "1,605"],
            ["Cargo vessels only (AIS types 70–79; 100% Class A)", "460,541", "—", "286"],
            ["  Missing SOG / COG / Heading in raw cargo records", "0 / 79,104 / 12,847", "—", "—"],
            ["After chronological sort & exact (mmsi, ts) deduplication", "460,448 (93 dropped)", "—", "286"],
            ["Underway points (SOG ∈ [0.26, 15.43] m/s, non-moored)", "79,405", "1,142 raw segs", "283"],
            ["  Logged raw AIS gaps >300 s / >1,200 s; jumps >5.0 km", "1,288 / 814 / 14", "—", "—"],
            ["Valid port-approach passages (≥15 pts, ≥900 s, ≥5.0 km)", "651 resampled tracks", "651 (307 In / 243 Out / 101 Lat)", "280"],
            ["  Median raw sampling interval / duration / span", "70 s / 146.6 min / 25.6 km", "—", "—"],
            ["Panel B: Vessel-disjoint temporal split (5-min windows, 1-min stride)", "", "", ""],
            ["Train (Oct 1–20, 65% of early vessels)", "41,781 clean win", "294", "130"],
            ["Validation (Oct 1–20, 15% of early vessels; clean + pert.)", "30,709 (2,417 pos)", "51 clean + 157 pert.", "30"],
            ["Controlled Test (Oct 1–20, 20% of early vessels; clean + pert.)", "32,917 (2,427 pos)", "83 clean + 168 pert.", "41"],
            ["Future Unseen Real (Oct 21–31, never seen in Oct 1–20)", "22,116 real win", "157", "79"],
            ["Future Returning Real (Oct 21–31, seen in Oct 1–20; excluded)", "—", "66", "33"],
        ],
        bold_rows=[0, 9, 10, 12, 13],
        midrules_after=[8],
        note="Note: Underway speed filter [0.26, 15.43] m/s corresponds to [0.5, 30.0] kn (1 kn = 0.5144 m/s); 300 s = 5 min, 900 s = 15 min, 1,200 s = 20 min; median duration 146.6 min = 8,796 s.",
        font_sz=8.0,
    )
    add_p(
        doc,
        "As documented in Table 2, 93 exact duplicate (mmsi, timestamp) entries were removed, and raw reception gaps exceeding 300 s (5 min; 1,288 "
        "occurrences), gaps exceeding 1,200 s (20 min; 814 occurrences), and unrealistic coordinate jumps >5.0 km (14 occurrences) were logged. "
        "Crucially, the NOAA AccessAIS dataset contains no verified ground-truth incident labels. To eliminate both temporal and vessel-identity data "
        "leakage, passages starting before October 21 (428 valid passages across 201 vessels) are partitioned strictly by unique Maritime Mobile Service "
        "Identity (MMSI) into Train (65%, 130 vessels), Validation (15%, 30 vessels), and Controlled Test (20%, 41 vessels). Passages starting on or "
        "after October 21 by the 79 cargo vessels that never appeared during October 1–20 (157 passages, 22,116 windows) form the independent Future "
        "Unseen Real evaluation set.",
    )

    # -----------------------------------------------------------------------
    # SECTION 4: METHODOLOGY
    # -----------------------------------------------------------------------
    add_h(doc, "4. Methodology", level=1)
    add_h(doc, "4.1. Trajectory Reconstruction, Gap Flagging, and Resampling", level=2)
    add_p(
        doc,
        "Raw cargo AIS messages are sorted by (mmsi, timestamp) and filtered to underway points satisfying SOG ∈ [0.26, 15.43] m/s ([0.5, 30.0] kn), "
        "removing berthed vessels (navigation_status = 5 with SOG < 0.77 m/s or 1.5 kn). Consecutive broadcasts from the same vessel are split into "
        "separate trajectory segments whenever the inter-message gap exceeds Δt > 1,200 s (20 min) or the Haversine step displacement exceeds 5.0 km. "
        "Short intra-harbor shifts (<15 AIS points, duration <900 s, or net displacement <5.0 km) are excluded, retaining 651 complete port-approach "
        "passages. Each passage is projected onto a local tangent plane (x, y) in kilometers centered at (φ0, λ0) = (33.62°N, −118.22°W) as given in Eq. (1):",
    )
    add_rich_eq(doc, [
        ("x", "var"), ("t", "sub"), (" = (", "op"), ("λ", "var"), ("t", "sub"), (" − ", "op"),
        ("λ", "var"), ("0", "sub_op"), (") · 111.32 cos(", "op"), ("φ", "var"), ("0", "sub_op"),
        ("),      ", "op"),
        ("y", "var"), ("t", "sub"), (" = (", "op"), ("φ", "var"), ("t", "sub"), (" − ", "op"),
        ("φ", "var"), ("0", "sub_op"), (") · 111.32", "op"),
    ], "1")
    add_p(
        doc,
        "and linearly resampled onto a uniform Δt = 60 s (1 min) grid to ensure consistent window spans and minute-level detection latency measurement. "
        "Rather than interpolating raw COG across the 0°/360° discontinuity, kinematic course θt is derived directly from spatial gradients via Eq. (2):",
    )
    add_rich_eq(doc, [
        ("θ", "var"), ("t", "sub"), (" = atan2(d", "op"), ("x", "var"), ("/d", "op"), ("t", "var"),
        (", d", "op"), ("y", "var"), ("/d", "op"), ("t", "var"), (") mod 360°", "op"),
    ], "2")
    add_p(
        doc,
        "with signed angular turn rate ωt = ((θt − θt−1 + 180°) mod 360°) − 180° (°/min; 1°/min = 0.291 mrad/s) and longitudinal acceleration "
        "at = vt − vt−1 (kn/min; 1 kn/min = 8.57 × 10⁻³ m/s²). Critically, every resampled timestamp stores the underlying raw AIS inter-message span "
        "ais_gap_sec(t) = tright − tleft so that interpolation bridges spanning >300 s (5 min) remain explicitly flagged as potential reception "
        "artifacts (Liang et al., 2024). Local traffic congestion is captured via neighbor_count, defined as the number of distinct underway cargo "
        "vessels within a 3.0 km radius during the same 120 s (2 min) time bucket.",
    )

    add_h(doc, "4.2. Radial-Velocity Port-Approach Segmentation and Directional Lane Centerlines", level=2)
    add_p(
        doc,
        "All spatial corridor models and statistical segment norms are learned exclusively on the 294 Training passages. For each point pt, let "
        "dgate(pt) = min(dHav(pt, Angel's Gate), dHav(pt, Queen's Gate)) denote the minimum Haversine distance to the two San Pedro breakwater "
        "entrances. Based on San Pedro Bay operational geometry, we partition dgate into four radial port-approach zones zt ∈ {0, 1, 2, 3} according to Eq. (3):",
    )
    add_rich_eq(doc, [
        ("z", "var"), ("t", "sub"),
        (" = 0 (Z1: <3.5 km);  1 (Z2: 3.5–8.0 km);  2 (Z3: 8.0–16.0 km);  3 (Z4: ≥16.0 km)", "op"),
    ], "3")
    add_p(
        doc,
        "Preliminary diagnostics revealed an important maritime geometry pitfall: simple compass-angle thresholds (e.g., classifying bearings "
        "285°–95° as inbound) systematically misclassify outbound ships departing via the Western TSS lane on west-northwesterly courses (270°–300°), "
        "inflating median outer-outbound cross-track error from 0.255 km to 3.818 km. To achieve geometry-invariant directional separation across all "
        "TSS arms, instantaneous transit direction bt ∈ {0 = Inbound, 1 = Outbound} and segment index st are computed from the 5-minute (300 s) "
        "moving-average radial velocity toward or away from the breakwater gates using Eq. (4):",
    )
    add_rich_eq(doc, [
        ("b", "var"), ("t", "sub"), (" = I(d", "op"), ("d̃", "var"), ("gate", "sub_op"), ("(", "op"),
        ("t", "var"), (")/d", "op"), ("t", "var"), (" > 0),      ", "op"),
        ("s", "var"), ("t", "sub"), (" = 2", "op"), ("z", "var"), ("t", "sub"), (" + ", "op"),
        ("b", "var"), ("t", "sub"), (" ∈ {0, 1, ..., 7}", "op"),
    ], "4")
    add_p(
        doc,
        "Within each transit direction b ∈ {0, 1}, training passages are arc-length resampled to 30 equidistant points and clustered using K-means "
        "(K = 5 lanes per direction, 20 random initializations) to derive coordinate-wise median reference centerlines (densified to 120 waypoints "
        "per lane; Fig. 1a). Unlike single-scale DBSCAN on raw point clouds—which can prune sparser offshore TSS branches—trajectory-level arc-length "
        "clustering preserves every outbound and inbound TSS corridor cleanly. For any observation pt, a KD-tree over same-direction centerlines "
        "yields directional cross-track distance droute(pt) and course alignment error Δθlane(pt) = |angdiff(θt, θlane)|, while an undirected KD-tree "
        "over all centerlines supplies the context-agnostic distance dglobal(pt). In addition, a directional spatial k-NN tree (k = 35 nearest "
        "same-direction underway training points) estimates the local spatial speed median v̂loc(pt) and robust scale σ̂loc(pt) = max(IQRloc/1.349, "
        "0.85 kn) (equivalent floor 0.44 m/s).",
    )
    add_p(
        doc,
        "Table 3 and Fig. 1b reveal the stark kinematic regime shift learned across the eight segments: median outbound speed declines smoothly from "
        "4.89 m/s (9.50 kn, IQR 0.62 m/s) in Z4 to 3.33 m/s (6.47 kn) in Z1; inbound median speed reaches its minimum (3.13 m/s or 6.08 kn) inside "
        "Z2 during pilot boarding; and 95th-percentile rate of turn expands tenfold from 1.42°/min (0.41 mrad/s) in Z4 to 15.79°/min (4.59 mrad/s) "
        "in Z1. Median cross-track distance to the learned directional centerlines stays uniformly tight (0.175–0.475 km) across all eight segments.",
    )
    add_table(
        doc,
        "Table 3. Port-approach navigation segment profiles learned exclusively from October 1–20 training passages (N = 294 passages, 130 cargo vessels, underway points SOG ≥ 0.77 m/s [1.5 kn]).",
        ["Approach Zone", "Dir.", "Points", "Med. SOG, m/s (kn)", "IQR SOG, m/s (kn)", "5th–95th SOG (kn)", "Med. d_route (km)", "95th ROT (°/min)"],
        [
            ["Z1: Inner (<3.5 km)", "Inbound", "4,109", "3.51 (6.83)", "1.59 (3.09)", "[2.8, 10.4]", "0.175", "14.91"],
            ["Z1: Inner (<3.5 km)", "Outbound", "4,264", "3.33 (6.47)", "1.52 (2.96)", "[2.2, 9.3]", "0.219", "15.79"],
            ["Z2: Pilot (3.5–8.0 km)", "Inbound", "4,636", "3.13 (6.08)", "1.83 (3.56)", "[2.1, 9.6]", "0.475", "11.90"],
            ["Z2: Pilot (3.5–8.0 km)", "Outbound", "4,215", "4.14 (8.04)", "2.58 (5.01)", "[2.0, 11.3]", "0.288", "11.72"],
            ["Z3: Precaut. (8.0–16.0 km)", "Inbound", "7,369", "4.22 (8.20)", "1.20 (2.33)", "[4.1, 11.0]", "0.308", "7.12"],
            ["Z3: Precaut. (8.0–16.0 km)", "Outbound", "5,509", "4.80 (9.33)", "0.69 (1.34)", "[7.1, 11.7]", "0.272", "6.40"],
            ["Z4: Outer (≥16.0 km)", "Inbound", "5,903", "4.63 (9.00)", "0.93 (1.80)", "[5.9, 11.3]", "0.223", "1.42"],
            ["Z4: Outer (≥16.0 km)", "Outbound", "4,498", "4.89 (9.50)", "0.62 (1.20)", "[7.7, 12.1]", "0.255", "1.53"],
        ],
        midrules_after=[1, 3, 5],
        note="Note: SI conversions: 1 kn = 0.5144 m/s; 1°/min = 0.291 mrad/s. IQR = interquartile range; ROT = rate of turn; SOG = speed over ground.",
        font_sz=7.8,
    )
    add_fig(
        doc,
        "Figure_1.png",
        "Fig. 1. San Pedro Bay pilot region and learned port-approach kinematics on the training set (294 cargo passages, 130 vessels): (a) directional inbound and outbound shipping-lane centerlines overlaid on approach zone rings Z1–Z4 and breakwater gates (Angel's Gate for POLA and Queen's Gate for POLB); (b) median speed over ground (±IQR/2, in m/s) and 95th-percentile rate of turn across zones Z1–Z4. Map lines delineate study areas and do not necessarily depict accepted national boundaries.",
    )

    add_h(doc, "4.3. Sliding-Window Feature Spaces: Global vs. Segment-Contextual Residuals", level=2)
    add_p(
        doc,
        "Resampled tracks are transformed into overlapping sliding windows of length W minutes (primary W = 5 min or 300 s; sensitivity tested across "
        "W ∈ {3, 5, 7, 10} min) with stride 1 min (60 s). Within each segment s ∈ {0, ..., 7}, point-level robust residuals are computed relative to "
        "training-set medians μ̃·,s and robust scales σ̃·,s = max(IQR·,s/1.349, ε) as defined in Eq. (5):",
    )
    add_rich_eq(doc, [
        ("z", "var"), ("route", "sub_op"), ("(", "op"), ("t", "var"), (") = max(0, (", "op"),
        ("d", "var"), ("route", "sub_op"), ("(", "op"), ("p", "var"), ("t", "sub"), (") − ", "op"),
        ("μ̃", "var"), ("d,s", "sub"), (")/", "op"), ("σ̃", "var"), ("d,s", "sub"), ("),      ", "op"),
        ("z", "var"), ("loc,sog", "sub_op"), ("(", "op"), ("t", "var"), (") = (", "op"),
        ("v", "var"), ("t", "sub"), (" − ", "op"), ("v̂", "var"), ("loc", "sub_op"), ("(", "op"),
        ("p", "var"), ("t", "sub"), ("))/", "op"), ("σ̂", "var"), ("loc", "sub_op"), ("(", "op"),
        ("p", "var"), ("t", "sub"), (")", "op"),
    ], "5")
    add_p(
        doc,
        "with analogous segment-standardized excesses for lane course alignment zθ(t), absolute turn rate zrot(t), and longitudinal acceleration "
        "zacc(t) (clipped to avoid single-point numerical blow-up). Table 4 specifies the exact 11-dimensional Global Feature Vector and "
        "13-dimensional Segment-Contextual Residual Vector (plus the optional inner-zone VSR speed-cap feature evaluated in Section 5.3).",
    )
    add_table(
        doc,
        "Table 4. Exact mathematical specification of the sliding-window feature spaces contrasting context-agnostic global features (11 dims) and port-approach segment-contextual features (13 dims).",
        ["Space", "Feature Name", "Window Definition (t ∈ [k−W+1, k])", "Physical / Maritime Meaning"],
        [
            ["Global (11)", "g_d_route_mean, max", "mean(d_global), max(d_global) [km]", "Undirected distance to nearest lane"],
            ["Global (11)", "g_sog_mean, std, min, max", "mean / std / min / max (v_t) [kn]", "Unconditioned window speed stats"],
            ["Global (11)", "g_rot_mean, max", "mean(|ω_t|), max(|ω_t|) [°/min]", "Unconditioned rate of turn"],
            ["Global (11)", "g_acc_max", "max(|a_t|) [kn/min]", "Peak speed change magnitude"],
            ["Global (11)", "g_low_speed_frac", "(1/W) Σ I(v_t < 2.5 kn)", "Global low-speed / stop fraction"],
            ["Global (11)", "g_neighbor_mean", "mean(neighbor_count_t)", "Nearby cargo vessels within 3.0 km"],
            ["Contextual (13)", "c_z_route_mean, max", "mean(z_route), max(z_route) [σ]", "Segment-scaled directional off-track"],
            ["Contextual (13)", "c_z_local_sog_mean", "mean(z_{loc,sog}) [σ]", "Signed speed residual vs. local k-NN"],
            ["Contextual (13)", "c_z_local_sog_abs_mean, max", "mean(|z_{loc,sog}|), max(|z_{loc,sog}|)", "Absolute local speed anomaly magnitude"],
            ["Contextual (13)", "c_z_sog_seg_mean", "mean((v_t − μ̃_{v,s})/σ̃_{v,s})", "Segment-level signed speed residual"],
            ["Contextual (13)", "c_z_cog_mean, max", "mean(z_θ), max(z_θ) [σ]", "Course misalignment vs. lane bearing"],
            ["Contextual (13)", "c_z_rot_mean, max", "mean(z_rot), max(z_rot) [σ]", "Turn rate excess above local zone norm"],
            ["Contextual (13)", "c_z_acc_max", "max(z_acc) [σ]", "Acceleration excess above zone norm"],
            ["Contextual (13)", "c_low_speed_outer", "(1/W) Σ I(v_t < 3.5 kn ∧ z_t ≥ 2)", "Active-corridor (Z3–Z4) loitering flag"],
            ["Contextual (13)", "c_neighbor_mean", "mean(neighbor_count_t)", "Local cargo traffic density (3.0 km)"],
            ["Hybrid Ext.", "c_inner_speed_cap_excess", "I(z_k ≤ 1) · max(0, max(v_t) − 9.5)", "Explicit inner-zone VSR speed cap"],
        ],
        midrules_after=[5, 14],
        note="Note: Speed thresholds 2.5 kn = 1.29 m/s, 3.5 kn = 1.80 m/s, and 9.5 kn = 4.89 m/s; contextual residuals are dimensionless robust z-scores (σ).",
        font_sz=7.6,
    )

    add_h(doc, "4.4. Comparable Anomaly Detection Models", level=2)
    add_p(doc, "All four models are trained strictly on the 41,781 clean training windows:")
    add_bullet(doc, "GST (Global Statistical Threshold): ",
               "Computes the root-mean-square robust z-score across the 11-dimensional global feature vector via Eq. (6):")
    add_rich_eq(doc, [
        ("S", "var"), ("GST", "sub_op"), ("(", "op"), ("x", "var"), ("glob", "sup_op"), ("w", "sub"),
        (") = [ (1/", "op"), ("D", "var"), (") Σ", "op"), ("j=1..D", "sub"),
        (" min(20, |(", "op"), ("x", "var"), ("w,j", "sub"), (" − ", "op"), ("μ̃", "var"), ("j", "sub"),
        (")/", "op"), ("σ̃", "var"), ("j", "sub"), ("|)", "op"), ("2", "sup_op"), (" ]", "op"), ("1/2", "sup_op"),
    ], "6")
    add_bullet(doc, "G-IF (Global Isolation Forest): ",
               "Standard Isolation Forest (Liu et al., 2008) with T = 250 isolation trees and subsample size ψ = 512 fitted on the global features. "
               "The anomaly score is the negated decision function (higher values indicate shorter expected isolation path length E[h(x)]).")
    add_bullet(doc, "SC-IF (Segment-Contextual Isolation Forest — Proposed): ",
               "Identical Isolation Forest architecture (T = 250, ψ = 512, identical random seeds) fitted on the contextual residual features. "
               "Holding the detector identical guarantees that differences between SC-IF and G-IF isolate the causal value of port-approach context.")
    add_bullet(doc, "C-LSTM-AE (Contextual LSTM Autoencoder): ",
               "A PyTorch sequence autoencoder operating on 5-step sequences of robust-scaled contextual features (24-unit single-layer LSTM encoder, "
               "repeated final hidden state into a 24-unit LSTM decoder and linear projection; trained for 14 epochs with Adam, learning rate 3×10⁻³, "
               "weight decay 10⁻⁴, batch size 256). Windows are scored by sequence reconstruction mean squared error (MSE).")

    add_h(doc, "4.5. Controlled Perturbation Protocol, Frozen Calibration, and Metrics", level=2)
    add_p(
        doc,
        "To measure Precision, Recall, F1, PR-AUC, ROC-AUC, false-alarm rates, and detection latency without relying on unavailable real incident "
        "labels, we keep all unperturbed validation (51 passages) and test (83 passages) tracks intact as clean negatives and inject physically "
        "consistent perturbations into separate trajectory copies across four anomaly types and three severity tiers (mild, moderate, severe; up to "
        "14 passages per type-severity cell):",
    )
    add_bullet(doc, "Route Deviation: ",
               "Raised-cosine lateral excursion perpendicular to local vessel heading with peak cross-track amplitude 1.0, 1.8, or 2.8 km over "
               "15–25 min (900–1,500 s), updating kinematic COG consistently along the deviated curve.")
    add_bullet(doc, "Speed Drop (Z3–Z4): ",
               "Smooth sinusoidal speed loss of −1.80, −2.68, or −3.60 m/s (−3.5, −5.2, or −7.0 kn, floored at 0.62 m/s or 1.2 kn) in active "
               "mid/outer corridors where normal cargo speed is 4.22–4.89 m/s (8.2–9.5 kn).")
    add_bullet(doc, "Inner-Zone Overspeeding (Z1–Z2): ",
               "Smooth speed surge of +1.80, +2.68, or +3.60 m/s (+3.5, +5.2, or +7.0 kn, capped at 9.26 m/s or 18.0 kn) inside the breakwater "
               "and pilot-boarding zones where normal speeds are reduced.")
    add_bullet(doc, "Unplanned Loitering / Drifting (Z3–Z4): ",
               "Speed reduction to 1.13, 0.67, or 0.31 m/s (2.2, 1.3, or 0.6 kn) coupled with a slow looping drift (radius 0.25–0.45 km) and "
               "heading oscillations (±25°, ±45°, or ±75°) in active transit lanes.")
    add_p(
        doc,
        "Fig. 2 illustrates representative controlled perturbations overlaid on the San Pedro Bay corridor centerlines. A sliding window is labeled "
        "positive (yw = 1) if at least two of its W minutes fall within the perturbed event interval. For each model m, the alarm threshold τm(α) is "
        "set strictly on the clean validation windows as the (1 − α) quantile (α = 2.5% primary balanced operating point; α ∈ {1.0%, 2.5%, 5.0%} in "
        "sensitivity sweeps) and kept frozen on all held-out test and future real-data evaluations. Following Saito and Rehmsmeier (2015), we "
        "prioritize PR-AUC alongside F1, Precision, Recall, ROC-AUC, Clean Window FPR, Normal-Passage Sustained False-Alarm Rate (fraction of clean "
        "passages with ≥2 consecutive alarmed minutes), Event Recall, and Median/Mean Detection Latency (minutes elapsed from anomaly onset to first "
        "true alarm). Statistical significance of PR-AUC differences is tested via paired passage-level bootstrap resampling (300 resamples).",
    )
    add_fig(
        doc,
        "Figure_2.png",
        "Fig. 2. Representative controlled synthetic perturbations (route deviation, unplanned loitering, outer-zone speed drop, and inner-zone overspeeding) injected into held-out cargo passages overlaid on normal San Pedro Bay corridor centerlines. Solid/dashed thick segments mark perturbed intervals; circle markers indicate perturbation onset. Map lines delineate study areas and do not necessarily depict accepted national boundaries.",
        width_in=5.4,
    )

    # -----------------------------------------------------------------------
    # SECTION 5: EXPERIMENTAL RESULTS
    # -----------------------------------------------------------------------
    add_h(doc, "5. Experimental Results", level=1)
    add_p(
        doc,
        "In strict compliance with maritime evaluation best practices (Riveiro et al., 2018), controlled synthetic benchmark results (Sections "
        "5.1–5.4) are reported completely separately from unlabeled real-data error analyses on unseen future vessels (Sections 5.5–5.6).",
    )

    add_h(doc, "5.1. Overall Controlled Perturbation Benchmark", level=2)
    add_p(
        doc,
        "Table 5 and Fig. 3 summarize overall controlled-test performance across the 32,917 held-out windows (83 clean passages + 168 perturbed "
        "passages from 41 unseen vessels; 2,427 positive windows) at the frozen α = 2.5% validation calibration budget. Conditioning the exact same "
        "Isolation Forest on port-approach segments delivers substantial, statistically significant gains across every aggregate metric: SC-IF raises "
        "PR-AUC from 0.4026 (G-IF) to 0.6343 (+0.2317 absolute gain), elevates Precision from 0.5244 to 0.6970 (+17.3 percentage points), improves F1 "
        "from 0.4319 to 0.5291 (+9.7 percentage points), and increases ROC-AUC from 0.8836 to 0.9198. Simultaneously, SC-IF lowers clean-window FPR "
        "from 3.00% to 1.70% (−43.3%) and slashes sustained false alarms on unperturbed passages by 56.4% (from 47.0% down to 20.5%), while preserving "
        "a 1.0 min (60 s) median detection latency.",
    )
    add_p(
        doc,
        "Paired passage-level bootstrap tests (300 resamples) confirm that SC-IF outperforms every baseline with p < 0.001: ΔPR-AUC(SC-IF − G-IF) = "
        "+0.2309 (95% CI [+0.1928, +0.2649], p < 0.001); ΔPR-AUC(SC-IF − C-LSTM-AE) = +0.0959 (95% CI [+0.0718, +0.1202], p < 0.001); and "
        "ΔPR-AUC(SC-IF − GST) = +0.3211 (95% CI [+0.2829, +0.3570], p < 0.001). Notably, although C-LSTM-AE attains slightly higher recall (0.4421 "
        "vs. 0.4265) and event recall (57.74% vs. 47.02%), its lower precision (0.5744 vs. 0.6970) and higher clean-passage false-alarm rate "
        "(34.9% vs. 20.5%) place it significantly behind SC-IF in both F1 and PR-AUC.",
    )
    add_table(
        doc,
        "Table 5. Overall controlled perturbation benchmark results on held-out test vessels (83 clean + 168 perturbed passages; 32,917 windows) using frozen validation thresholds calibrated at a 2.5% clean FPR budget.",
        ["Model", "Prec.", "Rec.", "F1", "PR-AUC", "ROC-AUC", "Clean Win. FPR (%)", "FA / Normal Pass.", "Event Rec. (%)", "Med. Lat. (min)"],
        [
            ["GST (Global Stat.)", "0.3793", "0.2246", "0.2821", "0.3110", "0.8345", "2.89", "0.4217", "31.55", "1.0"],
            ["G-IF (Global IF)", "0.5244", "0.3671", "0.4319", "0.4026", "0.8836", "3.00", "0.4699", "52.38", "1.0"],
            ["SC-IF (Segment-Contextual IF)", "0.6970", "0.4265", "0.5291", "0.6343", "0.9198", "1.70", "0.2048", "47.02", "1.0"],
            ["C-LSTM-AE (Contextual LSTM-AE)", "0.5744", "0.4421", "0.4997", "0.5377", "0.9103", "2.27", "0.3494", "57.74", "1.0"],
        ],
        bold_rows=[2],
        note="Note: Bold row indicates the proposed SC-IF model. Median latency 1.0 min = 60 s. FA = false alarm; FPR = false-positive rate.",
        font_sz=7.5,
    )
    add_fig(
        doc,
        "Figure_3.png",
        "Fig. 3. Controlled perturbation test evaluation across 41 held-out vessels: (a) Precision–Recall curves, (b) ROC curves, and (c) PR-AUC stratified by perturbation severity (mild, moderate, severe).",
    )

    add_h(doc, "5.2. Disaggregation by Anomaly Type and Perturbation Severity", level=2)
    add_p(
        doc,
        "Disaggregating controlled test metrics by anomaly type and perturbation severity (Table 6 and Fig. 4) exposes distinct physical mechanisms "
        "behind each model's strengths and limitations:",
    )
    add_bullet(doc, "Unplanned Loitering: ",
               "SC-IF achieves near-perfect discrimination (PR-AUC 0.9888, F1 0.8535), outperforming G-IF by +0.3749 PR-AUC (0.6139) and C-LSTM-AE "
               "by +0.1872 PR-AUC (0.8016), because segment context cleanly separates abnormal stopping in active Z3–Z4 TSS lanes from routine "
               "slow-speed pilotage inside Z1–Z2.")
    add_bullet(doc, "Route Deviation: ",
               "SC-IF improves PR-AUC by +79.8% over G-IF (0.2075 vs. 0.1154) and F1 by +73.0% (0.2048 vs. 0.1184), because segment-standardized "
               "directional cross-track error scales lateral offsets relative to each zone's customary lane width.")
    add_bullet(doc, "Outer-Zone Speed Drop: ",
               "SC-IF more than doubles G-IF's PR-AUC (0.1733 vs. 0.0796) and boosts F1 more than fivefold (0.1936 vs. 0.0357). C-LSTM-AE achieves "
               "the highest speed-drop F1 (0.2374) and PR-AUC (0.1872), reflecting the value of sequential temporal reconstruction across smooth "
               "deceleration profiles.")
    add_bullet(doc, "Inner-Zone Overspeeding (Physical Boundary Condition): ",
               "On Z1–Z2 overspeeding, G-IF records higher F1 (0.2656 vs. 0.1425) and slightly higher PR-AUC (0.1746 vs. 0.1658) than pure SC-IF. "
               "Table 3 reveals the physical cause: outbound ships exiting San Pedro Bay accelerate rapidly across Z2, creating a wide legitimate "
               "local speed IQR of 2.58 m/s (5.01 kn; 95th percentile 5.81 m/s or 11.3 kn). Dividing by this wide IQR attenuates moderate standardized "
               "residuals in SC-IF, whereas adding +2.68 m/s (+5.2 kn) to a 3.86 m/s (7.5 kn) ship pushes its absolute speed past G-IF's global 99th "
               "percentile (5.76 m/s or 11.2 kn). Section 5.3 directly tests and resolves this boundary condition via an explicit inner-zone speed cap.")
    add_bullet(doc, "Severity Scaling: ",
               "SC-IF dominates every severity tier, achieving relative PR-AUC gains over G-IF of +119.7% on mild (0.4614 vs. 0.2100), +103.2% on "
               "moderate (0.5544 vs. 0.2728), and +64.3% on severe perturbations (0.6531 vs. 0.3974).")
    add_table(
        doc,
        "Table 6. Controlled test PR-AUC and F1-score disaggregated by anomaly type and perturbation severity.",
        ["Category", "Subset", "GST PR-AUC", "G-IF PR-AUC", "SC-IF PR-AUC", "C-LSTM-AE PR-AUC", "GST F1", "G-IF F1", "SC-IF F1", "C-LSTM-AE F1"],
        [
            ["Anomaly Type", "Route Deviation", "0.0682", "0.1154", "0.2075", "0.1687", "0.0519", "0.1184", "0.2048", "0.1444"],
            ["Anomaly Type", "Speed Drop (Z3–Z4)", "0.0530", "0.0796", "0.1733", "0.1872", "0.0000", "0.0357", "0.1936", "0.2374"],
            ["Anomaly Type", "Inner Overspeed (Z1–Z2)", "0.0829", "0.1746", "0.1658", "0.1809", "0.0345", "0.2656", "0.1425", "0.1866"],
            ["Anomaly Type", "Unplanned Loitering", "0.5899", "0.6139", "0.9888", "0.8016", "0.5698", "0.6919", "0.8535", "0.7802"],
            ["Severity", "Mild", "0.1712", "0.2100", "0.4614", "0.3626", "—", "—", "—", "—"],
            ["Severity", "Moderate", "0.2070", "0.2728", "0.5544", "0.4801", "—", "—", "—", "—"],
            ["Severity", "Severe", "0.2728", "0.3974", "0.6531", "0.5601", "—", "—", "—", "—"],
        ],
        midrules_after=[3],
        note="Note: Severity F1-scores are omitted (—) because each severity subset shares the same clean negative pool and frozen operating threshold.",
        font_sz=7.4,
    )
    add_fig(
        doc,
        "Figure_4.png",
        "Fig. 4. Controlled test comparison by anomaly type and false-alarm burden: (a) PR-AUC per anomaly type, (b) F1-score at frozen validation thresholds, and (c) clean window FPR and normal-passage sustained false-alarm rates on unperturbed test trajectories.",
    )

    add_h(doc, "5.3. Feature-Group Ablation, VSR Speed-Cap Extension, Multi-Seed Stability, and Runtime", level=2)
    add_p(
        doc,
        "To decompose SC-IF's performance gain and verify stability across random forest initializations, Table 7 and Fig. 5 evaluate five Isolation "
        "Forest variants across five independent random seeds ({42, 101, 202, 303, 404}) using identical tree hyperparameters. Three clear findings emerge:",
    )
    add_bullet(doc, "Complementary Contributions of Route vs. Speed/Kinematic Context: ",
               "Adding directional route context alone (SC-IF Route Only) raises PR-AUC from 0.3988 ± 0.0067 to 0.5112 ± 0.0036 (+0.1124) and halves "
               "real-data Z1+Z2 false alarms from 51.2 to 25.2. Adding speed and kinematic context alone (SC-IF Speed/Kin Only) yields an even larger "
               "controlled PR-AUC jump to 0.6493 ± 0.0050 and lowers Z1+Z2 alarms to 15.8. Combining both (SC-IF Full Context) maximizes route-deviation "
               "PR-AUC (0.2200) while achieving the lowest real-data alarm burden of any variant: 30.4 total episodes and only 4.0 Z1+Z2 episodes (−92.2% vs. G-IF).")
    add_bullet(doc, "Closing the Inner-Overspeeding Gap via an Explicit VSR Speed Cap: ",
               "Appending a single physically grounded feature representing speed excess above 4.89 m/s (9.5 kn) inside Z1–Z2 (SC-IF + Inner VSR Cap) "
               "directly resolves the Z2 outbound variance limitation identified in Section 5.2: inner-overspeeding PR-AUC rises by +38.2% (from 0.1668 "
               "to 0.2305, surpassing G-IF's 0.1627 by +41.7%), overall PR-AUC climbs to 0.6431 ± 0.0027, and F1 increases to 0.5518, while keeping "
               "unseen-vessel real Z1+Z2 alarms low at 7.4 episodes.")
    add_bullet(doc, "Tight Multi-Seed Stability and Sub-Millisecond VTS Latency: ",
               "Across five seeds, SC-IF exhibits minimal variance (SD = 0.0037 in PR-AUC), trains on 41,781 windows in ≈0.65 s on CPU, and scores "
               "each 5-minute window in ≈0.01 ms—readily supporting real-time VTS monitoring across hundreds of concurrent vessels.")
    add_table(
        doc,
        "Table 7. Five-seed feature-group ablation and inner VSR speed-cap extension on the identical Isolation Forest architecture (T = 250, ψ = 512), reporting controlled test performance, unseen-vessel real alarms, and CPU runtime.",
        ["IF Variant (5 Seeds)", "Dims", "PR-AUC (Mean ± SD)", "F1", "Route", "Spd. Drop", "In. Over.", "Loiter.", "Real Ep.", "Real Z1+Z2", "Train (s)"],
        [
            ["G-IF (Global Only)", "11", "0.3988 ± 0.0067", "0.4055", "0.1243", "0.0756", "0.1627", "0.6085", "71.6", "51.2", "0.62"],
            ["SC-IF (Route Context Only)", "12", "0.5112 ± 0.0036", "0.4784", "0.1933", "0.0882", "0.1659", "0.8926", "53.8", "25.2", "0.63"],
            ["SC-IF (Speed/Kin Only)", "11", "0.6493 ± 0.0050", "0.5662", "0.1808", "0.1840", "0.2313", "0.9854", "39.6", "15.8", "0.64"],
            ["SC-IF (Full Context)", "13", "0.6355 ± 0.0037", "0.5402", "0.2200", "0.1749", "0.1668", "0.9896", "30.4", "4.0", "0.66"],
            ["SC-IF + Inner VSR Cap", "14", "0.6431 ± 0.0027", "0.5518", "0.2177", "0.1721", "0.2305", "0.9892", "33.8", "7.4", "0.66"],
        ],
        bold_rows=[3, 4],
        note="Note: Mean values over five random seeds ({42, 101, 202, 303, 404}) at α = 2.5%. Per-type columns report PR-AUC; inference latency is ≈0.01 ms/window across all variants.",
        font_sz=7.2,
    )
    add_fig(
        doc,
        "Figure_5.png",
        "Fig. 5. Five-seed controlled feature-group ablation on identical Isolation Forest: (a) overall controlled test PR-AUC (mean ± SD); (b) simultaneous reduction in unseen-vessel real-data alarms (total and Z1+Z2 episodes) alongside route-deviation and inner-overspeeding PR-AUC.",
    )

    add_h(doc, "5.4. Operating-Point Calibration Sweep and Sliding-Window Length Sensitivity", level=2)
    add_p(
        doc,
        "Practical VTS centers adjust alarm sensitivity according to traffic workload. Table 8 and Fig. 6a–b evaluate all four models across three "
        "clean validation FPR calibration budgets: conservative (α = 1.0%), balanced (α = 2.5%), and high-sensitivity (α = 5.0%). At every operating "
        "point, SC-IF dominates both F1 and false-alarm efficiency. Under conservative calibration (α = 1.0%), SC-IF achieves 0.9203 precision and "
        "0.4787 F1 with just 0.31% clean window FPR, alarms only 6.0% of clean test passages (versus 28.9% for G-IF), generates only 10.2 real "
        "episodes per 100 unseen passages, and triggers zero (0) inner-breakwater or pilot-zone false alarms across all 157 unseen real passages. "
        "Conversely, at α = 5.0%, G-IF floods operators with 107.0 sustained episodes per 100 passages (141 in Z1+Z2), whereas SC-IF maintains a "
        "manageable 43.9 episodes per 100 passages (25 in Z1+Z2) while boosting controlled F1 to 0.5531 and recall to 0.5715.",
    )
    add_p(
        doc,
        "Table 9 and Fig. 6c examine sliding-window duration W ∈ {3, 5, 7, 10} min (180–600 s) on identical perturbed and real tracks. At short "
        "W = 3 min (180 s), G-IF degrades sharply (PR-AUC 0.3053; 90 real episodes, 70 in Z1+Z2), whereas SC-IF already achieves PR-AUC 0.6187 "
        "(+0.3134 margin) and F1 0.5383. Increasing W from 3 to 10 min steadily reduces real alarm episodes (37 to 25) while raising mean detection "
        "latency from 2.39 min (143 s) to 3.41 min (205 s). The chosen W = 5 min (300 s) window sits at the operational Pareto knee, combining "
        "near-peak PR-AUC (0.6343), minimal Z1+Z2 alarms (4), and rapid response (median latency 1.0 min or 60 s; mean 2.73 min or 164 s).",
    )
    add_table(
        doc,
        "Table 8. Operating-point sensitivity across three frozen validation clean FPR calibration budgets (α ∈ {1.0%, 2.5%, 5.0%}) on both Controlled Test and Real Unseen-Vessel Future AIS.",
        ["Val α", "Model", "Prec.", "Rec.", "F1", "Clean FPR (%)", "FA / Pass.", "Ev. Rec. (%)", "Real Ep./100", "Real Z1+Z2"],
        [
            ["1.0%", "GST", "0.5188", "0.1821", "0.2696", "1.37", "0.2651", "23.21", "18.5", "25"],
            ["1.0%", "G-IF", "0.5068", "0.2007", "0.2875", "1.62", "0.2892", "25.00", "17.8", "25"],
            ["1.0%", "SC-IF", "0.9203", "0.3234", "0.4787", "0.31", "0.0602", "33.93", "10.2", "0"],
            ["1.0%", "C-LSTM-AE", "0.7656", "0.3284", "0.4596", "0.45", "0.0964", "41.07", "17.8", "2"],
            ["2.5%", "GST", "0.3793", "0.2246", "0.2821", "2.89", "0.4217", "31.55", "42.7", "59"],
            ["2.5%", "G-IF", "0.5244", "0.3671", "0.4319", "3.00", "0.4699", "52.38", "48.4", "53"],
            ["2.5%", "SC-IF", "0.6970", "0.4265", "0.5291", "1.70", "0.2048", "47.02", "19.7", "4"],
            ["2.5%", "C-LSTM-AE", "0.5744", "0.4421", "0.4997", "2.27", "0.3494", "57.74", "47.8", "19"],
            ["5.0%", "GST", "0.3680", "0.4129", "0.3891", "6.29", "0.6386", "53.57", "90.4", "125"],
            ["5.0%", "G-IF", "0.4142", "0.5192", "0.4608", "6.47", "0.7108", "69.64", "107.0", "141"],
            ["5.0%", "SC-IF", "0.5359", "0.5715", "0.5531", "4.53", "0.4337", "64.29", "43.9", "25"],
            ["5.0%", "C-LSTM-AE", "0.4660", "0.5867", "0.5194", "5.10", "0.5181", "73.81", "75.2", "40"],
        ],
        bold_rows=[2, 6, 10],
        midrules_after=[3, 7],
        note="Note: Thresholds are calibrated strictly on clean validation windows for each α and kept frozen during controlled testing and real-data evaluation.",
        font_sz=7.4,
    )
    add_table(
        doc,
        "Table 9. Sliding-window length sensitivity (W ∈ {3, 5, 7, 10} min) comparing G-IF and SC-IF at frozen α = 2.5% clean validation calibration.",
        ["W (min)", "Model", "PR-AUC", "ROC-AUC", "F1", "Clean FPR (%)", "FA / Pass.", "Mean Lat. (min)", "Real Ep.", "Real Z1+Z2"],
        [
            ["3", "G-IF", "0.3053", "0.8588", "0.3570", "2.88", "0.4940", "2.09", "90", "70"],
            ["3", "SC-IF", "0.6187", "0.9163", "0.5383", "1.78", "0.2530", "2.39", "37", "9"],
            ["5", "G-IF", "0.4026", "0.8836", "0.4319", "3.00", "0.4699", "2.14", "76", "53"],
            ["5", "SC-IF", "0.6343", "0.9198", "0.5291", "1.70", "0.2048", "2.73", "31", "4"],
            ["7", "G-IF", "0.4844", "0.8926", "0.4410", "3.05", "0.4337", "2.60", "69", "50"],
            ["7", "SC-IF", "0.6438", "0.9234", "0.5246", "1.94", "0.1928", "2.81", "32", "4"],
            ["10", "G-IF", "0.5067", "0.9038", "0.4589", "3.19", "0.3614", "2.79", "59", "43"],
            ["10", "SC-IF", "0.6372", "0.9232", "0.5041", "1.94", "0.1687", "3.41", "25", "4"],
        ],
        bold_rows=[1, 3, 5, 7],
        midrules_after=[1, 3, 5],
        note="Note: Window durations correspond to 180, 300, 420, and 600 s (1 min = 60 s).",
        font_sz=7.5,
    )
    add_fig(
        doc,
        "Figure_6.png",
        "Fig. 6. Operational sensitivity analysis: (a) Controlled test F1 across validation FPR calibration budgets α ∈ {1.0%, 2.5%, 5.0%}; (b) Real-data Z1+Z2 inner/pilot alarm episodes vs. α; (c) Sliding-window length W ∈ {3, 5, 7, 10} min (180–600 s) trade-off between PR-AUC and mean detection latency.",
    )

    add_h(doc, "5.5. Real-Data Error Analysis on Unseen Vessels and Future Period", level=2)
    add_p(
        doc,
        "Applying all four frozen models (α = 2.5%) to the 157 real, unperturbed passages executed by 79 completely unseen cargo vessels during "
        "October 21–31, 2024 (22,116 windows) directly tests temporal and vessel generalization (Table 10 and Fig. 7). Under identical Isolation "
        "Forest settings, G-IF generates 76 sustained alarm episodes (≥2 consecutive minutes above threshold; 48.4 per 100 passages, alarming 36.9% "
        "of unseen passages), with 53 episodes (69.7%) concentrated inside Z1 (Inner Breakwater, 29) and Z2 (Pilot Boarding, 24) and 27 episodes "
        "attributable directly to routine pilot/gate deceleration.",
    )
    add_p(
        doc,
        "By contrast, SC-IF cuts total sustained alarm episodes by 59.2% (down to 31 episodes; 19.7 per 100 passages; 15.9% of passages), collapses "
        "inner-breakwater and pilot-boarding (Z1+Z2) alarms by 92.5% (from 53 down to 4), and eliminates 96.3% of routine pilot-deceleration false "
        "alarms (from 27 down to 1). Across sharp-turn windows (|ωt| ≥ 15°/min [4.36 mrad/s] within 1.0 km of normal fairways), SC-IF suppresses "
        "132 false-alarm windows triggered by G-IF across 30 passages. Meanwhile, SC-IF focuses its alerts on genuine off-corridor/anchorage holding "
        "(17 episodes) and outer-zone kinematic events (15 episodes in Z4), while explicitly isolating 7 AIS-gap episodes (>300 s blackout) via the "
        "data-quality banner. Notably, C-LSTM-AE raises 75 sustained episodes (including 21 'other' reconstruction spikes in Z3–Z4), indicating higher "
        "sensitivity to benign temporal fluctuations on unseen vessels than tree-based SC-IF.",
    )
    add_table(
        doc,
        "Table 10. Real-data operational alarm frequency and cause attribution on 79 unseen cargo vessels (157 unperturbed passages, 22,116 windows) during October 21–31, 2024 at frozen α = 2.5% thresholds.",
        ["Model", "Sust. Ep.", "Ep./100 Pass.", "Pass. Alarm (%)", "Z1", "Z2", "Z3", "Z4", "Pilot Decel.", "Fairway Turn", "AIS Gap", "Off-Corr./Oth."],
        [
            ["GST", "67", "42.7", "36.9", "26", "33", "2", "6", "38", "0", "6", "23 / 0"],
            ["G-IF", "76", "48.4", "36.9", "29", "24", "5", "18", "27", "2", "10", "37 / 0"],
            ["SC-IF", "31", "19.7", "15.9", "2", "2", "12", "15", "1", "4", "7", "17 / 2"],
            ["C-LSTM-AE", "75", "47.8", "22.9", "7", "12", "30", "26", "11", "4", "9", "30 / 21"],
        ],
        bold_rows=[2],
        note="Note: Sustained episode = ≥2 consecutive alarmed minutes (≥120 s). AIS Gap = episode overlapping raw inter-message gap >300 s.",
        font_sz=7.2,
    )
    add_fig(
        doc,
        "Figure_7.png",
        "Fig. 7. Real-data error analysis on 79 unseen cargo vessels (157 passages, October 21–31, 2024): (a) sustained alarm episodes disaggregated by port-approach zone (Z1–Z4); (b) operational cause attribution demonstrating SC-IF's 96.3% suppression of routine pilot/gate deceleration alarms.",
    )

    add_h(doc, "5.6. Detailed Operational Case Studies on Unseen Vessels", level=2)
    add_p(
        doc,
        "To ground aggregate alarm statistics in concrete maritime operations, Table 11 and Fig. 8 examine four real passages executed by unseen "
        "cargo vessels during October 21–31, 2024:",
    )
    add_bullet(doc, "Case 1 — Routine Harbor Turn and Pilot Deceleration (HEROIC ACE, MMSI 352915000, Passage 269): ",
               "Entering cleanly along the Southern TSS into Queen's Gate, the vessel slows below 1.03 m/s (2.0 kn) and executes a routine "
               "berth-alignment turn (132.0°/min [38.4 mrad/s] peak window ROT) during t = 145–165 min. G-IF spikes to nearly 3× its frozen "
               "threshold (12 false-alarm windows), whereas SC-IF recognizes normal Z1–Z2 kinematics and remains below 1.0 throughout the passage "
               "(0 false alarms; Fig. 8a–b).")
    add_bullet(doc, "Case 2 — Pilot-Zone Deceleration Suppression (NAVIOS DOLPHIN, MMSI 249077000, 228 m bulk carrier, Passage 67): ",
               "During an inbound 183.8 min (11,028 s) approach on October 21, G-IF raises 37 alarm windows across inner-zone deceleration and "
               "maneuvering, whereas SC-IF suppresses 86.5% of those alerts (retaining only 5 windows during a localized lateral shift).")
    add_bullet(doc, "Case 3 — Sustained Off-Corridor Holding and Drift (SEASPAN EMERALD, MMSI 477207700, 294 m container ship, Passage 750): ",
               "Over 478.2 min (28,692 s) on October 26, the vessel holds up to 9.80 km off the customary inbound TSS lanes in southwestern San Pedro "
               "Bay at <0.51 m/s (1.0 kn). While G-IF drops back below threshold during most of the prolonged low-speed holding (t = 70–300 min), "
               "SC-IF maintains a continuous alert (>2.2× threshold across 445/475 windows; Fig. 8c–d). Operationally, this reflects outer-anchorage "
               "holding or berth-queue delay, not illegal conduct.")
    add_bullet(doc, "Case 4 — AIS Reception Gap Artifact (ONE BLUE JAY, MMSI 431080000, 364 m container ship, Passage 682): ",
               "Following a textbook Western TSS inbound transit on October 30, an 18-minute AIS blackout (1,080 s; shaded band in Fig. 8e–f) creates "
               "a linear interpolation chord (droute = 1.48 km) and artificial speed dip. Both G-IF and SC-IF spike across 5 windows, but the explicit "
               "ais_gap_max_sec > 300 s data-quality flag immediately marks the episode as a reception artifact rather than a vessel maneuver.")
    add_table(
        doc,
        "Table 11. Quantitative summary of four illustrative unseen-vessel real AIS case studies from October 21–31, 2024.",
        ["Vessel (MMSI, Length)", "Operational Phenomenon", "Dur. (min)", "SOG, m/s (kn)", "Max d_rt (km)", "Max ROT", "Max Gap", "G-IF Win.", "SC-IF Win."],
        [
            ["HEROIC ACE (352915000)", "Routine inner-zone turn / pilot decel.", "171.0", "0.62–5.50 (1.2–10.7)", "0.86", "132.0°/min", "120 s", "12", "0"],
            ["NAVIOS DOLPHIN (249077000, 228 m)", "Inbound pilot-zone deceleration", "183.8", "0.26–5.97 (0.5–11.6)", "5.73", "116.0°/min", "441 s", "37", "5"],
            ["SEASPAN EMERALD (477207700, 294 m)", "Sustained off-corridor holding / drift", "478.2", "0.26–5.56 (0.5–10.8)", "9.80", "178.9°/min", "940 s", "104", "445"],
            ["ONE BLUE JAY (431080000, 364 m)", "18-min AIS reception blackout artifact", "229.8", "0.36–5.09 (0.7–9.9)", "1.48", "17.1°/min", "1,080 s", "5", "5 (flagged)"],
        ],
        note="Note: SI conversions: 1 min = 60 s; 1 kn = 0.5144 m/s; 1°/min = 0.291 mrad/s.",
        font_sz=7.2,
    )
    add_fig(
        doc,
        "Figure_8.png",
        "Fig. 8. Three unseen-vessel real AIS case studies from October 21–31, 2024 (left: geographic trajectories with G-IF and SC-IF alarms; right: threshold-normalized anomaly scores vs. frozen threshold = 1.0 and SOG in m/s): (a–b) Case 1, HEROIC ACE routine inner-zone turn suppressed by SC-IF; (c–d) Case 3, SEASPAN EMERALD sustained off-corridor holding cleanly tracked by SC-IF; (e–f) Case 4, ONE BLUE JAY 18-minute (1,080 s) AIS reception gap artifact highlighted by the gap quality flag. Map lines delineate study areas and do not necessarily depict accepted national boundaries.",
        width_in=6.2,
    )

    # -----------------------------------------------------------------------
    # SECTION 6: DISCUSSION, OPERATIONAL IMPLICATIONS, AND LIMITATIONS
    # -----------------------------------------------------------------------
    add_h(doc, "6. Discussion, Operational Implications, and Limitations", level=1)

    add_h(doc, "6.1. Domain Context Versus Architectural Complexity", level=2)
    add_p(
        doc,
        "The controlled ablation confirms Hypothesis H1 across every experimental dimension. Holding the Isolation Forest detector strictly fixed, "
        "conditioning features on port-approach segments produced a +0.2317 PR-AUC gain (p < 0.001) on controlled perturbations and reduced sustained "
        "real-data alarms on unseen vessels by 59.2% (and inner/pilot-zone alarms by 92.5%). Equally revealing is the comparison with C-LSTM-AE: "
        "despite modeling temporal sequences with recurrent neural layers on the exact same contextual features, C-LSTM-AE trailed SC-IF by −0.0966 "
        "PR-AUC (p < 0.001) and triggered more than twice as many sustained real-data alarms (75 vs. 31). This reinforces a key engineering insight "
        "echoed in recent explainable maritime AI work (Skat-Rørdam et al., 2025): in structured port approaches governed by TSS lanes, pilot zones, "
        "and speed regulations, physically grounded spatial-kinematic feature conditioning often contributes far more than deep architectural "
        "complexity, while retaining sub-millisecond CPU inference and transparent residual diagnostics for watchstanders.",
    )

    add_h(doc, "6.2. VTS Alarm Triage and Non-Criminalization of Statistical Anomalies", level=2)
    add_p(
        doc,
        "From a human-factors perspective, reducing alarm episodes from 48.4 to 19.7 per 100 passages (at α = 2.5%)—and to 10.2 per 100 passages "
        "with zero inner-harbor false alarms at α = 1.0%—directly mitigates operator fatigue in busy VTS centers (Li et al., 2020). Our error audit "
        "further supports a practical three-tier VTS alarm-triage workflow: (i) automatically annotate or suppress alerts overlapping "
        "ais_gap_max_sec > 300 s as sensor/coverage artifacts (Case 4); (ii) display the dominant segment residual (zroute, zloc,sog, or zrot) "
        "alongside the alert so watchstanders immediately see why a score crossed threshold; and (iii) treat statistical alerts strictly as "
        "navigational attention cues. Crucially, a kinematic anomaly in AIS data never automatically implies illegal activity, dark-fleet behavior, or "
        "a security threat—as illustrated by SEASPAN EMERALD (Case 3), prolonged off-corridor holding routinely arises from port berth congestion or "
        "weather-induced anchorage delays. Likewise, controlled synthetic benchmark metrics quantify sensitivity to defined perturbations and must "
        "not be represented as verified incident detection accuracy.",
    )

    add_h(doc, "6.3. Limitations and Future Work", level=2)
    add_p(
        doc,
        "Four limitations merit investigation in follow-up studies. First, this pilot study restricted training and evaluation to a single vessel "
        "class (Cargo 70–79) over one calendar month in San Pedro Bay; extending segment-conditioned models to tankers, passenger ferries, tugs, and "
        "multi-season traffic will test cross-class and seasonal generalization. Second, environmental forcing (wind, swell, and coastal currents) was "
        "not included; integrating metocean reanalysis fields could distinguish weather-driven speed losses from propulsion anomalies. Third, our "
        "ablation showed that pairing statistical segment residuals with an explicit inner-zone speed cap (SC-IF + Inner VSR Cap) improves inner-zone "
        "overspeeding PR-AUC by 38.2%; finer along-track longitudinal profiling (e.g., 1.0 km bins along individual breakwater approaches) could "
        "further sharpen speed bounds in acceleration zones like Z2 Outbound. Fourth, formal adjudication of real-data alerts by licensed VTS "
        "officers and harbor pilots would provide operational precision estimates beyond automated cause attribution.",
    )

    # -----------------------------------------------------------------------
    # SECTION 7: CONCLUSIONS
    # -----------------------------------------------------------------------
    add_h(doc, "7. Conclusions", level=1)
    add_p(
        doc,
        "This study isolated and quantified the contribution of port-approach navigation segment context to AIS-based maritime anomaly detection "
        "through a controlled Isolation Forest ablation in San Pedro Bay using October 2024 NOAA AccessAIS cargo vessel trajectories. By combining "
        "radial-velocity inbound/outbound classification with directional shipping-lane centerlines across four physical approach zones, the "
        "Segment-Contextual Isolation Forest (SC-IF) achieved a PR-AUC of 0.6343 and F1 of 0.5291 on held-out controlled perturbations—surpassing an "
        "identical Global Isolation Forest (G-IF) by +0.2317 PR-AUC (p < 0.001), a Global Statistical Threshold by +0.3233, and a Contextual LSTM "
        "Autoencoder by +0.0966—while cutting normal-passage false alarms by 56.4% with a 1.0 min (60 s) median detection latency. Five-seed "
        "feature-group ablations confirmed that route and kinematic context act synergistically, and adding an inner-zone VSR speed-cap feature "
        "raised overall PR-AUC to 0.6431 ± 0.0027 while boosting inner-zone overspeeding PR-AUC by 38.2%. Deployed with frozen validation thresholds "
        "on 157 real passages of 79 unseen cargo vessels in a subsequent period, SC-IF reduced sustained alarm episodes by 59.2%, inner-breakwater and "
        "pilot-zone alarms by 92.5% (and to zero at α = 1.0%), and routine pilot-deceleration false alarms by 96.3%. Paired with explicit AIS "
        "reception-gap flagging and strict separation of synthetic and real-data findings, the framework offers a lightweight, transparent, and "
        "low-false-alarm baseline for operational civilian VTS port-approach surveillance.",
    )

    # -----------------------------------------------------------------------
    # MANDATORY BACK-MATTER SECTIONS (Exact Ocean Engineering Guide order)
    # -----------------------------------------------------------------------
    add_h(doc, "CRediT authorship contribution statement", level=2)
    add_p(
        doc,
        "Conceptualization, Data curation, Formal analysis, Investigation, Methodology, Software, Validation, Visualization, Writing – original draft, Writing – review and editing.",
        bold_prefix="Arda Çanakçı: ",
        line_spacing=1.35,
    )

    add_h(doc, "Declaration of competing interest", level=2)
    add_p(
        doc,
        "The author declares that there are no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.",
        line_spacing=1.35,
    )

    add_h(doc, "Funding", level=2)
    add_p(
        doc,
        "This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.",
        line_spacing=1.35,
    )

    add_h(doc, "Declaration of generative AI and AI-assisted technologies in the manuscript preparation process", level=2)
    add_p(
        doc,
        "During the preparation of this work the author used generative AI-assisted coding and editorial tools to improve language clarity, formatting compliance, and script structuring. After using these tools, the author reviewed, verified, and edited all data analyses, figures, citations, and manuscript text as needed and takes full responsibility for the content of the published article.",
        line_spacing=1.35,
    )

    add_h(doc, "Data availability", level=2)
    add_p(
        doc,
        "The raw terrestrial AIS dataset analyzed in this study is publicly deposited and openly accessible through the NOAA MarineCadastre AccessAIS repository (https://marinecadastre.gov/accessais/; San Pedro Bay bounding box, October 1–31, 2024; NOAA Office for Coastal Management and Bureau of Ocean Energy Management, 2024). All Python preprocessing, directional corridor extraction, controlled perturbation, and evaluation scripts together with derived summary tables will be deposited in a public research repository with a persistent DOI link upon submission.",
        line_spacing=1.35,
    )

    add_h(doc, "Acknowledgments", level=2)
    add_p(
        doc,
        "The author gratefully acknowledges the National Oceanic and Atmospheric Administration (NOAA) Office for Coastal Management and the Bureau of Ocean Energy Management (BOEM) for maintaining open public access to the MarineCadastre AccessAIS historical vessel traffic archive.",
        line_spacing=1.35,
    )

    # -----------------------------------------------------------------------
    # REFERENCES (40 VERIFIED CITATIONS — HARVARD STYLE + LTWA ABBREVIATIONS)
    # -----------------------------------------------------------------------
    add_h(doc, "References", level=1)
    refs = [
        "Bai, X., Xie, Z., Xu, X., Xiao, Y., 2023. An adaptive threshold fast DBSCAN algorithm with preserved trajectory feature points for vessel trajectory clustering. Ocean Eng. 280, 114930. https://doi.org/10.1016/j.oceaneng.2023.114930.",
        "Chang, T.-C., Kao, S.-L., 2026. Chaos-based two-stage framework for abnormal ship behavior identification using AIS data. Ocean Eng. 358, 125709. https://doi.org/10.1016/j.oceaneng.2026.125709.",
        "Davis, J., Goadrich, M., 2006. The relationship between Precision-Recall and ROC curves, in: Proc. 23rd Int. Conf. Mach. Learn. (ICML), pp. 233–240. https://doi.org/10.1145/1143844.1143874.",
        "Fernandez Arguedas, V., Pallotta, G., Vespe, M., 2018. Maritime traffic networks: From historical positioning data to unsupervised maritime traffic monitoring. IEEE Trans. Intell. Transp. Syst. 19(3), 722–732. https://doi.org/10.1109/TITS.2017.2699635.",
        "Gao, M., Shi, G., 2020. Ship-handling behavior pattern recognition using AIS sub-trajectory clustering analysis based on the T-SNE and spectral clustering algorithms. Ocean Eng. 205, 106919. https://doi.org/10.1016/j.oceaneng.2020.106919.",
        "Hörteborn, A., Ringsberg, J.W., 2021. A method for risk analysis of ship collisions with stationary infrastructure using AIS data and a ship manoeuvring simulator. Ocean Eng. 235, 109396. https://doi.org/10.1016/j.oceaneng.2021.109396.",
        "Kim, J.-K., 2021. Semi-continuous spatial statistical analysis using AIS data for vessel traffic flow characteristics in fairway. J. Mar. Sci. Eng. 9(4), 378. https://doi.org/10.3390/jmse9040378.",
        "Li, F., Chen, C.-H., Zheng, P., Feng, S., Xu, G., Khoo, L.P., 2020. An explorative context-aware machine learning approach to reducing human fatigue risk of traffic control operators. Saf. Sci. 125, 104655. https://doi.org/10.1016/j.ssci.2020.104655.",
        "Liang, M., Su, J., Liu, R.W., Lam, J.S.L., 2024. AISClean: AIS data-driven vessel trajectory reconstruction under uncertain conditions. Ocean Eng. 306, 117987. https://doi.org/10.1016/j.oceaneng.2024.117987.",
        "Liu, D., Rong, H., Guedes Soares, C., 2023. Shipping route modelling of AIS maritime traffic data at the approach to ports. Ocean Eng. 289, 115868. https://doi.org/10.1016/j.oceaneng.2023.115868.",
        "Liu, F.T., Ting, K.M., Zhou, Z.-H., 2008. Isolation Forest, in: Proc. 8th IEEE Int. Conf. Data Min. (ICDM), pp. 413–422. https://doi.org/10.1109/ICDM.2008.17.",
        "Liu, H., Liu, Y., Li, B., Qi, Z., 2022. Research on detection mechanism of vessel abnormal behavior based on immune genetic spectral clustering algorithm. Ocean Eng. 266, 113099. https://doi.org/10.1016/j.oceaneng.2022.113099.",
        "Liu, J., Li, J., Liu, C., 2024. AIS-based kinematic anomaly classification for maritime surveillance. Ocean Eng. 305, 118026. https://doi.org/10.1016/j.oceaneng.2024.118026.",
        "Liu, Z., Zhang, X., Wang, X., Yao, X., Zhang, M., Yin, J., Wan, C., 2026. A multi-phase trajectory approach for vessel behavior analysis in port areas by integrating AIS and geospatial data. Ocean Eng. 365, 127517. https://doi.org/10.1016/j.oceaneng.2026.127517.",
        "Meyers, S.D., Luther, M.E., Ringuet, S., Raulerson, G., Sherwood, E., 2020. Characterizing vessel traffic using the AIS: A case study in Florida's largest estuary. J. Waterw. Port Coast. Ocean Eng. 146(5), 05020005. https://doi.org/10.1061/(ASCE)WW.1943-5460.0000592.",
        "Murray, B., Perera, L.P., 2020. A dual linear autoencoder approach for vessel trajectory prediction using historical AIS data. Ocean Eng. 209, 107478. https://doi.org/10.1016/j.oceaneng.2020.107478.",
        "Nguyen, D., Vadaine, R., Hajduch, G., Garello, R., Fablet, R., 2022. GeoTrackNet—A maritime anomaly detector using probabilistic neural network representation of AIS tracks and a contrario detection. IEEE Trans. Intell. Transp. Syst. 23(6), 5655–5667. https://doi.org/10.1109/TITS.2021.3055614.",
        "[dataset] NOAA Office for Coastal Management and Bureau of Ocean Energy Management, 2024. MarineCadastre.gov AccessAIS: Automatic Identification System (AIS) Vessel Traffic Data, San Pedro Bay (October 2024). NOAA MarineCadastre Data Repository. https://marinecadastre.gov/accessais/ (accessed 30 November 2026).",
        "Pallotta, G., Vespe, M., Bryan, K., 2013. Vessel pattern knowledge discovery from AIS data: A framework for anomaly detection and route prediction. Entropy 15(6), 2218–2245. https://doi.org/10.3390/e15062218.",
        "Qi, Y., Yang, J., Xu, D., Shao, R., Duan, Y., Wang, Y., 2026. Vessel trajectory anomaly detection based on multi-scale convolutional autoencoder. Ocean Eng. 343, 123564. https://doi.org/10.1016/j.oceaneng.2025.123564.",
        "Riveiro, M., Pallotta, G., Vespe, M., 2018. Maritime anomaly detection: A review. WIREs Data Min. Knowl. Discov. 8(5), e1266. https://doi.org/10.1002/widm.1266.",
        "Rong, H., Teixeira, Â.P., Guedes Soares, C., 2021. Spatial correlation analysis of near ship collision hotspots with local maritime traffic characteristics. Reliab. Eng. Syst. Saf. 209, 107463. https://doi.org/10.1016/j.ress.2021.107463.",
        "Rong, H., Teixeira, Â.P., Guedes Soares, C., 2022a. Maritime traffic probabilistic prediction based on ship motion pattern extraction. Reliab. Eng. Syst. Saf. 217, 108061. https://doi.org/10.1016/j.ress.2021.108061.",
        "Rong, H., Teixeira, Â.P., Guedes Soares, C., 2022b. Ship collision avoidance behaviour recognition and analysis based on AIS data. Ocean Eng. 245, 110479. https://doi.org/10.1016/j.oceaneng.2021.110479.",
        "Saito, T., Rehmsmeier, M., 2015. The Precision-Recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLoS One 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432.",
        "Schubert, E., Sander, J., Ester, M., Kriegel, H.P., Xu, X., 2017. DBSCAN revisited, revisited: Why and how you should (still) use DBSCAN. ACM Trans. Database Syst. 42(3), 1–21. https://doi.org/10.1145/3068335.",
        "Silveira, P., Teixeira, Â.P., Guedes Soares, C., 2022. A method to extract the Quaternion Ship Domain parameters from AIS data. Ocean Eng. 257, 111568. https://doi.org/10.1016/j.oceaneng.2022.111568.",
        "Skat-Rørdam, H., Kjærsgaard, R., Hovad, E., Clemmensen, L., 2025. SEAuAIS: A self-explainable autoencoder with AIS-based maritime anomaly detection. Ocean Eng. 341, 122656. https://doi.org/10.1016/j.oceaneng.2025.122656.",
        "Sun, S., Lyu, H., Dong, C., 2023. AIS aided marine radar target tracking in a detection occluded environment. Ocean Eng. 288, 116133. https://doi.org/10.1016/j.oceaneng.2023.116133.",
        "Tu, E., Zhang, G., Rachmawati, L., Rajabally, E., Huang, G.-B., 2018. Exploiting AIS data for intelligent maritime navigation: A comprehensive survey from data to methodology. IEEE Trans. Intell. Transp. Syst. 19(5), 1559–1582. https://doi.org/10.1109/TITS.2017.2724551.",
        "Wang, J., Zhu, C., Zhou, Y., Zhang, W., 2017. Vessel spatio-temporal knowledge discovery with AIS trajectories using co-clustering. J. Navig. 70(6), 1383–1400. https://doi.org/10.1017/S0373463317000406.",
        "Wei, Z., Meng, X., Li, X., Zhang, X., Wang, Y., 2022. Vessel manoeuvring hot zone recognition and traffic analysis with AIS data. Ocean Eng. 266, 112858. https://doi.org/10.1016/j.oceaneng.2022.112858.",
        "Woo, D., Im, N., 2022. Estimation of the efficiency of vessel speed reduction to mitigate gas emission in Busan Port using the AIS database. J. Mar. Sci. Eng. 10(3), 435. https://doi.org/10.3390/jmse10030435.",
        "Xie, Z., Bai, X., Xu, X., Xiao, Y., 2024. An anomaly detection method based on ship behavior trajectory. Ocean Eng. 293, 116640. https://doi.org/10.1016/j.oceaneng.2023.116640.",
        "Xu, H., Rong, H., Guedes Soares, C., 2019. Use of AIS data for guidance and control of path-following autonomous vessels. Ocean Eng. 194, 106635. https://doi.org/10.1016/j.oceaneng.2019.106635.",
        "Yu, Q., Teixeira, Â.P., Liu, K., Rong, H., Guedes Soares, C., 2021. An integrated dynamic ship risk model based on Bayesian networks and evidential reasoning. Reliab. Eng. Syst. Saf. 216, 107993. https://doi.org/10.1016/j.ress.2021.107993.",
        "Zaman, B., Marijan, D., Kholodna, T., 2024. Online Ornstein–Uhlenbeck based anomaly detection and behavior classification using AIS data in maritime. Ocean Eng. 312, 119057. https://doi.org/10.1016/j.oceaneng.2024.119057.",
        "Zhang, C., Liu, S., Guo, M., Liu, Y., 2023. A novel ship trajectory clustering analysis and anomaly detection method based on AIS data. Ocean Eng. 288, 116082. https://doi.org/10.1016/j.oceaneng.2023.116082.",
        "Zhao, L., Fu, X., 2022. A method for correcting the closest point of approach index during vessel encounters based on dimension data from AIS. IEEE Trans. Intell. Transp. Syst. 23(8), 13745–13757. https://doi.org/10.1109/TITS.2021.3127223.",
        "Zhou, Y., Daamen, W., Vellinga, T., Hoogendoorn, S.P., 2019. Ship classification based on ship behavior clustering from AIS data. Ocean Eng. 175, 176–187. https://doi.org/10.1016/j.oceaneng.2019.02.005.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.32)
        p.paragraph_format.first_line_indent = Inches(-0.32)
        p.paragraph_format.space_after = Pt(4.0)
        p.paragraph_format.line_spacing = 1.2
        r = p.add_run(ref)
        r.font.name = "Liberation Serif"
        r.font.size = Pt(9.2)

    docx_1 = os.path.join(MS_DIR, "Ocean_Engineering_AIS_Anomaly_Manuscript.docx")
    docx_2 = os.path.join(DESKTOP, "Ocean_Engineering_AIS_Anomaly_Manuscript.docx")
    doc.save(docx_1)
    doc.save(docx_2)

    subprocess.run(["libreoffice", "--headless", "--convert-to", "pdf", docx_1, "--outdir", MS_DIR], check=True)
    subprocess.run(["libreoffice", "--headless", "--convert-to", "pdf", docx_2, "--outdir", DESKTOP], check=True)

    # Rebuild Overleaf / Elsevier LaTeX submission ZIP bundle (Figure_1..Figure_8 PDFs + 40-ref LTWA bib + highlights.tex)
    zip_path = os.path.join(DESKTOP, "Ocean_Engineering_AIS_Anomaly_LaTeX_Bundle.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in ["manuscript_ocean_engineering.tex", "references.bib", "highlights.tex", "elsarticle-harv.bst", "elsarticle.dtx", "elsarticle.ins"]:
            fp = os.path.join(MS_DIR, fn)
            if os.path.exists(fp):
                zf.write(fp, arcname=fn)
        for fn in sorted(os.listdir(FIG_DIR)):
            if fn.startswith("Figure_") and fn.endswith(".pdf"):
                zf.write(os.path.join(FIG_DIR, fn), arcname=f"figures/{fn}")

    print("ALL OCEAN ENGINEERING GUIDE-COMPLIANT DELIVERABLES BUILT SUCCESSFULLY!")


if __name__ == "__main__":
    main()
