"""Generate publication-grade vector workflow diagrams for the Ocean Engineering manuscript.

Produces two Elsevier double-column (176 mm) vector diagrams (PDF + SVG + 600 dpi PNG):
  1. Figure_Workflow_Study  -- End-to-end leakage-free study & benchmarking workflow (Sec. 3-5)
  2. Figure_Workflow_Methods -- Fixed-architecture multi-family method & VTS decision flow (Sec. 4.2-4.5, 6.2)

Uses the pipefig layout engine with strict automated lint verification.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")

SKILL_SCRIPTS = r"C:\Users\Ardac\.gemini\config\skills\pipeline-figure\scripts"
sys.path.insert(0, SKILL_SCRIPTS)
import pipefig as pf


def build_study_workflow(out_dir: str) -> None:
    """Diagram 1: Overall Paper & Leakage-Free Benchmarking Workflow (176 x 106 mm)."""
    d = pf.Diagram(width=176.0, height_mm=106.0, venue="generic", base_size=7.0)

    # ------------------------------------------------------------------ Stage 1: Data & Split
    d.panel("p1", 2, 2, 42, 62, title="1  AIS Data & Split", tint="grey", ref="Sec. 3")
    d.box("raw", 4.5, 10, 37, 11.5, "NOAA AccessAIS", role="input",
          sub="Oct 2024, cargo (70-79)")
    d.box("recon", 4.5, 25.5, 37, 12.5, "Track Recon. & 60 s Grid", role="process",
          sub=r"651 tracks, $\Delta t_{\mathrm{gap}}$ flag")
    d.box("split", 4.5, 42.5, 37, 18.5, "Vessel-Disjoint Split", role="novel", bold=True,
          sub="Train 130 | Val 30\nTest 41 | Future 79")
    d.arrow("raw", "recon", out="bottom", inn="top", flow="data")
    d.arrow("recon", "split", out="bottom", inn="top", flow="data")

    # ------------------------------------------------------------------ Stage 2: Spatial Context Engine
    d.panel("p2", 49, 2, 61, 62, title="2  Context Engine", tint="red", ref="Sec. 4.2-4.3")
    d.box("seg", 52, 10, 55, 11.5, "Radial-Velocity Segmentation", role="process",
          sub=r"Z1-Z4 ($d_{\mathrm{gate}}$) x In/Out ($s_t \in 0..7$)")
    d.box("lanes", 52, 26, 26, 13.5, "Lane Centerlines", role="model",
          sub="K=5 / dir.\nTrain-only")
    d.box("knn", 81, 26, 26, 13.5, "Local Norms", role="model",
          sub=r"Seg. IQR & $k$-NN" + "\nTrain-only")
    d.box("xglob", 52, 45.5, 24, 14, "Global Features", role="input",
          sub=r"$\mathbf{x}^{\mathrm{glob}}_w$ (11-D)")
    d.box("xctx", 79, 45.5, 28, 14, "Context Residuals", role="novel", bold=True,
          sub=r"$\mathbf{x}^{\mathrm{ctx}}_w$ (13-D)")

    d.arrow("split", "seg", out="right", inn="left", fo=0.18, fi=0.5,
            via=[(46.5, 42.5 + 18.5 * 0.18), (46.5, 15.75)], flow="train")
    d.arrow("seg", "lanes", out="bottom", inn="top", fo=0.236, fi=0.5, flow="train")
    d.arrow("seg", "knn", out="bottom", inn="top", fo=0.764, fi=0.5, flow="train")
    d.arrow("lanes", "xglob", out="bottom", inn="top", fo=0.46, fi=0.5, flow="data")
    d.arrow("lanes", "xctx", out="bottom", inn="top", fo=0.80, fi=0.22,
            via=[(72.8, 42.6), (85.2, 42.6)], flow="data")
    d.arrow("knn", "xctx", out="bottom", inn="top", fo=0.5, fi=0.536, flow="data")

    # ------------------------------------------------------------------ Stage 3: Fixed Models & Calibration
    d.panel("p3", 115, 2, 59, 62, title="3  Fixed Models & Calibration", tint="orange", ref="Sec. 4.4-4.5")
    d.box("fams", 118, 10.5, 53, 21.5, "3 Fixed Detector Families", role="learned",
          sub="Stat.: GST vs. SC-GST\nTree: G-IF vs. SC-IF (+2-Head)\nSeq.: G-LSTM-AE vs. C-LSTM-AE")
    d.box("cal", 118, 37.5, 53, 12.5, "Clean-Only Threshold Freeze", role="eval",
          sub=r"$\tau_m(\alpha)$ on clean Val ($\alpha \in \{1, 2.5, 5\}\%$)")
    d.box("freeze", 118, 53.5, 53, 8.0, "Frozen Detectors & Thresholds", role="learned")

    # Both Global and Context feature vectors feed Stage 3 fixed detector families
    d.arrow("xglob", "fams", out="bottom", inn="left", fo=0.5, fi=0.78,
            via=[(64.0, 62.0), (113.2, 62.0), (113.2, 10.5 + 21.5 * 0.78)], flow="data")
    d.arrow("xctx", "fams", out="right", inn="left", fo=0.5, fi=0.45,
            via=[(111.5, 52.5), (111.5, 10.5 + 21.5 * 0.45)], flow="train")
    d.arrow("fams", "cal", out="bottom", inn="top", flow="train")
    d.arrow("cal", "freeze", out="bottom", inn="top", flow="deploy")

    # ------------------------------------------------------------------ Stage 4: Dual Evaluation (Bottom)
    d.panel("p4", 49, 68, 125, 25.5, title="4  Strictly Separated Dual Evaluation", tint="green", ref="Sec. 5-6")
    d.box("pert", 52, 76.5, 36, 14.5, "Controlled Benchmark", role="eval",
          sub="4 types x 3 severities\n41 held-out Test ships")
    d.box("stat", 92, 76.5, 38, 14.5, "Statistical Verification", role="eval",
          sub="PR-AUC, FPR, 5-fold CV\nB=5,000 MMSI bootstrap")
    d.box("real", 134, 76.5, 37, 14.5, "Prospective VTS Audit", role="eval",
          sub="79 unseen Oct 21-31 ships\nZone, gap & case audit")

    # Connect split (Val/Test/Future) -> cal/pert cleanly on left, freeze -> pert & real
    d.box("held", 4.5, 76.5, 37, 14.5, "Held-Out Unseen Ships", role="input",
          sub="Test 41 + Future 79\nZero train overlap")
    d.arrow("split", "held", out="bottom", inn="top", flow="deploy")
    d.arrow("held", "pert", out="right", inn="left", flow="deploy")
    d.arrow("pert", "stat", out="right", inn="left", flow="deploy")
    d.arrow("freeze", "real", out="bottom", inn="top", fo=0.65, fi=0.5, flow="deploy")
    d.arrow("freeze", "pert", out="bottom", inn="top", fo=0.22, fi=0.50,
            via=[(129.66, 74.3), (70.0, 74.3)], flow="deploy")

    # ------------------------------------------------------------------ Full-Width Bottom Legend
    d.legend([
        ("Raw / global data", dict(patch="input")),
        ("Processing", dict(patch="process")),
        ("Context novelty", dict(patch="novel")),
        ("Spatial norm model", dict(patch="model")),
        ("Fixed detector", dict(patch="learned")),
        ("Eval / VTS audit", dict(patch="eval")),
        ("Data / global flow", dict(flow="data")),
        ("Train-only fit", dict(flow="train")),
        ("Frozen test / audit", dict(flow="deploy")),
    ], 2, 95.5, w=172, ncol=5, colw=34.2)

    out_base = os.path.join(out_dir, "Figure_Workflow_Study")
    d.save(out_base)


def build_methods_workflow(out_dir: str) -> None:
    """Diagram 2: Methodological Architecture & Multi-Family Detection Flow (176 x 104 mm)."""
    d = pf.Diagram(width=176.0, height_mm=104.0, venue="generic", base_size=7.0)

    # ------------------------------------------------------------------ Panel A: Feature Conditioning
    d.panel("pa", 2, 2, 44, 86, title="A  Feature Spaces", tint="blue", ref="Sec. 4.3")
    d.box("win", 5, 10, 38, 11.5, "5-Min Sliding Window", role="input",
          sub="Stride 1 min, 60 s grid")
    d.box("fg", 5, 26.5, 38, 14, "Global Vector (11-D)", role="input",
          sub=r"$d_{\mathrm{global}}$, raw SOG, ROT," + "\nAcc, low-spd, neighbors")
    d.box("fc", 5, 46, 38, 16.5, "Context Residuals (13-D)", role="novel", bold=True,
          sub=r"$z_{\mathrm{route}}, z_{\mathrm{loc,sog}}, z_v, z_\theta,$" + "\n" + r"$z_{\mathrm{rot}}, z_{\mathrm{acc}}$, outer-low")
    d.box("gapf", 5, 72, 38, 12.5, "Raw AIS Gap Tracker", role="process",
          sub=r"$\Delta t_{\mathrm{gap,max}} > 300\ \mathrm{s}$")

    d.arrow("win", "fg", out="bottom", inn="top", fo=0.5, fi=0.5, flow="data")
    d.arrow("win", "fc", out="left", inn="left", fo=0.5, fi=0.5,
            via=[(3.5, 15.75), (3.5, 54.25)], flow="data")
    d.arrow("win", "gapf", out="left", inn="left", fo=0.80, fi=0.5,
            via=[(2.7, 19.2), (2.7, 78.25)], flow="data")

    # ------------------------------------------------------------------ Panel B: Comparable Detector Families
    d.panel("pb", 52, 2, 74, 86, title="B  Fixed-Architecture Detectors", tint="orange", ref="Sec. 4.4")

    # Row 1: Statistical Threshold
    d.box("gst", 55, 10.5, 29, 11.5, "GST (Global)", role="process",
          sub="Clipped RMS z (Eq. 6)")
    d.box("scgst", 93, 10.5, 30, 11.5, "SC-GST (Context)", role="process",
          sub="Full & Pure Residual")

    # Row 2: Isolation Forest (Primary)
    d.box("gif", 55, 26.5, 29, 12, "G-IF (Global)", role="learned",
          sub=r"IF ($T=250, \psi=512$)")
    d.box("scif", 93, 26.5, 30, 12, "SC-IF (Proposed)", role="novel", bold=True,
          sub=r"Identical IF on $\mathbf{x}^{\mathrm{ctx}}_w$")

    # Row 3: LSTM Autoencoder
    d.box("glstm", 55, 43, 29, 11.5, "G-LSTM-AE", role="learned",
          sub="24-u seq. MSE (5-step)")
    d.box("clstm", 93, 43, 30, 11.5, "C-LSTM-AE", role="learned",
          sub="24-u seq. MSE (5-step)")

    # Row 4-5: Two-Head Pure-Residual SC-IF sub-branch
    d.box("h1", 55, 61.5, 30, 10.5, "Route / COG IF Head", role="novel",
          sub=r"$z_{\mathrm{route}}, z_\theta, z_{\mathrm{rot}}$")
    d.box("h2", 55, 74.5, 30, 10.5, "Speed / Kin. IF Head", role="novel",
          sub=r"$z_{\mathrm{loc,sog}}, z_v, z_{\mathrm{acc}}$")
    d.box("fuse", 93, 68, 30, 11.5, "Two-Head Fusion", role="novel", bold=True,
          sub=r"$\max(z_{\mathrm{route}}, z_{\mathrm{speed}})$")

    # Routing from Feature Spaces -> Detector Tracks via two clean vertical buses
    # Global bus at x=47.8 (Rows 1-3 only!)
    d.arrow("fg", "gst", out="right", inn="left", fo=0.22, fi=0.5,
            via=[(47.8, 26.5 + 14 * 0.22), (47.8, 16.25)], flow="forward")
    d.arrow("fg", "gif", out="right", inn="left", fo=0.52, fi=0.5,
            via=[(47.8, 26.5 + 14 * 0.52), (47.8, 32.5)], flow="forward")
    d.arrow("fg", "glstm", out="right", inn="left", fo=0.82, fi=0.5,
            via=[(47.8, 26.5 + 14 * 0.82), (47.8, 48.75)], flow="forward")

    # Context bus at x=50.0 -> SC-GST, SC-IF, C-LSTM-AE, h1, h2
    d.arrow("fc", "scgst", out="right", inn="bottom", fo=0.14, fi=0.25,
            via=[(50.0, 46 + 16.5 * 0.14), (50.0, 24.3), (100.5, 24.3)], flow="train")
    d.arrow("fc", "scif", out="right", inn="bottom", fo=0.34, fi=0.25,
            via=[(50.0, 46 + 16.5 * 0.34), (50.0, 40.8), (100.5, 40.8)], flow="train")
    d.arrow("fc", "clstm", out="right", inn="bottom", fo=0.54, fi=0.25,
            via=[(50.0, 46 + 16.5 * 0.54), (50.0, 56.8), (100.5, 56.8)], flow="train")
    d.arrow("fc", "h1", out="right", inn="left", fo=0.72, fi=0.5,
            via=[(50.0, 46 + 16.5 * 0.72), (50.0, 66.75)], flow="train")
    d.arrow("fc", "h2", out="right", inn="left", fo=0.88, fi=0.5,
            via=[(50.0, 46 + 16.5 * 0.88), (50.0, 79.75)], flow="train")

    d.arrow("h1", "fuse", out="right", inn="left", fo=0.5, fi=0.32,
            via=[(89.0, 66.75), (89.0, 71.7)], flow="train")
    d.arrow("h2", "fuse", out="right", inn="left", fo=0.5, fi=0.68,
            via=[(89.0, 79.75), (89.0, 75.8)], flow="train")

    # ------------------------------------------------------------------ Panel C: Frozen Decision & VTS Layer
    d.panel("pc", 132, 2, 42, 86, title="C  VTS Decision", tint="green", ref="Sec. 4.5")
    d.box("thr", 135, 17, 36, 13.5, "Frozen Threshold", role="eval",
          sub=r"$S_m > \tau_m(\alpha)$" + "\nClean-Val quantile")
    d.box("latch", 135, 37, 36, 13, "Persistence Latch", role="process",
          sub=r"$\geq 2$ consecutive min" + "\nSustained episode")
    d.box("vts", 135, 56, 36, 13.5, "VTS Caution Tier", role="output",
          sub="Non-audible advisory\n+ residual cues")
    d.box("badge", 135, 74, 36, 10.5, "Track-Integrity Badge", role="process",
          sub="Non-suppressing gap")

    # Global models score bus down x=88.5 -> horizontal channel y=59.2 -> x=129.8 -> Frozen Threshold!
    for key, y_mid in [("gst", 16.25), ("gif", 32.5), ("glstm", 48.75)]:
        d.arrow(key, "thr", out="right", inn="left", fo=0.5, fi=0.72,
                via=[(88.5, y_mid), (88.5, 59.2), (129.8, 59.2), (129.8, 17 + 13.5 * 0.72)], flow="deploy")

    # Context models score outputs bus at x=128.0 -> Frozen Threshold (fi=0.35)
    for key, y_mid in [("scgst", 16.25), ("scif", 32.5), ("clstm", 48.75), ("fuse", 73.75)]:
        d.arrow(key, "thr", out="right", inn="left", fo=0.5, fi=0.35,
                via=[(128.0, y_mid), (128.0, 17 + 13.5 * 0.35)], flow="deploy")

    d.arrow("thr", "latch", out="bottom", inn="top", flow="deploy")
    d.arrow("latch", "vts", out="bottom", inn="top", flow="deploy")
    d.arrow("gapf", "badge", out="bottom", inn="bottom", fo=0.5, fi=0.5,
            via=[(24.0, 90.2), (153.0, 90.2)], flow="feedback")

    # ------------------------------------------------------------------ Legend (Bottom Strip)
    d.legend([
        ("Global / raw", dict(patch="input")),
        ("Classical / rule", dict(patch="process")),
        ("Proposed context", dict(patch="novel")),
        ("Baseline learner", dict(patch="learned")),
        ("Calibration", dict(patch="eval")),
        ("VTS advisory", dict(patch="output")),
        ("Window prep", dict(flow="data")),
        ("Global path", dict(flow="forward")),
        ("Context path", dict(flow="train")),
        ("Score / alarm", dict(flow="deploy")),
        ("Gap flag (non-mask)", dict(flow="feedback")),
    ], 2, 93.2, w=172, ncol=6, colw=28.6)

    out_base = os.path.join(out_dir, "Figure_Workflow_Methods")
    d.save(out_base)


if __name__ == "__main__":
    out_dir = r"C:\Users\Ardac\OneDrive\Desktop\DenizcilikMakale\figures"
    os.makedirs(out_dir, exist_ok=True)
    print("Building Figure_Workflow_Study...")
    build_study_workflow(out_dir)
    print("\nBuilding Figure_Workflow_Methods...")
    build_methods_workflow(out_dir)
    print("\nDone.")
