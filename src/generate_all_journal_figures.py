#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Ocean Engineering (Elsevier) Publication Figure Generator
Generates strictly sequentially numbered Figure_1 .. Figure_8 (.png at 300+ DPI, >=2400 px width;
and vector .pdf with embedded TrueType fonts pdf.fonttype=42), colorblind-accessible palettes + linestyles,
SI unit annotations, and no redundant figure-level suptitles on images.
"""

import os
import json
import glob
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve, average_precision_score, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES_DIR = os.path.join(REPO_ROOT, "results")
FIG_DIR = os.path.join(REPO_ROOT, "plots")
MS_FIG_DIR = os.path.join(REPO_ROOT, "paper", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MS_FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ANGEL_GATE = (33.7083, -118.2508)
QUEEN_GATE = (33.7230, -118.1830)
GATE_MID = (33.7156, -118.2169)

# ColorBrewer Dark2 (colorblind-safe) + distinct linestyles for monochrome/CVD accessibility
COLORS = {
    "GST (Global Stat.)": "#666666",
    "G-IF (Global IF)": "#d95f02",
    "SC-IF (Segment-Contextual IF)": "#1b9e77",
    "C-LSTM-AE (Contextual LSTM-AE)": "#7570b3",
}
LINESTYLES = {
    "GST (Global Stat.)": ":",
    "G-IF (Global IF)": "--",
    "SC-IF (Segment-Contextual IF)": "-",
    "C-LSTM-AE (Contextual LSTM-AE)": "-.",
}
SHORT_NAMES = {
    "GST (Global Stat.)": "GST",
    "G-IF (Global IF)": "G-IF",
    "SC-IF (Segment-Contextual IF)": "SC-IF (Proposed)",
    "C-LSTM-AE (Contextual LSTM-AE)": "C-LSTM-AE",
}
SHORT_COLORS = {
    "GST": "#666666",
    "G-IF": "#d95f02",
    "SC-IF": "#1b9e77",
    "C-LSTM-AE": "#7570b3",
}
SHORT_LS = {
    "GST": ":",
    "G-IF": "--",
    "SC-IF": "-",
    "C-LSTM-AE": "-.",
}


def draw_zone_rings(ax, show_anch_labels=True):
    """Draw San Pedro Bay coastline/breakwater/33 CFR 110.214 Anchorages F-G & radial zone rings."""
    from matplotlib.patches import Polygon

    # Simplified San Pedro Bay / Palos Verdes / Long Beach / Seal Beach land mask
    land_poly = [
        (-118.50, 33.80), (-118.05, 33.80), (-118.05, 33.702),
        (-118.075, 33.720), (-118.105, 33.742), (-118.128, 33.754),
        (-118.160, 33.760), (-118.195, 33.763), (-118.220, 33.760),
        (-118.248, 33.752), (-118.276, 33.722), (-118.294, 33.705),
        (-118.330, 33.715), (-118.375, 33.738), (-118.415, 33.745),
        (-118.435, 33.775), (-118.420, 33.80),
    ]
    ax.add_patch(Polygon(land_poly, closed=True, facecolor="#ece7dc", edgecolor="#8c8475", linewidth=0.8, alpha=0.85, zorder=0))

    # Federal Breakwater segments (San Pedro, Middle, Long Beach)
    bw_segs = [
        [(-118.271, 33.710), (-118.250, 33.713)],  # San Pedro Breakwater
        [(-118.238, 33.710), (-118.188, 33.718)],  # Middle Breakwater
        [(-118.175, 33.722), (-118.137, 33.724)],  # Long Beach Breakwater
    ]
    for seg in bw_segs:
        ax.plot([seg[0][0], seg[1][0]], [seg[0][1], seg[1][1]], color="#2b2b2b", lw=2.3, solid_capstyle="butt", zorder=7)

    # Exact 33 CFR 110.214(b)(6)-(7) Commercial Anchorage Grounds F & G
    anch_f = [
        (-118.134444, 33.718083), (-118.175694, 33.718056), (-118.165222, 33.703694),
        (-118.158944, 33.680917), (-118.128833, 33.643389), (-118.114278, 33.679000),
    ]
    anch_g = [
        (-118.188306, 33.718167), (-118.205167, 33.718167), (-118.238667, 33.707167),
        (-118.217000, 33.680667), (-118.205278, 33.684139), (-118.193333, 33.703000),
    ]
    ax.add_patch(Polygon(anch_f, closed=True, facecolor="#9ecae1", edgecolor="#3182bd", linewidth=0.8, linestyle=":", alpha=0.28, zorder=1))
    ax.add_patch(Polygon(anch_g, closed=True, facecolor="#9ecae1", edgecolor="#3182bd", linewidth=0.8, linestyle=":", alpha=0.28, zorder=1))
    if show_anch_labels:
        ax.text(-118.144, 33.685, "Anch. F", fontsize=6.8, color="#08519c", ha="center", va="center", fontweight="bold", zorder=7)
        ax.text(-118.210, 33.699, "Anch. G", fontsize=6.8, color="#08519c", ha="center", va="center", fontweight="bold", zorder=7)

    km_lat = 111.32
    km_lon = 111.32 * np.cos(np.radians(GATE_MID[0]))
    theta = np.linspace(0, 2 * np.pi, 300)
    for r_km, lbl in [(3.5, "Z1 (3.5 km)"), (8.0, "Z2 (8.0 km)"), (16.0, "Z3 (16.0 km)")]:
        lons = GATE_MID[1] + (r_km / km_lon) * np.cos(theta)
        lats = GATE_MID[0] + (r_km / km_lat) * np.sin(theta)
        ax.plot(lons, lats, linestyle="--", color="#333333", linewidth=0.9, alpha=0.65)
        ang = np.radians(-70)
        lx = GATE_MID[1] + (r_km / km_lon) * np.cos(ang)
        ly = GATE_MID[0] + (r_km / km_lat) * np.sin(ang)
        if 33.46 <= ly <= 33.78 and -118.49 <= lx <= -118.06:
            ax.text(
                lx, ly - 0.008, lbl, fontsize=7.6, color="#222222", ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.80),
            )
    ax.scatter(
        [ANGEL_GATE[1], QUEEN_GATE[1]], [ANGEL_GATE[0], QUEEN_GATE[0]],
        marker="^", s=58, color="#b2182b", edgecolor="black", linewidth=0.6, zorder=8,
    )
    ax.text(ANGEL_GATE[1] - 0.015, ANGEL_GATE[0] + 0.014, "Angel's Gate\n(POLA)", fontsize=7.4, ha="right", fontweight="bold", color="#8c1515")
    ax.text(QUEEN_GATE[1] + 0.012, QUEEN_GATE[0] + 0.014, "Queen's Gate\n(POLB)", fontsize=7.4, ha="left", fontweight="bold", color="#8c1515")


def save_fig(fig, basename, dpi=300):
    for d in (FIG_DIR, MS_FIG_DIR):
        fig.savefig(os.path.join(d, f"{basename}.png"), dpi=dpi, bbox_inches="tight")
        fig.savefig(os.path.join(d, f"{basename}.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {basename}.png and {basename}.pdf")


def main():
    # Clean legacy fig*.{png,pdf} in manuscript/figures so bundle only ships Figure_1..Figure_8
    for old_f in glob.glob(os.path.join(MS_FIG_DIR, "fig*.*")):
        os.remove(old_f)

    with open(os.path.join(RES_DIR, "pipeline_summary.json")) as f:
        summ = json.load(f)
    df_map = pd.read_csv(os.path.join(RES_DIR, "train_map_sample.csv"))
    df_cl = pd.read_csv(os.path.join(RES_DIR, "corridor_centerlines.csv"))
    df_seg = pd.read_csv(os.path.join(RES_DIR, "table_segment_profiles.csv"))
    df_test = pd.read_csv(os.path.join(RES_DIR, "test_windows_scored.csv"))
    df_fut = pd.read_csv(os.path.join(RES_DIR, "future_windows_scored.csv"))
    df_over = pd.read_csv(os.path.join(RES_DIR, "table_test_overall.csv"))
    df_type = pd.read_csv(os.path.join(RES_DIR, "table_test_by_anomaly_type.csv"))
    df_sev = pd.read_csv(os.path.join(RES_DIR, "table_test_by_severity.csv"))
    df_real = pd.read_csv(os.path.join(RES_DIR, "table_real_future_error_analysis.csv"))
    df_pert = pd.read_csv(os.path.join(RES_DIR, "sample_perturbed_tracks.csv"))
    df_abl = pd.read_csv(os.path.join(RES_DIR, "table_ablation_5seed.csv"))
    df_fpr = pd.read_csv(os.path.join(RES_DIR, "table_fpr_budget_sensitivity.csv"))
    df_win = pd.read_csv(os.path.join(RES_DIR, "table_window_sensitivity.csv"))

    # =========================================================================
    # FIGURE 1: San Pedro Bay Pilot Region Corridors & Segment Kinematics
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax = axes[0]
    for tid, grp in df_map.groupby("traj_id"):
        d = grp["direction"].iloc[0]
        c = "#6baed6" if d == "Inbound" else ("#fdae6b" if d == "Outbound" else "#bdbdbd")
        ax.plot(grp["lon"].to_numpy(), grp["lat"].to_numpy(), color=c, linewidth=0.55, alpha=0.28)
    for (d, lid), grp in df_cl.groupby(["direction", "lane_id"]):
        c = "#08519c" if d == "Inbound" else "#d94801"
        ls = "-" if d == "Inbound" else "--"
        ax.plot(grp["lon"].to_numpy(), grp["lat"].to_numpy(), color=c, linestyle=ls, linewidth=2.1, alpha=0.92)
    draw_zone_rings(ax)
    ax.set_xlim(-118.50, -118.05)
    ax.set_ylim(33.45, 33.80)
    ax.set_xlabel("Longitude (°E; negative = West)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title("(a) Directional Approach Corridors and Radial Zones")
    handles = [
        Line2D([0], [0], color="#08519c", lw=2.2, ls="-", label="Inbound Lane Centerlines"),
        Line2D([0], [0], color="#d94801", lw=2.2, ls="--", label="Outbound Lane Centerlines"),
        Line2D([0], [0], color="#2b2b2b", lw=2.3, ls="-", label="Federal Breakwater"),
        Line2D([0], [0], color="#3182bd", lw=4.0, alpha=0.4, label="Anchorages F & G (33 CFR 110.214)"),
        Line2D([0], [0], color="#333333", lw=1.0, ls="--", label="Approach Zone Rings (Z1–Z4)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#b2182b", markeredgecolor="k", ms=7, label="Breakwater Gates (POLA/POLB)"),
    ]
    ax.legend(handles=handles, loc="lower left", framealpha=0.94, fontsize=7.8)
    ax.grid(True, linestyle=":", alpha=0.35)

    ax2 = axes[1]
    zones_lbl = ["Z1: Inner\n(<3.5 km)", "Z2: Pilot\n(3.5–8 km)", "Z3: Precaut.\n(8–16 km)", "Z4: Outer\n(≥16 km)"]
    x_pos = np.arange(4)
    inb = df_seg[df_seg["direction"] == "Inbound"].sort_values("segment_id")
    outb = df_seg[df_seg["direction"] == "Outbound"].sort_values("segment_id")
    w = 0.34
    # Plot speed in SI (m/s) with dual knots reference in label
    kn_to_ms = 0.514444
    ax2.bar(x_pos - w/2, inb["sog_med_kn"].to_numpy() * kn_to_ms, width=w,
            yerr=(inb["sog_iqr_kn"].to_numpy() / 2) * kn_to_ms,
            capsize=3, color="#3182bd", alpha=0.88, label="Inbound Median SOG (±IQR/2)")
    ax2.bar(x_pos + w/2, outb["sog_med_kn"].to_numpy() * kn_to_ms, width=w,
            yerr=(outb["sog_iqr_kn"].to_numpy() / 2) * kn_to_ms,
            capsize=3, color="#e6550d", alpha=0.88, hatch="//", edgecolor="#8c2d04", linewidth=0.4,
            label="Outbound Median SOG (±IQR/2)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(zones_lbl)
    ax2.set_ylabel("Speed Over Ground, m/s (1 m/s = 1.944 kn)", color="#1f4e79")
    ax2.set_ylim(0, 7.2)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(x_pos, inb["rot_q95_deg_min"].to_numpy(), marker="o", lw=2.0, color="#1b9e77", label="Inbound 95th-pct ROT")
    ax2_r.plot(x_pos, outb["rot_q95_deg_min"].to_numpy(), marker="s", lw=2.0, ls="--", color="#005a32", label="Outbound 95th-pct ROT")
    ax2_r.set_ylabel("95th-Pct Rate of Turn, °/min (0.291 mrad/s)", color="#005a32")
    ax2_r.set_ylim(0, 20.5)
    ax2.set_title("(b) Kinematic Regime Shift Across Zones Z1–Z4")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=7.4, ncol=1, framealpha=0.92)
    plt.tight_layout()
    save_fig(fig, "Figure_1")

    # =========================================================================
    # FIGURE 2: Representative Controlled Synthetic Perturbations Map
    # (No redundant figure-level title on image; >=2400 px width at 300 DPI)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(8.6, 6.0))
    for (_, _), grp in df_cl.groupby(["direction", "lane_id"]):
        ax.plot(grp["lon"].to_numpy(), grp["lat"].to_numpy(), color="#cccccc", linewidth=1.6, alpha=0.85, zorder=1)
    draw_zone_rings(ax)

    pert_styles = {
        "route_deviation": ("#d73027", "-", "Route Deviation (Off-Track Excursion)"),
        "loitering": ("#7570b3", "-", "Unplanned Loitering / Drifting"),
        "speed_drop": ("#1f78b4", "--", "Outer-Zone Speed Drop (Z3–Z4)"),
        "inner_overspeed": ("#e66101", "-.", "Inner-Zone Overspeeding (Z1–Z2)"),
    }
    for atype, (col, ls, lbl) in pert_styles.items():
        cands = [s for s in df_pert["sample_id"].unique() if atype in s and ("severe" in s or "moderate" in s)]
        if not cands:
            cands = [s for s in df_pert["sample_id"].unique() if atype in s]
        if not cands:
            continue
        sid = cands[0]
        sub = df_pert[df_pert["sample_id"] == sid]
        w_sub = df_test[df_test["sample_id"] == sid]
        pos_t = set(w_sub[w_sub["label"] == 1]["t_min"].to_numpy())
        ax.plot(sub["lon"].to_numpy(), sub["lat"].to_numpy(), color=col, lw=1.2, ls=":", alpha=0.65, zorder=3)
        pert_pts = sub[sub["t_min"].isin(pos_t)]
        ax.plot(pert_pts["lon"].to_numpy(), pert_pts["lat"].to_numpy(), color=col, lw=3.0, ls=ls, label=lbl, zorder=5)
        if len(pert_pts) > 0:
            ax.scatter(pert_pts["lon"].iloc[0], pert_pts["lat"].iloc[0], color=col, edgecolor="black", s=44, zorder=6)

    ax.set_xlim(-118.50, -118.05)
    ax.set_ylim(33.45, 33.80)
    ax.set_xlabel("Longitude (°E; negative = West)")
    ax.set_ylabel("Latitude (°N)")
    ax.legend(loc="lower left", framealpha=0.94, fontsize=8.4)
    ax.grid(True, linestyle=":", alpha=0.35)
    plt.tight_layout()
    save_fig(fig, "Figure_2", dpi=320)

    # =========================================================================
    # FIGURE 3: Controlled Test PR Curves, ROC Curves & Severity PR-AUC
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))
    y_true = df_test["label"].to_numpy()
    models_cols = [
        ("GST (Global Stat.)", "score_GST"),
        ("G-IF (Global IF)", "score_G_IF"),
        ("SC-IF (Segment-Contextual IF)", "score_SC_IF"),
        ("C-LSTM-AE (Contextual LSTM-AE)", "score_C_LSTM_AE"),
    ]
    for m_name, scol in models_cols:
        sc = df_test[scol].to_numpy()
        prec, rec, _ = precision_recall_curve(y_true, sc)
        ap = average_precision_score(y_true, sc)
        lw = 2.5 if "SC-IF" in m_name else 1.8
        axes[0].plot(rec, prec, color=COLORS[m_name], ls=LINESTYLES[m_name], lw=lw, label=f"{SHORT_NAMES[m_name]} (AP={ap:.3f})")
        fpr, tpr, _ = roc_curve(y_true, sc)
        auc = roc_auc_score(y_true, sc)
        axes[1].plot(fpr, tpr, color=COLORS[m_name], ls=LINESTYLES[m_name], lw=lw, label=f"{SHORT_NAMES[m_name]} (AUC={auc:.3f})")

    axes[0].set_title("(a) Precision–Recall Curves")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].legend(loc="upper right", fontsize=8.0)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    axes[1].plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.45)
    axes[1].set_title("(b) ROC Curves")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right", fontsize=8.0)
    axes[1].grid(True, linestyle="--", alpha=0.35)

    sevs = ["mild", "moderate", "severe"]
    x_s = np.arange(len(sevs))
    bw = 0.19
    for idx_m, (m_name, _) in enumerate(models_cols):
        vals = [df_sev[(df_sev["model"] == m_name) & (df_sev["severity"] == sv)]["pr_auc"].iloc[0] for sv in sevs]
        axes[2].bar(x_s + (idx_m - 1.5) * bw, vals, width=bw, color=COLORS[m_name], label=SHORT_NAMES[m_name])
    axes[2].set_xticks(x_s)
    axes[2].set_xticklabels(["Mild", "Moderate", "Severe"])
    axes[2].set_ylabel("PR-AUC")
    axes[2].set_ylim(0, 0.78)
    axes[2].set_title("(c) PR-AUC by Perturbation Severity")
    axes[2].legend(loc="upper left", fontsize=7.8)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    save_fig(fig, "Figure_3")

    # =========================================================================
    # FIGURE 4: Breakdown by Anomaly Type and Clean False-Alarm Burden
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))
    atypes = ["route_deviation", "speed_drop", "inner_overspeed", "loitering"]
    alabels = ["Route\nDeviation", "Speed\nDrop", "Inner\nOverspeed", "Unplanned\nLoitering"]
    x_a = np.arange(len(atypes))
    bw = 0.19
    for idx_m, (m_name, _) in enumerate(models_cols):
        v_pr = [df_type[(df_type["model"] == m_name) & (df_type["anomaly_type"] == a)]["pr_auc"].iloc[0] for a in atypes]
        v_f1 = [df_type[(df_type["model"] == m_name) & (df_type["anomaly_type"] == a)]["f1"].iloc[0] for a in atypes]
        axes[0].bar(x_a + (idx_m - 1.5) * bw, v_pr, width=bw, color=COLORS[m_name], label=SHORT_NAMES[m_name])
        axes[1].bar(x_a + (idx_m - 1.5) * bw, v_f1, width=bw, color=COLORS[m_name], label=SHORT_NAMES[m_name])

    axes[0].set_xticks(x_a)
    axes[0].set_xticklabels(alabels)
    axes[0].set_ylabel("PR-AUC")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("(a) PR-AUC by Anomaly Type")
    axes[0].legend(loc="upper left", fontsize=7.6)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    axes[1].set_xticks(x_a)
    axes[1].set_xticklabels(alabels)
    axes[1].set_ylabel("F1-Score (Frozen Validation Threshold)")
    axes[1].set_ylim(0, 0.96)
    axes[1].set_title("(b) F1-Score by Anomaly Type")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    m_order = [m for m, _ in models_cols]
    x_m = np.arange(len(m_order))
    fpr_w = [df_over[df_over["model"] == m]["fpr_window_pct"].iloc[0] for m in m_order]
    fa_p = [df_over[df_over["model"] == m]["fa_passage_rate"].iloc[0] * 100.0 for m in m_order]
    axes[2].bar(x_m - 0.18, fpr_w, width=0.34, color="#636363", label="Clean Window FPR (%)")
    axes[2].bar(x_m + 0.18, fa_p, width=0.34, color="#d73027", alpha=0.88, label="Normal Passages w/ Sustained Alarm (%)")
    for i, (vw, vp) in enumerate(zip(fpr_w, fa_p)):
        axes[2].text(i - 0.18, vw + 1.0, f"{vw:.1f}%", ha="center", fontsize=7.5)
        axes[2].text(i + 0.18, vp + 1.0, f"{vp:.1f}%", ha="center", fontsize=7.5, fontweight="bold")
    axes[2].set_xticks(x_m)
    axes[2].set_xticklabels([SHORT_NAMES[m] for m in m_order], rotation=10)
    axes[2].set_ylabel("False Alarm Rate (%)")
    axes[2].set_ylim(0, 58)
    axes[2].set_title("(c) False Alarms on Clean Test Passages")
    axes[2].legend(loc="upper right", fontsize=7.4)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    save_fig(fig, "Figure_4")

    # =========================================================================
    # FIGURE 5 (Sec 5.3): Five-Seed Feature-Group Ablation & VSR Cap Extension
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))
    short_labels = [
        "G-IF\n(Global Only)",
        "SC-IF\n(Route Ctx)",
        "SC-IF\n(Speed/Kin)",
        "SC-IF\n(Full Context)",
        "SC-IF + Emp.\nCap (9.5 kn)*",
    ]
    x = np.arange(len(df_abl))
    bar_cols = ["#d95f02", "#66c2a5", "#41ae76", "#1b9e77", "#006d2c"]

    ax = axes[0]
    ax.bar(x, df_abl["pr_auc_mean"].to_numpy(), yerr=df_abl["pr_auc_std"].to_numpy(),
           capsize=4, width=0.55, color=bar_cols, edgecolor="black", linewidth=0.5)
    for i, (m, s) in enumerate(zip(df_abl["pr_auc_mean"], df_abl["pr_auc_std"])):
        ax.text(i, m + s + 0.015, f"{m:.3f}", ha="center", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels)
    ax.set_ylabel("Controlled Test PR-AUC (5-Seed Mean ± SD)")
    ax.set_ylim(0, 0.76)
    ax.set_title("(a) Controlled Ablation on Identical Isolation Forest")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = axes[1]
    w = 0.34
    ax2.bar(x - w/2, df_abl["real_ep_mean"].to_numpy(), width=w, color="#4575b4", alpha=0.88, label="Total Real Episodes (157 Unseen Pass.)")
    ax2.bar(x + w/2, df_abl["real_z12_ep_mean"].to_numpy(), width=w, color="#d73027", alpha=0.88, label="Inner/Pilot Z1+Z2 Episodes")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels)
    ax2.set_ylabel("Sustained Real-Data Alert Episodes (5-Seed Mean)", color="#222222")
    ax2.set_ylim(0, 92)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(x, df_abl["inner_overspeed_pr_auc"].to_numpy(), marker="D", lw=2.0, color="#1b9e77", label="Inner Overspeed PR-AUC")
    ax2_r.plot(x, df_abl["route_pr_auc"].to_numpy(), marker="o", lw=2.0, ls="--", color="#7570b3", label="Route Deviation PR-AUC")
    ax2_r.set_ylabel("Per-Type Controlled PR-AUC", color="#1b9e77")
    ax2_r.set_ylim(0, 0.32)
    ax2.set_title("(b) Real-Data Alert Volume vs. Per-Type PR-AUC")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.4, framealpha=0.92)
    plt.tight_layout()
    save_fig(fig, "Figure_5")

    # =========================================================================
    # FIGURE 6 (Sec 5.4): Operating-Point FPR Budget Sweep & Window Sensitivity
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3))
    alphas = [1.0, 2.5, 5.0]
    markers_m = {"GST": "^", "G-IF": "s", "SC-IF": "o", "C-LSTM-AE": "D"}
    for mname in ["GST", "G-IF", "SC-IF", "C-LSTM-AE"]:
        sub = df_fpr[df_fpr["model"] == mname].sort_values("val_fpr_budget_pct")
        lw = 2.4 if mname == "SC-IF" else 1.7
        axes[0].plot(sub["val_fpr_budget_pct"].to_numpy(), sub["f1"].to_numpy(),
                     marker=markers_m[mname], ls=SHORT_LS[mname], lw=lw, color=SHORT_COLORS[mname], label=mname)
        axes[1].plot(sub["val_fpr_budget_pct"].to_numpy(), sub["real_z12_ep"].to_numpy(),
                     marker=markers_m[mname], ls=SHORT_LS[mname], lw=lw, color=SHORT_COLORS[mname], label=mname)

    axes[0].set_xticks(alphas)
    axes[0].set_xticklabels(["1.0%\n(Conservative)", "2.5%\n(Balanced)", "5.0%\n(Sensitive)"])
    axes[0].set_xlabel("Validation Clean FPR Budget (α)")
    axes[0].set_ylabel("Controlled Test F1-Score")
    axes[0].set_ylim(0.20, 0.62)
    axes[0].set_title("(a) Controlled Test F1 Across FPR Budgets")
    axes[0].legend(loc="lower right", fontsize=8.0)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    axes[1].set_xticks(alphas)
    axes[1].set_xticklabels(["1.0%", "2.5%", "5.0%"])
    axes[1].set_xlabel("Validation Clean FPR Budget (α)")
    axes[1].set_ylabel("Real-Data Z1+Z2 Alert Episodes")
    axes[1].set_title("(b) Unseen-Vessel Inner/Pilot Alerts vs. α")
    axes[1].legend(loc="upper left", fontsize=8.0)
    axes[1].grid(True, linestyle="--", alpha=0.35)

    ws = [3, 5, 7, 10]
    g_w = df_win[df_win["model"] == "G-IF"].sort_values("window_min")
    s_w = df_win[df_win["model"] == "SC-IF"].sort_values("window_min")
    axes[2].plot(ws, g_w["pr_auc"].to_numpy(), marker="s", ls="--", lw=2.0, color=SHORT_COLORS["G-IF"], label="G-IF PR-AUC")
    axes[2].plot(ws, s_w["pr_auc"].to_numpy(), marker="o", ls="-", lw=2.4, color=SHORT_COLORS["SC-IF"], label="SC-IF PR-AUC")
    axes[2].set_xticks(ws)
    axes[2].set_xlabel("Sliding-Window Length W (min)")
    axes[2].set_ylabel("Controlled Test PR-AUC", color="#1b9e77")
    axes[2].set_ylim(0.25, 0.74)
    axes[2].grid(True, linestyle="--", alpha=0.35)

    ax2_r = axes[2].twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(ws, s_w["mean_latency_min"].to_numpy(), marker="^", ls="-.", lw=1.8, color="#377eb8", label="SC-IF Mean Latency (min)")
    ax2_r.plot(ws, g_w["mean_latency_min"].to_numpy(), marker="v", ls=":", lw=1.6, color="#e41a1c", label="G-IF Mean Latency (min)")
    ax2_r.set_ylabel("Mean Detection Latency (min; 1 min = 60 s)", color="#377eb8")
    ax2_r.set_ylim(1.5, 4.2)
    axes[2].set_title("(c) Window Length W: PR-AUC vs. Latency")
    h1, l1 = axes[2].get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    axes[2].legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.2, framealpha=0.92)
    plt.tight_layout()
    save_fig(fig, "Figure_6")

    # =========================================================================
    # FIGURE 7 (Sec 5.5): Real-Data Unseen-Vessel Error Analysis (Oct 21-31)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))
    short_m = [SHORT_NAMES[m] for m in m_order]
    z1 = np.array([df_real[df_real["model"] == m]["ep_zone1_inner"].iloc[0] for m in m_order])
    z2 = np.array([df_real[df_real["model"] == m]["ep_zone2_pilot"].iloc[0] for m in m_order])
    z3 = np.array([df_real[df_real["model"] == m]["ep_zone3_precaut"].iloc[0] for m in m_order])
    z4 = np.array([df_real[df_real["model"] == m]["ep_zone4_outer"].iloc[0] for m in m_order])

    axes[0].bar(x_m, z1, width=0.52, color="#d73027", label="Z1: Inner Breakwater (<3.5 km)")
    axes[0].bar(x_m, z2, width=0.52, bottom=z1, color="#fc8d59", label="Z2: Pilot Boarding (3.5–8.0 km)")
    axes[0].bar(x_m, z3, width=0.52, bottom=z1 + z2, color="#91bfdb", label="Z3: Precautionary (8.0–16.0 km)")
    axes[0].bar(x_m, z4, width=0.52, bottom=z1 + z2 + z3, color="#4575b4", label="Z4: Outer TSS (≥16.0 km)")
    totals = z1 + z2 + z3 + z4
    for i, tot in enumerate(totals):
        axes[0].text(i, tot + 2.0, f"Total: {tot}", ha="center", fontsize=8.2, fontweight="bold")
    axes[0].set_xticks(x_m)
    axes[0].set_xticklabels(short_m)
    axes[0].set_ylabel("Sustained Alert Episodes (≥2 min)")
    axes[0].set_ylim(0, 108)
    axes[0].set_title("(a) Real-Data Sustained Alerts by Approach Zone")
    axes[0].legend(loc="upper left", fontsize=7.6)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    c_pilot = np.array([df_real[df_real["model"] == m]["pilot_or_gate_deceleration"].iloc[0] for m in m_order])
    c_turn = np.array([df_real[df_real["model"] == m]["sharp_fairway_turn"].iloc[0] for m in m_order])
    c_gap = np.array([df_real[df_real["model"] == m]["ais_gap_artifact"].iloc[0] for m in m_order])
    c_off = np.array([df_real[df_real["model"] == m]["off_corridor_or_anchorage"].iloc[0] for m in m_order])
    c_oth = np.array([df_real[df_real["model"] == m]["other_kinematic_excursion"].iloc[0] for m in m_order])

    axes[1].bar(x_m, c_pilot, width=0.52, color="#d73027", label="Pilot / Gate Deceleration (Heuristic)")
    axes[1].bar(x_m, c_turn, width=0.52, bottom=c_pilot, color="#e66101", label="Sharp Fairway Turn (Heuristic)")
    axes[1].bar(x_m, c_gap, width=0.52, bottom=c_pilot + c_turn, color="#7570b3", label="AIS Reception Gap (>300 s)")
    axes[1].bar(x_m, c_off, width=0.52, bottom=c_pilot + c_turn + c_gap, color="#377eb8", label="Off-Corridor / Anchorage Holding")
    axes[1].bar(x_m, c_oth, width=0.52, bottom=c_pilot + c_turn + c_gap + c_off, color="#1b9e77", label="Other Kinematic Excursion")
    axes[1].set_xticks(x_m)
    axes[1].set_xticklabels(short_m)
    axes[1].set_ylabel("Sustained Alert Episodes (≥2 min)")
    axes[1].set_ylim(0, 108)
    axes[1].set_title("(b) Heuristic Operational Cause Attribution")
    axes[1].legend(loc="upper left", fontsize=7.6)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    save_fig(fig, "Figure_7")

    # =========================================================================
    # FIGURE 8 (Sec 5.6): Three Unseen-Vessel Real AIS Case Studies (Cases 1, 3, 4)
    # =========================================================================
    thr_gif = summ["thresholds"]["G-IF (Global IF)"]["thr_fpr_2p5"]
    thr_scif = summ["thresholds"]["SC-IF (Segment-Contextual IF)"]["thr_fpr_2p5"]

    case_specs = [
        ("269_real", "(a)", "(b)", "Case 1: HEROIC ACE (MMSI 352915000) — Inner-Zone Approach & Low-Speed Decel."),
        ("750_real", "(c)", "(d)", "Case 3: SEASPAN EMERALD (MMSI 477207700) — Off-Corridor Holding"),
        ("682_real", "(e)", "(f)", "Case 4: ONE BLUE JAY (MMSI 431080000) — 18-min AIS Gap Artifact"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(12.4, 10.6), gridspec_kw={"width_ratios": [1.0, 1.45]})
    for row_i, (sid, lbl_l, lbl_r, desc) in enumerate(case_specs):
        sub = df_fut[df_fut["sample_id"] == sid].sort_values("t_min")
        ax_m = axes[row_i, 0]
        ax_t = axes[row_i, 1]

        for (_, _), grp in df_cl.groupby(["direction", "lane_id"]):
            ax_m.plot(grp["lon"].to_numpy(), grp["lat"].to_numpy(), color="#d9d9d9", lw=1.2, zorder=1)
        draw_zone_rings(ax_m)
        ax_m.plot(sub["lon"].to_numpy(), sub["lat"].to_numpy(), color="#222222", lw=1.6, zorder=3, label="Vessel Track")
        gif_pts = sub[sub["score_G_IF"] >= thr_gif]
        scif_pts = sub[sub["score_SC_IF"] >= thr_scif]
        if len(gif_pts) > 0:
            ax_m.scatter(gif_pts["lon"].to_numpy(), gif_pts["lat"].to_numpy(), color="#d95f02", s=26, marker="x", lw=1.2, zorder=5, label="G-IF Alarm")
        if len(scif_pts) > 0:
            ax_m.scatter(scif_pts["lon"].to_numpy(), scif_pts["lat"].to_numpy(), color="#1b9e77", s=24, marker="o", edgecolor="black", lw=0.4, zorder=6, label="SC-IF Alarm")

        ax_m.set_xlim(-118.50, -118.05)
        ax_m.set_ylim(33.45, 33.80)
        ax_m.set_xlabel("Longitude (°E; negative = West)")
        ax_m.set_ylabel("Latitude (°N)")
        ax_m.set_title(f"{lbl_l} {desc.split(' — ')[0]}", fontsize=9.2, fontweight="bold")
        ax_m.legend(loc="lower left", fontsize=7.2, framealpha=0.92)
        ax_m.grid(True, linestyle=":", alpha=0.35)

        t_arr = sub["t_min"].to_numpy()
        r_gif = sub["score_G_IF"].to_numpy() / thr_gif
        r_scif = sub["score_SC_IF"].to_numpy() / thr_scif
        ax_t.plot(t_arr, r_gif, color="#d95f02", ls="--", lw=1.7, label="G-IF Score / Threshold")
        ax_t.plot(t_arr, r_scif, color="#1b9e77", ls="-", lw=2.0, label="SC-IF Score / Threshold")
        ax_t.axhline(1.0, color="#b2182b", ls=":", lw=1.3, label="Frozen Alarm Threshold (= 1.0)")

        gap_mask = sub["ais_gap_max_sec"].to_numpy() > 300.0
        if np.any(gap_mask):
            ax_t.fill_between(t_arr, -1.5, 3.0, where=gap_mask, color="#7570b3", alpha=0.18, label="AIS Gap > 300 s")

        ax_sog = ax_t.twinx()
        ax_sog.spines["top"].set_visible(False)
        ax_sog.plot(t_arr, sub["raw_sog_mean"].to_numpy() * kn_to_ms, color="#377eb8", lw=1.1, ls="-.", alpha=0.75, label="SOG (m/s)")
        ax_sog.set_ylabel("SOG, m/s (1 m/s = 1.944 kn)", color="#377eb8", fontsize=8.3)
        ax_sog.set_ylim(0, 7.2)

        ymax = max(2.2, float(np.max(r_gif)) * 1.15, float(np.max(r_scif)) * 1.15)
        ymin = min(-0.6, float(np.min(r_gif)) * 1.1, float(np.min(r_scif)) * 1.1)
        ax_t.set_ylim(ymin, ymax)
        ax_t.set_xlabel("Passage Elapsed Time (min)")
        ax_t.set_ylabel("Threshold-Normalized Score")
        ax_t.set_title(f"{lbl_r} {desc.split(' — ')[1]} (Passage {sid.replace('_real', '')})", fontsize=9.2)
        h1, l1 = ax_t.get_legend_handles_labels()
        h2, l2 = ax_sog.get_legend_handles_labels()
        ax_t.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.1, ncol=2, framealpha=0.92)
        ax_t.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    save_fig(fig, "Figure_8")
    print("\nALL 8 OCEAN ENGINEERING FIGURES (Figure_1..Figure_8) GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
