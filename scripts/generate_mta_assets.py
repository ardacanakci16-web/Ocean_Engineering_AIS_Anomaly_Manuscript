#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generates MTA Yapay Zeka Merkezi standard visual assets from verified project data:
  1. assets/architecture.png : End-to-end Port-Approach Segment-Contextual AIS Anomaly Detection pipeline diagram.
  2. assets/demo.gif         : Real-data animated San Pedro Bay VTS replay (HEROIC ACE & SEASPAN EMERALD, <10 MB).
"""

import os
import io
import json
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

REPO = "/home/arda/Ocean_Engineering_AIS_Anomaly_Manuscript"
SRC_RES = "/home/arda/AIS-Port-Approach-Anomaly-OE/results"
ASSETS = os.path.join(REPO, "assets")
os.makedirs(ASSETS, exist_ok=True)

ANGEL_GATE = (33.7083, -118.2508)
QUEEN_GATE = (33.7230, -118.1830)
GATE_MID = (33.7156, -118.2169)


def build_architecture_png():
    fig, ax = plt.subplots(figsize=(14.0, 7.6), dpi=260)
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    # Background title banner
    ax.text(
        7.0, 7.22,
        "Port-Approach Segment-Contextual AIS Anomaly Detection — System Architecture",
        ha="center", va="center", fontsize=14.0, fontweight="bold", color="#102a43",
    )
    ax.text(
        7.0, 6.86,
        "Controlled Identical Isolation Forest Ablation (G-IF vs. SC-IF) with Radial-Velocity Segmentation & Leakage-Free Dual Validation",
        ha="center", va="center", fontsize=9.6, style="italic", color="#486581",
    )

    def box(x, y, w, h, title, body, fc, ec, title_c="#ffffff", body_c="#102a43"):
        # Outer card
        card = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=2,
        )
        ax.add_patch(card)
        # Header bar
        hh = 0.42
        hdr = FancyBboxPatch(
            (x, y + h - hh), w, hh, boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=ec, edgecolor=ec, linewidth=1.0, zorder=3,
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center",
                fontsize=8.9, fontweight="bold", color=title_c, zorder=4)
        ax.text(x + w / 2, y + (h - hh) / 2, body, ha="center", va="center",
                fontsize=7.7, color=body_c, linespacing=1.35, zorder=4)

    def arrow(x1, y1, x2, y2, color="#334e68", rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6.5,head_width=4.0",
            color=color, linewidth=1.7, zorder=5,
        )
        ax.add_patch(arr)

    # Row 1: Data Ingestion -> Trajectory Reconstruction -> Radial-Velocity Segment Modeling
    box(
        0.35, 4.55, 3.85, 1.95,
        "1. NOAA AccessAIS Ingestion & Audit",
        "San Pedro Bay (POLA / POLB), Oct 2024\n"
        "4,449,920 raw rows -> Cargo (70–79): 286 ships\n"
        "Strict MMSI-Disjoint Temporal Split:\n"
        "Oct 1–20: Train (130) | Val (30) | Test (41)\n"
        "Oct 21–31: 79 Unseen Future Vessels (157 pass.)",
        fc="#f0f4f8", ec="#1f4e79",
    )
    box(
        4.95, 4.55, 4.10, 1.95,
        "2. Trajectory Reconstruction & Gap Flag",
        "Chronological sort & exact (mmsi, ts) dedup\n"
        "Split at gap > 1,200 s or jump > 5.0 km\n"
        "651 valid passages -> 60 s uniform resampling\n"
        "Gradient course θ_t, turn rate ω_t, accel. a_t\n"
        "Explicit ais_gap_sec > 300 s quality flag",
        fc="#edf7f6", ec="#1b7a68",
    )
    box(
        9.80, 4.55, 3.85, 1.95,
        "3. Radial-Velocity 8-Segment Model (Train)",
        "4 Radial Zones: Z1 (<3.5), Z2 (3.5–8),\n"
        "Z3 (8–16), Z4 (≥16 km) from Breakwater Gates\n"
        "Direction b_t = I(d(d̃_gate)/dt > 0) [In / Out]\n"
        "Directional K-means (K=5) Lane Centerlines\n"
        "Spatial k-NN (k=35) Local Speed & Robust IQR",
        fc="#fff8eb", ec="#b45309",
    )

    arrow(4.26, 5.52, 4.89, 5.52)
    arrow(9.11, 5.52, 9.74, 5.52)

    # Row 2: Parallel Feature Branches -> Controlled Detector Ablation -> Frozen Calibration & Dual Evaluation
    box(
        0.35, 2.05, 4.10, 1.85,
        "4A. Global vs. Segment-Contextual Windows",
        "Sliding Windows W = 5 min (sweep: 3, 5, 7, 10)\n"
        "Global Space (11D): raw d_global, SOG, ROT, acc\n"
        "Contextual Space (13D): z_route(s), z_loc_sog,\n"
        "z_cog, z_rot(s), z_acc(s), outer loitering\n"
        "+ Hybrid Ext. (14D): Inner Z1–Z2 VSR Speed Cap",
        fc="#f3f0ff", ec="#5b21b6",
    )
    box(
        5.15, 2.05, 3.90, 1.85,
        "4B. Controlled Identical Detector Ablation",
        "Identical Isolation Forest (T = 250, ψ = 512):\n"
        "  • G-IF (Global 11D) vs. SC-IF (Context 13D/14D)\n"
        "Benchmarks on identical splits:\n"
        "  • GST (Global Robust Z-Score RMS)\n"
        "  • C-LSTM-AE (5-step PyTorch LSTM Autoencoder)",
        fc="#e6f4ea", ec="#157347",
    )
    box(
        9.75, 2.05, 3.90, 1.85,
        "5. Frozen Validation Calibration (α Sweep)",
        "Thresholds τ_m(α) fit strictly on clean Val\n"
        "Budgets: α ∈ {1.0%, 2.5% (primary), 5.0%}\n"
        "Strictly frozen for Test & Future Real AIS\n"
        "CPU Runtime: 0.66 s train | 0.01 ms / window\n"
        "5-Seed Stability & Paired Passage Bootstrap",
        fc="#fef2f2", ec="#b91c1c",
    )

    # Connecting arrow from Stage 3 down to Row 2
    arrow(11.72, 4.49, 11.72, 4.18, color="#334e68")
    ax.plot([2.40, 11.72], [4.18, 4.18], color="#334e68", lw=1.6, zorder=4)
    arrow(2.40, 4.18, 2.40, 3.96, color="#334e68")
    arrow(4.51, 2.97, 5.09, 2.97)
    arrow(9.11, 2.97, 9.69, 2.97)

    # Row 3: Dual Validation & Operational VTS Triage Outputs
    box(
        0.35, 0.25, 6.25, 1.25,
        "6A. Controlled Synthetic Perturbation Benchmark (41 Test Vessels)",
        "4 Anomaly Types × 3 Severities (Route Dev., Speed Drop, Inner Overspeed, Loitering)\n"
        "SC-IF PR-AUC: 0.6343 vs. G-IF 0.4026 (+0.2317, p < 0.001) | Clean Pass. FA: −56.4%\n"
        "SC-IF + Inner VSR Cap: PR-AUC 0.6431 ± 0.0027 | Inner Overspeed PR-AUC: +38.2%",
        fc="#eef6ff", ec="#1d4ed8",
    )
    box(
        7.40, 0.25, 6.25, 1.25,
        "6B. Unseen-Vessel Real AIS Audit & VTS Triage (79 Vessels)",
        "Sustained Alarms: 76 -> 31 (−59.2%) | Z1+Z2 Inner/Pilot: 53 -> 4 (−92.5%; 0 at α=1%)\n"
        "Routine Pilot Deceleration False Alarms: 27 -> 1 (−96.3%) | AIS-Gap Artifacts Flagged\n"
        "Non-Criminalization Rule: Statistical alerts = navigational cues, not illicit activity",
        fc="#ecfdf5", ec="#047857",
    )

    # Clean orthogonal split connector from Stage 5 to 6A & 6B
    ax.plot([11.70, 11.70], [1.99, 1.78], color="#334e68", lw=1.6, zorder=4)
    ax.plot([3.48, 11.70], [1.78, 1.78], color="#334e68", lw=1.6, zorder=4)
    arrow(3.48, 1.78, 3.48, 1.56, color="#1d4ed8")
    arrow(11.70, 1.78, 11.70, 1.56, color="#047857")

    out_path = os.path.join(ASSETS, "architecture.png")
    fig.savefig(out_path, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path} ({os.path.getsize(out_path)/1024:.1f} KB)")


def draw_zone_rings(ax):
    km_lat = 111.32
    km_lon = 111.32 * np.cos(np.radians(GATE_MID[0]))
    theta = np.linspace(0, 2 * np.pi, 220)
    for r_km, lbl in [(3.5, "Z1"), (8.0, "Z2"), (16.0, "Z3")]:
        lons = GATE_MID[1] + (r_km / km_lon) * np.cos(theta)
        lats = GATE_MID[0] + (r_km / km_lat) * np.sin(theta)
        ax.plot(lons, lats, ls="--", color="#555555", lw=0.8, alpha=0.6)
        ang = np.radians(-68)
        lx = GATE_MID[1] + (r_km / km_lon) * np.cos(ang)
        ly = GATE_MID[0] + (r_km / km_lat) * np.sin(ang)
        ax.text(lx, ly - 0.008, lbl, fontsize=7.5, color="#333333", ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
    ax.scatter([ANGEL_GATE[1], QUEEN_GATE[1]], [ANGEL_GATE[0], QUEEN_GATE[0]],
               marker="^", s=48, color="#b2182b", edgecolor="black", lw=0.5, zorder=8)


def build_demo_gif():
    with open(os.path.join(SRC_RES, "pipeline_summary.json")) as f:
        summ = json.load(f)
    df_cl = pd.read_csv(os.path.join(SRC_RES, "corridor_centerlines.csv"))
    df_fut = pd.read_csv(os.path.join(SRC_RES, "future_windows_scored.csv"))

    thr_gif = summ["thresholds"]["G-IF (Global IF)"]["thr_fpr_2p5"]
    thr_scif = summ["thresholds"]["SC-IF (Segment-Contextual IF)"]["thr_fpr_2p5"]

    # Two contrasting real unseen-vessel episodes:
    # Scene 1: HEROIC ACE (routine inner-zone turn -> G-IF false alarm, SC-IF calm)
    # Scene 2: SEASPAN EMERALD (real off-corridor drift -> SC-IF sustained tracking)
    scenes = [
        ("269_real", "Case 1: HEROIC ACE (MMSI 352915000) — Routine Pilot Turn (G-IF False Alarm vs. SC-IF Calm)", 28),
        ("750_real", "Case 3: SEASPAN EMERALD (MMSI 477207700) — Off-Corridor Holding 9.8 km (SC-IF Continuous Alert)", 28),
    ]

    frames = []
    for sid, header, n_steps in scenes:
        sub = df_fut[df_fut["sample_id"] == sid].sort_values("t_min").reset_index(drop=True)
        idxs = np.linspace(5, len(sub) - 1, n_steps, dtype=int)
        t_all = sub["t_min"].to_numpy()
        r_gif_all = sub["score_G_IF"].to_numpy() / thr_gif
        r_scif_all = sub["score_SC_IF"].to_numpy() / thr_scif
        sog_all = sub["raw_sog_mean"].to_numpy() * 0.514444  # m/s
        ymax = max(2.4, float(np.max(r_gif_all)) * 1.12, float(np.max(r_scif_all)) * 1.12)
        ymin = min(-0.6, float(np.min(r_gif_all)) * 1.1, float(np.min(r_scif_all)) * 1.1)

        for k in idxs:
            cur = sub.iloc[: k + 1]
            fig, (ax_m, ax_t) = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=115,
                                             gridspec_kw={"width_ratios": [1.0, 1.35]})
            fig.suptitle(header, fontsize=9.8, fontweight="bold", color="#102a43", y=0.98)

            # Left: Map replay
            for (d, _), grp in df_cl.groupby(["direction", "lane_id"]):
                c = "#bdd7e7" if d == "Inbound" else "#fdae6b"
                ax_m.plot(grp["lon"].to_numpy(), grp["lat"].to_numpy(), color=c, lw=1.1, alpha=0.85, zorder=1)
            draw_zone_rings(ax_m)
            ax_m.plot(cur["lon"].to_numpy(), cur["lat"].to_numpy(), color="#222222", lw=1.7, zorder=3, label="AIS Track")

            g_al = cur[cur["score_G_IF"] >= thr_gif]
            s_al = cur[cur["score_SC_IF"] >= thr_scif]
            if len(g_al) > 0:
                ax_m.scatter(g_al["lon"].to_numpy(), g_al["lat"].to_numpy(), color="#d95f02", s=24, marker="x", lw=1.2, zorder=5, label="G-IF Alarm")
            if len(s_al) > 0:
                ax_m.scatter(s_al["lon"].to_numpy(), s_al["lat"].to_numpy(), color="#1b9e77", s=22, marker="o", edgecolor="black", lw=0.4, zorder=6, label="SC-IF Alarm")

            # Current ship position marker
            ax_m.scatter([cur["lon"].iloc[-1]], [cur["lat"].iloc[-1]], color="#e41a1c", edgecolor="white", s=70, zorder=9)
            ax_m.set_xlim(-118.50, -118.05)
            ax_m.set_ylim(33.45, 33.80)
            ax_m.set_xlabel("Longitude (°W)", fontsize=8.2)
            ax_m.set_ylabel("Latitude (°N)", fontsize=8.2)
            ax_m.tick_params(labelsize=7.5)
            ax_m.legend(loc="lower left", fontsize=7.0, framealpha=0.92)
            ax_m.grid(True, ls=":", alpha=0.35)

            # Right: Live anomaly score chart
            t_c = t_all[: k + 1]
            ax_t.plot(t_c, r_gif_all[: k + 1], color="#d95f02", ls="--", lw=1.7, label="G-IF Score / Thr.")
            ax_t.plot(t_c, r_scif_all[: k + 1], color="#1b9e77", ls="-", lw=2.1, label="SC-IF Score / Thr.")
            ax_t.axhline(1.0, color="#b2182b", ls=":", lw=1.3, label="Frozen Threshold (=1.0)")
            ax_t.set_xlim(float(t_all[0]), float(t_all[-1]))
            ax_t.set_ylim(ymin, ymax)
            ax_t.set_xlabel("Passage Elapsed Time (min)", fontsize=8.2)
            ax_t.set_ylabel("Normalized Anomaly Score", fontsize=8.2)
            ax_t.tick_params(labelsize=7.5)
            ax_t.grid(True, ls="--", alpha=0.35)

            # Live telemetry badge
            t_now = int(cur["t_min"].iloc[-1])
            sog_now = sog_all[k]
            gif_cnt = int((cur["score_G_IF"] >= thr_gif).sum())
            scif_cnt = int((cur["score_SC_IF"] >= thr_scif).sum())
            badge = f"t = {t_now} min | SOG = {sog_now:.2f} m/s | Alerts -> G-IF: {gif_cnt}, SC-IF: {scif_cnt}"
            ax_t.set_title(badge, fontsize=8.5, color="#1f4e79")
            ax_t.legend(loc="upper left", fontsize=7.2, framealpha=0.92)

            plt.tight_layout(rect=[0, 0, 1, 0.93])
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=115, facecolor="white")
            plt.close(fig)
            buf.seek(0)
            im = Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=128)
            frames.append(im)

        # Hold last frame of each scene for 1.6 s
        for _ in range(8):
            frames.append(frames[-1])

    gif_path = os.path.join(ASSETS, "demo.gif")
    frames[0].save(
        gif_path, save_all=True, append_images=frames[1:],
        duration=160, loop=0, optimize=True,
    )
    sz_mb = os.path.getsize(gif_path) / (1024 * 1024)
    print(f"Saved {gif_path} ({sz_mb:.2f} MB, {len(frames)} frames)")
    assert sz_mb < 10.0, f"demo.gif exceeded 10 MB limit: {sz_mb:.2f} MB"


if __name__ == "__main__":
    build_architecture_png()
    build_demo_gif()
