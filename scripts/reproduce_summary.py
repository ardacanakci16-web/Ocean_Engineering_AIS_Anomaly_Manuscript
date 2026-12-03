#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prints the verified headline metrics and benchmark tables reported in the Ocean Engineering
manuscript directly from data/ CSV & JSON artifacts (no 419 MB raw AIS download required).
"""

import os
import json
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")


def main():
    with open(os.path.join(DATA_DIR, "pipeline_summary.json"), encoding="utf-8") as f:
        summ = json.load(f)

    df_over = pd.read_csv(os.path.join(DATA_DIR, "table_test_overall.csv"))
    df_abl = pd.read_csv(os.path.join(DATA_DIR, "table_ablation_5seed.csv"))
    df_real = pd.read_csv(os.path.join(DATA_DIR, "table_real_future_error_analysis.csv"))
    df_fpr = pd.read_csv(os.path.join(DATA_DIR, "table_fpr_budget_sensitivity.csv"))

    print("=" * 78)
    print("SAN PEDRO BAY PORT-APPROACH AIS ANOMALY DETECTION — VERIFIED SUMMARY")
    print("=" * 78)
    print(f"Pilot Region : San Pedro Bay (POLA/POLB), Oct 1-31, 2024 (Cargo AIS 70-79)")
    print(f"Dataset Split: Train=294 pass (130 ships) | Val=51+157 | Test=83+168 | Future=157 (79 unseen)")
    print("-" * 78)

    print("\n[Table 5] Controlled Perturbation Test (Frozen Val alpha = 2.5%):")
    cols_5 = ["model", "precision", "recall", "f1", "pr_auc", "roc_auc", "fpr_window_pct", "fa_passage_rate"]
    print(df_over[cols_5].to_string(index=False))

    print("\n[Table 7] 5-Seed Identical Isolation Forest Feature-Group Ablation:")
    cols_7 = ["variant", "n_features", "pr_auc_mean", "pr_auc_std", "f1_mean", "inner_overspeed_pr_auc", "real_ep_mean", "real_z12_ep_mean"]
    print(df_abl[cols_7].to_string(index=False))

    print("\n[Table 10] Real-Data Error Analysis on 79 Unseen Cargo Vessels (Oct 21-31, alpha = 2.5%):")
    cols_10 = ["model", "sustained_episodes", "episodes_per_100_passages", "ep_zone1_inner", "ep_zone2_pilot", "pilot_or_gate_deceleration", "ais_gap_artifact"]
    print(df_real[cols_10].to_string(index=False))

    sc_1p = df_fpr[(df_fpr["val_fpr_budget_pct"] == 1.0) & (df_fpr["model"] == "SC-IF")].iloc[0]
    print("\n[Operating Point Highlight @ Conservative Val alpha = 1.0%]:")
    print(f"  SC-IF Precision={sc_1p['precision']:.4f} | Clean FPR={sc_1p['clean_win_fpr_pct']:.2f}% | "
          f"Real Ep/100={sc_1p['real_ep_per_100']:.1f} | Real Z1+Z2 Alarms={int(sc_1p['real_z12_ep'])}")
    print("=" * 78)


if __name__ == "__main__":
    main()
