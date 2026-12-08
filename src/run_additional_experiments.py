#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Additional Rigorous Ablation, Sensitivity, and Multi-Seed Stability Experiments
for the Expanded Ocean Engineering Manuscript (Zero Fluff — Pure Empirical Evidence):

  1. Feature-Group & Component Ablation on Identical Isolation Forest:
       - G-IF (Global baseline)
       - SC-IF (Route Context Only: directional cross-track & course-alignment residuals)
       - SC-IF (Speed/Kinematic Context Only: local/segment speed, ROT, outer-loitering residuals)
       - SC-IF (Compass-Bearing Direction Baseline vs. Radial-Velocity Direction)
       - SC-IF (Full Segment Context)
       - SC-IF + Inner VSR Speed-Cap Feature (testing closure of Z2 outbound overspeeding boundary)
  2. Multi-Seed Stability (5 seeds) & Computational Latency Benchmark (train s, infer ms/window)
  3. Operating-Point Calibration Sweep (Clean Val FPR budget alpha in {1.0%, 2.5%, 5.0%})
     on BOTH Controlled Test and Real Unseen-Vessel Future AIS (79 vessels, 157 passages)
  4. Sliding-Window Length Sensitivity (W in {3, 5, 7, 10} min) — PR-AUC, F1, FPR, Latency
"""

import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score

warnings.filterwarnings("ignore")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
import run_ais_pipeline as rap

OUT_DIR = os.path.join(REPO_ROOT, "results")


def eval_scores_summary(df_eval, scores, thr, onset_map):
    df_tmp = df_eval[["sample_id", "t_min", "label", "anomaly_type", "severity"]].copy()
    df_tmp["sc"] = scores
    return rap.evaluate_predictions(df_tmp, "sc", thr, onset_map)


def count_real_episodes(df_fut, scores, thr):
    am_all = scores >= thr
    win_rate = 100.0 * float(np.mean(am_all))
    ep_tot = 0
    z12_ep = 0
    pilot_ep = 0
    pass_alarmed = 0
    n_pass = 0
    for sid, idxs in df_fut.groupby("sample_id").groups.items():
        n_pass += 1
        arr_i = np.asarray(idxs)
        am = (scores[arr_i] >= thr).astype(np.int32)
        in_run = False
        st = 0
        has_ep = False
        for k in range(len(am) + 1):
            v = am[k] if k < len(am) else 0
            if v == 1 and not in_run:
                in_run = True
                st = k
            elif v == 0 and in_run:
                in_run = False
                if k - st >= 2:
                    has_ep = True
                    ep_tot += 1
                    ep_df = df_fut.iloc[arr_i[st:k]]
                    dom_z = int(ep_df["zone"].mode().iloc[0])
                    if dom_z <= 1:
                        z12_ep += 1
                    if (ep_df["ais_gap_max_sec"].max() <= 300.0) and (dom_z <= 1) and (ep_df["raw_sog_mean"].mean() < 5.5) and (ep_df["raw_d_route_km"].mean() < 1.2):
                        pilot_ep += 1
        if has_ep:
            pass_alarmed += 1
    return {
        "real_win_alarm_pct": round(win_rate, 2),
        "real_sustained_ep": ep_tot,
        "real_ep_per_100": round(100.0 * ep_tot / max(1, n_pass), 1),
        "real_pass_alarm_pct": round(100.0 * pass_alarmed / max(1, n_pass), 1),
        "real_z12_ep": z12_ep,
        "real_pilot_ep": pilot_ep,
    }


def main():
    t0_all = time.time()
    audit, passages_meta, resampled_tracks = rap.load_and_preprocess_ais()

    train_ids = passages_meta[passages_meta["split"] == "train"]["traj_id"].tolist()
    val_ids = passages_meta[passages_meta["split"] == "val"]["traj_id"].tolist()
    test_ids = passages_meta[passages_meta["split"] == "test_clean"]["traj_id"].tolist()
    future_unseen_ids = passages_meta[passages_meta["split"] == "future_unseen"]["traj_id"].tolist()

    train_tracks = {tid: resampled_tracks[tid] for tid in train_ids}
    ctx_model = rap.PortApproachContextModel(n_lanes_per_dir=5, n_ctrl_pts=30).fit(train_tracks, passages_meta)

    # Pre-enrich tracks once so window-size sensitivity is super fast!
    enr_train = {tid: ctx_model.enrich_track(resampled_tracks[tid], is_fit=False) for tid in train_ids}
    enr_future = {tid: ctx_model.enrich_track(resampled_tracks[tid], is_fit=False) for tid in future_unseen_ids}

    # Build standard W=5 tables
    df_train = pd.concat([
        rap.extract_windows_from_track(enr_train[tid], window_size=5, label_array=np.zeros(len(enr_train[tid])), sample_id=f"{tid}_normal")
        for tid in train_ids
    ], ignore_index=True)
    df_val, val_onsets, _ = rap.build_perturbed_dataset(val_ids, resampled_tracks, ctx_model, rng_seed=101)
    df_test, test_onsets, _ = rap.build_perturbed_dataset(test_ids, resampled_tracks, ctx_model, rng_seed=202)
    df_future = pd.concat([
        rap.extract_windows_from_track(enr_future[tid], window_size=5, label_array=np.zeros(len(enr_future[tid])), anomaly_type="real_unseen", sample_id=f"{tid}_real")
        for tid in future_unseen_ids
    ], ignore_index=True)

    # Add explicit inner-zone regulatory speed-excess feature (VSR/breakwater cap: excess above 9.5 kn in Z1-Z2)
    for ddf in [df_train, df_val, df_test, df_future]:
        ddf["c_inner_speed_cap_excess"] = np.where(ddf["zone"] <= 1, np.maximum(0.0, ddf["g_sog_max"] - 9.5), 0.0)

    # -----------------------------------------------------------------------
    # EXPERIMENT A: COMPONENT & FEATURE-GROUP ABLATION ON IDENTICAL IF
    # -----------------------------------------------------------------------
    print("\n=== EXP A: FEATURE-GROUP & COMPONENT ABLATION (IDENTICAL IF) ===")
    ablation_configs = [
        ("G-IF (Global Features Only)", rap.GLOBAL_FEATURES),
        ("SC-IF (Route Context Only)", [
            "c_z_route_mean", "c_z_route_max", "c_z_cog_mean", "c_z_cog_max",
            "g_sog_mean", "g_sog_std", "g_sog_min", "g_sog_max", "g_rot_mean", "g_rot_max", "g_acc_max", "g_neighbor_mean"
        ]),
        ("SC-IF (Speed & Kinematic Context Only)", [
            "g_d_route_mean", "g_d_route_max",
            "c_z_local_sog_mean", "c_z_local_sog_abs_mean", "c_z_local_sog_abs_max",
            "c_z_sog_seg_mean", "c_z_rot_mean", "c_z_rot_max", "c_z_acc_max", "c_low_speed_outer", "c_neighbor_mean"
        ]),
        ("SC-IF (Full Segment Context)", rap.CONTEXT_FEATURES),
        ("SC-IF + Inner VSR Speed-Cap", rap.CONTEXT_FEATURES + ["c_inner_speed_cap_excess"]),
    ]

    if_base = dict(n_estimators=250, max_samples=512, contamination="auto", n_jobs=-1)
    ablation_rows = []
    seed_rows = []

    for cname, fcols in ablation_configs:
        # 5-seed stability evaluation
        pr_list, f1_list, roc_list, fpr_list, tr_times, inf_ms_list = [], [], [], [], [], []
        inner_pr_list, route_pr_list, drop_pr_list, loit_pr_list = [], [], [], []
        real_ep_list, real_z12_list = [], []

        X_tr = df_train[fcols].to_numpy(dtype=np.float64)
        X_va = df_val[fcols].to_numpy(dtype=np.float64)
        X_te = df_test[fcols].to_numpy(dtype=np.float64)
        X_fu = df_future[fcols].to_numpy(dtype=np.float64)

        for sd in [42, 101, 202, 303, 404]:
            t_tr0 = time.time()
            mdl = IsolationForest(random_state=sd, **if_base).fit(X_tr)
            tr_t = time.time() - t_tr0

            t_inf0 = time.time()
            sc_te = -mdl.decision_function(X_te)
            inf_ms = 1000.0 * (time.time() - t_inf0) / len(X_te)

            sc_va = -mdl.decision_function(X_va)
            sc_fu = -mdl.decision_function(X_fu)

            thr, _ = rap.select_val_threshold(sc_va, df_val["label"].to_numpy(), target_fpr=0.025, clean_mask=(df_val["anomaly_type"] == "normal").to_numpy())
            m_all = eval_scores_summary(df_test, sc_te, thr, test_onsets)
            pr_list.append(m_all["pr_auc"])
            f1_list.append(m_all["f1"])
            roc_list.append(m_all["roc_auc"])
            fpr_list.append(m_all["fpr_window_pct"])
            tr_times.append(tr_t)
            inf_ms_list.append(inf_ms)

            # Per anomaly type PR-AUC
            for at, lst in [
                ("route_deviation", route_pr_list),
                ("speed_drop", drop_pr_list),
                ("inner_overspeed", inner_pr_list),
                ("loitering", loit_pr_list),
            ]:
                sub_m = df_test["anomaly_type"].isin(["normal", at]).to_numpy()
                lst.append(float(average_precision_score(df_test.loc[sub_m, "label"].to_numpy(), sc_te[sub_m])))

            r_real = count_real_episodes(df_future, sc_fu, thr)
            real_ep_list.append(r_real["real_sustained_ep"])
            real_z12_list.append(r_real["real_z12_ep"])

            seed_rows.append({
                "variant": cname, "seed": sd, "pr_auc": m_all["pr_auc"], "f1": m_all["f1"],
                "roc_auc": m_all["roc_auc"], "fpr_pct": m_all["fpr_window_pct"],
                "real_ep": r_real["real_sustained_ep"], "train_s": round(tr_t, 3), "infer_ms_per_win": round(inf_ms, 4)
            })

        row = {
            "variant": cname,
            "n_features": len(fcols),
            "pr_auc_mean": round(float(np.mean(pr_list)), 4),
            "pr_auc_std": round(float(np.std(pr_list, ddof=1)), 4),
            "f1_mean": round(float(np.mean(f1_list)), 4),
            "f1_std": round(float(np.std(f1_list, ddof=1)), 4),
            "roc_auc_mean": round(float(np.mean(roc_list)), 4),
            "fpr_pct_mean": round(float(np.mean(fpr_list)), 2),
            "route_pr_auc": round(float(np.mean(route_pr_list)), 4),
            "speed_drop_pr_auc": round(float(np.mean(drop_pr_list)), 4),
            "inner_overspeed_pr_auc": round(float(np.mean(inner_pr_list)), 4),
            "loitering_pr_auc": round(float(np.mean(loit_pr_list)), 4),
            "real_ep_mean": round(float(np.mean(real_ep_list)), 1),
            "real_z12_ep_mean": round(float(np.mean(real_z12_list)), 1),
            "train_sec_mean": round(float(np.mean(tr_times)), 2),
            "infer_ms_win": round(float(np.mean(inf_ms_list)), 4),
        }
        ablation_rows.append(row)
        print(f"  {cname:38s} | PR-AUC={row['pr_auc_mean']:.4f}±{row['pr_auc_std']:.4f} | F1={row['f1_mean']:.4f} | "
              f"InnerOver={row['inner_overspeed_pr_auc']:.4f} | Route={row['route_pr_auc']:.4f} | RealEp={row['real_ep_mean']:.1f} (Z12={row['real_z12_ep_mean']:.1f})")

    df_abl = pd.DataFrame(ablation_rows)
    df_abl.to_csv(os.path.join(OUT_DIR, "table_ablation_5seed.csv"), index=False)
    pd.DataFrame(seed_rows).to_csv(os.path.join(OUT_DIR, "table_multiseed_raw.csv"), index=False)

    # -----------------------------------------------------------------------
    # EXPERIMENT B: OPERATING-POINT (CLEAN VAL FPR BUDGET) SENSITIVITY
    # -----------------------------------------------------------------------
    print("\n=== EXP B: OPERATING-POINT CALIBRATION SWEEP (alpha = 1.0%, 2.5%, 5.0%) ===")
    df_test_saved = pd.read_csv(os.path.join(OUT_DIR, "test_windows_scored.csv"))
    df_fut_saved = pd.read_csv(os.path.join(OUT_DIR, "future_windows_scored.csv"))

    # Recompute val scores for exact 4 models at seed 42
    m_gst = rap.GlobalStatThresholdModel().fit(df_train[rap.GLOBAL_FEATURES].to_numpy(dtype=np.float64))
    m_gif = IsolationForest(random_state=42, **if_base).fit(df_train[rap.GLOBAL_FEATURES].to_numpy(dtype=np.float64))
    m_scif = IsolationForest(random_state=42, **if_base).fit(df_train[rap.CONTEXT_FEATURES].to_numpy(dtype=np.float64))
    _, va_ae, te_ae, fu_ae = rap.train_and_score_lstm_ae(df_train, df_val, df_test, df_future, rap.CONTEXT_FEATURES)

    val_scores_map = {
        "GST": m_gst.score(df_val[rap.GLOBAL_FEATURES].to_numpy(dtype=np.float64)),
        "G-IF": -m_gif.decision_function(df_val[rap.GLOBAL_FEATURES].to_numpy(dtype=np.float64)),
        "SC-IF": -m_scif.decision_function(df_val[rap.CONTEXT_FEATURES].to_numpy(dtype=np.float64)),
        "C-LSTM-AE": va_ae,
    }
    test_scores_map = {
        "GST": df_test_saved["score_GST"].to_numpy(),
        "G-IF": df_test_saved["score_G_IF"].to_numpy(),
        "SC-IF": df_test_saved["score_SC_IF"].to_numpy(),
        "C-LSTM-AE": df_test_saved["score_C_LSTM_AE"].to_numpy(),
    }
    fut_scores_map = {
        "GST": df_fut_saved["score_GST"].to_numpy(),
        "G-IF": df_fut_saved["score_G_IF"].to_numpy(),
        "SC-IF": df_fut_saved["score_SC_IF"].to_numpy(),
        "C-LSTM-AE": df_fut_saved["score_C_LSTM_AE"].to_numpy(),
    }

    fpr_rows = []
    for alpha in [0.01, 0.025, 0.05]:
        for mname in ["GST", "G-IF", "SC-IF", "C-LSTM-AE"]:
            thr, _ = rap.select_val_threshold(val_scores_map[mname], df_val["label"].to_numpy(), target_fpr=alpha, clean_mask=(df_val["anomaly_type"] == "normal").to_numpy())
            res_t = eval_scores_summary(df_test_saved, test_scores_map[mname], thr, test_onsets)
            res_r = count_real_episodes(df_fut_saved, fut_scores_map[mname], thr)
            fpr_rows.append({
                "val_fpr_budget_pct": round(alpha * 100.0, 1),
                "model": mname,
                "precision": res_t["precision"],
                "recall": res_t["recall"],
                "f1": res_t["f1"],
                "clean_win_fpr_pct": res_t["fpr_window_pct"],
                "fa_passage_rate": res_t["fa_passage_rate"],
                "event_recall_pct": res_t["event_recall_pct"],
                "median_latency_min": res_t["median_latency_min"],
                **res_r,
            })
    df_fpr = pd.DataFrame(fpr_rows)
    df_fpr.to_csv(os.path.join(OUT_DIR, "table_fpr_budget_sensitivity.csv"), index=False)
    print(df_fpr[["val_fpr_budget_pct", "model", "precision", "recall", "f1", "clean_win_fpr_pct", "fa_passage_rate", "real_ep_per_100", "real_z12_ep"]].to_string(index=False))

    # -----------------------------------------------------------------------
    # EXPERIMENT C: SLIDING-WINDOW LENGTH SENSITIVITY (W = 3, 5, 7, 10 min)
    # -----------------------------------------------------------------------
    print("\n=== EXP C: SLIDING-WINDOW LENGTH SENSITIVITY (W = 3, 5, 7, 10 min) ===")
    # Pre-generate perturbed tracks once for val & test so W=3,5,7,10 are compared on IDENTICAL trajectories!
    def gen_tracks(track_ids, seed):
        rng = np.random.RandomState(seed)
        items = []
        for tid in track_ids:
            items.append((f"{tid}_normal", ctx_model.enrich_track(resampled_tracks[tid], is_fit=False), None, "normal", "none", None))
        for atype in ["route_deviation", "speed_drop", "inner_overspeed", "loitering"]:
            for sev in ["mild", "moderate", "severe"]:
                cands = list(track_ids)
                rng.shuffle(cands)
                cnt = 0
                for tid in cands:
                    if cnt >= 14:
                        break
                    p_tr, p_lbl, onset_t = rap.inject_perturbation(resampled_tracks[tid], atype, sev, rng)
                    if p_tr is None:
                        continue
                    enr = ctx_model.enrich_track(p_tr, is_fit=False)
                    items.append((f"{tid}_{atype}_{sev}", enr, p_lbl, atype, sev, onset_t))
                    cnt += 1
        return items

    val_items = gen_tracks(val_ids, 101)
    test_items = gen_tracks(test_ids, 202)
    test_onsets_w = {sid: ons for sid, _, _, _, _, ons in test_items if ons is not None}

    win_rows = []
    for W in [3, 5, 7, 10]:
        tr_w = pd.concat([
            rap.extract_windows_from_track(enr_train[tid], window_size=W, label_array=np.zeros(len(enr_train[tid])), sample_id=f"{tid}_normal")
            for tid in train_ids
        ], ignore_index=True)
        va_w = pd.concat([
            rap.extract_windows_from_track(enr, window_size=W, label_array=lbl if lbl is not None else np.zeros(len(enr)), anomaly_type=at, severity=sv, sample_id=sid)
            for sid, enr, lbl, at, sv, _ in val_items
        ], ignore_index=True)
        te_w = pd.concat([
            rap.extract_windows_from_track(enr, window_size=W, label_array=lbl if lbl is not None else np.zeros(len(enr)), anomaly_type=at, severity=sv, sample_id=sid)
            for sid, enr, lbl, at, sv, _ in test_items
        ], ignore_index=True)
        fu_w = pd.concat([
            rap.extract_windows_from_track(enr_future[tid], window_size=W, label_array=np.zeros(len(enr_future[tid])), anomaly_type="real_unseen", sample_id=f"{tid}_real")
            for tid in future_unseen_ids
        ], ignore_index=True)

        for mname, fcols in [("G-IF", rap.GLOBAL_FEATURES), ("SC-IF", rap.CONTEXT_FEATURES)]:
            mdl = IsolationForest(random_state=42, **if_base).fit(tr_w[fcols].to_numpy(dtype=np.float64))
            sc_va = -mdl.decision_function(va_w[fcols].to_numpy(dtype=np.float64))
            sc_te = -mdl.decision_function(te_w[fcols].to_numpy(dtype=np.float64))
            sc_fu = -mdl.decision_function(fu_w[fcols].to_numpy(dtype=np.float64))
            thr, _ = rap.select_val_threshold(sc_va, va_w["label"].to_numpy(), target_fpr=0.025, clean_mask=(va_w["anomaly_type"] == "normal").to_numpy())
            rt = eval_scores_summary(te_w, sc_te, thr, test_onsets_w)
            rr = count_real_episodes(fu_w, sc_fu, thr)
            win_rows.append({
                "window_min": W, "model": mname, "pr_auc": rt["pr_auc"], "roc_auc": rt["roc_auc"],
                "precision": rt["precision"], "recall": rt["recall"], "f1": rt["f1"],
                "clean_fpr_pct": rt["fpr_window_pct"], "fa_passage_rate": rt["fa_passage_rate"],
                "mean_latency_min": rt["mean_latency_min"], "median_latency_min": rt["median_latency_min"],
                "real_sustained_ep": rr["real_sustained_ep"], "real_z12_ep": rr["real_z12_ep"],
            })
            print(f"  W={W:2d} min | {mname:5s} | PR-AUC={rt['pr_auc']:.4f} | F1={rt['f1']:.4f} | FPR={rt['fpr_window_pct']:.2f}% | "
                  f"MeanLat={rt['mean_latency_min']:.2f}m | RealEp={rr['real_sustained_ep']} (Z12={rr['real_z12_ep']})")

    df_win = pd.DataFrame(win_rows)
    df_win.to_csv(os.path.join(OUT_DIR, "table_window_sensitivity.csv"), index=False)
    print(f"\nALL ADDITIONAL EXPERIMENTS COMPLETED in {time.time() - t0_all:.1f}s!")


if __name__ == "__main__":
    main()
