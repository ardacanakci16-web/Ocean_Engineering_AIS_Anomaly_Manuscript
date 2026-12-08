#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comprehensive Round-2 Peer-Review Empirical Verification & Ablation Suite
for Ocean Engineering Manuscript (San Pedro Bay AIS Anomaly Detection).

Addresses every remaining empirical request from R1, R2, R3, and Devil's Advocate:
  0. Full pipeline parity check + regeneration of intermediate artifacts for Figures 1-8
  1. Pure-Residual SC-IF (without c_low_speed_outer), SC-GST, G-IF (+undirected COG),
     8-Segment-Only SC-IF, and k-NN-Only SC-IF (5-seed stability + Non-Loitering Macro/Pooled PR-AUC)
  2. Deduplicated-Negative Test Audit + B=5,000 MMSI-Clustered Block Bootstrap
  3. 5-Fold Vessel-Disjoint Cross-Validation across all 201 early-period vessels
  4. Maritime Domain Robustness:
       4a. HDG-based ROT with SOG < 2.0 kn masking & <= 40 deg/min cap
       4b. 33 CFR 110.214 Commercial Anchorage F/G polygon & navigation_status==1 episode audit
       4c. Passage direction breakdown (Inbound / Outbound / Lateral)
       4d. Lane cluster count sensitivity K in {3, 4, 5, 6, 8}
       4e. Strictly causal trailing Eq. (4) smoother ([t-4, t]) vs centered ([t-2, t+2])
"""

import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from scipy.spatial import cKDTree
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score

warnings.filterwarnings("ignore")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
import run_ais_pipeline as rap

DATA_CSV = os.path.join(REPO_ROOT, "data", "1495888.csv")
RES_DIR = os.path.join(REPO_ROOT, "results")
os.makedirs(RES_DIR, exist_ok=True)

rap.CSV_PATH = DATA_CSV
rap.OUT_DIR = RES_DIR

SEEDS = [42, 101, 202, 303, 404]
IF_BASE = dict(n_estimators=250, max_samples=512, contamination="auto", n_jobs=-1)

# Exact 33 CFR 110.214(b)(6) Commercial Anchorage F (outside Long Beach Breakwater)
# (lon, lat) vertices in decimal degrees
ANCHORAGE_F_POLY = MplPath([
    (-118.134444, 33.718083),
    (-118.175694, 33.718056),
    (-118.165222, 33.703694),
    (-118.158944, 33.680917),
    (-118.128833, 33.643389),
    (-118.114278, 33.679000),
])

# Exact 33 CFR 110.214(b)(7) Commercial Anchorage G (outside Middle Breakwater)
ANCHORAGE_G_POLY = MplPath([
    (-118.188306, 33.718167),
    (-118.205167, 33.718167),
    (-118.238667, 33.707167),
    (-118.217000, 33.680667),
    (-118.205278, 33.684139),
    (-118.193333, 33.703000),
])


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
                    if (
                        ep_df["ais_gap_max_sec"].max() <= 300.0
                        and dom_z <= 1
                        and ep_df["raw_sog_mean"].mean() < 5.5
                        and ep_df["raw_d_route_km"].mean() < 1.2
                    ):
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


def add_extra_features(df_win, enr_map=None):
    """Add symmetric segment-speed and undirected-COG features needed for causal decomposition."""
    # Note: extra track-level features are computed during custom window extraction below
    return df_win


def extract_windows_extended(
    df_enriched: pd.DataFrame,
    ctx_model: rap.PortApproachContextModel,
    global_cl_cog: np.ndarray,
    window_size=5,
    label_array=None,
    anomaly_type="normal",
    severity="none",
    sample_id=None,
):
    wf = rap.extract_windows_from_track(
        df_enriched,
        window_size=window_size,
        label_array=label_array,
        anomaly_type=anomaly_type,
        severity=severity,
        sample_id=sample_id,
    )
    if len(wf) == 0:
        return wf

    # Undirected nearest-centerline course alignment error (direction-agnostic: min(d, 180-d))
    xy = df_enriched[["x_km", "y_km"]].to_numpy()
    cog = df_enriched["cog"].to_numpy()
    _, giq = ctx_model.global_cl_tree.query(xy, k=1)
    g_cl_cog = global_cl_cog[giq]
    diff_fwd = np.abs(rap.angular_diff_deg(cog, g_cl_cog))
    diff_rev = np.abs(rap.angular_diff_deg(cog, (g_cl_cog + 180.0) % 360.0))
    undir_cog_err = np.minimum(diff_fwd, diff_rev)

    # Symmetric segment-only speed absolute residuals (no k-NN)
    zs_abs = np.abs(df_enriched["z_sog_seg"].to_numpy())
    # Raw directional kinematics (for k-NN-only without 8-segment normalization)
    d_dir = df_enriched["d_route_km"].to_numpy()
    cog_dir = df_enriched["cog_align_err"].to_numpy()
    rot_raw = df_enriched["abs_rot"].to_numpy()
    acc_raw = df_enriched["abs_acc"].to_numpy()

    n = len(df_enriched)
    g_cog_m, g_cog_x = [], []
    zs_am, zs_ax = [], []
    dr_m, dr_x, cd_m, cd_x = [], [], [], []
    for end_i in range(window_size - 1, n):
        sl = slice(end_i - window_size + 1, end_i + 1)
        g_cog_m.append(float(np.mean(undir_cog_err[sl])))
        g_cog_x.append(float(np.max(undir_cog_err[sl])))
        zs_am.append(float(np.mean(zs_abs[sl])))
        zs_ax.append(float(np.max(zs_abs[sl])))
        dr_m.append(float(np.mean(d_dir[sl])))
        dr_x.append(float(np.max(d_dir[sl])))
        cd_m.append(float(np.mean(cog_dir[sl])))
        cd_x.append(float(np.max(cog_dir[sl])))

    wf["g_undir_cog_mean"] = g_cog_m
    wf["g_undir_cog_max"] = g_cog_x
    wf["c_z_sog_seg_abs_mean"] = zs_am
    wf["c_z_sog_seg_abs_max"] = zs_ax
    wf["c_raw_d_route_mean"] = dr_m
    wf["c_raw_d_route_max"] = dr_x
    wf["c_raw_cog_dir_mean"] = cd_m
    wf["c_raw_cog_dir_max"] = cd_x
    return wf


def build_perturbed_extended(track_ids, resampled_tracks, ctx_model, global_cl_cog, rng_seed=100):
    rng = np.random.RandomState(rng_seed)
    frames = []
    onset_map = {}
    pert_store = {}
    for tid in track_ids:
        tr = resampled_tracks[tid]
        enr = ctx_model.enrich_track(tr, is_fit=False)
        wf = extract_windows_extended(enr, ctx_model, global_cl_cog, 5, np.zeros(len(enr)), "normal", "none", f"{tid}_normal")
        if len(wf) > 0:
            frames.append(wf)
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
                sid = f"{tid}_{atype}_{sev}"
                wf = extract_windows_extended(enr, ctx_model, global_cl_cog, 5, p_lbl, atype, sev, sid)
                if len(wf) > 0 and wf["label"].sum() >= 3:
                    frames.append(wf)
                    onset_map[sid] = onset_t
                    if cnt < 2:
                        pert_store[sid] = enr
                    cnt += 1
    return pd.concat(frames, ignore_index=True), onset_map, pert_store


def mmsi_block_bootstrap(df_eval, score_a, score_b, B=5000, seed=42):
    """
    MMSI-clustered block bootstrap (resampling unique vessels with replacement)
    for delta PR-AUC = PR-AUC(score_a) - PR-AUC(score_b).
    """
    rng = np.random.RandomState(seed)
    mmsis = df_eval["mmsi"].to_numpy()
    y = df_eval["label"].to_numpy()
    uniq_m = np.unique(mmsis)
    idx_by_m = {m: np.where(mmsis == m)[0] for m in uniq_m}

    pt_a = float(average_precision_score(y, score_a))
    pt_b = float(average_precision_score(y, score_b))
    pt_diff = pt_a - pt_b

    diffs = np.empty(B, dtype=np.float64)
    n_m = len(uniq_m)
    valid = 0
    for b in range(B):
        chosen = rng.choice(uniq_m, size=n_m, replace=True)
        idx = np.concatenate([idx_by_m[m] for m in chosen])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            diffs[b] = np.nan
            continue
        diffs[b] = average_precision_score(yb, score_a[idx]) - average_precision_score(yb, score_b[idx])
        valid += 1
    diffs = diffs[~np.isnan(diffs)]
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    # Exact Monte Carlo p-value (Phipson & Smyth 2010): one-sided (k+1)/(B+1), two-sided 2*(min(k_le, k_ge)+1)/(B+1)
    p_one = float((np.sum(diffs <= 0.0) + 1) / (len(diffs) + 1))
    p_two = float(min(1.0, 2.0 * (min(np.sum(diffs <= 0.0), np.sum(diffs >= 0.0)) + 1) / (len(diffs) + 1)))
    return {
        "pr_auc_a": round(pt_a, 4),
        "pr_auc_b": round(pt_b, 4),
        "delta": round(pt_diff, 4),
        "ci95_lo": round(float(ci_lo), 4),
        "ci95_hi": round(float(ci_hi), 4),
        "p_one_sided": round(p_one, 5),
        "p_two_sided": round(p_two, 5),
        "B_valid": int(len(diffs)),
        "n_vessels": int(n_m),
    }


def eval_non_loitering_metrics(df_eval, scores):
    per_type = {}
    for at in ["route_deviation", "speed_drop", "inner_overspeed", "loitering"]:
        sub_m = df_eval["anomaly_type"].isin(["normal", at]).to_numpy()
        per_type[at] = float(average_precision_score(df_eval.loc[sub_m, "label"].to_numpy(), scores[sub_m]))
    nl_macro = float(np.mean([per_type["route_deviation"], per_type["speed_drop"], per_type["inner_overspeed"]]))
    nl_mask = df_eval["anomaly_type"].isin(["normal", "route_deviation", "speed_drop", "inner_overspeed"]).to_numpy()
    nl_pooled = float(average_precision_score(df_eval.loc[nl_mask, "label"].to_numpy(), scores[nl_mask]))
    return per_type, nl_macro, nl_pooled


def load_raw_with_hdg_and_nav():
    """Load raw cargo underway tracks retaining true AIS heading and navigation_status on 1-min grid."""
    usecols = [
        "mmsi", "base_date_time", "longitude", "latitude",
        "sog", "cog", "heading", "vessel_name", "vessel_type",
        "navigation_status", "vessel_length", "width", "draft", "transceiver"
    ]
    df = pd.read_csv(DATA_CSV, usecols=usecols, low_memory=False)
    cargo = df[df["vessel_type"].between(70, 79)].copy()
    cargo["ts"] = pd.to_datetime(cargo["base_date_time"])
    cargo = cargo.sort_values(["mmsi", "ts"]).drop_duplicates(subset=["mmsi", "ts"]).reset_index(drop=True)
    valid_kin = cargo[cargo["sog"].notna() & (cargo["sog"] >= 0.5) & (cargo["sog"] <= 30.0)].copy()
    valid_kin = valid_kin[~((valid_kin["navigation_status"] == 5.0) & (valid_kin["sog"] < 1.5))].copy()
    valid_kin["dt_sec"] = valid_kin.groupby("mmsi")["ts"].diff().dt.total_seconds()
    lat1 = valid_kin.groupby("mmsi")["latitude"].shift(1)
    lon1 = valid_kin.groupby("mmsi")["longitude"].shift(1)
    valid_kin["step_km"] = rap.haversine_km(lat1, lon1, valid_kin["latitude"], valid_kin["longitude"])
    new_traj = (valid_kin["dt_sec"].isna()) | (valid_kin["dt_sec"] > 1200) | (valid_kin["step_km"] > 5.0)
    valid_kin["traj_id"] = new_traj.cumsum()

    # For each traj_id, compute nearest-neighbor nav_status and HDG-based ROT on 1-min grid
    aux_by_tid = {}
    for tid, grp in valid_kin.groupby("traj_id"):
        grp = grp.sort_values("ts").reset_index(drop=True)
        t_sec = (grp["ts"] - grp["ts"].iloc[0]).dt.total_seconds().to_numpy()
        dur_s = t_sec[-1]
        if dur_s < 900:
            continue
        grid_s = np.arange(0.0, dur_s + 1.0, 60.0)
        if len(grid_s) < 12:
            continue
        idx_r = np.clip(np.searchsorted(t_sec, grid_s), 0, len(t_sec) - 1)
        idx_l = np.clip(idx_r - 1, 0, len(t_sec) - 1)
        choose_l = np.abs(grid_s - t_sec[idx_l]) <= np.abs(grid_s - t_sec[idx_r])
        idx_nn = np.where(choose_l, idx_l, idx_r)

        nav_nn = grp["navigation_status"].to_numpy()[idx_nn]
        hdg_raw = grp["heading"].to_numpy(dtype=np.float64)
        valid_hdg = np.isfinite(hdg_raw) & (hdg_raw >= 0.0) & (hdg_raw < 360.0)
        hdg_nn = np.where(valid_hdg[idx_nn], hdg_raw[idx_nn], np.nan)
        aux_by_tid[int(tid)] = {"nav_status": nav_nn, "hdg_deg": hdg_nn}
    return aux_by_tid


def main():
    t0_all = time.time()
    print("=" * 76)
    print("STAGE 0: FULL PIPELINE PARITY CHECK & ARTIFACT GENERATION")
    print("=" * 76)
    # Run the exact original pipeline first so results/ has all canonical CSVs & JSON
    rap.main()

    # Load saved parity summary and compare against repo's data/pipeline_summary.json
    with open(os.path.join(REPO_ROOT, "data", "pipeline_summary.json"), encoding="utf-8") as f:
        orig_sum = json.load(f)
    with open(os.path.join(RES_DIR, "pipeline_summary.json"), encoding="utf-8") as f:
        new_sum = json.load(f)

    parity = {}
    for k in ["total_raw_rows", "cargo_raw_rows", "cargo_underway_rows", "valid_passages", "inbound_passages", "outbound_passages", "lateral_passages"]:
        parity[k] = {"orig": orig_sum["audit"].get(k), "repro": new_sum["audit"].get(k)}
    for k in ["train_windows", "val_windows", "test_windows", "future_unseen_windows"]:
        parity[k] = {"orig": orig_sum.get(k), "repro": new_sum.get(k)}
    print("\n--- PARITY CHECK (orig data/ vs reproduced results/) ---")
    print(json.dumps(parity, indent=2))

    # Reload preprocessed tracks once for all Round-2 reviewer experiments
    audit, passages_meta, resampled_tracks = rap.load_and_preprocess_ais()
    train_ids = passages_meta[passages_meta["split"] == "train"]["traj_id"].tolist()
    val_ids = passages_meta[passages_meta["split"] == "val"]["traj_id"].tolist()
    test_ids = passages_meta[passages_meta["split"] == "test_clean"]["traj_id"].tolist()
    future_unseen_ids = passages_meta[passages_meta["split"] == "future_unseen"]["traj_id"].tolist()

    train_tracks = {tid: resampled_tracks[tid] for tid in train_ids}
    ctx_model = rap.PortApproachContextModel(n_lanes_per_dir=5, n_ctrl_pts=30).fit(train_tracks, passages_meta)
    global_cl_cog = np.concatenate([ctx_model.cl_meta[0][1], ctx_model.cl_meta[1][1]])

    enr_train = {tid: ctx_model.enrich_track(resampled_tracks[tid], is_fit=False) for tid in train_ids}
    enr_future = {tid: ctx_model.enrich_track(resampled_tracks[tid], is_fit=False) for tid in future_unseen_ids}

    df_train = pd.concat([
        extract_windows_extended(enr_train[tid], ctx_model, global_cl_cog, 5, np.zeros(len(enr_train[tid])), "normal", "none", f"{tid}_normal")
        for tid in train_ids
    ], ignore_index=True)
    df_val, val_onsets, _ = build_perturbed_extended(val_ids, resampled_tracks, ctx_model, global_cl_cog, rng_seed=101)
    df_test, test_onsets, _ = build_perturbed_extended(test_ids, resampled_tracks, ctx_model, global_cl_cog, rng_seed=202)
    df_future = pd.concat([
        extract_windows_extended(enr_future[tid], ctx_model, global_cl_cog, 5, np.zeros(len(enr_future[tid])), "real_unseen", "none", f"{tid}_real")
        for tid in future_unseen_ids
    ], ignore_index=True)

    # Deduplicated-negative test set: 1x clean test windows + positive windows only (no duplicated clean windows from perturbed tracks)
    dedup_mask = ((df_test["anomaly_type"] == "normal") | (df_test["label"] == 1)).to_numpy()
    df_test_dedup = df_test.loc[dedup_mask].reset_index(drop=True)
    print(f"\nTest windows: full={len(df_test)} (pos={df_test['label'].sum()}), dedup={len(df_test_dedup)} (pos={df_test_dedup['label'].sum()})")

    # =========================================================================
    # STAGE 1: CAUSAL DECOMPOSITION, PURE-RESIDUAL SC-IF & SC-GST (5 SEEDS)
    # =========================================================================
    print("\n" + "=" * 76)
    print("STAGE 1: CAUSAL DECOMPOSITION, PURE-RESIDUAL SC-IF & SC-GST (5 SEEDS)")
    print("=" * 76)

    PURE_RESIDUAL_FEATS = [c for c in rap.CONTEXT_FEATURES if c != "c_low_speed_outer"]
    GIF_UNDIR_COG_FEATS = rap.GLOBAL_FEATURES + ["g_undir_cog_mean", "g_undir_cog_max"]
    SEG_ONLY_PURE_FEATS = [
        "c_z_route_mean", "c_z_route_max",
        "c_z_sog_seg_mean", "c_z_sog_seg_abs_mean", "c_z_sog_seg_abs_max",
        "c_z_cog_mean", "c_z_cog_max",
        "c_z_rot_mean", "c_z_rot_max", "c_z_acc_max", "c_neighbor_mean",
    ]
    SEG_ONLY_WITH_LOIT_FEATS = SEG_ONLY_PURE_FEATS + ["c_low_speed_outer"]
    KNN_ONLY_PURE_FEATS = [
        "c_raw_d_route_mean", "c_raw_d_route_max",
        "c_z_local_sog_mean", "c_z_local_sog_abs_mean", "c_z_local_sog_abs_max",
        "c_raw_cog_dir_mean", "c_raw_cog_dir_max",
        "g_rot_mean", "g_rot_max", "g_acc_max", "c_neighbor_mean",
    ]

    variants = [
        ("GST (Global Stat.)", "gst", rap.GLOBAL_FEATURES),
        ("SC-GST (Pure Residual, 12d)", "gst", PURE_RESIDUAL_FEATS),
        ("SC-GST (Full Context, 13d)", "gst", rap.CONTEXT_FEATURES),
        ("G-IF (Global Only, 11d)", "if", rap.GLOBAL_FEATURES),
        ("G-IF (+Undirected COG, 13d)", "if", GIF_UNDIR_COG_FEATS),
        ("SC-IF (8-Seg Only, Pure, 11d)", "if", SEG_ONLY_PURE_FEATS),
        ("SC-IF (8-Seg Only + Loit, 12d)", "if", SEG_ONLY_WITH_LOIT_FEATS),
        ("SC-IF (k-NN Only, Pure, 11d)", "if", KNN_ONLY_PURE_FEATS),
        ("SC-IF (Pure Residual, 12d)", "if", PURE_RESIDUAL_FEATS),
        ("SC-IF (Full Context, 13d)", "if", rap.CONTEXT_FEATURES),
    ]

    decomp_rows = []
    seed42_test_scores = {}
    seed42_fut_scores = {}
    seed42_thrs = {}

    for vname, mtype, fcols in variants:
        X_tr = df_train[fcols].to_numpy(dtype=np.float64)
        X_va = df_val[fcols].to_numpy(dtype=np.float64)
        X_te = df_test[fcols].to_numpy(dtype=np.float64)
        X_fu = df_future[fcols].to_numpy(dtype=np.float64)

        runs = [42] if mtype == "gst" else SEEDS
        pr_l, pr_dedup_l, f1_l, roc_l, fpr_l = [], [], [], [], []
        nl_mac_l, nl_pool_l, nl_pool_dedup_l = [], [], []
        pt_dict = {at: [] for at in ["route_deviation", "speed_drop", "inner_overspeed", "loitering"]}
        ep_l, z12_l = [], []

        for sd in runs:
            if mtype == "gst":
                mdl = rap.GlobalStatThresholdModel().fit(X_tr)
                sc_va = mdl.score(X_va)
                sc_te = mdl.score(X_te)
                sc_fu = mdl.score(X_fu)
            else:
                mdl = IsolationForest(random_state=sd, **IF_BASE).fit(X_tr)
                sc_va = -mdl.decision_function(X_va)
                sc_te = -mdl.decision_function(X_te)
                sc_fu = -mdl.decision_function(X_fu)

            thr, _ = rap.select_val_threshold(sc_va, df_val["label"].to_numpy(), target_fpr=0.025, clean_mask=(df_val["anomaly_type"] == "normal").to_numpy())
            if sd == 42:
                seed42_test_scores[vname] = sc_te
                seed42_fut_scores[vname] = sc_fu
                seed42_thrs[vname] = thr

            df_tmp = df_test[["sample_id", "t_min", "label", "anomaly_type", "severity"]].copy()
            df_tmp["sc"] = sc_te
            m_all = rap.evaluate_predictions(df_tmp, "sc", thr, test_onsets)
            pr_l.append(m_all["pr_auc"])
            f1_l.append(m_all["f1"])
            roc_l.append(m_all["roc_auc"])
            fpr_l.append(m_all["fpr_window_pct"])

            pr_dedup_l.append(float(average_precision_score(df_test_dedup["label"].to_numpy(), sc_te[dedup_mask])))
            pt, nl_mac, nl_pool = eval_non_loitering_metrics(df_test, sc_te)
            for at in pt_dict:
                pt_dict[at].append(pt[at])
            nl_mac_l.append(nl_mac)
            nl_pool_l.append(nl_pool)
            _, _, nl_pool_d = eval_non_loitering_metrics(df_test_dedup, sc_te[dedup_mask])
            nl_pool_dedup_l.append(nl_pool_d)

            rr = count_real_episodes(df_future, sc_fu, thr)
            ep_l.append(rr["real_sustained_ep"])
            z12_l.append(rr["real_z12_ep"])

        row = {
            "variant": vname,
            "n_features": len(fcols),
            "pr_auc_mean": round(float(np.mean(pr_l)), 4),
            "pr_auc_std": round(float(np.std(pr_l, ddof=1)) if len(pr_l) > 1 else 0.0, 4),
            "pr_auc_dedup_mean": round(float(np.mean(pr_dedup_l)), 4),
            "nl_macro_pr_auc": round(float(np.mean(nl_mac_l)), 4),
            "nl_pooled_pr_auc": round(float(np.mean(nl_pool_l)), 4),
            "nl_pooled_dedup_pr_auc": round(float(np.mean(nl_pool_dedup_l)), 4),
            "f1_mean": round(float(np.mean(f1_l)), 4),
            "f1_std": round(float(np.std(f1_l, ddof=1)) if len(f1_l) > 1 else 0.0, 4),
            "roc_auc_mean": round(float(np.mean(roc_l)), 4),
            "fpr_pct_mean": round(float(np.mean(fpr_l)), 2),
            "route_pr_auc": round(float(np.mean(pt_dict["route_deviation"])), 4),
            "speed_drop_pr_auc": round(float(np.mean(pt_dict["speed_drop"])), 4),
            "inner_overspeed_pr_auc": round(float(np.mean(pt_dict["inner_overspeed"])), 4),
            "loitering_pr_auc": round(float(np.mean(pt_dict["loitering"])), 4),
            "real_ep_mean": round(float(np.mean(ep_l)), 1),
            "real_z12_ep_mean": round(float(np.mean(z12_l)), 1),
        }
        decomp_rows.append(row)
        print(
            f"  {vname:32s} | PR={row['pr_auc_mean']:.4f}±{row['pr_auc_std']:.4f} (dedup={row['pr_auc_dedup_mean']:.4f}) "
            f"| NL-Mac={row['nl_macro_pr_auc']:.4f} NL-Pool={row['nl_pooled_pr_auc']:.4f} (dedup={row['nl_pooled_dedup_pr_auc']:.4f}) "
            f"| F1={row['f1_mean']:.4f} | FPR={row['fpr_pct_mean']:.2f}% | RealEp={row['real_ep_mean']:.1f} (Z12={row['real_z12_ep_mean']:.1f})"
        )

    # Also evaluate G-LSTM-AE (Global 11d) and C-LSTM-AE (Contextual 13d) + Two-Head IF Fusion (Route + Speed/Kin Pure)
    val_clean_m = (df_val["anomaly_type"] == "normal").to_numpy()
    _, va_gae, te_gae, fu_gae = rap.train_and_score_lstm_ae(df_train, df_val, df_test, df_future, rap.GLOBAL_FEATURES)
    thr_gae, _ = rap.select_val_threshold(va_gae, df_val["label"].to_numpy(), target_fpr=0.025, clean_mask=val_clean_m)
    df_test_saved = pd.read_csv(os.path.join(RES_DIR, "test_windows_scored.csv"))
    df_fut_saved = pd.read_csv(os.path.join(RES_DIR, "future_windows_scored.csv"))
    sc_ae_test = df_test_saved["score_C_LSTM_AE"].to_numpy()
    sc_ae_fut = df_fut_saved["score_C_LSTM_AE"].to_numpy()
    thr_cae = new_sum["thresholds"]["C-LSTM-AE (Contextual LSTM-AE)"]["thr_fpr_2p5"]

    for lstm_name, n_f, sc_t, sc_f, th in [
        ("G-LSTM-AE (Global, 11d, s42)", len(rap.GLOBAL_FEATURES), te_gae, fu_gae, thr_gae),
        ("C-LSTM-AE (Contextual, 13d, s42)", len(rap.CONTEXT_FEATURES), sc_ae_test, sc_ae_fut, thr_cae),
    ]:
        seed42_test_scores[lstm_name] = sc_t
        df_tmp = df_test[["sample_id", "t_min", "label", "anomaly_type", "severity"]].copy()
        df_tmp["sc"] = sc_t
        m_all = rap.evaluate_predictions(df_tmp, "sc", th, test_onsets)
        pr_d = float(average_precision_score(df_test_dedup["label"].to_numpy(), sc_t[dedup_mask]))
        pt, nl_mac, nl_pool = eval_non_loitering_metrics(df_test, sc_t)
        _, _, nl_pool_d = eval_non_loitering_metrics(df_test_dedup, sc_t[dedup_mask])
        rr = count_real_episodes(df_future, sc_f, th)
        row = {
            "variant": lstm_name, "n_features": n_f,
            "pr_auc_mean": m_all["pr_auc"], "pr_auc_std": 0.0,
            "pr_auc_dedup_mean": round(pr_d, 4),
            "nl_macro_pr_auc": round(nl_mac, 4), "nl_pooled_pr_auc": round(nl_pool, 4),
            "nl_pooled_dedup_pr_auc": round(nl_pool_d, 4),
            "f1_mean": m_all["f1"], "f1_std": 0.0,
            "roc_auc_mean": m_all["roc_auc"], "fpr_pct_mean": m_all["fpr_window_pct"],
            "route_pr_auc": round(pt["route_deviation"], 4), "speed_drop_pr_auc": round(pt["speed_drop"], 4),
            "inner_overspeed_pr_auc": round(pt["inner_overspeed"], 4), "loitering_pr_auc": round(pt["loitering"], 4),
            "real_ep_mean": float(rr["real_sustained_ep"]), "real_z12_ep_mean": float(rr["real_z12_ep"]),
        }
        decomp_rows.append(row)
        print(f"  {lstm_name:32s} | PR={row['pr_auc_mean']:.4f} (dedup={row['pr_auc_dedup_mean']:.4f}) | NL-Pool={row['nl_pooled_pr_auc']:.4f} (dedup={row['nl_pooled_dedup_pr_auc']:.4f}) | F1={row['f1_mean']:.4f} | FPR={row['fpr_pct_mean']:.2f}% | RealEp={row['real_ep_mean']:.1f} (Z12={row['real_z12_ep_mean']:.1f})")

    # Two-Head IF Fusion (Route Context Head + Speed/Kinematics Pure Head, max of train-clean z-scores)
    ROUTE_HEAD = ["c_z_route_mean", "c_z_route_max", "c_z_cog_mean", "c_z_cog_max", "c_neighbor_mean"]
    SPEED_HEAD = ["c_z_local_sog_mean", "c_z_local_sog_abs_mean", "c_z_local_sog_abs_max", "c_z_sog_seg_mean", "c_z_rot_mean", "c_z_rot_max", "c_z_acc_max", "c_neighbor_mean"]
    pr_l, pr_dedup_l, f1_l, roc_l, fpr_l = [], [], [], [], []
    nl_mac_l, nl_pool_l, nl_pool_dedup_l = [], [], []
    pt_dict = {at: [] for at in ["route_deviation", "speed_drop", "inner_overspeed", "loitering"]}
    ep_l, z12_l = [], []
    for sd in SEEDS:
        m_r = IsolationForest(random_state=sd, **IF_BASE).fit(df_train[ROUTE_HEAD].to_numpy(dtype=np.float64))
        m_s = IsolationForest(random_state=sd, **IF_BASE).fit(df_train[SPEED_HEAD].to_numpy(dtype=np.float64))
        def _zmax(df_x, mu_r, sd_r, mu_s, sd_s):
            zr = (-m_r.decision_function(df_x[ROUTE_HEAD].to_numpy(dtype=np.float64)) - mu_r) / sd_r
            zs = (-m_s.decision_function(df_x[SPEED_HEAD].to_numpy(dtype=np.float64)) - mu_s) / sd_s
            return np.maximum(zr, zs)
        tr_r = -m_r.decision_function(df_train[ROUTE_HEAD].to_numpy(dtype=np.float64))
        tr_s = -m_s.decision_function(df_train[SPEED_HEAD].to_numpy(dtype=np.float64))
        mu_r, sd_r = float(np.median(tr_r)), max(float(np.percentile(tr_r, 75) - np.percentile(tr_r, 25)) / 1.349, 1e-6)
        mu_s, sd_s = float(np.median(tr_s)), max(float(np.percentile(tr_s, 75) - np.percentile(tr_s, 25)) / 1.349, 1e-6)
        sc_va = _zmax(df_val, mu_r, sd_r, mu_s, sd_s)
        sc_te = _zmax(df_test, mu_r, sd_r, mu_s, sd_s)
        sc_fu = _zmax(df_future, mu_r, sd_r, mu_s, sd_s)
        thr, _ = rap.select_val_threshold(sc_va, df_val["label"].to_numpy(), target_fpr=0.025, clean_mask=val_clean_m)
        if sd == 42:
            seed42_test_scores["SC-IF (Two-Head Pure, 12d)"] = sc_te
        df_tmp = df_test[["sample_id", "t_min", "label", "anomaly_type", "severity"]].copy()
        df_tmp["sc"] = sc_te
        m_all = rap.evaluate_predictions(df_tmp, "sc", thr, test_onsets)
        pr_l.append(m_all["pr_auc"]); f1_l.append(m_all["f1"]); roc_l.append(m_all["roc_auc"]); fpr_l.append(m_all["fpr_window_pct"])
        pr_dedup_l.append(float(average_precision_score(df_test_dedup["label"].to_numpy(), sc_te[dedup_mask])))
        pt, nl_mac, nl_pool = eval_non_loitering_metrics(df_test, sc_te)
        for at in pt_dict: pt_dict[at].append(pt[at])
        nl_mac_l.append(nl_mac); nl_pool_l.append(nl_pool)
        _, _, nl_pool_d = eval_non_loitering_metrics(df_test_dedup, sc_te[dedup_mask])
        nl_pool_dedup_l.append(nl_pool_d)
        rr = count_real_episodes(df_future, sc_fu, thr)
        ep_l.append(rr["real_sustained_ep"]); z12_l.append(rr["real_z12_ep"])
    row_2h = {
        "variant": "SC-IF (Two-Head Pure, 12d)", "n_features": 12,
        "pr_auc_mean": round(float(np.mean(pr_l)), 4), "pr_auc_std": round(float(np.std(pr_l, ddof=1)), 4),
        "pr_auc_dedup_mean": round(float(np.mean(pr_dedup_l)), 4),
        "nl_macro_pr_auc": round(float(np.mean(nl_mac_l)), 4), "nl_pooled_pr_auc": round(float(np.mean(nl_pool_l)), 4),
        "nl_pooled_dedup_pr_auc": round(float(np.mean(nl_pool_dedup_l)), 4),
        "f1_mean": round(float(np.mean(f1_l)), 4), "f1_std": round(float(np.std(f1_l, ddof=1)), 4),
        "roc_auc_mean": round(float(np.mean(roc_l)), 4), "fpr_pct_mean": round(float(np.mean(fpr_l)), 2),
        "route_pr_auc": round(float(np.mean(pt_dict["route_deviation"])), 4), "speed_drop_pr_auc": round(float(np.mean(pt_dict["speed_drop"])), 4),
        "inner_overspeed_pr_auc": round(float(np.mean(pt_dict["inner_overspeed"])), 4), "loitering_pr_auc": round(float(np.mean(pt_dict["loitering"])), 4),
        "real_ep_mean": round(float(np.mean(ep_l)), 1), "real_z12_ep_mean": round(float(np.mean(z12_l)), 1),
    }
    decomp_rows.append(row_2h)
    print(f"  {'SC-IF (Two-Head Pure, 12d)':32s} | PR={row_2h['pr_auc_mean']:.4f}±{row_2h['pr_auc_std']:.4f} (dedup={row_2h['pr_auc_dedup_mean']:.4f}) | NL-Pool={row_2h['nl_pooled_pr_auc']:.4f} (dedup={row_2h['nl_pooled_dedup_pr_auc']:.4f}) | F1={row_2h['f1_mean']:.4f} | FPR={row_2h['fpr_pct_mean']:.2f}% | RealEp={row_2h['real_ep_mean']:.1f} (Z12={row_2h['real_z12_ep_mean']:.1f})")

    df_decomp = pd.DataFrame(decomp_rows)
    df_decomp.to_csv(os.path.join(RES_DIR, "table_round2_causal_decomposition.csv"), index=False)

    # =========================================================================
    # STAGE 2: B=5,000 MMSI-CLUSTERED BLOCK BOOTSTRAP (FULL & DEDUP NEGATIVES)
    # =========================================================================
    print("\n" + "=" * 76)
    print("STAGE 2: B=5,000 MMSI-CLUSTERED BLOCK BOOTSTRAP (FULL & DEDUP NEGATIVES)")
    print("=" * 76)
    seed42_test_scores["C-LSTM-AE"] = sc_ae_test
    seed42_test_scores["G-LSTM-AE"] = te_gae

    boot_pairs = [
        ("SC-IF (Full Context, 13d)", "G-IF (Global Only, 11d)"),
        ("SC-IF (Pure Residual, 12d)", "G-IF (Global Only, 11d)"),
        ("SC-IF (Pure Residual, 12d)", "G-IF (+Undirected COG, 13d)"),
        ("SC-IF (8-Seg Only, Pure, 11d)", "G-IF (Global Only, 11d)"),
        ("SC-IF (k-NN Only, Pure, 11d)", "G-IF (Global Only, 11d)"),
        ("SC-GST (Full Context, 13d)", "GST (Global Stat.)"),
        ("SC-GST (Pure Residual, 12d)", "GST (Global Stat.)"),
        ("SC-IF (Full Context, 13d)", "SC-GST (Full Context, 13d)"),
        ("SC-IF (Full Context, 13d)", "C-LSTM-AE"),
        ("C-LSTM-AE", "G-LSTM-AE"),
    ]
    nl_mask_full = df_test["anomaly_type"].isin(["normal", "route_deviation", "speed_drop", "inner_overspeed"]).to_numpy()
    nl_mask_dedup = df_test_dedup["anomaly_type"].isin(["normal", "route_deviation", "speed_drop", "inner_overspeed"]).to_numpy()

    boot_rows = []
    for ma, mb in boot_pairs:
        sa = seed42_test_scores[ma]
        sb = seed42_test_scores[mb]
        for scope_name, df_s, sa_s, sb_s in [
            ("All_Full", df_test, sa, sb),
            ("All_Dedup", df_test_dedup, sa[dedup_mask], sb[dedup_mask]),
            ("NonLoit_Full", df_test.loc[nl_mask_full], sa[nl_mask_full], sb[nl_mask_full]),
            ("NonLoit_Dedup", df_test_dedup.loc[nl_mask_dedup], sa[dedup_mask][nl_mask_dedup], sb[dedup_mask][nl_mask_dedup]),
        ]:
            br = mmsi_block_bootstrap(df_s, sa_s, sb_s, B=5000, seed=42)
            br["model_a"] = ma
            br["model_b"] = mb
            br["scope"] = scope_name
            boot_rows.append(br)
            print(f"  [{scope_name:13s}] {ma} vs {mb}: dPR={br['delta']:+.4f} 95%CI=[{br['ci95_lo']:+.4f}, {br['ci95_hi']:+.4f}] p1={br['p_one_sided']:.5f}")

    df_boot = pd.DataFrame(boot_rows)
    # Holm-Bonferroni adjustment within each scope across all pairs
    df_boot["p_two_holm"] = 1.0
    for sc_name, grp in df_boot.groupby("scope"):
        idxs = grp.index.to_numpy()
        pvals = grp["p_two_sided"].to_numpy()
        order = np.argsort(pvals)
        m_tests = len(pvals)
        adj = np.empty(m_tests)
        running_max = 0.0
        for rank, o_i in enumerate(order):
            val = min(1.0, pvals[o_i] * (m_tests - rank))
            running_max = max(running_max, val)
            adj[o_i] = running_max
        df_boot.loc[idxs, "p_two_holm"] = np.round(adj, 5)
    df_boot.to_csv(os.path.join(RES_DIR, "table_round2_mmsi_bootstrap_5000.csv"), index=False)

    # =========================================================================
    # STAGE 3: 5-FOLD VESSEL-DISJOINT CROSS-VALIDATION (ALL 201 EARLY VESSELS)
    # =========================================================================
    print("\n" + "=" * 76)
    print("STAGE 3: 5-FOLD VESSEL-DISJOINT CV (ALL 201 EARLY-PERIOD VESSELS)")
    print("=" * 76)
    early_meta = passages_meta[passages_meta["split"].isin(["train", "val", "test_clean"])].copy()
    early_mmsis = np.array(sorted(early_meta["mmsi"].unique()))
    rng_cv = np.random.RandomState(42)
    rng_cv.shuffle(early_mmsis)
    folds = np.array_split(early_mmsis, 5)

    cv_rows = []
    for f_idx in range(5):
        te_m = set(folds[f_idx])
        va_m = set(folds[(f_idx + 1) % 5])
        tr_m = set(early_mmsis) - te_m - va_m

        f_tr_ids = early_meta[early_meta["mmsi"].isin(tr_m)]["traj_id"].tolist()
        f_va_ids = early_meta[early_meta["mmsi"].isin(va_m)]["traj_id"].tolist()
        f_te_ids = early_meta[early_meta["mmsi"].isin(te_m)]["traj_id"].tolist()

        f_ctx = rap.PortApproachContextModel(n_lanes_per_dir=5, n_ctrl_pts=30).fit(
            {tid: resampled_tracks[tid] for tid in f_tr_ids}, passages_meta
        )
        f_df_tr = pd.concat([
            rap.extract_windows_from_track(f_ctx.enrich_track(resampled_tracks[tid], is_fit=False), 5, np.zeros(len(resampled_tracks[tid])), "normal", "none", f"{tid}_normal")
            for tid in f_tr_ids
        ], ignore_index=True)
        f_df_va, _, _ = rap.build_perturbed_dataset(f_va_ids, resampled_tracks, f_ctx, rng_seed=300 + f_idx)
        f_df_te, f_onsets, _ = rap.build_perturbed_dataset(f_te_ids, resampled_tracks, f_ctx, rng_seed=400 + f_idx)
        f_dedup = ((f_df_te["anomaly_type"] == "normal") | (f_df_te["label"] == 1)).to_numpy()

        for mname, mtype, fcols in [
            ("GST", "gst", rap.GLOBAL_FEATURES),
            ("SC-GST (Full)", "gst", rap.CONTEXT_FEATURES),
            ("G-IF", "if", rap.GLOBAL_FEATURES),
            ("SC-IF (Pure Residual)", "if", PURE_RESIDUAL_FEATS),
            ("SC-IF (Full)", "if", rap.CONTEXT_FEATURES),
        ]:
            X_tr_f = f_df_tr[fcols].to_numpy(dtype=np.float64)
            X_va_f = f_df_va[fcols].to_numpy(dtype=np.float64)
            X_te_f = f_df_te[fcols].to_numpy(dtype=np.float64)
            if mtype == "gst":
                m = rap.GlobalStatThresholdModel().fit(X_tr_f)
                sv, st = m.score(X_va_f), m.score(X_te_f)
            else:
                m = IsolationForest(random_state=42, **IF_BASE).fit(X_tr_f)
                sv, st = -m.decision_function(X_va_f), -m.decision_function(X_te_f)
            thr, _ = rap.select_val_threshold(sv, f_df_va["label"].to_numpy(), target_fpr=0.025, clean_mask=(f_df_va["anomaly_type"] == "normal").to_numpy())
            tmp = f_df_te[["sample_id", "t_min", "label", "anomaly_type", "severity"]].copy()
            tmp["sc"] = st
            ev = rap.evaluate_predictions(tmp, "sc", thr, f_onsets)
            _, nl_mac, nl_pool = eval_non_loitering_metrics(f_df_te, st)
            pr_dedup = float(average_precision_score(f_df_te.loc[f_dedup, "label"].to_numpy(), st[f_dedup]))
            cv_rows.append({
                "fold": f_idx + 1, "model": mname, "n_test_vessels": len(te_m),
                "pr_auc": ev["pr_auc"], "pr_auc_dedup": round(pr_dedup, 4),
                "nl_macro_pr_auc": round(nl_mac, 4), "nl_pooled_pr_auc": round(nl_pool, 4),
                "f1": ev["f1"], "roc_auc": ev["roc_auc"], "clean_fpr_pct": ev["fpr_window_pct"],
            })
        print(f"  Completed CV fold {f_idx + 1}/5 (test vessels={len(te_m)})")

    df_cv = pd.DataFrame(cv_rows)
    df_cv.to_csv(os.path.join(RES_DIR, "table_round2_5fold_vessel_cv.csv"), index=False)
    cv_summary = df_cv.groupby("model")[["pr_auc", "pr_auc_dedup", "nl_macro_pr_auc", "nl_pooled_pr_auc", "f1", "clean_fpr_pct"]].agg(["mean", "std"])
    print("\n--- 5-FOLD VESSEL-DISJOINT CV SUMMARY ---")
    print(cv_summary.round(4).to_string())

    # =========================================================================
    # STAGE 4A: HDG-BASED ROT WITH SOG < 2.0 KN MASKING & <= 40 DEG/MIN CAP
    # =========================================================================
    print("\n" + "=" * 76)
    print("STAGE 4A: HDG-BASED ROT + LOW-SPEED MASKING (SOG<2.0 kn, <=40 deg/min)")
    print("=" * 76)
    aux_by_tid = load_raw_with_hdg_and_nav()

    def compute_hdg_rot(tr, aux):
        sog = tr["sog"].to_numpy()
        cog = tr["cog"].to_numpy()
        hdg = aux["hdg_deg"] if aux is not None and len(aux["hdg_deg"]) == len(tr) else np.full(len(tr), np.nan)
        rot_hdg = np.zeros(len(tr), dtype=np.float64)
        for i in range(1, len(tr)):
            # Always mask near-zero speeds (SOG < 2.0 kn) to eliminate stationary/pivoting spikes
            if sog[i] < 2.0 or sog[i - 1] < 2.0:
                val = 0.0
            elif np.isfinite(hdg[i]) and np.isfinite(hdg[i - 1]):
                val = abs(rap.angular_diff_deg(hdg[i], hdg[i - 1]))
            else:
                val = abs(rap.angular_diff_deg(cog[i], cog[i - 1]))
            rot_hdg[i] = min(val, 40.0)
        return rot_hdg

    # Patch enrich_track temporarily to use HDG-based ROT
    orig_enrich = rap.PortApproachContextModel.enrich_track

    def enrich_with_hdg(self, tr, is_fit=False):
        df = orig_enrich(self, tr, is_fit=True)
        tid = int(tr["traj_id"].iloc[0])
        aux = aux_by_tid.get(tid)
        # Check FULL-track cog & sog equality so mid-track perturbations NEVER get overwritten by unperturbed HDG!
        raw_tr = resampled_tracks.get(tid)
        is_unperturbed = (
            aux is not None
            and raw_tr is not None
            and len(aux["hdg_deg"]) == len(tr)
            and len(raw_tr) == len(tr)
            and np.allclose(tr["cog"].to_numpy(), raw_tr["cog"].to_numpy(), atol=1e-3)
            and np.allclose(tr["sog"].to_numpy(), raw_tr["sog"].to_numpy(), atol=1e-3)
        )
        if is_unperturbed:
            df["abs_rot"] = compute_hdg_rot(tr, aux)
        else:
            sog = tr["sog"].to_numpy()
            r_raw = df["abs_rot"].to_numpy().copy()
            r_raw = np.where(sog < 2.0, 0.0, np.minimum(r_raw, 40.0))
            df["abs_rot"] = r_raw

        if not is_fit:
            seg_id = df["segment_id"].to_numpy()
            z_route = np.zeros(len(df))
            z_sog = np.zeros(len(df))
            z_cog = np.zeros(len(df))
            z_rot = np.zeros(len(df))
            z_acc = np.zeros(len(df))
            for sid in np.unique(seg_id):
                m = (seg_id == sid)
                st = self.seg_stats.get(int(sid), self.seg_stats[0])
                z_route[m] = np.maximum(0.0, (df["d_route_km"].to_numpy()[m] - st["d_route_km"]["med"]) / st["d_route_km"]["mad"])
                z_sog[m] = (df["sog"].to_numpy()[m] - st["sog"]["med"]) / st["sog"]["mad"]
                z_cog[m] = np.maximum(0.0, (df["cog_align_err"].to_numpy()[m] - st["cog_align_err"]["med"]) / st["cog_align_err"]["mad"])
                z_rot[m] = np.maximum(0.0, (df["abs_rot"].to_numpy()[m] - st["abs_rot"]["med"]) / st["abs_rot"]["mad"])
                z_acc[m] = np.maximum(0.0, (df["abs_acc"].to_numpy()[m] - st["abs_acc"]["med"]) / st["abs_acc"]["mad"])
            df["z_route_seg"] = np.clip(z_route, 0.0, 20.0)
            df["z_sog_seg"] = np.clip(z_sog, -12.0, 12.0)
            df["z_local_sog_signed"] = np.clip(df["local_sog_z"].to_numpy(), -12.0, 12.0)
            df["z_local_sog_abs"] = np.abs(df["z_local_sog_signed"].to_numpy())
            df["z_cog_seg"] = np.clip(z_cog, 0.0, 15.0)
            df["z_rot_seg"] = np.clip(z_rot, 0.0, 15.0)
            df["z_acc_seg"] = np.clip(z_acc, 0.0, 15.0)
        return df

    rap.PortApproachContextModel.enrich_track = enrich_with_hdg
    ctx_hdg = rap.PortApproachContextModel(n_lanes_per_dir=5, n_ctrl_pts=30).fit(train_tracks, passages_meta)
    hdg_seg_rot = {int(sid): round(st["abs_rot"]["q95"], 2) for sid, st in sorted(ctx_hdg.seg_stats.items())}
    print("  HDG-masked 95th-pct ROT by segment_id (deg/min):", hdg_seg_rot)

    df_tr_h = pd.concat([
        rap.extract_windows_from_track(ctx_hdg.enrich_track(resampled_tracks[tid], is_fit=False), 5, np.zeros(len(resampled_tracks[tid])), "normal", "none", f"{tid}_normal")
        for tid in train_ids
    ], ignore_index=True)
    df_va_h, _, _ = rap.build_perturbed_dataset(val_ids, resampled_tracks, ctx_hdg, rng_seed=101)
    df_te_h, onsets_h, _ = rap.build_perturbed_dataset(test_ids, resampled_tracks, ctx_hdg, rng_seed=202)
    df_fu_h = pd.concat([
        rap.extract_windows_from_track(ctx_hdg.enrich_track(resampled_tracks[tid], is_fit=False), 5, np.zeros(len(resampled_tracks[tid])), "real_unseen", "none", f"{tid}_real")
        for tid in future_unseen_ids
    ], ignore_index=True)

    hdg_res = []
    for mname, fcols in [("G-IF (HDG-ROT)", rap.GLOBAL_FEATURES), ("SC-IF Pure (HDG-ROT)", PURE_RESIDUAL_FEATS), ("SC-IF Full (HDG-ROT)", rap.CONTEXT_FEATURES)]:
        prs, f1s, fprs, eps, z12s = [], [], [], [], []
        for sd in SEEDS:
            m = IsolationForest(random_state=sd, **IF_BASE).fit(df_tr_h[fcols].to_numpy(dtype=np.float64))
            sv = -m.decision_function(df_va_h[fcols].to_numpy(dtype=np.float64))
            st = -m.decision_function(df_te_h[fcols].to_numpy(dtype=np.float64))
            sf = -m.decision_function(df_fu_h[fcols].to_numpy(dtype=np.float64))
            thr, _ = rap.select_val_threshold(sv, df_va_h["label"].to_numpy(), target_fpr=0.025, clean_mask=(df_va_h["anomaly_type"] == "normal").to_numpy())
            tmp = df_te_h[["sample_id", "t_min", "label", "anomaly_type", "severity"]].copy()
            tmp["sc"] = st
            ev = rap.evaluate_predictions(tmp, "sc", thr, onsets_h)
            rr = count_real_episodes(df_fu_h, sf, thr)
            prs.append(ev["pr_auc"]); f1s.append(ev["f1"]); fprs.append(ev["fpr_window_pct"])
            eps.append(rr["real_sustained_ep"]); z12s.append(rr["real_z12_ep"])
        row = {
            "model": mname, "pr_auc_mean": round(float(np.mean(prs)), 4), "pr_auc_std": round(float(np.std(prs, ddof=1)), 4),
            "f1_mean": round(float(np.mean(f1s)), 4), "fpr_pct_mean": round(float(np.mean(fprs)), 2),
            "real_ep_mean": round(float(np.mean(eps)), 1), "real_z12_ep_mean": round(float(np.mean(z12s)), 1),
        }
        hdg_res.append(row)
        print(f"  {mname:24s} | PR={row['pr_auc_mean']:.4f}±{row['pr_auc_std']:.4f} | F1={row['f1_mean']:.4f} | RealEp={row['real_ep_mean']:.1f} (Z12={row['real_z12_ep_mean']:.1f})")
    rap.PortApproachContextModel.enrich_track = orig_enrich

    # =========================================================================
    # STAGE 4B & 4C: ANCHORAGE F/G, NAV_STATUS==1 & DIRECTION BREAKDOWN
    # =========================================================================
    print("\n" + "=" * 76)
    print("STAGE 4B & 4C: 33 CFR 110.214 ANCHORAGE F/G, NAV_STATUS==1 & DIRECTION")
    print("=" * 76)
    df_fut_saved = pd.read_csv(os.path.join(RES_DIR, "future_windows_scored.csv"))
    meta_dir_map = passages_meta.set_index("traj_id")["direction"].to_dict()
    df_fut_saved["direction"] = df_fut_saved["traj_id"].map(meta_dir_map)

    # Map nav_status onto df_fut_saved windows
    nav_win = np.full(len(df_fut_saved), np.nan)
    for tid, grp in df_fut_saved.groupby("traj_id"):
        aux = aux_by_tid.get(int(tid))
        if aux is None:
            continue
        ns = aux["nav_status"]
        # Window indices correspond to end_i = 4 .. len-1
        idx_arr = grp.index.to_numpy()
        if len(ns) >= len(idx_arr) + 4:
            nav_win[idx_arr] = ns[4 : 4 + len(idx_arr)]
    df_fut_saved["nav_status"] = nav_win
    pts_ll = np.column_stack([df_fut_saved["lon"].to_numpy(), df_fut_saved["lat"].to_numpy()])
    df_fut_saved["in_anch_F"] = ANCHORAGE_F_POLY.contains_points(pts_ll)
    df_fut_saved["in_anch_G"] = ANCHORAGE_G_POLY.contains_points(pts_ll)

    anch_rows = []
    for m_name, scol in [
        ("GST (Global Stat.)", "score_GST"),
        ("G-IF (Global IF)", "score_G_IF"),
        ("SC-IF (Segment-Contextual IF)", "score_SC_IF"),
        ("C-LSTM-AE (Contextual LSTM-AE)", "score_C_LSTM_AE"),
    ]:
        thr = new_sum["thresholds"][m_name]["thr_fpr_2p5"]
        tot = f_cnt = g_cnt = nav1_cnt = 0
        dir_cnt = {"Inbound": 0, "Outbound": 0, "Lateral": 0}
        for sid, grp in df_fut_saved.groupby("sample_id"):
            am = (grp[scol].to_numpy() >= thr).astype(np.int32)
            in_run = False
            st = 0
            for k in range(len(am) + 1):
                v = am[k] if k < len(am) else 0
                if v == 1 and not in_run:
                    in_run = True; st = k
                elif v == 0 and in_run:
                    in_run = False
                    if k - st >= 2:
                        tot += 1
                        ep = grp.iloc[st:k]
                        if ep["in_anch_F"].any(): f_cnt += 1
                        if ep["in_anch_G"].any(): g_cnt += 1
                        if (ep["nav_status"] == 1.0).any(): nav1_cnt += 1
                        d_str = ep["direction"].iloc[0]
                        dir_cnt[d_str] = dir_cnt.get(d_str, 0) + 1
        row = {
            "model": m_name, "total_ep": tot,
            "ep_in_anchorage_F": f_cnt, "ep_in_anchorage_G": g_cnt,
            "ep_with_nav_status_1": nav1_cnt,
            "ep_inbound": dir_cnt["Inbound"], "ep_outbound": dir_cnt["Outbound"], "ep_lateral": dir_cnt["Lateral"],
        }
        anch_rows.append(row)
        print(f"  {m_name:32s} | Tot={tot:2d} | AnchF={f_cnt:2d} AnchG={g_cnt:2d} Nav1={nav1_cnt:2d} | In={dir_cnt['Inbound']:2d} Out={dir_cnt['Outbound']:2d} Lat={dir_cnt['Lateral']:2d}")
    pd.DataFrame(anch_rows).to_csv(os.path.join(RES_DIR, "table_round2_anchorage_direction_audit.csv"), index=False)

    # =========================================================================
    # STAGE 4D: LANE CLUSTER COUNT SENSITIVITY K in {3, 4, 5, 6, 8}
    # =========================================================================
    print("\n" + "=" * 76)
    print("STAGE 4D: CLUSTER COUNT SENSITIVITY K in {3, 4, 5, 6, 8} (5 SEEDS)")
    print("=" * 76)
    k_rows = []
    for K in [3, 4, 5, 6, 8]:
        cm_k = rap.PortApproachContextModel(n_lanes_per_dir=K, n_ctrl_pts=30).fit(train_tracks, passages_meta)
        tr_k = pd.concat([
            rap.extract_windows_from_track(cm_k.enrich_track(resampled_tracks[tid], is_fit=False), 5, np.zeros(len(resampled_tracks[tid])), "normal", "none", f"{tid}_normal")
            for tid in train_ids
        ], ignore_index=True)
        va_k, _, _ = rap.build_perturbed_dataset(val_ids, resampled_tracks, cm_k, rng_seed=101)
        te_k, ons_k, _ = rap.build_perturbed_dataset(test_ids, resampled_tracks, cm_k, rng_seed=202)
        fu_k = pd.concat([
            rap.extract_windows_from_track(cm_k.enrich_track(resampled_tracks[tid], is_fit=False), 5, np.zeros(len(resampled_tracks[tid])), "real_unseen", "none", f"{tid}_real")
            for tid in future_unseen_ids
        ], ignore_index=True)
        prs, f1s, fprs, eps, z12s = [], [], [], [], []
        for sd in SEEDS:
            m = IsolationForest(random_state=sd, **IF_BASE).fit(tr_k[rap.CONTEXT_FEATURES].to_numpy(dtype=np.float64))
            sv = -m.decision_function(va_k[rap.CONTEXT_FEATURES].to_numpy(dtype=np.float64))
            st = -m.decision_function(te_k[rap.CONTEXT_FEATURES].to_numpy(dtype=np.float64))
            sf = -m.decision_function(fu_k[rap.CONTEXT_FEATURES].to_numpy(dtype=np.float64))
            thr, _ = rap.select_val_threshold(sv, va_k["label"].to_numpy(), target_fpr=0.025, clean_mask=(va_k["anomaly_type"] == "normal").to_numpy())
            tmp = te_k[["sample_id", "t_min", "label", "anomaly_type", "severity"]].copy()
            tmp["sc"] = st
            ev = rap.evaluate_predictions(tmp, "sc", thr, ons_k)
            rr = count_real_episodes(fu_k, sf, thr)
            prs.append(ev["pr_auc"]); f1s.append(ev["f1"]); fprs.append(ev["fpr_window_pct"])
            eps.append(rr["real_sustained_ep"]); z12s.append(rr["real_z12_ep"])
        row = {
            "K_lanes_per_dir": K,
            "n_fitted_lanes_inb": len(cm_k.centerlines[0]),
            "n_fitted_lanes_out": len(cm_k.centerlines[1]),
            "pr_auc_mean": round(float(np.mean(prs)), 4),
            "pr_auc_std": round(float(np.std(prs, ddof=1)), 4),
            "f1_mean": round(float(np.mean(f1s)), 4),
            "fpr_pct_mean": round(float(np.mean(fprs)), 2),
            "real_ep_mean": round(float(np.mean(eps)), 1),
            "real_z12_ep_mean": round(float(np.mean(z12s)), 1),
        }
        k_rows.append(row)
        print(f"  K={K} (lanes={row['n_fitted_lanes_inb']}/{row['n_fitted_lanes_out']}) | PR={row['pr_auc_mean']:.4f}±{row['pr_auc_std']:.4f} | F1={row['f1_mean']:.4f} | RealEp={row['real_ep_mean']:.1f} (Z12={row['real_z12_ep_mean']:.1f})")
    pd.DataFrame(k_rows).to_csv(os.path.join(RES_DIR, "table_round2_k_sensitivity.csv"), index=False)

    # =========================================================================
    # STAGE 4E: STRICTLY CAUSAL TRAILING EQ. (4) ([t-4, t]) CHECK
    # =========================================================================
    print("\n" + "=" * 76)
    print("STAGE 4E: CAUSAL TRAILING EQ. (4) ([t-4, t]) VS CENTERED ([t-2, t+2])")
    print("=" * 76)
    orig_dir_bin = rap.PortApproachContextModel._get_direction_bin

    def causal_dir_bin(self, cog_arr, dist_gate_arr):
        d = np.asarray(dist_gate_arr, dtype=np.float64)
        if len(d) >= 5:
            # Strictly causal 5-min trailing moving average [t-4..t] and backward diff
            kernel = np.ones(5) / 5.0
            d_smooth = np.convolve(np.pad(d, (4, 0), mode="edge"), kernel, mode="valid")
            dr_dt = np.diff(d_smooth, prepend=d_smooth[0])
        else:
            dr_dt = np.diff(d, prepend=d[0])
        return np.where(dr_dt <= 0.0, 0, 1)

    # Also apply strictly causal backward finite differences to Eq. (2) COG on tracks in Stage 4E
    causal_tracks = {}
    for tid, tr in resampled_tracks.items():
        tc = tr.copy()
        dx_b = np.diff(tc["x_km"].to_numpy(), prepend=tc["x_km"].iloc[0])
        dy_b = np.diff(tc["y_km"].to_numpy(), prepend=tc["y_km"].iloc[0])
        if len(dx_b) > 1:
            dx_b[0], dy_b[0] = dx_b[1], dy_b[1]
        tc["cog"] = np.degrees(np.arctan2(dx_b, dy_b)) % 360.0
        causal_tracks[tid] = tc

    rap.PortApproachContextModel._get_direction_bin = causal_dir_bin
    cm_c = rap.PortApproachContextModel(n_lanes_per_dir=5, n_ctrl_pts=30).fit({tid: causal_tracks[tid] for tid in train_ids}, passages_meta)
    tr_c = pd.concat([
        rap.extract_windows_from_track(cm_c.enrich_track(causal_tracks[tid], is_fit=False), 5, np.zeros(len(causal_tracks[tid])), "normal", "none", f"{tid}_normal")
        for tid in train_ids
    ], ignore_index=True)
    va_c, _, _ = rap.build_perturbed_dataset(val_ids, causal_tracks, cm_c, rng_seed=101)
    te_c, ons_c, _ = rap.build_perturbed_dataset(test_ids, causal_tracks, cm_c, rng_seed=202)
    fu_c = pd.concat([
        rap.extract_windows_from_track(cm_c.enrich_track(causal_tracks[tid], is_fit=False), 5, np.zeros(len(causal_tracks[tid])), "real_unseen", "none", f"{tid}_real")
        for tid in future_unseen_ids
    ], ignore_index=True)
    prs_c, f1s_c, fprs_c, eps_c, z12s_c = [], [], [], [], []
    for sd in SEEDS:
        m = IsolationForest(random_state=sd, **IF_BASE).fit(tr_c[rap.CONTEXT_FEATURES].to_numpy(dtype=np.float64))
        sv = -m.decision_function(va_c[rap.CONTEXT_FEATURES].to_numpy(dtype=np.float64))
        st = -m.decision_function(te_c[rap.CONTEXT_FEATURES].to_numpy(dtype=np.float64))
        sf = -m.decision_function(fu_c[rap.CONTEXT_FEATURES].to_numpy(dtype=np.float64))
        thr, _ = rap.select_val_threshold(sv, va_c["label"].to_numpy(), target_fpr=0.025, clean_mask=(va_c["anomaly_type"] == "normal").to_numpy())
        tmp = te_c[["sample_id", "t_min", "label", "anomaly_type", "severity"]].copy()
        tmp["sc"] = st
        ev = rap.evaluate_predictions(tmp, "sc", thr, ons_c)
        rr = count_real_episodes(fu_c, sf, thr)
        prs_c.append(ev["pr_auc"]); f1s_c.append(ev["f1"]); fprs_c.append(ev["fpr_window_pct"])
        eps_c.append(rr["real_sustained_ep"]); z12s_c.append(rr["real_z12_ep"])
    rap.PortApproachContextModel._get_direction_bin = orig_dir_bin

    causal_summary = {
        "causal_trailing_pr_auc_mean": round(float(np.mean(prs_c)), 4),
        "causal_trailing_pr_auc_std": round(float(np.std(prs_c, ddof=1)), 4),
        "causal_trailing_f1_mean": round(float(np.mean(f1s_c)), 4),
        "causal_trailing_fpr_pct_mean": round(float(np.mean(fprs_c)), 2),
        "causal_trailing_real_ep_mean": round(float(np.mean(eps_c)), 1),
        "causal_trailing_real_z12_mean": round(float(np.mean(z12s_c)), 1),
    }
    print("  Causal Trailing Eq.(4) SC-IF (5 seeds):", json.dumps(causal_summary))

    # Save master JSON bundle
    master = {
        "parity": parity,
        "hdg_rot_q95_by_segment": hdg_seg_rot,
        "hdg_rot_models": hdg_res,
        "causal_trailing_eq4": causal_summary,
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    with open(os.path.join(RES_DIR, "round2_reviewer_experiments_summary.json"), "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)
    print(f"\nALL ROUND-2 REVIEWER EXPERIMENTS COMPLETED in {time.time() - t0_all:.1f}s!")


if __name__ == "__main__":
    main()
