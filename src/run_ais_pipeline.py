#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Complete Experimental Pipeline for Ocean Engineering Manuscript:
"Quantifying the Value of Port-Approach Segment Context in AIS Maritime Anomaly Detection:
A Controlled Ablation of Isolation Forest in San Pedro Bay"

Key Methodological Upgrades:
  - Directional Shipping Lane Centerline Extraction (West/South/Coastal x Inbound/Outbound)
    fitted strictly on Training trajectories (no offshore lane dropout!)
  - Local Spatial-Segment Normal Profiling (median & IQR of cross-track offset, speed,
    course alignment, turn rate, and acceleration per approach segment & spatial neighborhood)
  - Four strictly comparable models:
      1) GST: Global Statistical Threshold (robust Mahalanobis/Z baseline)
      2) G-IF: Global Isolation Forest (context-agnostic)
      3) SC-IF: Segment-Contextual Isolation Forest (IDENTICAL IsolationForest + approach-segment residuals)
      4) C-LSTM-AE: Segment-Contextual LSTM Autoencoder (PyTorch sequence neural baseline)
  - Controlled Perturbation Benchmark (4 anomaly types x 3 severities) with frozen Val threshold
  - Real-data Unseen-Vessel Future Evaluation (Oct 21-31, 2024; 79 unseen cargo vessels, 157 passages)
"""

import os
import json
import time
import warnings
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

import platform
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CSV_PATH = os.path.join(REPO_ROOT, "data", "1495888.csv")
OUT_DIR = os.path.join(REPO_ROOT, "results")
os.makedirs(OUT_DIR, exist_ok=True)

# San Pedro Bay Breakwater Gates: Angel's Gate (Port of LA) & Queen's Gate (Port of Long Beach)
ANGEL_GATE = (33.7083, -118.2508)
QUEEN_GATE = (33.7230, -118.1830)
REF_LAT = 33.62
REF_LON = -118.22
KM_PER_DEG_LAT = 111.32
KM_PER_DEG_LON = 111.32 * np.cos(np.radians(REF_LAT))


def latlon_to_xy_km(lat, lon):
    x = (np.asarray(lon, dtype=np.float64) - REF_LON) * KM_PER_DEG_LON
    y = (np.asarray(lat, dtype=np.float64) - REF_LAT) * KM_PER_DEG_LAT
    return x, y


def xy_km_to_latlon(x, y):
    lon = np.asarray(x, dtype=np.float64) / KM_PER_DEG_LON + REF_LON
    lat = np.asarray(y, dtype=np.float64) / KM_PER_DEG_LAT + REF_LAT
    return lat, lon


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2.0) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def dist_to_breakwater_km(lat, lon):
    d1 = haversine_km(lat, lon, ANGEL_GATE[0], ANGEL_GATE[1])
    d2 = haversine_km(lat, lon, QUEEN_GATE[0], QUEEN_GATE[1])
    return np.minimum(d1, d2)


def angular_diff_deg(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def assign_approach_zone(dist_km):
    """
    4 physically grounded radial port-approach zones around San Pedro Bay breakwater gates:
      Z1 (0): Inner Breakwater & Fairway Gate (< 3.5 km)
      Z2 (1): Pilot Boarding & Deceleration Zone (3.5 - 8.0 km)
      Z3 (2): Precautionary Area & TSS Convergence (8.0 - 16.0 km)
      Z4 (3): Outer Offshore TSS Corridor (>= 16.0 km)
    """
    d = np.asarray(dist_km)
    z = np.zeros_like(d, dtype=np.int32)
    z[(d >= 3.5) & (d < 8.0)] = 1
    z[(d >= 8.0) & (d < 16.0)] = 2
    z[d >= 16.0] = 3
    return z


# ---------------------------------------------------------------------------
# STAGE 2 & 3: DATA LOADING, CLEANING, SEGMENTATION & RESAMPLING
# ---------------------------------------------------------------------------

def load_and_preprocess_ais():
    print("[Stage 2] Loading NOAA AccessAIS dataset...")
    t0 = time.time()
    usecols = [
        "mmsi", "base_date_time", "longitude", "latitude",
        "sog", "cog", "heading", "vessel_name", "vessel_type",
        "navigation_status", "vessel_length", "width", "draft", "transceiver"
    ]
    df = pd.read_csv(CSV_PATH, usecols=usecols, low_memory=False)
    audit = {
        "total_raw_rows": int(len(df)),
        "total_unique_vessels": int(df["mmsi"].nunique()),
        "date_min": str(df["base_date_time"].min()),
        "date_max": str(df["base_date_time"].max()),
        "lat_min": float(df["latitude"].min()),
        "lat_max": float(df["latitude"].max()),
        "lon_min": float(df["longitude"].min()),
        "lon_max": float(df["longitude"].max()),
    }

    # Single vessel type: Cargo (AIS types 70-79)
    cargo = df[df["vessel_type"].between(70, 79)].copy()
    audit["cargo_raw_rows"] = int(len(cargo))
    audit["cargo_raw_vessels"] = int(cargo["mmsi"].nunique())
    audit["cargo_missing_sog"] = int(cargo["sog"].isna().sum())
    audit["cargo_missing_cog"] = int(cargo["cog"].isna().sum())
    audit["cargo_missing_heading"] = int(cargo["heading"].isna().sum())

    cargo["ts"] = pd.to_datetime(cargo["base_date_time"])
    cargo = cargo.sort_values(["mmsi", "ts"]).reset_index(drop=True)
    n_before_dedup = len(cargo)
    cargo = cargo.drop_duplicates(subset=["mmsi", "ts"]).reset_index(drop=True)
    audit["cargo_duplicates_removed"] = int(n_before_dedup - len(cargo))

    # Keep underway points (SOG in [0.5, 30.0] kn; remove moored stationary records)
    valid_kin = cargo[cargo["sog"].notna() & (cargo["sog"] >= 0.5) & (cargo["sog"] <= 30.0)].copy()
    valid_kin = valid_kin[~((valid_kin["navigation_status"] == 5.0) & (valid_kin["sog"] < 1.5))].copy()
    audit["cargo_underway_rows"] = int(len(valid_kin))
    audit["cargo_underway_vessels"] = int(valid_kin["mmsi"].nunique())

    # Raw inter-message gaps and step distances
    valid_kin["dt_sec"] = valid_kin.groupby("mmsi")["ts"].diff().dt.total_seconds()
    lat1 = valid_kin.groupby("mmsi")["latitude"].shift(1)
    lon1 = valid_kin.groupby("mmsi")["longitude"].shift(1)
    valid_kin["step_km"] = haversine_km(lat1, lon1, valid_kin["latitude"], valid_kin["longitude"])

    audit["raw_gaps_gt_5min"] = int((valid_kin["dt_sec"] > 300).sum())
    audit["raw_gaps_gt_20min"] = int((valid_kin["dt_sec"] > 1200).sum())
    audit["raw_jumps_gt_5km"] = int((valid_kin["step_km"] > 5.0).sum())

    # Split trajectories on >20 min gap or >5 km jump
    new_traj = (valid_kin["dt_sec"].isna()) | (valid_kin["dt_sec"] > 1200) | (valid_kin["step_km"] > 5.0)
    valid_kin["traj_id"] = new_traj.cumsum()

    tstats = valid_kin.groupby("traj_id").agg(
        mmsi=("mmsi", "first"),
        vessel_name=("vessel_name", "first"),
        vessel_type=("vessel_type", "first"),
        vessel_length=("vessel_length", "median"),
        n_pts=("ts", "size"),
        t_start=("ts", "min"),
        t_end=("ts", "max"),
        lat_start=("latitude", "first"),
        lon_start=("longitude", "first"),
        lat_end=("latitude", "last"),
        lon_end=("longitude", "last"),
        mean_sog=("sog", "mean"),
        med_dt=("dt_sec", "median"),
        max_dt=("dt_sec", "max"),
    ).reset_index()
    tstats["dur_min"] = (tstats["t_end"] - tstats["t_start"]).dt.total_seconds() / 60.0
    tstats["disp_km"] = haversine_km(tstats["lat_start"], tstats["lon_start"], tstats["lat_end"], tstats["lon_end"])
    tstats["d_gate_start"] = dist_to_breakwater_km(tstats["lat_start"], tstats["lon_start"])
    tstats["d_gate_end"] = dist_to_breakwater_km(tstats["lat_end"], tstats["lon_end"])

    keep_mask = (tstats["n_pts"] >= 15) & (tstats["dur_min"] >= 15.0) & (tstats["disp_km"] >= 5.0)
    passages_meta = tstats[keep_mask].copy().reset_index(drop=True)

    conds = [
        passages_meta["d_gate_end"] < passages_meta["d_gate_start"] - 3.0,
        passages_meta["d_gate_end"] > passages_meta["d_gate_start"] + 3.0,
    ]
    passages_meta["direction"] = np.select(conds, ["Inbound", "Outbound"], default="Lateral")

    audit["total_raw_segments"] = int(len(tstats))
    audit["valid_passages"] = int(len(passages_meta))
    audit["valid_passage_vessels"] = int(passages_meta["mmsi"].nunique())
    audit["inbound_passages"] = int((passages_meta["direction"] == "Inbound").sum())
    audit["outbound_passages"] = int((passages_meta["direction"] == "Outbound").sum())
    audit["lateral_passages"] = int((passages_meta["direction"] == "Lateral").sum())
    audit["median_sampling_sec"] = float(passages_meta["med_dt"].median())
    audit["median_duration_min"] = float(passages_meta["dur_min"].median())
    audit["median_disp_km"] = float(passages_meta["disp_km"].median())

    keep_ids = set(passages_meta["traj_id"])
    pts_valid = valid_kin[valid_kin["traj_id"].isin(keep_ids)].copy()

    print(f"[Stage 3] Resampling {len(passages_meta)} valid passages to uniform 1-minute grid...")
    resampled_tracks = {}
    for tid, grp in pts_valid.groupby("traj_id"):
        grp = grp.sort_values("ts").reset_index(drop=True)
        t_sec = (grp["ts"] - grp["ts"].iloc[0]).dt.total_seconds().to_numpy()
        dur_s = t_sec[-1]
        if dur_s < 900:
            continue
        grid_s = np.arange(0.0, dur_s + 1.0, 60.0)
        if len(grid_s) < 12:
            continue

        x_raw, y_raw = latlon_to_xy_km(grp["latitude"].to_numpy(), grp["longitude"].to_numpy())
        sog_raw = grp["sog"].to_numpy()

        x_g = np.interp(grid_s, t_sec, x_raw)
        y_g = np.interp(grid_s, t_sec, y_raw)
        sog_g = np.interp(grid_s, t_sec, sog_raw)
        lat_g, lon_g = xy_km_to_latlon(x_g, y_g)

        dx = np.gradient(x_g)
        dy = np.gradient(y_g)
        cog_g = np.degrees(np.arctan2(dx, dy)) % 360.0

        idx_right = np.clip(np.searchsorted(t_sec, grid_s), 0, len(t_sec) - 1)
        idx_left = np.clip(idx_right - 1, 0, len(t_sec) - 1)
        nearest_gap = np.minimum(np.abs(grid_s - t_sec[idx_right]), np.abs(grid_s - t_sec[idx_left]))
        local_span = t_sec[idx_right] - t_sec[idx_left]

        ts_grid = grp["ts"].iloc[0] + pd.to_timedelta(grid_s, unit="s")

        resampled_tracks[int(tid)] = pd.DataFrame({
            "traj_id": int(tid),
            "mmsi": int(grp["mmsi"].iloc[0]),
            "ts": ts_grid,
            "t_min": grid_s / 60.0,
            "lat": lat_g,
            "lon": lon_g,
            "x_km": x_g,
            "y_km": y_g,
            "sog": sog_g,
            "cog": cog_g,
            "dist_gate_km": dist_to_breakwater_km(lat_g, lon_g),
            "ais_gap_sec": local_span,
            "nearest_raw_sec": nearest_gap,
        })

    # Neighbor cargo traffic density within 3 km and +/- 2 min (unit-safe across pandas 2.x/3.x)
    all_pts_list = []
    for tid, tr in resampled_tracks.items():
        sub = tr[["traj_id", "mmsi", "ts", "x_km", "y_km"]].copy()
        sub["t_bin"] = (sub["ts"].astype("datetime64[s]").astype("int64") // 120)
        all_pts_list.append(sub)
    all_pts = pd.concat(all_pts_list, ignore_index=True)

    neighbor_counts = np.zeros(len(all_pts), dtype=np.int32)
    for tb, idxs in all_pts.groupby("t_bin").groups.items():
        if len(idxs) <= 1:
            continue
        arr_idx = np.asarray(idxs)
        xy = all_pts.loc[arr_idx, ["x_km", "y_km"]].to_numpy()
        mmsis = all_pts.loc[arr_idx, "mmsi"].to_numpy()
        tree = cKDTree(xy)
        pairs = tree.query_ball_point(xy, r=3.0)
        for k_i, nbrs in enumerate(pairs):
            my_mmsi = mmsis[k_i]
            neighbor_counts[arr_idx[k_i]] = len({int(mmsis[j]) for j in nbrs if mmsis[j] != my_mmsi})

    all_pts["neighbor_count"] = neighbor_counts
    for tid, grp in all_pts.groupby("traj_id"):
        resampled_tracks[int(tid)]["neighbor_count"] = grp["neighbor_count"].to_numpy()

    passages_meta = passages_meta[passages_meta["traj_id"].isin(resampled_tracks.keys())].copy().reset_index(drop=True)

    # Strict Temporal & Vessel-Disjoint Split
    t_split = pd.Timestamp("2024-10-21 00:00:00")
    early = passages_meta[passages_meta["t_start"] < t_split].copy()
    late = passages_meta[passages_meta["t_start"] >= t_split].copy()

    early_mmsis = np.array(sorted(early["mmsi"].unique()))
    rng = np.random.RandomState(SEED)
    rng.shuffle(early_mmsis)
    n_e = len(early_mmsis)
    train_mmsis = set(early_mmsis[: int(0.65 * n_e)])
    val_mmsis = set(early_mmsis[int(0.65 * n_e) : int(0.80 * n_e)])
    test_mmsis = set(early_mmsis[int(0.80 * n_e) :])
    late_unseen_mmsis = set(late["mmsi"].unique()) - set(early["mmsi"].unique())

    def assign_split(row):
        if row["t_start"] < t_split:
            if row["mmsi"] in train_mmsis:
                return "train"
            elif row["mmsi"] in val_mmsis:
                return "val"
            else:
                return "test_clean"
        else:
            return "future_unseen" if row["mmsi"] in late_unseen_mmsis else "future_seen"

    passages_meta["split"] = passages_meta.apply(assign_split, axis=1)
    audit["splits"] = passages_meta.groupby("split").agg(
        passages=("traj_id", "size"),
        vessels=("mmsi", "nunique"),
        inbound=("direction", lambda s: int((s == "Inbound").sum())),
        outbound=("direction", lambda s: int((s == "Outbound").sum())),
    ).to_dict(orient="index")

    print(f"Done loading & resampling in {time.time() - t0:.1f}s.")
    return audit, passages_meta, resampled_tracks


# ---------------------------------------------------------------------------
# DIRECTIONAL SHIPPING LANE CENTERLINES & SEGMENT CONTEXT MODEL (TRAIN ONLY)
# ---------------------------------------------------------------------------

class PortApproachContextModel:
    """
    Learns typical shipping corridor centerlines and port-approach segment distributions
    strictly from training trajectories (zero data leakage):
      1. Clusters Inbound and Outbound training trajectories into main approach lanes
         (West TSS, South TSS, Eastern/Coastal) using fixed 25-point arc-length resampling
         + K-Means, producing smooth directional centerline polylines with median speed & bearing!
      2. Also maintains directional spatial k-NN clouds for local expected speed (median & IQR)
         at any (x, y) coordinate so inner-harbor vs. offshore speed norms are spatially sharp.
      3. Computes segment-level robust norms (median & MAD) across the 8 port-approach segments
         (4 radial approach zones x Inbound/Outbound).
    """

    def __init__(self, n_lanes_per_dir=4, n_ctrl_pts=30):
        self.n_lanes_per_dir = n_lanes_per_dir
        self.n_ctrl_pts = n_ctrl_pts
        self.centerlines = {}      # dir_bin -> list of dicts {xy, lat, lon, sog, cog, n_tracks}
        self.cl_trees = {}         # dir_bin -> cKDTree of combined centerline waypoints
        self.cl_meta = {}          # dir_bin -> (xy, cog, sog, lane_id)
        self.global_cl_tree = None
        self.ref_trees = {}        # dir_bin -> spatial k-NN of clean underway train points
        self.ref_sog = {}
        self.ref_cog = {}
        self.seg_stats = {}

    def _get_direction_bin(self, cog_arr, dist_gate_arr):
        """
        Physically exact Inbound vs. Outbound classification using radial velocity
        toward/away from the San Pedro Bay breakwater gates (Angel's/Queen's Gate),
        eliminating compass-wrap errors in the westbound TSS lane (COG ~ 270-300 deg).
          0 = Inbound (dist_to_gate decreasing: radial rate <= 0)
          1 = Outbound (dist_to_gate increasing: radial rate > 0)
        """
        d = np.asarray(dist_gate_arr, dtype=np.float64)
        # Smooth radial derivative over a 5-min window to ignore minor wave/maneuver jitter
        if len(d) >= 5:
            kernel = np.ones(5) / 5.0
            d_smooth = np.convolve(np.pad(d, (2, 2), mode="edge"), kernel, mode="valid")
        else:
            d_smooth = d
        dr_dt = np.gradient(d_smooth)
        return np.where(dr_dt <= 0.0, 0, 1)

    def _resample_fixed(self, tr: pd.DataFrame, k_pts: int):
        x = tr["x_km"].to_numpy()
        y = tr["y_km"].to_numpy()
        sog = tr["sog"].to_numpy()
        s = np.cumsum(np.sqrt(np.diff(x, prepend=x[0])**2 + np.diff(y, prepend=y[0])**2))
        if s[-1] < 1e-3:
            return None
        s_norm = s / s[-1]
        grid = np.linspace(0.0, 1.0, k_pts)
        xr = np.interp(grid, s_norm, x)
        yr = np.interp(grid, s_norm, y)
        sr = np.interp(grid, s_norm, sog)
        return xr, yr, sr

    def fit(self, train_tracks_dict, passages_meta):
        meta_dir = passages_meta.set_index("traj_id")["direction"].to_dict()
        all_cl_xy = []

        for dbin, d_str in [(0, "Inbound"), (1, "Outbound")]:
            # Collect directional tracks for centerline extraction
            vec_list = []
            xr_list, yr_list, sr_list = [], [], []
            raw_pts_list = []

            for tid, tr in train_tracks_dict.items():
                if meta_dir.get(tid) != d_str:
                    continue
                core = tr[tr["sog"] >= 2.0]
                if len(core) >= 8:
                    raw_pts_list.append(core)
                res = self._resample_fixed(tr, self.n_ctrl_pts)
                if res is not None:
                    xr, yr, sr = res
                    # Vector of (x, y) for K-Means lane clustering
                    vec_list.append(np.concatenate([xr, yr]))
                    xr_list.append(xr)
                    yr_list.append(yr)
                    sr_list.append(sr)

            V = np.vstack(vec_list)
            X_mat = np.vstack(xr_list)
            Y_mat = np.vstack(yr_list)
            S_mat = np.vstack(sr_list)

            km = KMeans(n_clusters=self.n_lanes_per_dir, random_state=SEED, n_init=20).fit(V)
            lanes = []
            cl_xy_all, cl_cog_all, cl_sog_all, cl_lid_all = [], [], [], []

            for cid in range(self.n_lanes_per_dir):
                m = (km.labels_ == cid)
                if np.sum(m) < 4:
                    continue
                # Robust median centerline polyline (densified to 120 waypoints along lane)
                mx = np.median(X_mat[m], axis=0)
                my = np.median(Y_mat[m], axis=0)
                ms = np.median(S_mat[m], axis=0)

                t_old = np.linspace(0, 1, self.n_ctrl_pts)
                t_dense = np.linspace(0, 1, 120)
                dx_d = np.interp(t_dense, t_old, mx)
                dy_d = np.interp(t_dense, t_old, my)
                ds_d = np.interp(t_dense, t_old, ms)
                dlat, dlon = xy_km_to_latlon(dx_d, dy_d)
                dcog = np.degrees(np.arctan2(np.gradient(dx_d), np.gradient(dy_d))) % 360.0

                xy_lane = np.column_stack([dx_d, dy_d])
                lanes.append({
                    "lane_id": int(cid),
                    "direction": d_str,
                    "n_tracks": int(np.sum(m)),
                    "xy": xy_lane,
                    "lat": dlat,
                    "lon": dlon,
                    "sog": ds_d,
                    "cog": dcog,
                })
                cl_xy_all.append(xy_lane)
                cl_cog_all.append(dcog)
                cl_sog_all.append(ds_d)
                cl_lid_all.append(np.full(len(xy_lane), cid, dtype=np.int32))
                all_cl_xy.append(xy_lane)

            self.centerlines[dbin] = lanes
            comb_xy = np.vstack(cl_xy_all)
            self.cl_trees[dbin] = cKDTree(comb_xy)
            self.cl_meta[dbin] = (
                comb_xy,
                np.concatenate(cl_cog_all),
                np.concatenate(cl_sog_all),
                np.concatenate(cl_lid_all),
            )

            # Build spatial k-NN cloud from ALL underway points in this direction (no offshore dropout!)
            dfd = pd.concat(raw_pts_list, ignore_index=True)
            self.ref_trees[dbin] = cKDTree(dfd[["x_km", "y_km"]].to_numpy())
            self.ref_sog[dbin] = dfd["sog"].to_numpy()
            self.ref_cog[dbin] = dfd["cog"].to_numpy()

        self.global_cl_tree = cKDTree(np.vstack(all_cl_xy))

        # Fit segment-level robust norms strictly on underway Train points
        train_enr = [self.enrich_track(tr, is_fit=True) for tr in train_tracks_dict.values()]
        df_tr = pd.concat(train_enr, ignore_index=True)
        df_tr_u = df_tr[df_tr["sog"] >= 1.5].copy()

        cols = ["d_route_km", "sog", "local_sog_diff", "cog_align_err", "abs_rot", "abs_acc"]
        for sid, grp in df_tr_u.groupby("segment_id"):
            st = {}
            for col in cols:
                med = float(np.median(grp[col]))
                iqr = float(np.percentile(grp[col], 75) - np.percentile(grp[col], 25))
                min_mad = 0.20 if col == "d_route_km" else (0.75 if col == "sog" else (0.55 if col == "local_sog_diff" else 0.25))
                mad = max(iqr / 1.349, min_mad)
                st[col] = {
                    "med": med,
                    "mad": mad,
                    "iqr": iqr,
                    "q05": float(np.percentile(grp[col], 5)),
                    "q95": float(np.percentile(grp[col], 95)),
                    "n": int(len(grp)),
                }
            self.seg_stats[int(sid)] = st
        return self

    def enrich_track(self, tr: pd.DataFrame, is_fit=False):
        df = tr.copy()
        xy = df[["x_km", "y_km"]].to_numpy()
        cog = df["cog"].to_numpy()
        sog = df["sog"].to_numpy()
        dist_gate = df["dist_gate_km"].to_numpy()

        zone = assign_approach_zone(dist_gate)
        dbin = self._get_direction_bin(cog, dist_gate)
        seg_id = zone * 2 + dbin

        rot = np.zeros(len(df), dtype=np.float64)
        rot[1:] = angular_diff_deg(cog[1:], cog[:-1])
        acc = np.zeros(len(df), dtype=np.float64)
        acc[1:] = sog[1:] - sog[:-1]

        # Global distance to ANY centerline (context-agnostic)
        d_global, _ = self.global_cl_tree.query(xy, k=1)

        # Directional centerline cross-track distance & local spatial speed/course profile
        d_route = np.zeros(len(df), dtype=np.float64)
        cog_align_err = np.zeros(len(df), dtype=np.float64)
        local_exp_sog = np.zeros(len(df), dtype=np.float64)
        local_sog_iqr = np.zeros(len(df), dtype=np.float64)

        for d_val in [0, 1]:
            mask = (dbin == d_val)
            if not np.any(mask):
                continue
            dq, iq = self.cl_trees[d_val].query(xy[mask], k=1)
            d_route[mask] = dq
            cl_cog = self.cl_meta[d_val][1][iq]
            cog_align_err[mask] = np.abs(angular_diff_deg(cog[mask], cl_cog))

            # Local spatial k-NN speed norm (k=35 nearest historical underway points in same direction)
            _, r_iq = self.ref_trees[d_val].query(xy[mask], k=35)
            nbr_sogs = self.ref_sog[d_val][r_iq]
            local_exp_sog[mask] = np.median(nbr_sogs, axis=1)
            q75 = np.percentile(nbr_sogs, 75, axis=1)
            q25 = np.percentile(nbr_sogs, 25, axis=1)
            local_sog_iqr[mask] = np.maximum((q75 - q25) / 1.349, 0.85)

        df["zone"] = zone
        df["dir_bin"] = dbin
        df["segment_id"] = seg_id
        df["d_global_km"] = d_global
        df["d_route_km"] = d_route
        df["local_exp_sog"] = local_exp_sog
        df["local_sog_diff"] = sog - local_exp_sog
        df["local_sog_z"] = (sog - local_exp_sog) / local_sog_iqr
        df["cog_align_err"] = cog_align_err
        df["abs_rot"] = np.abs(rot)
        df["abs_acc"] = np.abs(acc)

        if not is_fit:
            z_route = np.zeros(len(df))
            z_sog = np.zeros(len(df))
            z_cog = np.zeros(len(df))
            z_rot = np.zeros(len(df))
            z_acc = np.zeros(len(df))

            for sid in np.unique(seg_id):
                m = (seg_id == sid)
                st = self.seg_stats.get(int(sid), self.seg_stats[0])
                z_route[m] = np.maximum(0.0, (d_route[m] - st["d_route_km"]["med"]) / st["d_route_km"]["mad"])
                z_sog[m] = (sog[m] - st["sog"]["med"]) / st["sog"]["mad"]
                z_cog[m] = np.maximum(0.0, (cog_align_err[m] - st["cog_align_err"]["med"]) / st["cog_align_err"]["mad"])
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


# ---------------------------------------------------------------------------
# SLIDING-WINDOW FEATURE TABLE (5-MIN WINDOWS, 1-MIN STRIDE)
# ---------------------------------------------------------------------------

GLOBAL_FEATURES = [
    "g_d_route_mean",
    "g_d_route_max",
    "g_sog_mean",
    "g_sog_std",
    "g_sog_min",
    "g_sog_max",
    "g_rot_mean",
    "g_rot_max",
    "g_acc_max",
    "g_low_speed_frac",
    "g_neighbor_mean",
]

CONTEXT_FEATURES = [
    "c_z_route_mean",
    "c_z_route_max",
    "c_z_local_sog_mean",
    "c_z_local_sog_abs_mean",
    "c_z_local_sog_abs_max",
    "c_z_sog_seg_mean",
    "c_z_cog_mean",
    "c_z_cog_max",
    "c_z_rot_mean",
    "c_z_rot_max",
    "c_z_acc_max",
    "c_low_speed_outer",
    "c_neighbor_mean",
]


def extract_windows_from_track(
    df_enriched: pd.DataFrame,
    window_size=5,
    label_array=None,
    anomaly_type="normal",
    severity="none",
    sample_id=None,
):
    n = len(df_enriched)
    if n < window_size:
        return pd.DataFrame()

    rows = []
    d_glob = df_enriched["d_global_km"].to_numpy()
    d_route_raw = df_enriched["d_route_km"].to_numpy()
    sog = df_enriched["sog"].to_numpy()
    rot = df_enriched["abs_rot"].to_numpy()
    acc = df_enriched["abs_acc"].to_numpy()
    nbr = df_enriched["neighbor_count"].to_numpy()
    zone = df_enriched["zone"].to_numpy()
    seg = df_enriched["segment_id"].to_numpy()
    gap = df_enriched["ais_gap_sec"].to_numpy()
    lat = df_enriched["lat"].to_numpy()
    lon = df_enriched["lon"].to_numpy()
    t_min = df_enriched["t_min"].to_numpy()
    ts = df_enriched["ts"].to_numpy()

    zr = df_enriched["z_route_seg"].to_numpy()
    zs = df_enriched["z_sog_seg"].to_numpy()
    zls_s = df_enriched["z_local_sog_signed"].to_numpy()
    zls_a = df_enriched["z_local_sog_abs"].to_numpy()
    zc = df_enriched["z_cog_seg"].to_numpy()
    zrot = df_enriched["z_rot_seg"].to_numpy()
    zacc = df_enriched["z_acc_seg"].to_numpy()

    tid = int(df_enriched["traj_id"].iloc[0])
    mmsi = int(df_enriched["mmsi"].iloc[0])
    sid_str = sample_id if sample_id is not None else f"{tid}_normal"

    for end_i in range(window_size - 1, n):
        st_i = end_i - window_size + 1
        sl = slice(st_i, end_i + 1)

        y_win = int(np.sum(label_array[sl]) >= 2) if label_array is not None else 0
        low_spd_all = float(np.mean(sog[sl] < 2.5))
        low_spd_outer = float(np.mean((sog[sl] < 3.5) & (zone[sl] >= 2)))

        rows.append({
            "sample_id": sid_str,
            "traj_id": tid,
            "mmsi": mmsi,
            "t_min": float(t_min[end_i]),
            "ts": ts[end_i],
            "lat": float(lat[end_i]),
            "lon": float(lon[end_i]),
            "zone": int(zone[end_i]),
            "segment_id": int(seg[end_i]),
            "ais_gap_max_sec": float(np.max(gap[sl])),
            "raw_d_route_km": float(np.mean(d_route_raw[sl])),
            "raw_sog_mean": float(np.mean(sog[sl])),
            "label": y_win,
            "anomaly_type": anomaly_type,
            "severity": severity,
            # Global features
            "g_d_route_mean": float(np.mean(d_glob[sl])),
            "g_d_route_max": float(np.max(d_glob[sl])),
            "g_sog_mean": float(np.mean(sog[sl])),
            "g_sog_std": float(np.std(sog[sl])),
            "g_sog_min": float(np.min(sog[sl])),
            "g_sog_max": float(np.max(sog[sl])),
            "g_rot_mean": float(np.mean(rot[sl])),
            "g_rot_max": float(np.max(rot[sl])),
            "g_acc_max": float(np.max(acc[sl])),
            "g_low_speed_frac": low_spd_all,
            "g_neighbor_mean": float(np.mean(nbr[sl])),
            # Segment-contextual features
            "c_z_route_mean": float(np.mean(zr[sl])),
            "c_z_route_max": float(np.max(zr[sl])),
            "c_z_local_sog_mean": float(np.mean(zls_s[sl])),
            "c_z_local_sog_abs_mean": float(np.mean(zls_a[sl])),
            "c_z_local_sog_abs_max": float(np.max(zls_a[sl])),
            "c_z_sog_seg_mean": float(np.mean(zs[sl])),
            "c_z_cog_mean": float(np.mean(zc[sl])),
            "c_z_cog_max": float(np.max(zc[sl])),
            "c_z_rot_mean": float(np.mean(zrot[sl])),
            "c_z_rot_max": float(np.max(zrot[sl])),
            "c_z_acc_max": float(np.max(zacc[sl])),
            "c_low_speed_outer": low_spd_outer,
            "c_neighbor_mean": float(np.mean(nbr[sl])),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# STAGE 5: CONTROLLED PERTURBATION INJECTOR (4 TYPES x 3 SEVERITIES)
# ---------------------------------------------------------------------------

def inject_perturbation(tr_raw: pd.DataFrame, anomaly_type: str, severity: str, rng: np.random.RandomState):
    df = tr_raw.copy().reset_index(drop=True)
    n = len(df)
    if n < 30:
        return None, None, None

    x = df["x_km"].to_numpy().copy()
    y = df["y_km"].to_numpy().copy()
    sog = df["sog"].to_numpy().copy()
    cog = df["cog"].to_numpy().copy()
    dist_g = df["dist_gate_km"].to_numpy()
    zones = assign_approach_zone(dist_g)
    labels = np.zeros(n, dtype=np.int32)
    dur = rng.randint(15, min(25, max(16, n // 3)))

    if anomaly_type == "route_deviation":
        offsets = {"mild": 1.0, "moderate": 1.8, "severe": 2.8}
        amp_km = offsets[severity]
        start_i = rng.randint(6, max(7, n - dur - 5))
        end_i = min(n - 3, start_i + dur)
        side = rng.choice([-1.0, 1.0])
        L = end_i - start_i
        t_env = np.linspace(0.0, 1.0, L)
        env = 0.5 * (1.0 - np.cos(2.0 * np.pi * t_env))
        mean_cog_rad = np.radians(cog[start_i:end_i])
        x[start_i:end_i] += amp_km * env * (np.cos(mean_cog_rad) * side)
        y[start_i:end_i] += amp_km * env * (-np.sin(mean_cog_rad) * side)
        labels[start_i:end_i] = (env >= 0.30).astype(np.int32)
        onset_idx = start_i + int(np.argmax(env >= 0.30))

    elif anomaly_type == "speed_drop":
        cand_idxs = np.where((zones >= 2) & (sog >= 7.0))[0]
        if len(cand_idxs) < 12:
            return None, None, None
        valid_starts = [i for i in cand_idxs if i + 12 < n and np.mean(zones[i : i + 12] >= 2) > 0.7]
        if not valid_starts:
            return None, None, None
        start_i = int(rng.choice(valid_starts))
        end_i = min(n - 2, start_i + min(dur, 18))
        drops = {"mild": 3.5, "moderate": 5.2, "severe": 7.0}
        drop_kn = drops[severity]
        L = end_i - start_i
        env = np.sin(np.pi * np.linspace(0.0, 1.0, L))
        sog[start_i:end_i] = np.maximum(1.2, sog[start_i:end_i] - drop_kn * env)
        labels[start_i:end_i] = (env >= 0.40).astype(np.int32)
        onset_idx = start_i + int(np.argmax(env >= 0.40))

    elif anomaly_type == "inner_overspeed":
        cand_idxs = np.where((zones <= 1) & (sog <= 7.5))[0]
        if len(cand_idxs) < 10:
            return None, None, None
        valid_starts = [i for i in cand_idxs if i + 10 < n and np.mean(zones[i : i + 10] <= 1) > 0.65]
        if not valid_starts:
            return None, None, None
        start_i = int(rng.choice(valid_starts))
        end_i = min(n - 2, start_i + min(dur, 14))
        boosts = {"mild": 3.5, "moderate": 5.2, "severe": 7.0}
        boost_kn = boosts[severity]
        L = end_i - start_i
        env = np.sin(np.pi * np.linspace(0.0, 1.0, L))
        sog[start_i:end_i] = np.minimum(18.0, sog[start_i:end_i] + boost_kn * env)
        labels[start_i:end_i] = (env >= 0.40).astype(np.int32)
        onset_idx = start_i + int(np.argmax(env >= 0.40))

    elif anomaly_type == "loitering":
        cand_idxs = np.where((zones >= 2) & (sog >= 6.5))[0]
        if len(cand_idxs) < 12:
            return None, None, None
        valid_starts = [i for i in cand_idxs if i + 14 < n and np.mean(zones[i : i + 14] >= 2) > 0.7]
        if not valid_starts:
            return None, None, None
        start_i = int(rng.choice(valid_starts))
        end_i = min(n - 2, start_i + min(dur, 18))
        L = end_i - start_i
        drift_sog = {"mild": 2.2, "moderate": 1.3, "severe": 0.6}[severity]
        turn_amp = {"mild": 25.0, "moderate": 45.0, "severe": 75.0}[severity]
        sog[start_i:end_i] = np.maximum(0.4, drift_sog + rng.normal(0, 0.2, size=L))
        theta = np.linspace(0, 2.0 * np.pi, L)
        rad_km = {"mild": 0.25, "moderate": 0.35, "severe": 0.45}[severity]
        x[start_i:end_i] = x[start_i] + rad_km * (np.cos(theta) - 1.0)
        y[start_i:end_i] = y[start_i] + rad_km * np.sin(theta)
        df = df.iloc[:end_i].copy()
        x = x[: len(df)]
        y = y[: len(df)]
        sog = sog[: len(df)]
        labels = labels[: len(df)]
        labels[start_i:end_i] = 1
        onset_idx = start_i
    else:
        raise ValueError(anomaly_type)

    lat_new, lon_new = xy_km_to_latlon(x, y)
    dx = np.gradient(x)
    dy = np.gradient(y)
    cog_new = np.degrees(np.arctan2(dx, dy)) % 360.0
    if anomaly_type == "loitering":
        L_eff = end_i - start_i
        cog_new[start_i:end_i] = (cog_new[start_i:end_i] + turn_amp * np.sin(np.linspace(0, 4 * np.pi, L_eff))) % 360.0

    df["x_km"] = x
    df["y_km"] = y
    df["lat"] = lat_new
    df["lon"] = lon_new
    df["sog"] = sog
    df["cog"] = cog_new
    df["dist_gate_km"] = dist_to_breakwater_km(lat_new, lon_new)
    return df, labels, float(df["t_min"].iloc[onset_idx])


# ---------------------------------------------------------------------------
# STAGE 4: MODELS (GST, G-IF, SC-IF, C-LSTM-AE)
# ---------------------------------------------------------------------------

class GlobalStatThresholdModel:
    def __init__(self):
        self.med = None
        self.scale = None

    def fit(self, X):
        self.med = np.median(X, axis=0)
        q75 = np.percentile(X, 75, axis=0)
        q25 = np.percentile(X, 25, axis=0)
        self.scale = np.maximum((q75 - q25) / 1.349, 1e-3)
        return self

    def score(self, X):
        z = np.clip(np.abs((X - self.med) / self.scale), 0.0, 20.0)
        return np.sqrt(np.mean(z ** 2, axis=1))


class ContextualLSTMAutoencoder(nn.Module):
    def __init__(self, in_dim, hidden_dim=24):
        super().__init__()
        self.enc = nn.LSTM(in_dim, hidden_dim, batch_first=True)
        self.dec = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.out = nn.Linear(hidden_dim, in_dim)

    def forward(self, x):
        _, (h, _) = self.enc(x)
        h_rep = h[-1].unsqueeze(1).repeat(1, x.size(1), 1)
        dec_out, _ = self.dec(h_rep)
        return self.out(dec_out)


def build_sequence_tensors(df_windows: pd.DataFrame, feat_cols, seq_len=5, scaler=None):
    X_raw = df_windows[feat_cols].to_numpy(dtype=np.float32)
    if scaler is None:
        med = np.median(X_raw, axis=0)
        iqr = np.percentile(X_raw, 75, axis=0) - np.percentile(X_raw, 25, axis=0)
        scale = np.maximum(iqr / 1.349, 1e-3)
        scaler = (med, scale)
    else:
        med, scale = scaler
    X_norm = np.clip((X_raw - med) / scale, -10.0, 10.0)

    seqs = np.zeros((len(df_windows), seq_len, len(feat_cols)), dtype=np.float32)
    for sid, idxs in df_windows.groupby("sample_id", sort=False).groups.items():
        arr_i = np.asarray(idxs)
        sub = X_norm[arr_i]
        for k in range(len(arr_i)):
            st = max(0, k - seq_len + 1)
            chunk = sub[st : k + 1]
            if len(chunk) < seq_len:
                pad = np.repeat(chunk[:1], seq_len - len(chunk), axis=0)
                chunk = np.vstack([pad, chunk])
            seqs[arr_i[k]] = chunk
    return seqs, scaler


LAST_LSTM_TIMING = {}


def train_and_score_lstm_ae(df_train, df_val, df_test, df_future, feat_cols):
    import time as _t
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Training LSTM Autoencoder ({len(feat_cols)}d) on {device}...")
    X_tr_seq, scaler = build_sequence_tensors(df_train, feat_cols, seq_len=5, scaler=None)
    X_va_seq, _ = build_sequence_tensors(df_val, feat_cols, seq_len=5, scaler=scaler)
    X_te_seq, _ = build_sequence_tensors(df_test, feat_cols, seq_len=5, scaler=scaler)
    X_fu_seq, _ = build_sequence_tensors(df_future, feat_cols, seq_len=5, scaler=scaler)

    model = ContextualLSTMAutoencoder(len(feat_cols), hidden_dim=24).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    t_tr0 = _t.perf_counter()
    dl = DataLoader(TensorDataset(torch.from_numpy(X_tr_seq)), batch_size=256, shuffle=True)
    model.train()
    for _ in range(14):
        for (bx,) in dl:
            bx = bx.to(device)
            opt.zero_grad()
            loss = loss_fn(model(bx), bx)
            loss.backward()
            opt.step()
    tr_sec = _t.perf_counter() - t_tr0

    def score_seq(X_seq):
        model.eval()
        scores = []
        with torch.no_grad():
            for i in range(0, len(X_seq), 1024):
                bx = torch.from_numpy(X_seq[i : i + 1024]).to(device)
                err = torch.mean((model(bx) - bx) ** 2, dim=(1, 2)).cpu().numpy()
                scores.append(err)
        return np.concatenate(scores)

    sc_tr = score_seq(X_tr_seq)
    sc_va = score_seq(X_va_seq)
    t_inf0 = _t.perf_counter()
    sc_te = score_seq(X_te_seq)
    inf_ms = 1000.0 * (_t.perf_counter() - t_inf0) / len(X_te_seq)
    sc_fu = score_seq(X_fu_seq)
    LAST_LSTM_TIMING.clear()
    LAST_LSTM_TIMING.update({"train_sec": round(tr_sec, 4), "infer_ms_per_win": round(inf_ms, 5), "device": str(device)})
    return sc_tr, sc_va, sc_te, sc_fu


# ---------------------------------------------------------------------------
# EVALUATION HELPERS
# ---------------------------------------------------------------------------

def select_val_threshold(scores_val, labels_val, target_fpr=0.025, clean_mask=None):
    if clean_mask is not None:
        clean_scores = scores_val[np.asarray(clean_mask, dtype=bool)]
    else:
        clean_scores = scores_val[labels_val == 0]
    thr_fpr = float(np.percentile(clean_scores, 100.0 * (1.0 - target_fpr)))
    prec, rec, thrs = precision_recall_curve(labels_val, scores_val)
    f1s = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-9)
    thr_f1 = float(thrs[int(np.argmax(f1s))])
    return thr_fpr, thr_f1


def evaluate_predictions(df_eval: pd.DataFrame, score_col: str, thr: float, onset_map: dict):
    y_true = df_eval["label"].to_numpy()
    scores = df_eval[score_col].to_numpy()
    y_pred = (scores >= thr).astype(np.int32)

    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    pr_auc = float(average_precision_score(y_true, scores)) if len(np.unique(y_true)) > 1 else np.nan
    roc_auc = float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) > 1 else np.nan

    clean_df = df_eval[df_eval["anomaly_type"] == "normal"]
    clean_preds = (clean_df[score_col].to_numpy() >= thr).astype(np.int32)
    fpr_win = float(np.mean(clean_preds)) * 100.0

    fa_passages = 0
    n_clean_passages = 0
    for sid, grp in clean_df.groupby("sample_id"):
        n_clean_passages += 1
        p_arr = (grp[score_col].to_numpy() >= thr).astype(np.int32)
        if len(p_arr) >= 2 and np.any((p_arr[:-1] == 1) & (p_arr[1:] == 1)):
            fa_passages += 1
    fa_per_passage = float(fa_passages) / max(1, n_clean_passages)

    pert_df = df_eval[df_eval["anomaly_type"] != "normal"]
    latencies = []
    events_detected = 0
    total_events = 0
    for sid, grp in pert_df.groupby("sample_id"):
        total_events += 1
        onset_t = onset_map.get(sid, None)
        if onset_t is None:
            continue
        ev_rows = grp[(grp["label"] == 1) & (grp[score_col] >= thr)]
        if len(ev_rows) > 0:
            events_detected += 1
            latencies.append(max(0.0, float(ev_rows["t_min"].iloc[0]) - onset_t))

    event_recall = 100.0 * events_detected / max(1, total_events)
    med_latency = float(np.median(latencies)) if latencies else np.nan
    mean_latency = float(np.mean(latencies)) if latencies else np.nan

    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "fpr_window_pct": round(fpr_win, 2),
        "fa_passage_rate": round(fa_per_passage, 4),
        "event_recall_pct": round(event_recall, 2),
        "median_latency_min": round(med_latency, 2) if not np.isnan(med_latency) else None,
        "mean_latency_min": round(mean_latency, 2) if not np.isnan(mean_latency) else None,
    }


def build_perturbed_dataset(track_ids, resampled_tracks, ctx_model: PortApproachContextModel, rng_seed=100):
    rng = np.random.RandomState(rng_seed)
    window_frames = []
    onset_map = {}
    perturbed_tracks_store = {}

    for tid in track_ids:
        tr = resampled_tracks[tid]
        enr = ctx_model.enrich_track(tr, is_fit=False)
        sid = f"{tid}_normal"
        wf = extract_windows_from_track(enr, window_size=5, label_array=np.zeros(len(enr)), anomaly_type="normal", severity="none", sample_id=sid)
        if len(wf) > 0:
            window_frames.append(wf)

    atypes = ["route_deviation", "speed_drop", "inner_overspeed", "loitering"]
    severities = ["mild", "moderate", "severe"]

    for atype in atypes:
        for sev in severities:
            cand_ids = list(track_ids)
            rng.shuffle(cand_ids)
            count_ok = 0
            for tid in cand_ids:
                if count_ok >= 14:
                    break
                tr = resampled_tracks[tid]
                p_tr, p_lbl, onset_t = inject_perturbation(tr, atype, sev, rng)
                if p_tr is None:
                    continue
                enr = ctx_model.enrich_track(p_tr, is_fit=False)
                sid = f"{tid}_{atype}_{sev}"
                wf = extract_windows_from_track(enr, window_size=5, label_array=p_lbl, anomaly_type=atype, severity=sev, sample_id=sid)
                if len(wf) > 0 and wf["label"].sum() >= 3:
                    window_frames.append(wf)
                    onset_map[sid] = onset_t
                    if count_ok < 2:
                        perturbed_tracks_store[sid] = enr
                    count_ok += 1

    return pd.concat(window_frames, ignore_index=True), onset_map, perturbed_tracks_store


def main():
    audit, passages_meta, resampled_tracks = load_and_preprocess_ais()

    train_ids = passages_meta[passages_meta["split"] == "train"]["traj_id"].tolist()
    val_ids = passages_meta[passages_meta["split"] == "val"]["traj_id"].tolist()
    test_ids = passages_meta[passages_meta["split"] == "test_clean"]["traj_id"].tolist()
    future_unseen_ids = passages_meta[passages_meta["split"] == "future_unseen"]["traj_id"].tolist()

    print("\n[Stage 3] Fitting Directional Lane Centerline & Segment Context Model on Train...")
    train_tracks = {tid: resampled_tracks[tid] for tid in train_ids}
    ctx_model = PortApproachContextModel(n_lanes_per_dir=5, n_ctrl_pts=30).fit(train_tracks, passages_meta)

    # Save centerlines for Map Figure 1 & 2!
    cl_rows = []
    for dbin, lanes in ctx_model.centerlines.items():
        for ln in lanes:
            for k in range(len(ln["lat"])):
                cl_rows.append({
                    "direction": ln["direction"],
                    "lane_id": ln["lane_id"],
                    "n_tracks": ln["n_tracks"],
                    "lat": ln["lat"][k],
                    "lon": ln["lon"][k],
                    "sog_med": ln["sog"][k],
                })
    pd.DataFrame(cl_rows).to_csv(os.path.join(OUT_DIR, "corridor_centerlines.csv"), index=False)

    # Save segment profile summary
    seg_rows = []
    zone_names = {
        0: "Z1: Inner Breakwater (<3.5 km)",
        1: "Z2: Pilot Boarding (3.5-8 km)",
        2: "Z3: Precautionary (8-16 km)",
        3: "Z4: Outer TSS (>=16 km)",
    }
    dir_names = {0: "Inbound", 1: "Outbound"}
    for sid, st in sorted(ctx_model.seg_stats.items()):
        seg_rows.append({
            "segment_id": sid,
            "zone": zone_names[sid // 2],
            "direction": dir_names[sid % 2],
            "n_points": st["sog"]["n"],
            "sog_med_kn": round(st["sog"]["med"], 2),
            "sog_iqr_kn": round(st["sog"]["iqr"], 2),
            "sog_q05_q95": f"[{st['sog']['q05']:.1f}, {st['sog']['q95']:.1f}]",
            "d_route_med_km": round(st["d_route_km"]["med"], 3),
            "d_route_q95_km": round(st["d_route_km"]["q95"], 3),
            "rot_q95_deg_min": round(st["abs_rot"]["q95"], 2),
        })
    df_seg = pd.DataFrame(seg_rows)
    df_seg.to_csv(os.path.join(OUT_DIR, "table_segment_profiles.csv"), index=False)
    print("\nLearned Port-Approach Segment Profiles (Train - Directional Centerlines):")
    print(df_seg.to_string(index=False))

    # Build sliding-window tables
    train_wf_list = []
    for tid in train_ids:
        enr = ctx_model.enrich_track(resampled_tracks[tid], is_fit=False)
        wf = extract_windows_from_track(enr, window_size=5, label_array=np.zeros(len(enr)), sample_id=f"{tid}_normal")
        if len(wf) > 0:
            train_wf_list.append(wf)
    df_train = pd.concat(train_wf_list, ignore_index=True)

    df_val, val_onsets, _ = build_perturbed_dataset(val_ids, resampled_tracks, ctx_model, rng_seed=101)
    df_test, test_onsets, test_pert_tracks = build_perturbed_dataset(test_ids, resampled_tracks, ctx_model, rng_seed=202)

    future_wf_list = []
    for tid in future_unseen_ids:
        enr = ctx_model.enrich_track(resampled_tracks[tid], is_fit=False)
        wf = extract_windows_from_track(enr, window_size=5, label_array=np.zeros(len(enr)), anomaly_type="real_unseen", sample_id=f"{tid}_real")
        if len(wf) > 0:
            future_wf_list.append(wf)
    df_future = pd.concat(future_wf_list, ignore_index=True)

    print(f"\nWindow counts -> Train: {len(df_train)}, Val: {len(df_val)} (pos={df_val['label'].sum()}), "
          f"Test: {len(df_test)} (pos={df_test['label'].sum()}), Future Unseen Real: {len(df_future)}")

    # Train 4 models strictly on Train
    X_tr_g = df_train[GLOBAL_FEATURES].to_numpy(dtype=np.float64)
    X_va_g = df_val[GLOBAL_FEATURES].to_numpy(dtype=np.float64)
    X_te_g = df_test[GLOBAL_FEATURES].to_numpy(dtype=np.float64)
    X_fu_g = df_future[GLOBAL_FEATURES].to_numpy(dtype=np.float64)

    X_tr_c = df_train[CONTEXT_FEATURES].to_numpy(dtype=np.float64)
    X_va_c = df_val[CONTEXT_FEATURES].to_numpy(dtype=np.float64)
    X_te_c = df_test[CONTEXT_FEATURES].to_numpy(dtype=np.float64)
    X_fu_c = df_future[CONTEXT_FEATURES].to_numpy(dtype=np.float64)

    import time as _time
    import sklearn as _sk
    runtime_bench = {
        "cpu_processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch_num_threads": int(torch.get_num_threads()),
        "sklearn_version": _sk.__version__,
        "pandas_version": pd.__version__,
        "torch_version": torch.__version__,
    }

    t0 = _time.perf_counter()
    m_gst = GlobalStatThresholdModel().fit(X_tr_g)
    gst_tr_s = _time.perf_counter() - t0
    df_val["score_GST"] = m_gst.score(X_va_g)
    t0 = _time.perf_counter()
    df_test["score_GST"] = m_gst.score(X_te_g)
    gst_inf_ms = 1000.0 * (_time.perf_counter() - t0) / len(X_te_g)
    df_future["score_GST"] = m_gst.score(X_fu_g)
    runtime_bench["GST"] = {"train_sec": round(gst_tr_s, 4), "infer_ms_per_win": round(gst_inf_ms, 5)}

    if_params = dict(n_estimators=250, max_samples=512, contamination="auto", random_state=SEED, n_jobs=-1)
    t0 = _time.perf_counter()
    m_gif = IsolationForest(**if_params).fit(X_tr_g)
    gif_tr_s = _time.perf_counter() - t0
    df_val["score_G_IF"] = -m_gif.decision_function(X_va_g)
    t0 = _time.perf_counter()
    df_test["score_G_IF"] = -m_gif.decision_function(X_te_g)
    gif_inf_ms = 1000.0 * (_time.perf_counter() - t0) / len(X_te_g)
    df_future["score_G_IF"] = -m_gif.decision_function(X_fu_g)
    runtime_bench["G-IF"] = {"train_sec": round(gif_tr_s, 4), "infer_ms_per_win": round(gif_inf_ms, 5)}

    t0 = _time.perf_counter()
    m_scif = IsolationForest(**if_params).fit(X_tr_c)
    scif_tr_s = _time.perf_counter() - t0
    df_val["score_SC_IF"] = -m_scif.decision_function(X_va_c)
    t0 = _time.perf_counter()
    df_test["score_SC_IF"] = -m_scif.decision_function(X_te_c)
    scif_inf_ms = 1000.0 * (_time.perf_counter() - t0) / len(X_te_c)
    df_future["score_SC_IF"] = -m_scif.decision_function(X_fu_c)
    runtime_bench["SC-IF"] = {"train_sec": round(scif_tr_s, 4), "infer_ms_per_win": round(scif_inf_ms, 5)}

    t0 = _time.perf_counter()
    _, va_ae, te_ae, fu_ae = train_and_score_lstm_ae(df_train, df_val, df_test, df_future, CONTEXT_FEATURES)
    ae_total_s = _time.perf_counter() - t0
    df_val["score_C_LSTM_AE"] = va_ae
    df_test["score_C_LSTM_AE"] = te_ae
    df_future["score_C_LSTM_AE"] = fu_ae
    runtime_bench["C-LSTM-AE"] = dict(LAST_LSTM_TIMING, total_train_and_score_sec=round(ae_total_s, 3))

    models_meta = [
        ("GST (Global Stat.)", "score_GST"),
        ("G-IF (Global IF)", "score_G_IF"),
        ("SC-IF (Segment-Contextual IF)", "score_SC_IF"),
        ("C-LSTM-AE (Contextual LSTM-AE)", "score_C_LSTM_AE"),
    ]

    thresholds = {}
    overall_rows = []
    by_type_rows = []
    by_sev_rows = []

    val_clean_mask = (df_val["anomaly_type"] == "normal").to_numpy()
    dedup_test_mask = ((df_test["anomaly_type"] == "normal") | (df_test["label"] == 1)).to_numpy()
    for m_name, scol in models_meta:
        thr_fpr, thr_f1 = select_val_threshold(df_val[scol].to_numpy(), df_val["label"].to_numpy(), target_fpr=0.025, clean_mask=val_clean_mask)
        thresholds[m_name] = {"thr_fpr_2p5": thr_fpr, "thr_val_f1": thr_f1}

        res_all = evaluate_predictions(df_test, scol, thr_fpr, test_onsets)
        res_all["model"] = m_name
        res_all["threshold_used"] = round(thr_fpr, 4)
        res_all["pr_auc_dedup"] = round(float(average_precision_score(df_test.loc[dedup_test_mask, "label"].to_numpy(), df_test.loc[dedup_test_mask, scol].to_numpy())), 4)
        overall_rows.append(res_all)

        for atype in ["route_deviation", "speed_drop", "inner_overspeed", "loitering"]:
            sub_df = df_test[df_test["anomaly_type"].isin(["normal", atype])].copy()
            r_t = evaluate_predictions(sub_df, scol, thr_fpr, test_onsets)
            r_t["model"] = m_name
            r_t["anomaly_type"] = atype
            by_type_rows.append(r_t)

        for sev in ["mild", "moderate", "severe"]:
            sub_df = df_test[df_test["anomaly_type"].isin(["normal"]) | (df_test["severity"] == sev)].copy()
            r_s = evaluate_predictions(sub_df, scol, thr_fpr, test_onsets)
            r_s["model"] = m_name
            r_s["severity"] = sev
            by_sev_rows.append(r_s)

    df_overall = pd.DataFrame(overall_rows)
    df_by_type = pd.DataFrame(by_type_rows)
    df_by_sev = pd.DataFrame(by_sev_rows)

    df_overall.to_csv(os.path.join(OUT_DIR, "table_test_overall.csv"), index=False)
    df_by_type.to_csv(os.path.join(OUT_DIR, "table_test_by_anomaly_type.csv"), index=False)
    df_by_sev.to_csv(os.path.join(OUT_DIR, "table_test_by_severity.csv"), index=False)

    print("\n=== OVERALL CONTROLLED TEST RESULTS (Frozen Val Threshold @ 2.5% Clean FPR) ===")
    print(df_overall[["model", "precision", "recall", "f1", "pr_auc", "roc_auc", "fpr_window_pct", "fa_passage_rate", "event_recall_pct", "median_latency_min"]].to_string(index=False))

    print("\n=== BREAKDOWN BY ANOMALY TYPE (PR-AUC) ===")
    print(df_by_type.pivot(index="anomaly_type", columns="model", values="pr_auc").to_string())
    print("\n=== BREAKDOWN BY ANOMALY TYPE (F1) ===")
    print(df_by_type.pivot(index="anomaly_type", columns="model", values="f1").to_string())
    print("\n=== BREAKDOWN BY ANOMALY TYPE (EVENT RECALL %) ===")
    print(df_by_type.pivot(index="anomaly_type", columns="model", values="event_recall_pct").to_string())
    print("\n=== BREAKDOWN BY SEVERITY (PR-AUC) ===")
    print(df_by_sev.pivot(index="severity", columns="model", values="pr_auc").to_string())

    # Stage 6: Real-data unseen-vessel future evaluation
    real_rows = []
    for m_name, scol in models_meta:
        thr = thresholds[m_name]["thr_fpr_2p5"]
        alarm_mask = df_future[scol].to_numpy() >= thr
        win_alarm_pct = 100.0 * float(np.mean(alarm_mask))

        ep_count = 0
        passages_with_alarm = 0
        zone_alarm_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        cause_counts = {
            "ais_gap_artifact": 0,
            "pilot_or_gate_deceleration": 0,
            "sharp_fairway_turn": 0,
            "off_corridor_or_anchorage": 0,
            "other_kinematic_excursion": 0,
        }

        for sid, grp in df_future.groupby("sample_id"):
            am = (grp[scol].to_numpy() >= thr).astype(np.int32)
            in_run = False
            run_start = 0
            has_ep = False
            for idx_k in range(len(am) + 1):
                val = am[idx_k] if idx_k < len(am) else 0
                if val == 1 and not in_run:
                    in_run = True
                    run_start = idx_k
                elif val == 0 and in_run:
                    in_run = False
                    if idx_k - run_start >= 2:
                        has_ep = True
                        ep_count += 1
                        ep_df = grp.iloc[run_start:idx_k]
                        dom_z = int(ep_df["zone"].mode().iloc[0])
                        zone_alarm_counts[dom_z] += 1
                        if ep_df["ais_gap_max_sec"].max() > 300.0:
                            cause_counts["ais_gap_artifact"] += 1
                        elif (dom_z <= 1) and (ep_df["raw_sog_mean"].mean() < 5.5) and (ep_df["raw_d_route_km"].mean() < 1.2):
                            cause_counts["pilot_or_gate_deceleration"] += 1
                        elif (ep_df["g_rot_max"].max() > 12.0) and (ep_df["raw_d_route_km"].mean() < 1.2):
                            cause_counts["sharp_fairway_turn"] += 1
                        elif ep_df["raw_d_route_km"].mean() >= 1.2:
                            cause_counts["off_corridor_or_anchorage"] += 1
                        else:
                            cause_counts["other_kinematic_excursion"] += 1
            if has_ep:
                passages_with_alarm += 1

        n_fut_pass = df_future["sample_id"].nunique()
        real_rows.append({
            "model": m_name,
            "window_alarm_rate_pct": round(win_alarm_pct, 2),
            "sustained_episodes": ep_count,
            "episodes_per_100_passages": round(100.0 * ep_count / max(1, n_fut_pass), 1),
            "passages_alarmed_pct": round(100.0 * passages_with_alarm / max(1, n_fut_pass), 1),
            "ep_zone1_inner": zone_alarm_counts[0],
            "ep_zone2_pilot": zone_alarm_counts[1],
            "ep_zone3_precaut": zone_alarm_counts[2],
            "ep_zone4_outer": zone_alarm_counts[3],
            **cause_counts,
        })

    df_real = pd.DataFrame(real_rows)
    df_real.to_csv(os.path.join(OUT_DIR, "table_real_future_error_analysis.csv"), index=False)
    print("\n=== REAL-DATA ERROR ANALYSIS (79 Unseen Vessels, 157 Passages, Oct 21-31) ===")
    print(df_real.to_string(index=False))

    # Select 4 illustrative real-world case studies
    thr_gif = thresholds["G-IF (Global IF)"]["thr_fpr_2p5"]
    thr_scif = thresholds["SC-IF (Segment-Contextual IF)"]["thr_fpr_2p5"]

    cases_info = []
    cand_a = df_future[(df_future["zone"] <= 1) & (df_future["raw_sog_mean"] < 5.0) & (df_future["score_G_IF"] >= thr_gif) & (df_future["score_SC_IF"] < thr_scif * 0.85)]
    if len(cand_a) > 0:
        cases_info.append(("Case_A_PilotDecel_FalseAlarmSuppressed", cand_a.groupby("sample_id").size().idxmax()))

    cand_b = df_future[(df_future["raw_d_route_km"] >= 2.0) & (df_future["score_SC_IF"] >= thr_scif)]
    if len(cand_b) > 0:
        cases_info.append(("Case_B_OffCorridor_Excursion", cand_b.groupby("sample_id")["score_SC_IF"].max().idxmax()))

    cand_c = df_future[(df_future["zone"] <= 1) & (df_future["raw_sog_mean"] >= 9.0) & (df_future["score_SC_IF"] >= thr_scif) & (df_future["score_G_IF"] < thr_gif)]
    if len(cand_c) > 0:
        cases_info.append(("Case_C_InnerHarbor_HighSpeed", cand_c.groupby("sample_id")["score_SC_IF"].max().idxmax()))

    cand_d = df_future[(df_future["ais_gap_max_sec"] > 300.0) & ((df_future["score_SC_IF"] >= thr_scif) | (df_future["score_G_IF"] >= thr_gif))]
    if len(cand_d) > 0:
        cases_info.append(("Case_D_AIS_Gap_Artifact", cand_d.groupby("sample_id")["ais_gap_max_sec"].max().idxmax()))

    print("\nSelected Real-World Case Studies:", cases_info)

    # Save artifacts for plotting
    df_test.to_csv(os.path.join(OUT_DIR, "test_windows_scored.csv"), index=False)
    df_future.to_csv(os.path.join(OUT_DIR, "future_windows_scored.csv"), index=False)
    passages_meta.to_csv(os.path.join(OUT_DIR, "passages_metadata.csv"), index=False)

    train_map_pts = pd.concat(
        [resampled_tracks[tid][["traj_id", "lat", "lon", "sog", "dist_gate_km"]].assign(
            direction=passages_meta.loc[passages_meta["traj_id"] == tid, "direction"].iloc[0]
        ) for tid in train_ids[::2]],
        ignore_index=True
    )
    train_map_pts.to_csv(os.path.join(OUT_DIR, "train_map_sample.csv"), index=False)

    pert_map_list = []
    for sid, ptr in test_pert_tracks.items():
        sub = ptr[["traj_id", "t_min", "lat", "lon", "sog", "dist_gate_km", "d_route_km"]].copy()
        sub["sample_id"] = sid
        pert_map_list.append(sub)
    pd.concat(pert_map_list, ignore_index=True).to_csv(os.path.join(OUT_DIR, "sample_perturbed_tracks.csv"), index=False)

    summary_out = {
        "audit": audit,
        "runtime_bench": runtime_bench,
        "thresholds": thresholds,
        "cases": cases_info,
        "train_windows": int(len(df_train)),
        "val_windows": int(len(df_val)),
        "val_clean_windows": int(val_clean_mask.sum()),
        "val_pos_windows": int(df_val["label"].sum()),
        "test_windows": int(len(df_test)),
        "test_dedup_windows": int(dedup_test_mask.sum()),
        "test_pos_windows": int(df_test["label"].sum()),
        "future_unseen_windows": int(len(df_future)),
        "future_unseen_passages": int(df_future["sample_id"].nunique()),
        "future_unseen_vessels": int(df_future["mmsi"].nunique()),
    }
    with open(os.path.join(OUT_DIR, "pipeline_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2, default=str)

    print("\n=== UPGRADED PIPELINE COMPLETED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
