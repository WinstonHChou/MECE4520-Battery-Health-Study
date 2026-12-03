"""Stage 2: Per-cycle health-indicator feature engineering and Spearman correlation analysis.

Statistical note:
  Spearman rank correlation is exploratory statistics (neither supervised nor unsupervised).
  It measures monotonic (not strictly linear) relationships and is robust to outliers.

Outputs:
  - results/features_per_cycle.csv            : Per-discharge-cycle health-indicator table
  - results/stage2_spearman_correlations.csv  : Per-cell and pooled Spearman rho with capacity
  - results/stage2_feature_audit.csv          : Missingness, variance, stability, and keep/drop flags
  - figures/02_spearman_heatmap.png           : Annotated Spearman correlation heatmap
  - figures/02_ic_curves_example.png          : Smoothed -dQ/dV (IC) curve evolution on B0005
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
import numpy as np
import pandas as pd
import scipy.io
from scipy.signal import savgol_filter
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    ACTIVE_DISCHARGE_CURRENT_A,
    ALL_EXTRACTED_FEATURES,
    CELL_IDS,
    CHARGE_COOLDOWN_MAX_WINDOW_S,
    DATA_DIR,
    DISCHARGE_COMMON_THRESHOLD_V,
    DROPPED_FEATURES,
    FEATURE_SET_FULL_CLEAN,
    FIGURES_DIR,
    IC_GRID_DV,
    IC_GRID_V_MAX,
    IC_GRID_V_MIN,
    IC_PEAK_V_MAX,
    IC_PEAK_V_MIN,
    IC_SAVGOL_POLYORDER,
    IC_SAVGOL_WINDOW,
    RESULTS_DIR,
)

FEATURE_LABELS = {
    "t_charge_to_4p2v_s": "Charge time to 4.2 V (s)",
    "t_charge_temp_peak_s": "Charge T-peak time, post-cooldown (s)",
    "t_charge_temp_peak_raw_s": "Charge T-peak time, raw argmax (s) [flagged]",
    "t_discharge_to_2p5v_s": "Discharge time to 2.5 V (s) [flagged]",
    "t_discharge_to_2p8v_s": "Discharge time to 2.8 V (s)",
    "t_discharge_temp_peak_s": "Discharge T-peak time (s)",
    "v_discharge_mean_v": "Mean active discharge voltage (V)",
    "v_discharge_min_v": "Min active discharge voltage (V) [flagged]",
    "discharge_duration_s": "Active discharge duration (s)",
    "ic_peak_height_ah_per_v": "IC (-dQ/dV) peak height (Ah/V)",
    "ic_peak_voltage_v": "IC (-dQ/dV) peak voltage (V)",
    "ic_area_ah": "IC (-dQ/dV) area [3.25-3.90 V] (Ah)",
}


def compute_smoothed_ic_curve(
    voltage: np.ndarray,
    current: np.ndarray,
    time_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute smoothed incremental capacity (-dQ/dV) on a uniform voltage grid.

    Uses trapezoidal integration of |I(t)| over active discharge to form Q(V),
    interpolates onto a uniform voltage grid, and applies a Savitzky-Golay
    differentiating filter (deriv=1) to suppress finite-difference noise.
    """
    dt = np.diff(time_s, prepend=time_s[0])
    abs_i = np.abs(current)
    dq = 0.5 * (abs_i + np.roll(abs_i, 1)) * dt
    dq[0] = 0.0
    q_ah = np.cumsum(dq) / 3600.0

    # Sort by voltage ascending (early discharge = high V, low Q; late = low V, high Q)
    order = np.argsort(voltage)
    v_sorted = voltage[order]
    q_sorted = q_ah[order]

    n_grid = round((IC_GRID_V_MAX - IC_GRID_V_MIN) / IC_GRID_DV) + 1
    v_grid = np.linspace(IC_GRID_V_MIN, IC_GRID_V_MAX, n_grid)
    q_grid = np.interp(v_grid, v_sorted, q_sorted)

    # Because Q decreases as V increases, -dQ/dV is positive across the discharge plateau
    neg_dq_dv = -savgol_filter(
        q_grid,
        window_length=IC_SAVGOL_WINDOW,
        polyorder=IC_SAVGOL_POLYORDER,
        deriv=1,
        delta=IC_GRID_DV,
    )
    return v_grid, neg_dq_dv


def _extract_charge_features(charge_data: np.void) -> dict[str, float]:
    """Extract time-to-4.2V and charging temperature peak time from one charge cycle."""
    v = np.asarray(charge_data["Voltage_measured"][0], dtype=float)
    temp = np.asarray(charge_data["Temperature_measured"][0], dtype=float)
    t = np.asarray(charge_data["Time"][0], dtype=float)

    # Filter out NaNs and single-sample voltage sensor spikes (>4.5 V or <1.0 V)
    valid = np.isfinite(v) & np.isfinite(temp) & np.isfinite(t) & (v > 1.0) & (v < 4.5)
    v, temp, t = v[valid], temp[valid], t[valid]
    if v.size == 0:
        return {
            "t_charge_to_4p2v_s": np.nan,
            "t_charge_temp_peak_raw_s": np.nan,
            "t_charge_temp_peak_s": np.nan,
        }

    hits_42 = np.where(v >= 4.2)[0]
    t_to_42 = float(t[hits_42[0]]) if hits_42.size > 0 else np.nan
    t_peak_raw = float(t[int(np.argmax(temp))])

    # Post-cooldown thermal peak: locate initial cooldown trough before CC->CV transition
    cool_end = (
        min(CHARGE_COOLDOWN_MAX_WINDOW_S, t_to_42)
        if np.isfinite(t_to_42)
        else CHARGE_COOLDOWN_MAX_WINDOW_S
    )
    cool_mask = t <= max(cool_end, t[0] + 1.0)
    idx_trough = int(np.argmin(temp[cool_mask]))
    idx_peak = idx_trough + int(np.argmax(temp[idx_trough:]))
    t_peak_clean = float(t[idx_peak])

    return {
        "t_charge_to_4p2v_s": t_to_42,
        "t_charge_temp_peak_raw_s": t_peak_raw,
        "t_charge_temp_peak_s": t_peak_clean,
    }


def _extract_discharge_features(discharge_data: np.void) -> dict[str, float]:
    """Extract voltage, thermal, duration, and smoothed dQ/dV features from one discharge cycle."""
    v = np.asarray(discharge_data["Voltage_measured"][0], dtype=float)
    cur = np.asarray(discharge_data["Current_measured"][0], dtype=float)
    temp = np.asarray(discharge_data["Temperature_measured"][0], dtype=float)
    t = np.asarray(discharge_data["Time"][0], dtype=float)

    # Isolate active constant-current load period (excludes synchronized post-cutoff rest tail)
    active = cur < ACTIVE_DISCHARGE_CURRENT_A
    v_a, cur_a, t_a = v[active], cur[active], t[active]

    hits_25 = np.where(v_a <= 2.5)[0]
    t_to_25 = float(t_a[hits_25[0]]) if hits_25.size > 0 else np.nan

    hits_common = np.where(v_a <= DISCHARGE_COMMON_THRESHOLD_V)[0]
    t_to_common = float(t_a[hits_common[0]]) if hits_common.size > 0 else np.nan

    t_dis_temp_peak = float(t[int(np.argmax(temp))])
    v_mean = float(np.mean(v_a))
    v_min = float(np.min(v_a))
    active_dur = float(t_a[-1] - t_a[0])

    # Smoothed Incremental Capacity (dQ/dV) on the plateau window [3.25, 3.90] V
    v_grid, neg_dq_dv = compute_smoothed_ic_curve(v_a, cur_a, t_a)
    plateau_mask = (v_grid >= IC_PEAK_V_MIN) & (v_grid <= IC_PEAK_V_MAX)
    v_plat = v_grid[plateau_mask]
    ic_plat = neg_dq_dv[plateau_mask]

    pk_idx = int(np.argmax(ic_plat))
    ic_peak_height = float(ic_plat[pk_idx])
    ic_peak_voltage = float(v_plat[pk_idx])
    ic_area = float(np.trapezoid(np.maximum(ic_plat, 0.0), v_plat))

    return {
        "t_discharge_to_2p5v_s": t_to_25,
        "t_discharge_to_2p8v_s": t_to_common,
        "t_discharge_temp_peak_s": t_dis_temp_peak,
        "v_discharge_mean_v": v_mean,
        "v_discharge_min_v": v_min,
        "discharge_duration_s": active_dur,
        "ic_peak_height_ah_per_v": ic_peak_height,
        "ic_peak_voltage_v": ic_peak_voltage,
        "ic_area_ah": ic_area,
    }


def extract_all_features(
    clean_df: pd.DataFrame,
    data_dir: Path = DATA_DIR,
) -> pd.DataFrame:
    """Build per-discharge-cycle health-indicator feature table for all 4 cells."""
    meta_cols = [
        "cell_id",
        "cycle_index",
        "raw_cycle_index",
        "capacity_ah",
        "soh",
        "soh_pct",
        "reached_eol",
        "eol_cycle",
        "rul_cycles",
        "past_eol",
        "delta_capacity_ah",
        "is_regen_cycle",
        "paired_charge_raw_idx",
        "paired_charge_status",
    ]

    rows = []
    for cell_id in CELL_IDS:
        mat = scipy.io.loadmat(str(data_dir / f"{cell_id}.mat"))
        cycles = mat[cell_id][0, 0]["cycle"][0]
        sub = clean_df[clean_df["cell_id"] == cell_id].sort_values("cycle_index")

        for _, row in sub.iterrows():
            record = {col: row[col] for col in meta_cols}

            if pd.isna(row["paired_charge_raw_idx"]):
                chg_feats = {
                    "t_charge_to_4p2v_s": np.nan,
                    "t_charge_temp_peak_raw_s": np.nan,
                    "t_charge_temp_peak_s": np.nan,
                }
            else:
                chg_data = cycles[int(row["paired_charge_raw_idx"])]["data"][0, 0]
                chg_feats = _extract_charge_features(chg_data)

            dis_data = cycles[int(row["raw_cycle_index"])]["data"][0, 0]
            dis_feats = _extract_discharge_features(dis_data)

            record.update(chg_feats)
            record.update(dis_feats)
            rows.append(record)

    return pd.DataFrame(rows)


def compute_spearman_and_audit(
    features_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-cell + pooled Spearman correlations and feature stability audit."""
    corr_rows = []
    audit_rows = []

    for feat in ALL_EXTRACTED_FEATURES:
        per_cell_rho: dict[str, float] = {}
        per_cell_missing_pct: dict[str, float] = {}
        per_cell_std: dict[str, float] = {}

        for cell_id in CELL_IDS:
            sub = features_df[features_df["cell_id"] == cell_id]
            vals = sub[feat]
            n_tot = len(sub)
            n_valid = int(vals.notna().sum())
            per_cell_missing_pct[cell_id] = 100.0 * (n_tot - n_valid) / n_tot
            per_cell_std[cell_id] = float(vals.std()) if n_valid >= 2 else np.nan

            # Require >= 10 valid points to compute a meaningful Spearman correlation
            if n_valid >= 10 and vals.nunique(dropna=True) > 1:
                valid_mask = vals.notna()
                rho, _ = spearmanr(vals[valid_mask], sub.loc[valid_mask, "capacity_ah"])
                per_cell_rho[cell_id] = float(rho)
            else:
                per_cell_rho[cell_id] = np.nan

        # Pooled Spearman across all valid rows
        valid_all = features_df[feat].notna()
        pooled_rho, _ = spearmanr(
            features_df.loc[valid_all, feat],
            features_df.loc[valid_all, "capacity_ah"],
        )

        valid_rhos = [r for r in per_cell_rho.values() if np.isfinite(r)]
        sign_consistent = len(valid_rhos) == len(CELL_IDS) and (
            all(r > 0 for r in valid_rhos) or all(r < 0 for r in valid_rhos)
        )
        max_missing_pct = max(per_cell_missing_pct.values())
        min_std = float(np.nanmin(list(per_cell_std.values())))

        is_dropped = feat in DROPPED_FEATURES
        status = "drop_flagged" if is_dropped else "keep"
        reason = DROPPED_FEATURES.get(feat, "Stable and monotonic across all 4 cells")

        corr_rows.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS[feat],
                **per_cell_rho,
                "pooled_all_cells": float(pooled_rho),
                "status": status,
            }
        )
        audit_rows.append(
            {
                "feature": feat,
                "status": status,
                "total_missing": int(features_df[feat].isna().sum()),
                "max_cell_missing_pct": round(max_missing_pct, 2),
                "min_cell_std": round(min_std, 4),
                "min_abs_cell_rho": round(min(abs(r) for r in valid_rhos), 4)
                if valid_rhos
                else np.nan,
                "pooled_rho": round(float(pooled_rho), 4),
                "sign_consistent_all_4_cells": sign_consistent,
                "note": reason,
            }
        )

    corr_df = pd.DataFrame(corr_rows)
    audit_df = pd.DataFrame(audit_rows)
    return corr_df, audit_df


def plot_spearman_heatmap(
    corr_df: pd.DataFrame,
    out_path: Path = FIGURES_DIR / "02_spearman_heatmap.png",
) -> None:
    """Plot annotated Spearman rank correlation heatmap (kept features above, flagged below)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Order kept features first, then flagged/dropped features
    kept = corr_df[corr_df["status"] == "keep"]
    flagged = corr_df[corr_df["status"] != "keep"]
    ordered = pd.concat([kept, flagged], ignore_index=True)

    cols = [*CELL_IDS, "pooled_all_cells"]
    display_cols = [*CELL_IDS, "Pooled\n(4 cells)"]
    mat = ordered[cols].to_numpy(dtype=float)

    # Custom annotations so NaN shows why it's missing
    annot = np.empty(mat.shape, dtype=object)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if np.isnan(val):
                annot[i, j] = "N/A\n(97% miss)"
            else:
                annot[i, j] = f"{val:+.3f}"

    fig, ax = plt.subplots(figsize=(9.6, 6.8), dpi=200)
    ax.set_facecolor("#EAEAEA")
    sns.heatmap(
        mat,
        ax=ax,
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        annot=annot,
        fmt="",
        annot_kws={"fontsize": 8.8, "fontweight": "bold"},
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Spearman Rank Correlation (ρ) with Capacity"},
        xticklabels=display_cols,
        yticklabels=ordered["label"].tolist(),
    )

    # Explicitly label NaN cells (seaborn skips annotating masked NaN entries)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isnan(mat[i, j]):
                ax.text(
                    j + 0.5,
                    i + 0.5,
                    annot[i, j],
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color="#444444",
                )

    # Visual divider between kept modeling features and flagged/dropped features
    n_kept = len(kept)
    ax.axhline(n_kept, color="#111111", linewidth=2.2, linestyle="--")
    ax.axvline(len(CELL_IDS), color="#222222", linewidth=1.4, linestyle="-")

    ax.set_title(
        "Stage 2: Spearman Rank Correlation of Health Indicators with Discharge Capacity\n"
        "(Above dashed line: kept modeling features | Below: flagged & dropped)",
        fontsize=11.0,
        fontweight="bold",
        pad=12,
    )
    ax.tick_params(axis="y", labelsize=9.0)
    ax.tick_params(axis="x", labelsize=9.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_ic_curves_example(
    clean_df: pd.DataFrame,
    cell_id: str = "B0005",
    data_dir: Path = DATA_DIR,
    out_path: Path = FIGURES_DIR / "02_ic_curves_example.png",
) -> None:
    """Plot smoothed -dQ/dV (incremental capacity) curves across aging for one cell."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mat = scipy.io.loadmat(str(data_dir / f"{cell_id}.mat"))
    cycles = mat[cell_id][0, 0]["cycle"][0]
    sub = clean_df[clean_df["cell_id"] == cell_id].sort_values("cycle_index")

    sample_cycles = [1, 40, 80, 120, 160]
    colors = plt.cm.viridis(np.linspace(0.05, 0.90, len(sample_cycles)))

    fig, ax = plt.subplots(figsize=(8.2, 4.7), dpi=200)
    for cyc_num, color in zip(sample_cycles, colors, strict=True):
        row = sub[sub["cycle_index"] == cyc_num].iloc[0]
        d = cycles[int(row["raw_cycle_index"])]["data"][0, 0]
        v = np.asarray(d["Voltage_measured"][0], dtype=float)
        cur = np.asarray(d["Current_measured"][0], dtype=float)
        t = np.asarray(d["Time"][0], dtype=float)
        act = cur < ACTIVE_DISCHARGE_CURRENT_A
        v_grid, neg_dq_dv = compute_smoothed_ic_curve(v[act], cur[act], t[act])

        mask = (v_grid >= IC_PEAK_V_MIN) & (v_grid <= IC_PEAK_V_MAX)
        vg, ic = v_grid[mask], neg_dq_dv[mask]
        pk = int(np.argmax(ic))

        ax.plot(
            vg,
            ic,
            color=color,
            linewidth=2.2,
            label=f"Cycle {cyc_num:3d} (SOH = {row['soh_pct']:.1f}%)",
        )
        ax.scatter([vg[pk]], [ic[pk]], color=color, edgecolor="black", s=45, zorder=5)

    ax.annotate(
        "Aging shifts IC peak\ndownward & left\n(loss of active material\n+ higher resistance)",
        xy=(3.412, 2.80),
        xytext=(3.265, 4.75),
        fontsize=8.6,
        arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 1.3},
        bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#666666", "alpha": 0.95},
    )

    ax.set_title(
        f"Smoothed Incremental Capacity (−dQ/dV) Evolution on Cell {cell_id}\n"
        f"(Savitzky-Golay filter: window={IC_SAVGOL_WINDOW} pts / 0.10 V, polyorder={IC_SAVGOL_POLYORDER})",
        fontsize=10.8,
        fontweight="bold",
    )
    ax.set_xlabel("Discharge Terminal Voltage (V)", fontsize=10.2)
    ax.set_ylabel("Incremental Capacity −dQ/dV (Ah/V)", fontsize=10.2)
    ax.set_xlim(IC_PEAK_V_MIN, IC_PEAK_V_MAX)
    ax.set_ylim(0.0, 6.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.8, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_stage2(
    data_dir: Path = DATA_DIR,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, pd.DataFrame]:
    """Execute Stage 2 end-to-end and write feature tables and correlation plots."""
    clean_path = results_dir / "discharge_cycles_clean.csv"
    if not clean_path.exists():
        raise FileNotFoundError(
            f"Missing {clean_path}. Run Stage 1 (`uv run python src/01_load_clean.py`) first."
        )

    clean_df = pd.read_csv(clean_path)
    features_df = extract_all_features(clean_df, data_dir=data_dir)
    corr_df, audit_df = compute_spearman_and_audit(features_df)

    features_df.to_csv(results_dir / "features_per_cycle.csv", index=False)
    corr_df.to_csv(results_dir / "stage2_spearman_correlations.csv", index=False)
    audit_df.to_csv(results_dir / "stage2_feature_audit.csv", index=False)

    plot_spearman_heatmap(corr_df, out_path=figures_dir / "02_spearman_heatmap.png")
    plot_ic_curves_example(
        clean_df,
        cell_id="B0005",
        data_dir=data_dir,
        out_path=figures_dir / "02_ic_curves_example.png",
    )

    print("=== Stage 2 Complete ===")
    print(f"Extracted {len(ALL_EXTRACTED_FEATURES)} features across {len(features_df)} cycles.")
    print(f"Kept {len(FEATURE_SET_FULL_CLEAN)} clean features; flagged/dropped {len(DROPPED_FEATURES)}.")
    print("\n--- Spearman Correlation with Capacity (per cell & pooled) ---")
    print(
        corr_df[["feature", *CELL_IDS, "pooled_all_cells", "status"]].to_string(
            index=False, float_format=lambda x: f"{x:+.3f}"
        )
    )
    print("\n--- Feature Stability Audit ---")
    print(
        audit_df[
            [
                "feature",
                "status",
                "total_missing",
                "max_cell_missing_pct",
                "sign_consistent_all_4_cells",
                "note",
            ]
        ].to_string(index=False)
    )

    return {
        "features": features_df,
        "correlations": corr_df,
        "audit": audit_df,
    }


if __name__ == "__main__":
    run_stage2()
