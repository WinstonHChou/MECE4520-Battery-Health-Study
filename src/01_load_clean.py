"""Stage 1: Load, clean, and inspect the NASA PCoE Li-ion Battery Aging dataset.

Outputs:
  - results/all_cycles_raw.csv          : Tidy table of every raw cycle (charge/discharge/impedance)
  - results/discharge_cycles_clean.csv  : Clean discharge cycles with SOH, RUL, and paired charge info
  - results/stage1_cleaning_log.csv     : Per-cell counts of raw, dropped, flagged, and kept cycles
  - results/stage1_eol_summary.csv      : Per-cell EOL threshold analysis (1.40 Ah, 70% rated, 70% init, 75% rated)
  - figures/01_capacity_fade.png        : Capacity (Ah) and SOH (%) vs. discharge cycle for all 4 cells
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
import numpy as np
import pandas as pd
import scipy.io

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    ALT_EOL_INITIAL_FRACTION_70,
    ALT_EOL_RATED_FRACTION_75,
    CELL_IDS,
    DATA_DIR,
    EOL_THRESHOLD_AH,
    EOL_THRESHOLD_RATED_FRACTION,
    FIGURES_DIR,
    NOMINAL_DISCHARGE_CUTOFF_V,
    RATED_CAPACITY_AH,
    RESULTS_DIR,
)


def _format_matlab_time(time_vec: np.ndarray) -> str:
    """Convert MATLAB 6-element datevec [Y, M, D, h, m, s] to ISO-8601 string."""
    y, mo, d, h, mi = [round(float(x)) for x in time_vec[:5]]
    sec_float = float(time_vec[5])
    sec = int(sec_float)
    usec = round((sec_float - sec) * 1_000_000)
    if usec >= 1_000_000:
        sec += 1
        usec -= 1_000_000
    if sec >= 60:
        sec = 59
        usec = 999_999
    return datetime(y, mo, d, h, mi, sec, usec).isoformat(timespec="milliseconds")


def parse_cell_mat(cell_id: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Parse one NASA PCoE .mat file into a tidy per-raw-cycle DataFrame."""
    mat_path = data_dir / f"{cell_id}.mat"
    if not mat_path.exists():
        raise FileNotFoundError(
            f"Missing {mat_path}. Run `uv run python scripts/download_data.py` first."
        )

    mat = scipy.io.loadmat(str(mat_path))
    cycles = mat[cell_id][0, 0]["cycle"][0]

    rows = []
    seen_timestamps: set[str] = set()
    prev_non_imp_type: str | None = None

    for raw_idx, cyc in enumerate(cycles):
        cyc_type = str(cyc["type"][0]).strip().lower()
        amb_temp = float(cyc["ambient_temperature"].flat[0])
        ts_str = _format_matlab_time(cyc["time"][0])
        is_dup_ts = ts_str in seen_timestamps
        seen_timestamps.add(ts_str)

        data = cyc["data"][0, 0]

        n_samples = 0
        duration_s = np.nan
        capacity_ah = np.nan
        v_min = np.nan
        v_max = np.nan
        v_start = np.nan
        v_end = np.nan
        has_nan = False
        is_incomplete = False
        anomaly_flags: list[str] = []

        if cyc_type in ("charge", "discharge"):
            v = np.asarray(data["Voltage_measured"][0], dtype=float)
            cur = np.asarray(data["Current_measured"][0], dtype=float)
            temp = np.asarray(data["Temperature_measured"][0], dtype=float)
            tm = np.asarray(data["Time"][0], dtype=float)

            n_samples = int(v.size)
            duration_s = float(tm[-1]) if tm.size > 0 else np.nan
            has_nan = bool(
                np.isnan(v).any()
                or np.isnan(cur).any()
                or np.isnan(temp).any()
                or np.isnan(tm).any()
            )
            if n_samples > 0:
                v_min = float(np.nanmin(v))
                v_max = float(np.nanmax(v))
                v_start = float(v[0])
                v_end = float(v[-1])

            if cyc_type == "discharge":
                cap_arr = data["Capacity"]
                if cap_arr.size > 0:
                    cap_val = float(cap_arr.flat[0])
                    if np.isfinite(cap_val) and cap_val > 0:
                        capacity_ah = cap_val
                if not np.isfinite(capacity_ah) or capacity_ah <= 0:
                    is_incomplete = True
                    anomaly_flags.append("invalid_capacity")
                if n_samples < 50 or not np.isfinite(duration_s) or duration_s <= 0:
                    is_incomplete = True
                    anomaly_flags.append("short_discharge")
                if has_nan:
                    is_incomplete = True
                    anomaly_flags.append("nan_measurements")
            else:
                # Charge cycle quality flags (used when pairing charge features in Stage 2)
                if n_samples < 100 or not np.isfinite(duration_s) or duration_s < 100:
                    is_incomplete = True
                    anomaly_flags.append("aborted_short_charge")
                elif duration_s < 2000:
                    is_incomplete = True
                    anomaly_flags.append("partial_topoff_charge")
                if has_nan:
                    is_incomplete = True
                    anomaly_flags.append("nan_measurements")
                if np.isfinite(v_max) and v_max > 4.5:
                    is_incomplete = True
                    anomaly_flags.append("voltage_spike_gt_4.5V")
        else:
            # Impedance cycle
            if "Sense_current" in data.dtype.names:
                n_samples = int(np.asarray(data["Sense_current"]).size)

        is_consec_charge = cyc_type == "charge" and prev_non_imp_type == "charge"
        if is_consec_charge:
            anomaly_flags.append("consecutive_charge_no_intervening_discharge")
        if is_dup_ts:
            anomaly_flags.append("duplicate_timestamp")

        if cyc_type != "impedance":
            prev_non_imp_type = cyc_type

        # Determine modeling drop reason for the discharge-cycle table
        if cyc_type == "impedance":
            drop_reason = "impedance"
            kept_discharge = False
        elif cyc_type == "charge":
            drop_reason = "charge_cycle_auxiliary" if not is_incomplete else "charge_cycle_anomalous"
            kept_discharge = False
        elif is_dup_ts:
            drop_reason = "duplicate_discharge"
            kept_discharge = False
        elif is_incomplete:
            drop_reason = "incomplete_discharge"
            kept_discharge = False
        else:
            drop_reason = ""
            kept_discharge = True

        rows.append(
            {
                "cell_id": cell_id,
                "raw_cycle_index": raw_idx,
                "type": cyc_type,
                "timestamp": ts_str,
                "ambient_temperature_c": amb_temp,
                "n_samples": n_samples,
                "duration_s": duration_s,
                "capacity_ah": capacity_ah,
                "v_min": v_min,
                "v_max": v_max,
                "v_start": v_start,
                "v_end": v_end,
                "has_nan": has_nan,
                "is_incomplete": is_incomplete,
                "is_duplicate_timestamp": is_dup_ts,
                "is_consecutive_charge": is_consec_charge,
                "anomaly_flags": ";".join(anomaly_flags),
                "drop_reason": drop_reason,
                "kept_discharge": kept_discharge,
            }
        )

    return pd.DataFrame(rows)


def build_clean_discharge_table(
    raw_df: pd.DataFrame,
    eol_threshold_ah: float = EOL_THRESHOLD_AH,
    rated_capacity_ah: float = RATED_CAPACITY_AH,
) -> pd.DataFrame:
    """Filter to valid discharge cycles, pair preceding charge cycle, and add SOH/RUL."""
    cell_tables = []

    for cell_id in CELL_IDS:
        cell_raw = raw_df[raw_df["cell_id"] == cell_id].sort_values("raw_cycle_index")
        dis = cell_raw[cell_raw["kept_discharge"]].copy().reset_index(drop=True)
        dis["cycle_index"] = np.arange(1, len(dis) + 1, dtype=int)

        # Pair each discharge cycle with the best preceding charge cycle since previous discharge
        charges = cell_raw[cell_raw["type"] == "charge"]
        paired_idxs: list[float] = []
        paired_statuses: list[str] = []

        prev_dis_raw = -1
        for raw_idx in dis["raw_cycle_index"].tolist():
            cand = charges[
                (charges["raw_cycle_index"] > prev_dis_raw)
                & (charges["raw_cycle_index"] < raw_idx)
            ]
            if len(cand) == 0:
                paired_idxs.append(np.nan)
                paired_statuses.append("missing_unlogged")
            elif len(cand) == 1:
                row = cand.iloc[0]
                paired_idxs.append(float(row["raw_cycle_index"]))
                paired_statuses.append("ok" if not row["is_incomplete"] else "single_anomalous")
            else:
                # Multiple charge cycles between two discharges: prefer the latest clean full charge
                clean_cand = cand[~cand["is_incomplete"]]
                if len(clean_cand) > 0:
                    chosen = clean_cand.iloc[-1]
                    paired_idxs.append(float(chosen["raw_cycle_index"]))
                    if chosen["raw_cycle_index"] == cand.iloc[-1]["raw_cycle_index"]:
                        paired_statuses.append("ok_latest_of_pair")
                    else:
                        paired_statuses.append("ok_clean_earlier_of_pair")
                else:
                    # Fallback if all candidates were flagged (e.g., split charge)
                    chosen = cand.iloc[-1]
                    paired_idxs.append(float(chosen["raw_cycle_index"]))
                    paired_statuses.append("fallback_anomalous_of_pair")
            prev_dis_raw = raw_idx

        dis["paired_charge_raw_idx"] = paired_idxs
        dis["paired_charge_status"] = paired_statuses

        # SOH = capacity / 2.0 Ah
        dis["soh"] = dis["capacity_ah"] / rated_capacity_ah
        dis["soh_pct"] = 100.0 * dis["soh"]

        # RUL = cycles remaining until capacity first falls to <= eol_threshold_ah
        below_mask = dis["capacity_ah"] <= eol_threshold_ah
        if below_mask.any():
            eol_cycle = int(dis.loc[below_mask, "cycle_index"].iloc[0])
            dis["eol_threshold_ah"] = eol_threshold_ah
            dis["reached_eol"] = True
            dis["eol_cycle"] = float(eol_cycle)
            dis["rul_signed"] = eol_cycle - dis["cycle_index"]
            dis["rul_cycles"] = np.maximum(0, eol_cycle - dis["cycle_index"]).astype(float)
            dis["past_eol"] = dis["cycle_index"] > eol_cycle
        else:
            dis["eol_threshold_ah"] = eol_threshold_ah
            dis["reached_eol"] = False
            dis["eol_cycle"] = np.nan
            dis["rul_signed"] = np.nan
            dis["rul_cycles"] = np.nan
            dis["past_eol"] = False

        # Capacity regeneration indicator
        dis["delta_capacity_ah"] = dis["capacity_ah"].diff()
        dis["is_regen_cycle"] = dis["delta_capacity_ah"] > 0

        keep_cols = [
            "cell_id",
            "cycle_index",
            "raw_cycle_index",
            "timestamp",
            "ambient_temperature_c",
            "n_samples",
            "duration_s",
            "v_min",
            "v_max",
            "capacity_ah",
            "soh",
            "soh_pct",
            "eol_threshold_ah",
            "reached_eol",
            "eol_cycle",
            "rul_cycles",
            "rul_signed",
            "past_eol",
            "delta_capacity_ah",
            "is_regen_cycle",
            "paired_charge_raw_idx",
            "paired_charge_status",
        ]
        cell_tables.append(dis[keep_cols])

    return pd.concat(cell_tables, ignore_index=True)


def build_cleaning_log(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize raw, dropped, flagged, and kept cycle counts per cell."""
    rows = []
    for cell_id in CELL_IDS:
        r = raw_df[raw_df["cell_id"] == cell_id]
        c = clean_df[clean_df["cell_id"] == cell_id]

        n_raw = len(r)
        n_imp = int((r["type"] == "impedance").sum())
        n_chg = int((r["type"] == "charge").sum())
        n_chg_anom = int(((r["type"] == "charge") & r["is_incomplete"]).sum())
        n_chg_consec = int(((r["type"] == "charge") & r["is_consecutive_charge"]).sum())
        n_dis_raw = int((r["type"] == "discharge").sum())
        n_dis_dropped = int(((r["type"] == "discharge") & (~r["kept_discharge"])).sum())
        n_dup_ts = int(r["is_duplicate_timestamp"].sum())
        n_dis_kept = len(c)
        n_missing_paired_chg = int((c["paired_charge_status"] == "missing_unlogged").sum())

        rows.append(
            {
                "cell_id": cell_id,
                "raw_total_cycles": n_raw,
                "dropped_impedance": n_imp,
                "auxiliary_charge_total": n_chg,
                "flagged_anomalous_charge": n_chg_anom,
                "flagged_consecutive_charge": n_chg_consec,
                "raw_discharge_cycles": n_dis_raw,
                "dropped_invalid_or_dup_discharge": n_dis_dropped,
                "duplicate_timestamps": n_dup_ts,
                "total_non_modeling_removed": n_raw - n_dis_kept,
                "kept_valid_discharge_cycles": n_dis_kept,
                "discharge_missing_preceding_charge": n_missing_paired_chg,
            }
        )
    return pd.DataFrame(rows)


def build_eol_summary(
    clean_df: pd.DataFrame,
    eol_threshold_ah: float = EOL_THRESHOLD_AH,
    rated_capacity_ah: float = RATED_CAPACITY_AH,
) -> pd.DataFrame:
    """Report per-cell capacity bounds and EOL crossing under multiple thresholds."""
    rows = []
    rated_70_ah = EOL_THRESHOLD_RATED_FRACTION * rated_capacity_ah
    rated_75_ah = ALT_EOL_RATED_FRACTION_75 * rated_capacity_ah

    for cell_id in CELL_IDS:
        c = clean_df[clean_df["cell_id"] == cell_id].sort_values("cycle_index")
        caps = c["capacity_ah"].to_numpy()
        cyc_idx = c["cycle_index"].to_numpy()
        c_init = float(caps[0])
        c_min = float(caps.min())
        c_min_cyc = int(cyc_idx[int(np.argmin(caps))])
        c_last = float(caps[-1])

        def first_cross(
            thr: float,
            _caps: np.ndarray = caps,
            _cyc_idx: np.ndarray = cyc_idx,
        ) -> tuple[bool, float]:
            hits = _cyc_idx[_caps <= thr]
            if len(hits) > 0:
                return True, float(hits[0])
            return False, np.nan

        reached_cfg, eol_cfg = first_cross(eol_threshold_ah)
        reached_r70, eol_r70 = first_cross(rated_70_ah)
        init_70_ah = ALT_EOL_INITIAL_FRACTION_70 * c_init
        reached_i70, eol_i70 = first_cross(init_70_ah)
        reached_r75, eol_r75 = first_cross(rated_75_ah)

        rows.append(
            {
                "cell_id": cell_id,
                "n_discharge_cycles": len(c),
                "nominal_cutoff_v": NOMINAL_DISCHARGE_CUTOFF_V[cell_id],
                "initial_capacity_ah": round(c_init, 4),
                "initial_soh_pct": round(100.0 * c_init / rated_capacity_ah, 2),
                "min_capacity_ah": round(c_min, 4),
                "min_soh_pct": round(100.0 * c_min / rated_capacity_ah, 2),
                "min_capacity_cycle": c_min_cyc,
                "final_capacity_ah": round(c_last, 4),
                "config_eol_threshold_ah": eol_threshold_ah,
                "reached_config_eol": reached_cfg,
                "eol_cycle_config": eol_cfg,
                "rated_70pct_threshold_ah": rated_70_ah,
                "reached_rated_70pct": reached_r70,
                "eol_cycle_rated_70pct": eol_r70,
                "init_70pct_threshold_ah": round(init_70_ah, 4),
                "reached_init_70pct": reached_i70,
                "eol_cycle_init_70pct": eol_i70,
                "rated_75pct_threshold_ah": rated_75_ah,
                "reached_rated_75pct": reached_r75,
                "eol_cycle_rated_75pct": eol_r75,
                "n_regen_cycles_dC_gt_0": int(c["is_regen_cycle"].sum()),
                "n_large_regen_dC_gt_0.02Ah": int((c["delta_capacity_ah"] > 0.02).sum()),
            }
        )
    return pd.DataFrame(rows)


def plot_capacity_fade(
    clean_df: pd.DataFrame,
    eol_threshold_ah: float = EOL_THRESHOLD_AH,
    rated_capacity_ah: float = RATED_CAPACITY_AH,
    out_path: Path = FIGURES_DIR / "01_capacity_fade.png",
) -> None:
    """Plot capacity (Ah) and SOH (%) vs. discharge cycle for all four cells."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Colorblind-safe Okabe-Ito inspired palette
    palette = {
        "B0005": "#0072B2",  # blue
        "B0006": "#D55E00",  # vermilion
        "B0007": "#009E73",  # bluish green
        "B0018": "#CC79A7",  # reddish purple
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=200, sharex=True)

    eol_soh_pct = 100.0 * eol_threshold_ah / rated_capacity_ah

    for cell_id in CELL_IDS:
        sub = clean_df[clean_df["cell_id"] == cell_id].sort_values("cycle_index")
        color = palette[cell_id]
        cutoff_v = NOMINAL_DISCHARGE_CUTOFF_V[cell_id]
        label = f"{cell_id} (n={len(sub)}, cutoff={cutoff_v:.1f}V)"

        ax1.plot(
            sub["cycle_index"],
            sub["capacity_ah"],
            label=label,
            color=color,
            linewidth=2.0,
        )
        ax2.plot(
            sub["cycle_index"],
            sub["soh_pct"],
            label=cell_id,
            color=color,
            linewidth=2.0,
        )

        # Mark first EOL crossing
        if bool(sub["reached_eol"].iloc[0]):
            eol_c = int(sub["eol_cycle"].iloc[0])
            eol_row = sub[sub["cycle_index"] == eol_c].iloc[0]
            ax1.scatter(
                [eol_c],
                [eol_row["capacity_ah"]],
                color=color,
                edgecolor="black",
                s=55,
                zorder=5,
            )
            ax2.scatter(
                [eol_c],
                [eol_row["soh_pct"]],
                color=color,
                edgecolor="black",
                s=55,
                zorder=5,
            )

    # EOL threshold reference lines
    ax1.axhline(
        eol_threshold_ah,
        color="#222222",
        linestyle="--",
        linewidth=1.5,
        label=f"EOL threshold = {eol_threshold_ah:.2f} Ah (70% rated)",
    )
    ax1.axhline(
        ALT_EOL_RATED_FRACTION_75 * rated_capacity_ah,
        color="#777777",
        linestyle=":",
        linewidth=1.2,
        label="Sensitivity: 1.50 Ah (75% rated)",
    )

    ax2.axhline(
        eol_soh_pct,
        color="#222222",
        linestyle="--",
        linewidth=1.5,
        label=f"EOL = {eol_soh_pct:.0f}% SOH",
    )

    # Annotate B0007 never crossing 1.40 Ah
    b07 = clean_df[clean_df["cell_id"] == "B0007"]
    b07_min_row = b07.loc[b07["capacity_ah"].idxmin()]
    ax1.annotate(
        f"B0007 min = {b07_min_row['capacity_ah']:.4f} Ah\n(never reaches 1.40 Ah)",
        xy=(b07_min_row["cycle_index"], b07_min_row["capacity_ah"]),
        xytext=(92, 1.80),
        fontsize=8.5,
        color=palette["B0007"],
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": palette["B0007"], "lw": 1.3},
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": palette["B0007"], "alpha": 0.95},
    )

    # Annotate a prominent capacity regeneration rebound on B0018
    b18 = clean_df[clean_df["cell_id"] == "B0018"]
    b18_regen_row = b18.loc[b18["delta_capacity_ah"].idxmax()]
    ax2.annotate(
        "Rest-induced\ncapacity rebound",
        xy=(b18_regen_row["cycle_index"], b18_regen_row["soh_pct"]),
        xytext=(60, 93),
        fontsize=8.5,
        color="#444444",
        arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#888888", "alpha": 0.9},
    )

    ax1.set_title("Discharge Capacity Fade (NASA PCoE, 24 °C)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Discharge Cycle Index", fontsize=10.5)
    ax1.set_ylabel("Measured Capacity (Ah)", fontsize=10.5)
    ax1.set_ylim(1.10, 2.10)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

    ax2.set_title("State of Health (SOH = Capacity / 2.0 Ah)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Discharge Cycle Index", fontsize=10.5)
    ax2.set_ylabel("State of Health (%)", fontsize=10.5)
    ax2.set_ylim(55.0, 105.0)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower left", fontsize=8.5, framealpha=0.92)

    fig.suptitle(
        "NASA 18650 Li-ion Cells: Capacity Fade, EOL Crossings (circles), and Capacity Regeneration",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_stage1(
    eol_threshold_ah: float = EOL_THRESHOLD_AH,
    data_dir: Path = DATA_DIR,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, pd.DataFrame]:
    """Execute Stage 1 end-to-end and write all tables and figures."""
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    raw_frames = [parse_cell_mat(cid, data_dir=data_dir) for cid in CELL_IDS]
    raw_df = pd.concat(raw_frames, ignore_index=True)

    clean_df = build_clean_discharge_table(
        raw_df,
        eol_threshold_ah=eol_threshold_ah,
        rated_capacity_ah=RATED_CAPACITY_AH,
    )
    cleaning_log = build_cleaning_log(raw_df, clean_df)
    eol_summary = build_eol_summary(
        clean_df,
        eol_threshold_ah=eol_threshold_ah,
        rated_capacity_ah=RATED_CAPACITY_AH,
    )

    raw_df.to_csv(results_dir / "all_cycles_raw.csv", index=False)
    clean_df.to_csv(results_dir / "discharge_cycles_clean.csv", index=False)
    cleaning_log.to_csv(results_dir / "stage1_cleaning_log.csv", index=False)
    eol_summary.to_csv(results_dir / "stage1_eol_summary.csv", index=False)

    plot_capacity_fade(
        clean_df,
        eol_threshold_ah=eol_threshold_ah,
        rated_capacity_ah=RATED_CAPACITY_AH,
        out_path=figures_dir / "01_capacity_fade.png",
    )

    print("=== Stage 1 Complete ===")
    print("\n--- Cleaning Log ---")
    print(cleaning_log.to_string(index=False))
    print("\n--- EOL & Capacity Summary ---")
    print(
        eol_summary[
            [
                "cell_id",
                "n_discharge_cycles",
                "nominal_cutoff_v",
                "initial_capacity_ah",
                "min_capacity_ah",
                "reached_config_eol",
                "eol_cycle_config",
                "reached_init_70pct",
                "eol_cycle_init_70pct",
                "reached_rated_75pct",
                "eol_cycle_rated_75pct",
            ]
        ].to_string(index=False)
    )

    # Print anomalous raw cycles
    anomalies = raw_df[raw_df["anomaly_flags"] != ""][
        [
            "cell_id",
            "raw_cycle_index",
            "type",
            "n_samples",
            "duration_s",
            "v_min",
            "v_max",
            "anomaly_flags",
        ]
    ]
    print(f"\n--- Flagged Raw Cycle Anomalies ({len(anomalies)} rows) ---")
    print(anomalies.to_string(index=False))

    return {
        "raw": raw_df,
        "clean": clean_df,
        "cleaning_log": cleaning_log,
        "eol_summary": eol_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Load, clean, and inspect NASA battery data.")
    parser.add_argument(
        "--eol-threshold",
        type=float,
        default=EOL_THRESHOLD_AH,
        help=f"End-of-life capacity threshold in Ah (default: {EOL_THRESHOLD_AH} = 70%% of 2.0 Ah rated).",
    )
    args = parser.parse_args()
    run_stage1(eol_threshold_ah=args.eol_threshold)


if __name__ == "__main__":
    main()
