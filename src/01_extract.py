"""Stage 1: Lazy HDF5 extraction, published batch corrections, caching, and EDA plots.

Reads the three MATR / Severson et al. (2019) v7.3 .mat files lazily via h5py
(never loading the full within-cycle I/V/T/t time series), applies the exact
published merges/exclusions (140 raw -> 124 clean cells), and caches compact
Parquet + NPZ files into `data/processed/` so all downstream stages run in seconds.

Outputs:
  - data/processed/cells_meta.parquet      : 124-row cell metadata & Severson split labels
  - data/processed/summary_cycles.parquet  : Per-cycle summary arrays for all 124 cells
  - data/processed/qdlin_tdlin.npz         : Vdlin (1000,) + Qdlin/Tdlin (124, n_cycles, 1000)
  - results/stage1_batch_summary.csv       : Per-batch cell counts and cycle-life statistics
  - results/stage1_anomaly_log.csv         : Audit log of dropped/merged cells & early glitches
  - figures/01_capacity_fade_sample.png    : Discharge capacity vs. cycle colored by cycle life
  - figures/01_cycle_life_histogram.png    : Cycle-life distribution (overall & by batch)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import h5py
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

from src.config import (
    BATCH1_DROP_INDICES,
    BATCH2_CONTINUATION_MAP,
    BATCH3_DROP_INDICES,
    BATCH_FILES,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DEFAULT_N_CYCLES,
    EXTRACT_CYCLES,
    FIGURES_DIR,
    RESULTS_DIR,
)

SUMMARY_FIELDS = ["cycle", "QDischarge", "QCharge", "IR", "Tmin", "Tavg", "Tmax", "chargetime"]


def _decode_matlab_str(f: h5py.File, ref: h5py.Reference) -> str:
    arr = np.asarray(f[ref][()])
    if arr.size == 0:
        return ""
    if arr.dtype == np.uint16:
        return "".join(chr(int(c)) for c in arr.ravel() if int(c) != 0).strip()
    return arr.tobytes()[::2].decode("utf-8", errors="ignore").strip()


def _read_scalar(f: h5py.File, ref: h5py.Reference) -> float:
    arr = np.asarray(f[ref][()], dtype=float).ravel()
    if arr.size == 0 or not np.isfinite(arr[0]):
        return float("nan")
    return float(arr[0])


def _read_summary_dict(f: h5py.File, summary_ref: h5py.Reference) -> dict[str, np.ndarray]:
    grp = f[summary_ref]
    return {fld: np.asarray(grp[fld][()], dtype=float).ravel() for fld in SUMMARY_FIELDS}


def _read_qdlin_tdlin_at_cycles(
    f: h5py.File,
    cycles_ref: h5py.Reference,
    target_cycles: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Lazily read Qdlin and Tdlin at 1-indexed cycle numbers (0-indexed = c - 1)."""
    grp = f[cycles_ref]
    n_avail = int(grp["Qdlin"].shape[0])
    qdlin_out = np.full((len(target_cycles), 1000), np.nan, dtype=np.float32)
    tdlin_out = np.full((len(target_cycles), 1000), np.nan, dtype=np.float32)

    for k, cyc_num in enumerate(target_cycles):
        idx = cyc_num - 1  # 1-indexed cycle k -> 0-indexed slot k-1
        if 0 <= idx < n_avail:
            q_vec = np.asarray(f[grp["Qdlin"][idx, 0]][()], dtype=np.float32).ravel()
            t_vec = np.asarray(f[grp["Tdlin"][idx, 0]][()], dtype=np.float32).ravel()
            if q_vec.size == 1000:
                qdlin_out[k] = q_vec
            if t_vec.size == 1000:
                tdlin_out[k] = t_vec
    return qdlin_out, tdlin_out


def extract_and_cache(
    extract_cycles: list[int] = EXTRACT_CYCLES,
    raw_dir: Path = DATA_RAW_DIR,
    processed_dir: Path = DATA_PROCESSED_DIR,
    results_dir: Path = RESULTS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], pd.DataFrame]:
    """Lazily extract all 124 clean cells from the 3 HDF5 files and write processed caches."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    b2_continued_set = {v[0] for v in BATCH2_CONTINUATION_MAP.values()}
    anomaly_rows: list[dict[str, object]] = []
    meta_rows: list[dict[str, object]] = []
    summary_frames: list[pd.DataFrame] = []
    qdlin_list: list[np.ndarray] = []
    tdlin_list: list[np.ndarray] = []
    vdlin_ref: np.ndarray | None = None

    with (
        h5py.File(raw_dir / BATCH_FILES[1]["filename"], "r") as f1,
        h5py.File(raw_dir / BATCH_FILES[2]["filename"], "r") as f2,
        h5py.File(raw_dir / BATCH_FILES[3]["filename"], "r") as f3,
    ):
        files = {1: f1, 2: f2, 3: f3}
        b2_grp = f2["batch"]

        for batch_id in (1, 2, 3):
            f = files[batch_id]
            batch = f["batch"]
            n_raw = int(batch["summary"].shape[0])

            if vdlin_ref is None:
                vdlin_ref = np.asarray(f[batch["Vdlin"][0, 0]][()], dtype=np.float32).ravel()

            for raw_idx in range(n_raw):
                cell_id = f"b{batch_id}c{raw_idx}"

                # Apply published exclusions / merges
                if batch_id == 1 and raw_idx in BATCH1_DROP_INDICES:
                    anomaly_rows.append(
                        {
                            "category": "excluded_cell",
                            "cell_id": cell_id,
                            "batch_id": batch_id,
                            "detail": "Dropped per Severson et al.: did not reach 80% capacity (0.88 Ah) in Batch 1",
                        }
                    )
                    continue
                if batch_id == 2 and raw_idx in b2_continued_set:
                    anomaly_rows.append(
                        {
                            "category": "merged_continuation",
                            "cell_id": cell_id,
                            "batch_id": batch_id,
                            "detail": "Continuation of Batch 1 cell; appended to Batch 1 and removed from Batch 2",
                        }
                    )
                    continue
                if batch_id == 3 and raw_idx in BATCH3_DROP_INDICES:
                    raw_cl = _read_scalar(f, batch["cycle_life"][raw_idx, 0])
                    reason = (
                        "NaN cycle_life (unfinished channel)"
                        if np.isnan(raw_cl)
                        else "Noisy channel excluded per Severson et al."
                    )
                    anomaly_rows.append(
                        {
                            "category": "excluded_cell",
                            "cell_id": cell_id,
                            "batch_id": batch_id,
                            "detail": reason,
                        }
                    )
                    continue

                cl = _read_scalar(f, batch["cycle_life"][raw_idx, 0])
                policy = _decode_matlab_str(f, batch["policy"][raw_idx, 0])
                policy_readable = _decode_matlab_str(f, batch["policy_readable"][raw_idx, 0])
                barcode = _decode_matlab_str(f, batch["barcode"][raw_idx, 0])
                channel_id = _decode_matlab_str(f, batch["channel_id"][raw_idx, 0])

                summary = _read_summary_dict(f, batch["summary"][raw_idx, 0])
                merged_from = ""

                # Merge Batch 2 continuation onto Batch 1 cells b1c0..b1c4
                if batch_id == 1 and raw_idx in BATCH2_CONTINUATION_MAP:
                    b2_idx, add_len = BATCH2_CONTINUATION_MAP[raw_idx]
                    merged_from = f"b2c{b2_idx}"
                    cl = cl + float(add_len)
                    s2 = _read_summary_dict(f2, b2_grp["summary"][b2_idx, 0])
                    n1 = len(summary["cycle"])
                    for fld in SUMMARY_FIELDS:
                        if fld == "cycle":
                            summary[fld] = np.concatenate([summary[fld], s2[fld] + float(n1)])
                        else:
                            summary[fld] = np.concatenate([summary[fld], s2[fld]])

                # Extract Qdlin / Tdlin lazily for target cycles (all <= 150, well inside first segment)
                qdlin, tdlin = _read_qdlin_tdlin_at_cycles(
                    f, batch["cycles"][raw_idx, 0], extract_cycles
                )
                qdlin_list.append(qdlin)
                tdlin_list.append(tdlin)

                # Audit early-cycle (cycles 2..150, 0-idx 1..149) summary glitches
                early_end = min(150, len(summary["QDischarge"]))
                qd_early = summary["QDischarge"][1:early_end]
                ir_early = summary["IR"][1:early_end]
                ct_early = summary["chargetime"][1:early_end]

                glitch_notes: list[str] = []
                qd_bad = np.where((qd_early > 1.2) | (qd_early < 0.7))[0] + 2
                if qd_bad.size > 0:
                    vals = [round(float(qd_early[c - 2]), 3) for c in qd_bad]
                    glitch_notes.append(f"QD_spike@{qd_bad.tolist()}={vals}Ah")
                ir_bad = np.where((ir_early <= 0) | (ir_early > 0.05))[0] + 2
                if ir_bad.size > 0:
                    glitch_notes.append(f"IR_zero_or_spike@{ir_bad.tolist()}")
                ct_bad = np.where((ct_early > 60) | (ct_early <= 0))[0] + 2
                if ct_bad.size > 0:
                    vals = [round(float(ct_early[c - 2]), 1) for c in ct_bad]
                    glitch_notes.append(f"chargetime_spike@{ct_bad.tolist()}={vals}min")

                if glitch_notes:
                    anomaly_rows.append(
                        {
                            "category": "early_summary_glitch",
                            "cell_id": cell_id,
                            "batch_id": batch_id,
                            "detail": "; ".join(glitch_notes),
                        }
                    )

                meta_rows.append(
                    {
                        "cell_idx": len(meta_rows),
                        "cell_id": cell_id,
                        "batch_id": batch_id,
                        "raw_cell_idx": raw_idx,
                        "barcode": barcode,
                        "channel_id": channel_id,
                        "policy": policy,
                        "policy_readable": policy_readable,
                        "cycle_life": round(cl),
                        "log10_cycle_life": float(np.log10(cl)),
                        "n_summary_cycles": len(summary["cycle"]),
                        "cycle1_qd_is_zero": bool(summary["QDischarge"][0] == 0.0),
                        "merged_from_b2": merged_from,
                        "has_early_summary_glitch": bool(glitch_notes),
                        "early_glitch_detail": "; ".join(glitch_notes),
                    }
                )

                # Standardize 1..N cycle index for clean summary table
                n_cyc = len(summary["cycle"])
                cell_sum_df = pd.DataFrame(
                    {
                        "cell_id": cell_id,
                        "batch_id": np.int8(batch_id),
                        "cycle": np.arange(1, n_cyc + 1, dtype=np.int32),
                        "QDischarge": summary["QDischarge"].astype(np.float32),
                        "QCharge": summary["QCharge"].astype(np.float32),
                        "IR": summary["IR"].astype(np.float32),
                        "Tmin": summary["Tmin"].astype(np.float32),
                        "Tavg": summary["Tavg"].astype(np.float32),
                        "Tmax": summary["Tmax"].astype(np.float32),
                        "chargetime": summary["chargetime"].astype(np.float32),
                    }
                )
                summary_frames.append(cell_sum_df)

    meta_df = pd.DataFrame(meta_rows)

    # Assign exact Severson et al. (2019) split indices (verified against Load Data.ipynb & LoadData.m)
    # Ordered as [batch1 (41), batch2 (43), batch3 (40)] -> total 124
    n_b1_b2 = int((meta_df["batch_id"].isin([1, 2])).sum())
    primary_test_idx = set(np.hstack((np.arange(0, n_b1_b2, 2), n_b1_b2 - 1)).tolist())
    train_idx = set(np.arange(1, n_b1_b2 - 1, 2).tolist())
    secondary_test_idx = set(np.arange(n_b1_b2, len(meta_df)).tolist())

    def _split_name(idx: int) -> str:
        if idx in train_idx:
            return "train"
        if idx in primary_test_idx:
            return "primary_test"
        if idx in secondary_test_idx:
            return "secondary_test"
        raise ValueError(f"Unassigned cell index: {idx}")

    meta_df["severson_split"] = [ _split_name(i) for i in meta_df["cell_idx"].tolist() ]

    summary_df = pd.concat(summary_frames, ignore_index=True)
    anomaly_df = pd.DataFrame(anomaly_rows)

    assert vdlin_ref is not None
    npz_payload = {
        "cell_ids": meta_df["cell_id"].to_numpy(dtype="U16"),
        "cycles": np.asarray(extract_cycles, dtype=np.int32),
        "Vdlin": vdlin_ref,
        "Qdlin": np.stack(qdlin_list, axis=0),
        "Tdlin": np.stack(tdlin_list, axis=0),
    }

    meta_df.to_parquet(processed_dir / "cells_meta.parquet", index=False)
    summary_df.to_parquet(processed_dir / "summary_cycles.parquet", index=False)
    np.savez_compressed(processed_dir / "qdlin_tdlin.npz", **npz_payload)

    anomaly_df.to_csv(results_dir / "stage1_anomaly_log.csv", index=False)
    return meta_df, summary_df, npz_payload, anomaly_df


def build_batch_summary(meta_df: pd.DataFrame, summary_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize cell counts, cycle-life quantiles, and missing values per batch & overall."""
    rows = []
    groups: list[tuple[str, pd.DataFrame]] = [
        (f"Batch {bid}", meta_df[meta_df["batch_id"] == bid]) for bid in (1, 2, 3)
    ]
    groups.append(("All (124 cells)", meta_df))

    for label, sub in groups:
        cl = sub["cycle_life"].to_numpy(dtype=float)
        sub_sum = summary_df[summary_df["cell_id"].isin(sub["cell_id"])]
        n_nan_summary = int(sub_sum[["QDischarge", "QCharge", "IR", "Tavg", "chargetime"]].isna().sum().sum())
        rows.append(
            {
                "group": label,
                "n_cells": len(sub),
                "n_train": int((sub["severson_split"] == "train").sum()),
                "n_primary_test": int((sub["severson_split"] == "primary_test").sum()),
                "n_secondary_test": int((sub["severson_split"] == "secondary_test").sum()),
                "cl_min": int(cl.min()),
                "cl_q25": round(float(np.percentile(cl, 25)), 1),
                "cl_median": round(float(np.median(cl)), 1),
                "cl_mean": round(float(cl.mean()), 1),
                "cl_q75": round(float(np.percentile(cl, 75)), 1),
                "cl_max": int(cl.max()),
                "n_cells_cl_lt_100": int((cl < 100).sum()),
                "n_cells_cl_lt_150": int((cl < 150).sum()),
                "n_summary_nan": n_nan_summary,
                "n_cells_with_early_glitch": int(sub["has_early_summary_glitch"].sum()),
            }
        )
    return pd.DataFrame(rows)


def plot_capacity_fade_sample(
    meta_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    n_sample: int = 36,
    out_path: Path = FIGURES_DIR / "01_capacity_fade_sample.png",
) -> None:
    """Plot discharge capacity vs. cycle for a stratified sample of cells colored by cycle life."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ordered = meta_df.sort_values("cycle_life").reset_index(drop=True)
    pick_pos = np.unique(np.linspace(0, len(ordered) - 1, n_sample).round().astype(int))
    sample_meta = ordered.iloc[pick_pos]

    cmap = plt.cm.viridis
    norm = mcolors.Normalize(
        vmin=float(meta_df["cycle_life"].min()),
        vmax=float(meta_df["cycle_life"].max()),
    )

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=200)

    for _, row in sample_meta.iterrows():
        cid = row["cell_id"]
        cl = float(row["cycle_life"])
        sub = summary_df[summary_df["cell_id"] == cid].sort_values("cycle")
        cyc = sub["cycle"].to_numpy(dtype=float)
        qd = sub["QDischarge"].to_numpy(dtype=float)

        # Mask cycle-1 zero placeholder and rare single-cycle DAQ spikes (>1.2 Ah) for clean visual
        valid = (cyc >= 2) & (qd > 0.70) & (qd < 1.20) & (cyc <= cl)
        ax.plot(
            cyc[valid],
            qd[valid],
            color=cmap(norm(cl)),
            linewidth=1.35,
            alpha=0.88,
        )

    ax.axhline(0.88, color="#222222", linestyle="--", linewidth=1.4, label="EOL = 0.88 Ah (80% nominal)")
    ax.axvline(
        DEFAULT_N_CYCLES,
        color="#D55E00",
        linestyle=":",
        linewidth=1.8,
        label=f"Early-prediction cutoff (N = {DEFAULT_N_CYCLES} cycles)",
    )
    ax.axvspan(0, DEFAULT_N_CYCLES, color="#D55E00", alpha=0.07)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label("Cycle Life (cycles to 0.88 Ah)", fontsize=10.0)

    ax.annotate(
        "Most cells look nearly flat in the\nfirst 100 cycles → early capacity\nalone barely separates lifetimes",
        xy=(85, 1.075),
        xytext=(1200, 1.035),
        fontsize=8.8,
        arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 1.2, "connectionstyle": "arc3,rad=-0.12"},
        bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#777777", "alpha": 0.95},
    )

    ax.set_title(
        f"MATR LFP/Graphite Cells: Discharge Capacity Fade (Stratified Sample, n = {len(sample_meta)} of 124)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("Cycle Number", fontsize=10.5)
    ax.set_ylabel("Discharge Capacity (Ah)", fontsize=10.5)
    ax.set_xlim(0, 2300)
    ax.set_ylim(0.85, 1.12)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=9.0, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_cycle_life_histogram(
    meta_df: pd.DataFrame,
    out_path: Path = FIGURES_DIR / "01_cycle_life_histogram.png",
) -> None:
    """Plot overall and per-batch cycle-life histograms (illustrating batch shift)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    batch_colors = {1: "#0072B2", 2: "#D55E00", 3: "#009E73"}
    bins = np.linspace(100, 2300, 23)  # 100-cycle wide bins

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=200)

    # Panel 1: Stacked histogram by batch
    data_by_batch = [
        meta_df.loc[meta_df["batch_id"] == b, "cycle_life"].to_numpy() for b in (1, 2, 3)
    ]
    labels = [
        f"Batch 1 (n={len(data_by_batch[0])}, med={np.median(data_by_batch[0]):.0f})",
        f"Batch 2 (n={len(data_by_batch[1])}, med={np.median(data_by_batch[1]):.0f})",
        f"Batch 3 (n={len(data_by_batch[2])}, med={np.median(data_by_batch[2]):.0f})",
    ]
    ax1.hist(
        data_by_batch,
        bins=bins,
        stacked=True,
        color=[batch_colors[1], batch_colors[2], batch_colors[3]],
        edgecolor="white",
        linewidth=0.7,
        label=labels,
    )
    med_all = float(meta_df["cycle_life"].median())
    ax1.axvline(med_all, color="#111111", linestyle="--", linewidth=1.4, label=f"Overall median = {med_all:.0f}")
    ax1.set_title("Cycle-Life Distribution Across All 124 Cells (Stacked by Batch)", fontsize=10.8, fontweight="bold")
    ax1.set_xlabel("Cycle Life (cycles to 0.88 Ah)", fontsize=10.0)
    ax1.set_ylabel("Number of Cells", fontsize=10.0)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.3, framealpha=0.92)

    # Panel 2: Per-batch boxplot + jittered points (highlights batch-to-batch shift)
    rng = np.random.default_rng(42)
    positions = [1, 2, 3]
    bp = ax2.boxplot(
        data_by_batch,
        positions=positions,
        widths=0.45,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.8},
    )
    for patch, bid in zip(bp["boxes"], (1, 2, 3), strict=True):
        patch.set_facecolor(batch_colors[bid])
        patch.set_alpha(0.35)

    for pos, arr, bid in zip(positions, data_by_batch, (1, 2, 3), strict=True):
        jitter = rng.uniform(-0.14, 0.14, size=len(arr))
        ax2.scatter(
            pos + jitter,
            arr,
            color=batch_colors[bid],
            edgecolor="white",
            linewidth=0.4,
            s=30,
            alpha=0.9,
            zorder=3,
        )

    ax2.set_xticks(positions)
    ax2.set_xticklabels(
        ["Batch 1\n(May 2017, n=41)", "Batch 2\n(Jun 2017, n=43)", "Batch 3\n(Apr 2018, n=40)"],
        fontsize=9.3,
    )
    ax2.set_title("Strong Batch-to-Batch Shift in Cycle Life", fontsize=10.8, fontweight="bold")
    ax2.set_ylabel("Cycle Life (cycles to 0.88 Ah)", fontsize=10.0)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "MATR Dataset (Severson et al., 2019): 124 Cleaned Cells Spanning 148 to 2,237 Cycles",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_stage1(
    extract_cycles: list[int] = EXTRACT_CYCLES,
    raw_dir: Path = DATA_RAW_DIR,
    processed_dir: Path = DATA_PROCESSED_DIR,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, pd.DataFrame]:
    """Execute Stage 1 end-to-end: lazy extract, cache, report, and plot."""
    meta_df, summary_df, npz_payload, anomaly_df = extract_and_cache(
        extract_cycles=extract_cycles,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        results_dir=results_dir,
    )
    batch_summary = build_batch_summary(meta_df, summary_df)
    batch_summary.to_csv(results_dir / "stage1_batch_summary.csv", index=False)

    plot_capacity_fade_sample(
        meta_df,
        summary_df,
        out_path=figures_dir / "01_capacity_fade_sample.png",
    )
    plot_cycle_life_histogram(
        meta_df,
        out_path=figures_dir / "01_cycle_life_histogram.png",
    )

    # Check Qdlin/Tdlin missingness in cached npz
    qdlin_nans = int(np.isnan(npz_payload["Qdlin"]).sum())
    tdlin_nans = int(np.isnan(npz_payload["Tdlin"]).sum())

    print("=== Stage 1 Complete: Lazy Extraction & Caching ===")
    print(f"Cached {len(meta_df)} cells, {len(summary_df):,} per-cycle summary rows.")
    print(
        f"Cached Qdlin & Tdlin for cycles {extract_cycles}: "
        f"shape={npz_payload['Qdlin'].shape}, Qdlin NaNs={qdlin_nans}, Tdlin NaNs={tdlin_nans}"
    )
    print("\n--- Per-Batch & Overall Summary ---")
    print(batch_summary.to_string(index=False))

    print("\n--- Severson Split Counts ---")
    print(meta_df.groupby(["severson_split", "batch_id"]).size().unstack(fill_value=0).to_string())

    glitches = anomaly_df[anomaly_df["category"] == "early_summary_glitch"]
    print(f"\n--- Early-Cycle Summary Glitches (cycles 2..150, {len(glitches)} cells) ---")
    print(glitches[["cell_id", "batch_id", "detail"]].to_string(index=False))

    return {
        "meta": meta_df,
        "summary": summary_df,
        "batch_summary": batch_summary,
        "anomalies": anomaly_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Extract & cache MATR dataset.")
    parser.add_argument(
        "--cycles",
        type=int,
        nargs="+",
        default=EXTRACT_CYCLES,
        help="1-indexed cycle numbers to cache Qdlin/Tdlin (default: config.EXTRACT_CYCLES).",
    )
    args = parser.parse_args()
    run_stage1(extract_cycles=args.cycles)


if __name__ == "__main__":
    main()
