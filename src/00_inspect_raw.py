"""Stage 0: Data access & lazy HDF5 v7.3 inspection of the three MATR .mat files.

Verifies exact file sizes, inspects top-level and `batch` HDF5 keys, counts raw
cells per batch, and summarizes the raw `cycle_life` distribution without loading
within-cycle time series into memory.

Outputs:
  - results/stage0_raw_inspection.csv : Per-batch file size, keys, cell counts, and cycle_life stats
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import h5py
import numpy as np
import pandas as pd

from src.config import BATCH_FILES, DATA_RAW_DIR, RESULTS_DIR


def _read_scalar_or_nan(f: h5py.File, ref: h5py.Reference) -> float:
    arr = np.asarray(f[ref][()], dtype=float).ravel()
    if arr.size == 0 or not np.isfinite(arr[0]):
        return float("nan")
    return float(arr[0])


def run_stage0(
    raw_dir: Path = DATA_RAW_DIR,
    results_dir: Path = RESULTS_DIR,
) -> pd.DataFrame:
    """Inspect all three raw HDF5 .mat files lazily and report key summary statistics."""
    results_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    all_raw_cl = []

    print("=== Stage 0: MATR / Severson et al. (2019) Raw HDF5 Inspection ===\n")

    for batch_id, info in BATCH_FILES.items():
        path = raw_dir / info["filename"]
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Download from {info['url']} or run "
                "`uv run python scripts/download_data.py`."
            )

        size_bytes = path.stat().st_size
        size_gib = size_bytes / (1024**3)
        size_ok = size_bytes == info["expected_bytes"]

        with h5py.File(path, "r") as f:
            top_keys = sorted(f.keys())
            batch = f["batch"]
            batch_keys = sorted(batch.keys())
            n_cells = int(batch["summary"].shape[0])

            # Check sub-keys of summary and cycles on cell 0 (lazy)
            summary_keys = sorted(f[batch["summary"][0, 0]].keys())
            cycle_keys = sorted(f[batch["cycles"][0, 0]].keys())
            vdlin_len = int(np.asarray(f[batch["Vdlin"][0, 0]][()]).size)

            cycle_lives = []
            n_summary_cycles = []
            for i in range(n_cells):
                cl = _read_scalar_or_nan(f, batch["cycle_life"][i, 0])
                cycle_lives.append(cl)
                q_dis = np.asarray(f[batch["summary"][i, 0]]["QDischarge"][()]).ravel()
                n_summary_cycles.append(int(q_dis.size))

        cl_arr = np.asarray(cycle_lives, dtype=float)
        valid_cl = cl_arr[np.isfinite(cl_arr)]
        n_missing_cl = int(np.isnan(cl_arr).sum())
        n_lt_100_cl = int((valid_cl < 100).sum())
        n_lt_100_sum = int((np.asarray(n_summary_cycles) < 100).sum())

        for idx, cl_val in enumerate(cycle_lives):
            all_raw_cl.append(
                {
                    "batch_id": batch_id,
                    "raw_cell_idx": idx,
                    "cell_key": f"b{batch_id}c{idx}",
                    "raw_cycle_life": cl_val,
                    "n_summary_cycles": n_summary_cycles[idx],
                }
            )

        print(f"Batch {batch_id}: {info['filename']}")
        print(
            f"  File size     : {size_bytes:,} bytes ({size_gib:.2f} GiB) "
            f"[{'OK' if size_ok else 'SIZE MISMATCH'}]"
        )
        print(f"  Top-level keys: {top_keys}")
        print(f"  batch keys    : {batch_keys}")
        print(f"  summary keys  : {summary_keys}")
        print(f"  cycles keys   : {cycle_keys} (Vdlin length = {vdlin_len})")
        print(
            f"  Raw cells     : {n_cells} | missing/NaN cycle_life: {n_missing_cl} | "
            f"summary len < 100: {n_lt_100_sum}"
        )
        if valid_cl.size > 0:
            q25, q50, q75 = np.percentile(valid_cl, [25, 50, 75])
            print(
                f"  cycle_life    : min={valid_cl.min():.0f}, Q25={q25:.0f}, "
                f"median={q50:.0f}, mean={valid_cl.mean():.1f}, Q75={q75:.0f}, "
                f"max={valid_cl.max():.0f}"
            )
        if n_missing_cl > 0:
            miss_keys = [f"b{batch_id}c{i}" for i, v in enumerate(cycle_lives) if np.isnan(v)]
            print(f"  NaN cycle_life cells: {miss_keys}")
        print()

        summary_rows.append(
            {
                "batch_id": batch_id,
                "filename": info["filename"],
                "size_bytes": size_bytes,
                "size_gib": round(size_gib, 3),
                "size_verified": size_ok,
                "top_keys": ";".join(top_keys),
                "batch_keys": ";".join(batch_keys),
                "n_raw_cells": n_cells,
                "n_nan_cycle_life": n_missing_cl,
                "n_cycle_life_lt_100": n_lt_100_cl,
                "n_summary_len_lt_100": n_lt_100_sum,
                "cl_min": float(valid_cl.min()) if valid_cl.size else np.nan,
                "cl_q25": float(np.percentile(valid_cl, 25)) if valid_cl.size else np.nan,
                "cl_median": float(np.median(valid_cl)) if valid_cl.size else np.nan,
                "cl_mean": round(float(valid_cl.mean()), 2) if valid_cl.size else np.nan,
                "cl_q75": float(np.percentile(valid_cl, 75)) if valid_cl.size else np.nan,
                "cl_max": float(valid_cl.max()) if valid_cl.size else np.nan,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    raw_cells_df = pd.DataFrame(all_raw_cl)

    summary_df.to_csv(results_dir / "stage0_raw_inspection.csv", index=False)
    raw_cells_df.to_csv(results_dir / "stage0_raw_cell_list.csv", index=False)

    total_cells = int(summary_df["n_raw_cells"].sum())
    total_gib = float(summary_df["size_gib"].sum())
    print(f"Total raw cells across 3 batches: {total_cells} ({total_gib:.2f} GiB total)")
    return summary_df


if __name__ == "__main__":
    run_stage0()
