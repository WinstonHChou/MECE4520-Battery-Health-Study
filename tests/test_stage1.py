"""Unit tests for Stage 1: MATR lazy extraction, batch fixes, caching, and split counts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED_DIR, EXTRACT_CYCLES, FIGURES_DIR, RESULTS_DIR


def test_stage1_cache_and_outputs_exist() -> None:
    assert (DATA_PROCESSED_DIR / "cells_meta.parquet").exists()
    assert (DATA_PROCESSED_DIR / "summary_cycles.parquet").exists()
    assert (DATA_PROCESSED_DIR / "qdlin_tdlin.npz").exists()
    assert (RESULTS_DIR / "stage1_batch_summary.csv").exists()
    assert (RESULTS_DIR / "stage1_anomaly_log.csv").exists()
    assert (FIGURES_DIR / "01_capacity_fade_sample.png").exists()
    assert (FIGURES_DIR / "01_cycle_life_histogram.png").exists()


def test_124_cells_and_severson_splits() -> None:
    meta = pd.read_parquet(DATA_PROCESSED_DIR / "cells_meta.parquet")
    assert len(meta) == 124
    assert meta["cell_id"].nunique() == 124
    assert meta["batch_id"].value_counts().to_dict() == {1: 41, 2: 43, 3: 40}
    assert meta["severson_split"].value_counts().to_dict() == {
        "train": 41,
        "primary_test": 43,
        "secondary_test": 40,
    }
    # Check merged Batch 1 -> Batch 2 cycle lives match published totals
    merged = meta.set_index("cell_id")
    assert int(merged.loc["b1c0", "cycle_life"]) == 1852
    assert int(merged.loc["b1c1", "cycle_life"]) == 2160
    assert int(merged.loc["b1c2", "cycle_life"]) == 2237
    assert int(merged.loc["b1c3", "cycle_life"]) == 1434
    assert int(merged.loc["b1c4", "cycle_life"]) == 1709
    assert int(meta["cycle_life"].min()) == 148
    assert int(meta["cycle_life"].max()) == 2237


def test_qdlin_tdlin_npz_integrity() -> None:
    npz = np.load(DATA_PROCESSED_DIR / "qdlin_tdlin.npz")
    assert npz["cell_ids"].shape == (124,)
    assert npz["cycles"].tolist() == EXTRACT_CYCLES
    assert npz["Vdlin"].shape == (1000,)
    assert npz["Qdlin"].shape == (124, len(EXTRACT_CYCLES), 1000)
    assert npz["Tdlin"].shape == (124, len(EXTRACT_CYCLES), 1000)
    assert int(np.isnan(npz["Qdlin"]).sum()) == 0
    assert int(np.isnan(npz["Tdlin"]).sum()) == 0
