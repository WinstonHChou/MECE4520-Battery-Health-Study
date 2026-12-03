"""Unit tests for Stage 0: MATR raw HDF5 files, sizes, keys, and cell counts."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import BATCH_FILES, DATA_RAW_DIR, RESULTS_DIR


def test_raw_files_present_and_verified() -> None:
    if not DATA_RAW_DIR.exists() or not any(DATA_RAW_DIR.glob("*.mat")):
        pytest.skip("Raw HDF5 files in data/raw/ are git-ignored and not present locally.")
    for info in BATCH_FILES.values():
        path = DATA_RAW_DIR / info["filename"]
        assert path.exists(), f"Missing raw file: {path}"
        assert path.stat().st_size == info["expected_bytes"]


def test_stage0_summary_counts() -> None:
    df = pd.read_csv(RESULTS_DIR / "stage0_raw_inspection.csv").set_index("batch_id")
    assert int(df.loc[1, "n_raw_cells"]) == 46
    assert int(df.loc[2, "n_raw_cells"]) == 48
    assert int(df.loc[3, "n_raw_cells"]) == 46
    assert int(df["n_raw_cells"].sum()) == 140
    assert bool(df["size_verified"].all())
    assert int(df.loc[3, "n_nan_cycle_life"]) == 2
