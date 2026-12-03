"""Unit tests for Stage 1: data loading, cleaning, SOH, and RUL definitions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CELL_IDS, EOL_THRESHOLD_AH, RATED_CAPACITY_AH, RESULTS_DIR


def test_stage1_outputs_exist() -> None:
    for fname in [
        "all_cycles_raw.csv",
        "discharge_cycles_clean.csv",
        "stage1_cleaning_log.csv",
        "stage1_eol_summary.csv",
    ]:
        assert (RESULTS_DIR / fname).exists(), f"Missing {fname}"


def test_discharge_cycle_counts_and_validity() -> None:
    clean = pd.read_csv(RESULTS_DIR / "discharge_cycles_clean.csv")
    expected_counts = {"B0005": 168, "B0006": 168, "B0007": 168, "B0018": 132}
    assert set(clean["cell_id"].unique()) == set(CELL_IDS)
    for cid, count in expected_counts.items():
        sub = clean[clean["cell_id"] == cid]
        assert len(sub) == count
        assert (sub["capacity_ah"] > 0).all()
        assert sub["capacity_ah"].notna().all()
        assert np.allclose(sub["soh"], sub["capacity_ah"] / RATED_CAPACITY_AH)


def test_eol_and_b0007_censoring() -> None:
    clean = pd.read_csv(RESULTS_DIR / "discharge_cycles_clean.csv")
    expected_eol = {"B0005": 125, "B0006": 109, "B0018": 97}
    for cid, eol_cyc in expected_eol.items():
        sub = clean[clean["cell_id"] == cid].sort_values("cycle_index")
        assert bool(sub["reached_eol"].iloc[0]) is True
        assert int(sub["eol_cycle"].iloc[0]) == eol_cyc
        assert float(sub[sub["cycle_index"] == eol_cyc]["capacity_ah"].iloc[0]) <= EOL_THRESHOLD_AH
        assert float(sub[sub["cycle_index"] == eol_cyc - 1]["capacity_ah"].iloc[0]) > EOL_THRESHOLD_AH
        assert float(sub[sub["cycle_index"] == eol_cyc]["rul_cycles"].iloc[0]) == 0.0
        assert float(sub[sub["cycle_index"] == 1]["rul_cycles"].iloc[0]) == float(eol_cyc - 1)

    b07 = clean[clean["cell_id"] == "B0007"]
    assert bool(b07["reached_eol"].iloc[0]) is False
    assert b07["eol_cycle"].isna().all()
    assert b07["rul_cycles"].isna().all()
    assert b07["capacity_ah"].min() > EOL_THRESHOLD_AH
