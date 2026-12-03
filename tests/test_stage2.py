"""Unit tests for Stage 2: health-indicator features, Spearman correlations, and audit flags."""

from __future__ import annotations

import pandas as pd

from src.config import (
    ALL_EXTRACTED_FEATURES,
    CELL_IDS,
    DROPPED_FEATURES,
    FEATURE_SET_FULL_CLEAN,
    FIGURES_DIR,
    RESULTS_DIR,
)


def test_stage2_outputs_exist() -> None:
    for fname in [
        "features_per_cycle.csv",
        "stage2_spearman_correlations.csv",
        "stage2_feature_audit.csv",
    ]:
        assert (RESULTS_DIR / fname).exists(), f"Missing {fname}"
    assert (FIGURES_DIR / "02_spearman_heatmap.png").exists()
    assert (FIGURES_DIR / "02_ic_curves_example.png").exists()


def test_feature_dimensions_and_clean_completeness() -> None:
    df = pd.read_csv(RESULTS_DIR / "features_per_cycle.csv")
    assert len(df) == 636
    for feat in ALL_EXTRACTED_FEATURES:
        assert feat in df.columns

    # Discharge-side clean features should have 0 missing values across all 636 cycles
    discharge_clean = [f for f in FEATURE_SET_FULL_CLEAN if not f.startswith("t_charge_")]
    assert int(df[discharge_clean].isna().sum().sum()) == 0

    # Charge-side clean features should only be missing on the 3 unlogged-charge cycles (#90 on B0005/6/7)
    charge_clean = [f for f in FEATURE_SET_FULL_CLEAN if f.startswith("t_charge_")]
    for fc in charge_clean:
        assert int(df[fc].isna().sum()) == 3


def test_spearman_consistency_and_drop_flags() -> None:
    corr = pd.read_csv(RESULTS_DIR / "stage2_spearman_correlations.csv").set_index("feature")
    audit = pd.read_csv(RESULTS_DIR / "stage2_feature_audit.csv").set_index("feature")

    for feat in FEATURE_SET_FULL_CLEAN:
        assert audit.loc[feat, "status"] == "keep"
        assert bool(audit.loc[feat, "sign_consistent_all_4_cells"]) is True
        for cid in CELL_IDS:
            assert abs(float(corr.loc[feat, cid])) > 0.85

    for feat in DROPPED_FEATURES:
        assert audit.loc[feat, "status"] == "drop_flagged"
