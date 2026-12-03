"""Unit tests for Stage 2: MATR early-cycle feature engineering & Spearman audit."""

from __future__ import annotations

import pandas as pd

from src.config import ALL_FEATURES, DEFAULT_N_CYCLES, FIGURES_DIR, RESULTS_DIR


def test_stage2_outputs_exist() -> None:
    assert (RESULTS_DIR / f"features_N{DEFAULT_N_CYCLES}.csv").exists()
    assert (RESULTS_DIR / "stage2_spearman_correlations.csv").exists()
    assert (RESULTS_DIR / "stage2_feature_audit.csv").exists()
    assert (FIGURES_DIR / "02_spearman_heatmap.png").exists()
    assert (FIGURES_DIR / "02_delta_q_curves.png").exists()


def test_stage2_feature_completeness_and_signal() -> None:
    feat = pd.read_csv(RESULTS_DIR / f"features_N{DEFAULT_N_CYCLES}.csv")
    assert len(feat) == 124
    for col in ALL_FEATURES:
        assert col in feat.columns
        assert int(feat[col].isna().sum()) == 0
        assert float(feat[col].std()) > 0.0

    corr = pd.read_csv(RESULTS_DIR / "stage2_spearman_correlations.csv").set_index("feature")
    # Strongest predictor must be dq_log10_var with |rho| > 0.88
    assert float(corr.loc["dq_log10_var", "pooled_all_124"]) < -0.88

    # Verify Simpson's paradox flag on internal resistance
    audit = pd.read_csv(RESULTS_DIR / "stage2_feature_audit.csv").set_index("feature")
    assert bool(audit.loc["ir_mean", "simpsons_paradox"]) is True
