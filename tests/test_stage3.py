"""Unit tests for Stage 3: SUPERVISED REGRESSION modeling & Severson benchmark checks."""

from __future__ import annotations

import pandas as pd

from src.config import FIGURES_DIR, N_RANDOM_SPLITS, RESULTS_DIR, SENSOR_FEATURES


def test_stage3_outputs_exist() -> None:
    expected_csvs = [
        "stage3_protocol1_severson.csv",
        "stage3_protocol1_policy_sensitivity.csv",
        "stage3_protocol2_random8020.csv",
        "stage3_protocol3_lobo.csv",
        "stage3_severson_predictions.csv",
        "stage3_linear_coefficients.csv",
    ]
    for name in expected_csvs:
        assert (RESULTS_DIR / name).exists(), f"Missing {name}"
    assert (FIGURES_DIR / "03_model_comparison.png").exists()


def test_stage3_severson_benchmark_sanity() -> None:
    p1 = pd.read_csv(RESULTS_DIR / "stage3_protocol1_severson.csv").set_index("model")
    assert len(p1) == 8
    assert p1[["primary_rmse", "secondary_rmse", "primary_mpe_pct", "secondary_mpe_pct"]].isna().sum().sum() == 0

    # Sanity check against Severson et al. (2019) published benchmarks:
    # Constant ~400 primary; Single-Feature Variance ~138 primary / ~196 secondary;
    # Elastic Net ~100 primary / ~214 secondary.
    const_p = float(p1.loc["Constant (Train Mean)", "primary_rmse"])
    assert 380.0 <= const_p <= 425.0

    var_p = float(p1.loc["Single-Feature (log10 Var ΔQ)", "primary_rmse"])
    var_s = float(p1.loc["Single-Feature (log10 Var ΔQ)", "secondary_rmse"])
    assert 125.0 <= var_p <= 150.0
    assert 180.0 <= var_s <= 215.0

    en_p = float(p1.loc["Elastic Net", "primary_rmse"])
    assert 85.0 <= en_p <= 135.0
    assert en_p < var_p  # Multi-feature Elastic Net improves primary test over 1-feature


def test_stage3_protocols_and_coefficients() -> None:
    p2 = pd.read_csv(RESULTS_DIR / "stage3_protocol2_random8020.csv")
    assert len(p2) == 8
    assert (p2["n_splits"] == N_RANDOM_SPLITS).all()
    assert p2[["rmse_mean", "rmse_std", "mpe_mean_pct"]].isna().sum().sum() == 0

    p3 = pd.read_csv(RESULTS_DIR / "stage3_protocol3_lobo.csv")
    assert len(p3) == 8
    assert p3[["holdout_b1_rmse", "holdout_b2_rmse", "holdout_b3_rmse"]].isna().sum().sum() == 0

    preds = pd.read_csv(RESULTS_DIR / "stage3_severson_predictions.csv")
    assert len(preds) == 124
    assert preds.isna().sum().sum() == 0

    coefs = pd.read_csv(RESULTS_DIR / "stage3_linear_coefficients.csv")
    assert set(coefs["model"]) == {"Ridge (L2)", "LASSO (L1)", "Elastic Net"}
    assert len(coefs) == 3 * len(SENSOR_FEATURES)
    # LASSO and Elastic Net must retain dq_log10_var as non-zero
    for m in ("LASSO (L1)", "Elastic Net"):
        sub = coefs[(coefs["model"] == m) & (coefs["feature"] == "dq_log10_var")]
        assert bool(sub["is_nonzero"].iloc[0]) is True
