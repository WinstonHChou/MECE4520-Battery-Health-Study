"""Stage 3: SUPERVISED REGRESSION modeling, validation protocols, and benchmark checks.

Learning Type:
  SUPERVISED REGRESSION — one row per cell, target = log10(cycle_life),
  predictions inverted via 10 ** y_pred to report RMSE (cycles) and
  Mean Percent Error (MPE = mean(|y - y_hat| / y) * 100%).

Validation Protocols (strictly leak-free; all scalers & CV tuning inside training folds):
  - Protocol 1 (Severson et al. 2019 split): 41 train / 43 primary test (B1+B2) / 40 secondary test (B3)
  - Protocol 2 (Repeated random 80/20): 25 deterministic splits over all 124 cells (mean +/- std)
  - Protocol 3 (Leave-One-Batch-Out, LOBO): train on 2 batches, test on held-out 3rd batch

Outputs:
  - results/stage3_protocol1_severson.csv
  - results/stage3_protocol1_policy_sensitivity.csv
  - results/stage3_protocol2_random8020.csv
  - results/stage3_protocol3_lobo.csv
  - results/stage3_severson_predictions.csv
  - results/stage3_linear_coefficients.csv
  - figures/03_model_comparison.png
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import GridSearchCV, KFold, ShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    ALL_FEATURES,
    DEFAULT_FEATURE_SET,
    DEFAULT_N_CYCLES,
    FIGURES_DIR,
    N_RANDOM_SPLITS,
    RANDOM_SEED,
    RANDOM_TEST_SIZE,
    RESULTS_DIR,
    SENSOR_FEATURES,
    TARGET_TRANSFORM,
)

# Simplest-first ordering for all tables and figures
MODEL_ORDER = [
    "Constant (Train Mean)",
    "Single-Feature (log10 Var ΔQ)",
    "Ridge (L2)",
    "LASSO (L1)",
    "Elastic Net",
    "Random Forest",
    "Gradient Boosting",
    "SVR (RBF)",
]


def get_feature_columns(feature_set: str = DEFAULT_FEATURE_SET) -> list[str]:
    """Return ordered list of feature columns for the requested config flag."""
    if feature_set == "sensor_only":
        return list(SENSOR_FEATURES)
    if feature_set == "full_with_policy":
        return list(ALL_FEATURES)
    raise ValueError(f"Unknown feature_set={feature_set!r}; expected 'sensor_only' or 'full_with_policy'.")


def target_forward(y_cycles: np.ndarray, transform: str = TARGET_TRANSFORM) -> np.ndarray:
    """Transform cycle_life into modeling target space."""
    arr = np.asarray(y_cycles, dtype=float)
    if transform == "log10":
        return np.log10(arr)
    if transform == "none":
        return arr
    raise ValueError(f"Unsupported TARGET_TRANSFORM={transform!r}")


def target_inverse(y_transformed: np.ndarray, transform: str = TARGET_TRANSFORM) -> np.ndarray:
    """Invert predictions from target space back to cycle counts."""
    arr = np.asarray(y_transformed, dtype=float)
    if transform == "log10":
        return np.power(10.0, arr)
    if transform == "none":
        return arr
    raise ValueError(f"Unsupported TARGET_TRANSFORM={transform!r}")


def compute_metrics(y_true_cycles: np.ndarray, y_pred_cycles: np.ndarray) -> dict[str, float]:
    """Compute RMSE (cycles) and Mean Percent Error (MPE, %) in original cycle units."""
    yt = np.asarray(y_true_cycles, dtype=float)
    yp = np.asarray(y_pred_cycles, dtype=float)
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    mpe_pct = float(np.mean(np.abs(yt - yp) / yt) * 100.0)
    return {"rmse": rmse, "mpe_pct": mpe_pct}


def build_model_specs(
    random_state: int = RANDOM_SEED,
    cv_splits: int = 5,
) -> dict[str, Callable[[], BaseEstimator]]:
    """Return factory functions for all 8 SUPERVISED REGRESSION models (simplest first)."""
    inner_cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    return {
        "Constant (Train Mean)": lambda: DummyRegressor(strategy="mean"),
        "Single-Feature (log10 Var ΔQ)": lambda: LinearRegression(),
        "Ridge (L2)": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", RidgeCV(alphas=np.logspace(-3, 4, 50), cv=inner_cv)),
            ]
        ),
        "LASSO (L1)": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LassoCV(
                        alphas=np.logspace(-4, 1, 50),
                        cv=inner_cv,
                        max_iter=50_000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Elastic Net": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    ElasticNetCV(
                        l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 1.0],
                        alphas=np.logspace(-4, 1, 40),
                        cv=inner_cv,
                        max_iter=50_000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random Forest": lambda: GridSearchCV(
            RandomForestRegressor(random_state=random_state),
            param_grid={
                "n_estimators": [200],
                "max_depth": [3, 5, None],
                "min_samples_leaf": [1, 2, 4],
            },
            cv=inner_cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        ),
        "Gradient Boosting": lambda: GridSearchCV(
            GradientBoostingRegressor(random_state=random_state),
            param_grid={
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.03, 0.05, 0.1],
                "max_depth": [2, 3],
            },
            cv=inner_cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        ),
        "SVR (RBF)": lambda: GridSearchCV(
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", SVR(kernel="rbf")),
                ]
            ),
            param_grid={
                "model__C": [0.5, 1.0, 5.0, 10.0, 50.0, 100.0],
                "model__gamma": [0.001, 0.005, 0.01, 0.05, "scale"],
                "model__epsilon": [0.01, 0.03, 0.05],
            },
            cv=inner_cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        ),
    }


def _select_model_columns(model_name: str, feature_cols: list[str]) -> list[str]:
    """Single-Feature model uses only dq_log10_var; all other models use feature_cols."""
    if model_name == "Single-Feature (log10 Var ΔQ)":
        return ["dq_log10_var"]
    return feature_cols


def _summarize_fitted_model(model_name: str, estimator: BaseEstimator) -> tuple[str, int | None]:
    """Extract readable best hyperparameters and count of non-zero linear coefficients."""
    if model_name == "Constant (Train Mean)":
        return "mean(log10_y)", 0
    if model_name == "Single-Feature (log10 Var ΔQ)":
        return "OLS on dq_log10_var", 1
    if model_name == "Ridge (L2)":
        m = estimator.named_steps["model"]
        n_nz = int(np.sum(np.abs(m.coef_) > 1e-8))
        return f"alpha={m.alpha_:.4g}", n_nz
    if model_name == "LASSO (L1)":
        m = estimator.named_steps["model"]
        n_nz = int(np.sum(np.abs(m.coef_) > 1e-8))
        return f"alpha={m.alpha_:.4g}", n_nz
    if model_name == "Elastic Net":
        m = estimator.named_steps["model"]
        n_nz = int(np.sum(np.abs(m.coef_) > 1e-8))
        return f"alpha={m.alpha_:.4g}, l1_ratio={m.l1_ratio_:.2f}", n_nz
    if isinstance(estimator, GridSearchCV):
        bp = estimator.best_params_
        cleaned = ", ".join(f"{k.replace('model__', '')}={v}" for k, v in bp.items())
        return cleaned, None
    return "", None


def fit_and_predict(
    model_name: str,
    builder: Callable[[], BaseEstimator],
    df_train: pd.DataFrame,
    df_eval: pd.DataFrame,
    feature_cols: list[str],
    transform: str = TARGET_TRANSFORM,
) -> tuple[BaseEstimator, np.ndarray]:
    """Fit a SUPERVISED REGRESSION model strictly on df_train and predict cycles on df_eval."""
    cols = _select_model_columns(model_name, feature_cols)
    x_train = df_train[cols].to_numpy(dtype=float)
    y_train = target_forward(df_train["cycle_life"].to_numpy(dtype=float), transform=transform)
    x_eval = df_eval[cols].to_numpy(dtype=float)

    est = builder()
    est.fit(x_train, y_train)
    y_pred_cycles = target_inverse(est.predict(x_eval), transform=transform)
    return est, y_pred_cycles


def run_protocol1_severson(
    feat_df: pd.DataFrame,
    feature_cols: list[str],
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Protocol 1: Exact Severson et al. (2019) Train / Primary Test / Secondary Test split."""
    df_tr = feat_df[feat_df["severson_split"] == "train"].copy()

    specs = build_model_specs(random_state=random_state)
    summary_rows: list[dict[str, Any]] = []
    pred_df = feat_df[
        ["cell_idx", "cell_id", "batch_id", "severson_split", "policy_readable", "cycle_life"]
    ].copy()
    coef_records: list[dict[str, Any]] = []

    for model_name in MODEL_ORDER:
        est, pred_all = fit_and_predict(
            model_name=model_name,
            builder=specs[model_name],
            df_train=df_tr,
            df_eval=feat_df,
            feature_cols=feature_cols,
        )
        col_slug = (
            model_name.lower()
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("-", "_")
            .replace("Δ", "d")
        )
        pred_df[f"pred_{col_slug}"] = pred_all

        # Slice predictions back onto train / primary / secondary / primary-per-batch
        tr_mask = (feat_df["severson_split"] == "train").to_numpy()
        p_mask = (feat_df["severson_split"] == "primary_test").to_numpy()
        p_b1_mask = p_mask & (feat_df["batch_id"] == 1).to_numpy()
        p_b2_mask = p_mask & (feat_df["batch_id"] == 2).to_numpy()
        s_mask = (feat_df["severson_split"] == "secondary_test").to_numpy()

        y_true = feat_df["cycle_life"].to_numpy(dtype=float)
        m_tr = compute_metrics(y_true[tr_mask], pred_all[tr_mask])
        m_p = compute_metrics(y_true[p_mask], pred_all[p_mask])
        m_p_b1 = compute_metrics(y_true[p_b1_mask], pred_all[p_b1_mask])
        m_p_b2 = compute_metrics(y_true[p_b2_mask], pred_all[p_b2_mask])
        m_s = compute_metrics(y_true[s_mask], pred_all[s_mask])

        best_params, n_nz = _summarize_fitted_model(model_name, est)
        summary_rows.append(
            {
                "model": model_name,
                "train_rmse": m_tr["rmse"],
                "train_mpe_pct": m_tr["mpe_pct"],
                "primary_rmse": m_p["rmse"],
                "primary_mpe_pct": m_p["mpe_pct"],
                "primary_b1_rmse": m_p_b1["rmse"],
                "primary_b2_rmse": m_p_b2["rmse"],
                "secondary_rmse": m_s["rmse"],
                "secondary_mpe_pct": m_s["mpe_pct"],
                "n_nonzero_features": n_nz,
                "best_params": best_params,
            }
        )

        # Save standardized coefficients for regularized linear models (Ridge, LASSO, Elastic Net)
        if model_name in ("Ridge (L2)", "LASSO (L1)", "Elastic Net"):
            lin = est.named_steps["model"]
            for feat_name, coef_val in zip(feature_cols, lin.coef_, strict=True):
                coef_records.append(
                    {
                        "model": model_name,
                        "feature": feat_name,
                        "std_coef": float(coef_val),
                        "abs_std_coef": float(abs(coef_val)),
                        "is_nonzero": bool(abs(coef_val) > 1e-8),
                    }
                )

    summary_df = pd.DataFrame(summary_rows)
    coef_df = pd.DataFrame(coef_records)
    return summary_df, pred_df, coef_df


def run_protocol2_random_splits(
    feat_df: pd.DataFrame,
    feature_cols: list[str],
    n_splits: int = N_RANDOM_SPLITS,
    test_size: float = RANDOM_TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Protocol 2: Repeated random 80/20 splits across all 124 cells (mean +/- std)."""
    splitter = ShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=random_state)
    splits = list(splitter.split(feat_df))

    rows: list[dict[str, Any]] = []
    for model_name in MODEL_ORDER:
        split_rmses: list[float] = []
        split_mpes: list[float] = []
        batch_true: dict[int, list[np.ndarray]] = {1: [], 2: [], 3: []}
        batch_pred: dict[int, list[np.ndarray]] = {1: [], 2: [], 3: []}

        for split_i, (tr_idx, te_idx) in enumerate(splits):
            specs = build_model_specs(random_state=random_state + split_i)
            df_tr = feat_df.iloc[tr_idx]
            df_te = feat_df.iloc[te_idx]

            _, y_pred = fit_and_predict(
                model_name=model_name,
                builder=specs[model_name],
                df_train=df_tr,
                df_eval=df_te,
                feature_cols=feature_cols,
            )
            y_true = df_te["cycle_life"].to_numpy(dtype=float)
            m = compute_metrics(y_true, y_pred)
            split_rmses.append(m["rmse"])
            split_mpes.append(m["mpe_pct"])

            b_ids = df_te["batch_id"].to_numpy()
            for bid in (1, 2, 3):
                bmask = b_ids == bid
                if np.any(bmask):
                    batch_true[bid].append(y_true[bmask])
                    batch_pred[bid].append(y_pred[bmask])

        per_batch_rmse = {}
        for bid in (1, 2, 3):
            yt_b = np.concatenate(batch_true[bid])
            yp_b = np.concatenate(batch_pred[bid])
            per_batch_rmse[f"batch{bid}_rmse"] = compute_metrics(yt_b, yp_b)["rmse"]

        rows.append(
            {
                "model": model_name,
                "n_splits": n_splits,
                "rmse_mean": float(np.mean(split_rmses)),
                "rmse_std": float(np.std(split_rmses, ddof=1)),
                "rmse_median": float(np.median(split_rmses)),
                "mpe_mean_pct": float(np.mean(split_mpes)),
                "mpe_std_pct": float(np.std(split_mpes, ddof=1)),
                **per_batch_rmse,
            }
        )

    return pd.DataFrame(rows)


def run_protocol3_lobo(
    feat_df: pd.DataFrame,
    feature_cols: list[str],
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Protocol 3: Leave-One-Batch-Out (train on 2 batches, test on held-out 3rd batch)."""
    specs = build_model_specs(random_state=random_state)
    rows: list[dict[str, Any]] = []

    for model_name in MODEL_ORDER:
        rec: dict[str, Any] = {"model": model_name}
        rmses: list[float] = []
        mpes: list[float] = []

        for holdout_batch in (1, 2, 3):
            df_tr = feat_df[feat_df["batch_id"] != holdout_batch]
            df_te = feat_df[feat_df["batch_id"] == holdout_batch]
            _, y_pred = fit_and_predict(
                model_name=model_name,
                builder=specs[model_name],
                df_train=df_tr,
                df_eval=df_te,
                feature_cols=feature_cols,
            )
            m = compute_metrics(df_te["cycle_life"].to_numpy(dtype=float), y_pred)
            rec[f"holdout_b{holdout_batch}_rmse"] = m["rmse"]
            rec[f"holdout_b{holdout_batch}_mpe_pct"] = m["mpe_pct"]
            rmses.append(m["rmse"])
            mpes.append(m["mpe_pct"])

        rec["lobo_mean_rmse"] = float(np.mean(rmses))
        rec["lobo_mean_mpe_pct"] = float(np.mean(mpes))
        rows.append(rec)

    return pd.DataFrame(rows)


def plot_model_comparison(
    p1_df: pd.DataFrame,
    p2_df: pd.DataFrame,
    out_path: Path = FIGURES_DIR / "03_model_comparison.png",
) -> None:
    """Plot Protocol 1 (Severson split) vs. Protocol 2 (25x random 80/20) RMSE comparison."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=200, sharey=True)

    models = p1_df["model"].tolist()
    y_pos = np.arange(len(models))
    bar_h = 0.36

    # Panel 1: Protocol 1 (Severson split — Primary B1+B2 vs. Secondary Batch 3)
    b1 = ax1.barh(
        y_pos - bar_h / 2,
        p1_df["primary_rmse"],
        height=bar_h,
        color="#0072B2",
        alpha=0.92,
        label="Primary Test (Batches 1–2, n=43)",
    )
    b2 = ax1.barh(
        y_pos + bar_h / 2,
        p1_df["secondary_rmse"],
        height=bar_h,
        color="#D55E00",
        alpha=0.90,
        label="Secondary Test (Unseen Batch 3, n=40)",
    )

    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            ax1.text(
                w + 6,
                bar.get_y() + bar.get_height() / 2,
                f"{w:.0f}",
                va="center",
                ha="left",
                fontsize=8.2,
                color="#222222",
            )

    ax1.axvline(100, color="#0072B2", linestyle=":", linewidth=1.1, alpha=0.65)
    ax1.axvline(196, color="#D55E00", linestyle=":", linewidth=1.1, alpha=0.65)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(models, fontsize=9.2)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(float(p1_df["secondary_rmse"].max()) + 65, 575))
    ax1.set_xlabel("Test RMSE (cycles, lower is better)", fontsize=9.6)
    ax1.set_title(
        "Protocol 1: Severson et al. (2019) Split\n(Train: 41 B1–B2 cells | Dotted: published 100 & 196)",
        fontsize=10.4,
        fontweight="bold",
    )
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=8.3, framealpha=0.95)

    # Panel 2: Protocol 2 (25x random 80/20 splits across all 124 cells)
    means = p2_df["rmse_mean"].to_numpy()
    stds = p2_df["rmse_std"].to_numpy()
    colors_p2 = ["#777777" if i == 0 else "#009E73" for i in range(len(models))]

    bars_p2 = ax2.barh(
        y_pos,
        means,
        xerr=stds,
        height=0.56,
        color=colors_p2,
        alpha=0.90,
        capsize=3.5,
        error_kw={"ecolor": "#222222", "elinewidth": 1.1},
    )
    for bar, m_val, s_val in zip(bars_p2, means, stds, strict=True):
        ax2.text(
            m_val + s_val + 6,
            bar.get_y() + bar.get_height() / 2,
            f"{m_val:.0f} ± {s_val:.0f}",
            va="center",
            ha="left",
            fontsize=8.3,
            color="#222222",
        )

    ax2.set_xlim(0, max(float((means + stds).max()) + 95, 520))
    ax2.set_xlabel("Test RMSE (cycles, mean ± 1 SD across 25 splits)", fontsize=9.6)
    ax2.set_title(
        f"Protocol 2: {int(p2_df['n_splits'].iloc[0])}× Random 80/20 Splits (All 124 Cells)\n"
        "(All 3 batches represented in training — no batch shift)",
        fontsize=10.4,
        fontweight="bold",
    )
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Stage 3 (SUPERVISED REGRESSION): Simple Linear Models Match or Beat Complex Models",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_stage3(
    n_cycles: int = DEFAULT_N_CYCLES,
    feature_set: str = DEFAULT_FEATURE_SET,
    n_random_splits: int = N_RANDOM_SPLITS,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, pd.DataFrame]:
    """Execute Stage 3 SUPERVISED REGRESSION across Protocols 1, 2, 3 + policy sensitivity."""
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    feat_path = results_dir / f"features_N{n_cycles}.csv"
    if not feat_path.exists():
        raise FileNotFoundError(
            f"Missing Stage 2 feature table {feat_path}. Run `uv run python src/02_features.py` first."
        )

    feat_df = pd.read_csv(feat_path)
    feature_cols = get_feature_columns(feature_set)

    # Protocol 1: Severson split (default feature set)
    p1_df, pred_df, coef_df = run_protocol1_severson(
        feat_df=feat_df,
        feature_cols=feature_cols,
        random_state=RANDOM_SEED,
    )

    # Sensitivity check: Protocol 1 with policy descriptors included
    alt_set = "full_with_policy" if feature_set == "sensor_only" else "sensor_only"
    p1_alt_df, _, _ = run_protocol1_severson(
        feat_df=feat_df,
        feature_cols=get_feature_columns(alt_set),
        random_state=RANDOM_SEED,
    )
    p1_alt_df.insert(0, "feature_set", alt_set)

    # Protocol 2: Repeated random 80/20 splits
    p2_df = run_protocol2_random_splits(
        feat_df=feat_df,
        feature_cols=feature_cols,
        n_splits=n_random_splits,
        test_size=RANDOM_TEST_SIZE,
        random_state=RANDOM_SEED,
    )

    # Protocol 3: Leave-One-Batch-Out
    p3_df = run_protocol3_lobo(
        feat_df=feat_df,
        feature_cols=feature_cols,
        random_state=RANDOM_SEED,
    )

    # Save CSV artifacts
    p1_df.to_csv(results_dir / "stage3_protocol1_severson.csv", index=False)
    p1_alt_df.to_csv(results_dir / "stage3_protocol1_policy_sensitivity.csv", index=False)
    p2_df.to_csv(results_dir / "stage3_protocol2_random8020.csv", index=False)
    p3_df.to_csv(results_dir / "stage3_protocol3_lobo.csv", index=False)
    pred_df.to_csv(results_dir / "stage3_severson_predictions.csv", index=False)
    coef_df.to_csv(results_dir / "stage3_linear_coefficients.csv", index=False)

    plot_model_comparison(
        p1_df=p1_df,
        p2_df=p2_df,
        out_path=figures_dir / "03_model_comparison.png",
    )

    print(
        f"=== Stage 3 Complete: SUPERVISED REGRESSION (N={n_cycles}, feature_set={feature_set}, "
        f"p={len(feature_cols)}, target={TARGET_TRANSFORM}) ==="
    )
    print("\n--- Protocol 1: Severson et al. (2019) Split (41 Train / 43 Primary / 40 Secondary) ---")
    print(
        p1_df[
            [
                "model",
                "primary_rmse",
                "primary_mpe_pct",
                "primary_b1_rmse",
                "primary_b2_rmse",
                "secondary_rmse",
                "secondary_mpe_pct",
                "n_nonzero_features",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.1f}")
    )

    print(f"\n--- Protocol 1 Sensitivity Check ({alt_set}) ---")
    print(
        p1_alt_df[
            ["model", "primary_rmse", "primary_mpe_pct", "secondary_rmse", "secondary_mpe_pct"]
        ].to_string(index=False, float_format=lambda x: f"{x:.1f}")
    )

    print(f"\n--- Protocol 2: {n_random_splits}x Random 80/20 Splits (All 124 Cells) ---")
    print(
        p2_df[
            [
                "model",
                "rmse_mean",
                "rmse_std",
                "mpe_mean_pct",
                "mpe_std_pct",
                "batch1_rmse",
                "batch2_rmse",
                "batch3_rmse",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.1f}")
    )

    print("\n--- Protocol 3: Leave-One-Batch-Out (Batch Shift Check) ---")
    print(
        p3_df[
            [
                "model",
                "holdout_b1_rmse",
                "holdout_b2_rmse",
                "holdout_b3_rmse",
                "lobo_mean_rmse",
                "lobo_mean_mpe_pct",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.1f}")
    )

    return {
        "protocol1": p1_df,
        "protocol1_alt": p1_alt_df,
        "protocol2": p2_df,
        "protocol3": p3_df,
        "predictions": pred_df,
        "coefficients": coef_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: SUPERVISED REGRESSION modeling.")
    parser.add_argument("--n-cycles", type=int, default=DEFAULT_N_CYCLES)
    parser.add_argument(
        "--feature-set",
        choices=["sensor_only", "full_with_policy"],
        default=DEFAULT_FEATURE_SET,
    )
    parser.add_argument("--n-random-splits", type=int, default=N_RANDOM_SPLITS)
    args = parser.parse_args()
    run_stage3(
        n_cycles=args.n_cycles,
        feature_set=args.feature_set,
        n_random_splits=args.n_random_splits,
    )


if __name__ == "__main__":
    main()
