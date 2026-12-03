"""Stage 2: Early-cycle feature engineering (cycles <= N) and Spearman correlation analysis.

Statistical note:
  Spearman rank correlation is exploratory statistics (neither supervised nor unsupervised).
  It captures monotonic relationships robustly without assuming linearity.

All features are built strictly from cycles 2..N (default N = 100, configurable via --n-cycles)
using only the cached `data/processed/` files so runs complete in < 1 second.

Outputs:
  - results/features_N{N}.csv                : One-row-per-cell feature table
  - results/stage2_spearman_correlations.csv : Per-batch and pooled Spearman rho vs. log10(cycle_life)
  - results/stage2_feature_audit.csv         : Variance, missingness, sign consistency, & batch-shift flags
  - figures/02_spearman_heatmap.png          : Annotated Spearman correlation heatmap
  - figures/02_delta_q_curves.png            : DeltaQ(V) curves (short vs. long life) & log-var scatter
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew, spearmanr

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    ALL_FEATURES,
    BASE_COMPARE_CYCLE,
    DATA_PROCESSED_DIR,
    DEFAULT_N_CYCLES,
    FIGURES_DIR,
    MASK_EARLY_SUMMARY_GLITCHES,
    POLICY_FEATURES,
    RESULTS_DIR,
    VALID_CHARGETIME_BOUNDS_MIN,
    VALID_IR_BOUNDS_OHM,
    VALID_QD_BOUNDS_AH,
)

POLICY_PATTERN = re.compile(r"^([0-9.]+)C\(([0-9.]+)%\)-([0-9.]+)C?")

FEATURE_LABELS = {
    "dq_log10_var": r"$\log_{10}\,\mathrm{Var}(\Delta Q_{N-10}(V))$",
    "dq_min": r"$\mathrm{Min}(\Delta Q_{N-10}(V))$ (Ah)",
    "dq_mean": r"$\mathrm{Mean}(\Delta Q_{N-10}(V))$ (Ah)",
    "dq_skew": r"$\mathrm{Skewness}(\Delta Q_{N-10}(V))$",
    "dq_kurt": r"$\mathrm{Kurtosis}(\Delta Q_{N-10}(V))$",
    "q_c2": "Capacity at cycle 2 (Ah)",
    "q_cN": "Capacity at cycle N (Ah)",
    "q_max_minus_c2": "Max(Q) − Q(cycle 2) (Ah)",
    "q_slope_tail": "Capacity slope (cycles N−20..N)",
    "q_intercept_tail": "Capacity intercept (cycles N−20..N)",
    "ir_mean": "Mean internal resistance (Ω)",
    "ir_min": "Min internal resistance (Ω)",
    "ir_diff": "IR change (cycle N − cycle 2) (Ω)",
    "temp_mean": "Mean cycle temperature (°C)",
    "temp_max": "Max cycle temperature (°C)",
    "chargetime_mean": "Mean charge time (min)",
    "policy_c1": "Policy: Stage-1 C-rate (C1)",
    "policy_soc_switch": "Policy: Switch SOC (%)",
    "policy_c2": "Policy: Stage-2 C-rate (C2)",
    "policy_eff_c": "Policy: Effective C-rate to 80%",
}


def parse_policy(policy_readable: str) -> tuple[float, float, float, float]:
    """Parse charge policy string like '3.6C(80%)-3.6C' -> (C1, SOC_switch, C2, eff_C)."""
    match = POLICY_PATTERN.match(policy_readable.strip())
    if match is None:
        return (np.nan, np.nan, np.nan, np.nan)
    c1 = float(match.group(1))
    soc = float(match.group(2))
    c2 = float(match.group(3))
    eff_c = (soc / 80.0) * c1 + ((80.0 - soc) / 80.0) * c2
    return (c1, soc, c2, eff_c)


def build_feature_table(
    n_cycles: int = DEFAULT_N_CYCLES,
    base_cycle: int = BASE_COMPARE_CYCLE,
    mask_glitches: bool = MASK_EARLY_SUMMARY_GLITCHES,
    exclude_already_failed: bool = True,
    processed_dir: Path = DATA_PROCESSED_DIR,
) -> pd.DataFrame:
    """Build one-row-per-cell feature table strictly from cycles 2..n_cycles."""
    meta = pd.read_parquet(processed_dir / "cells_meta.parquet")
    summary = pd.read_parquet(processed_dir / "summary_cycles.parquet")
    npz = np.load(processed_dir / "qdlin_tdlin.npz")

    cached_cycles = npz["cycles"].tolist()
    if n_cycles not in cached_cycles or base_cycle not in cached_cycles:
        raise ValueError(
            f"Requested cycles ({base_cycle}, {n_cycles}) not in cached cycles {cached_cycles}."
        )

    i_base = cached_cycles.index(base_cycle)
    i_n = cached_cycles.index(n_cycles)
    qdlin_all = npz["Qdlin"]  # (124, n_cached, 1000)
    dq_all = qdlin_all[:, i_n, :].astype(np.float64) - qdlin_all[:, i_base, :].astype(np.float64)

    # Pre-group summary by cell_id for speed
    summary_early = summary[(summary["cycle"] >= 2) & (summary["cycle"] <= n_cycles)]
    grouped_sum = {cid: grp.sort_values("cycle") for cid, grp in summary_early.groupby("cell_id")}

    rows = []
    for idx, mrow in meta.iterrows():
        cid = str(mrow["cell_id"])
        cl = int(mrow["cycle_life"])
        if exclude_already_failed and cl <= n_cycles:
            continue

        sub = grouped_sum[cid]
        cyc = sub["cycle"].to_numpy(dtype=float)
        q = sub["QDischarge"].to_numpy(dtype=float)
        ir = sub["IR"].to_numpy(dtype=float)
        tavg = sub["Tavg"].to_numpy(dtype=float)
        tmax = sub["Tmax"].to_numpy(dtype=float)
        ct = sub["chargetime"].to_numpy(dtype=float)

        if mask_glitches:
            q_ok = (q >= VALID_QD_BOUNDS_AH[0]) & (q <= VALID_QD_BOUNDS_AH[1])
            ir_ok = (ir > VALID_IR_BOUNDS_OHM[0]) & (ir <= VALID_IR_BOUNDS_OHM[1])
            ct_ok = (ct > VALID_CHARGETIME_BOUNDS_MIN[0]) & (ct <= VALID_CHARGETIME_BOUNDS_MIN[1])
        else:
            q_ok = np.isfinite(q)
            ir_ok = np.isfinite(ir)
            ct_ok = np.isfinite(ct)

        # Capacity descriptors strictly <= n_cycles
        q_valid = q[q_ok]
        cyc_q = cyc[q_ok]
        q_c2 = float(q_valid[0])
        q_cn = float(q_valid[-1])
        q_max_minus_c2 = float(np.max(q_valid) - q_c2)

        tail_start = max(2.0, float(n_cycles - 20))
        tail_mask = cyc_q >= tail_start
        slope, intercept = np.polyfit(cyc_q[tail_mask], q_valid[tail_mask], 1)

        # Internal resistance, temperature, charge time over 2..n_cycles
        ir_valid = ir[ir_ok]
        ir_mean = float(np.mean(ir_valid))
        ir_min = float(np.min(ir_valid))
        ir_diff = float(ir_valid[-1] - ir_valid[0])

        temp_mean = float(np.mean(tavg))
        temp_max = float(np.max(tmax))
        ct_mean = float(np.mean(ct[ct_ok]))

        # Delta Q(V) = Q_N(V) - Q_10(V) on Vdlin
        dq_i = dq_all[idx]
        dq_var = float(np.var(dq_i, ddof=1))
        dq_log10_var = float(np.log10(max(dq_var, 1e-12)))
        dq_min = float(np.min(dq_i))
        dq_mean = float(np.mean(dq_i))
        dq_skew = float(skew(dq_i))
        dq_kurt = float(kurtosis(dq_i))

        c1, soc, c2, eff_c = parse_policy(str(mrow["policy_readable"]))

        rows.append(
            {
                "cell_idx": int(mrow["cell_idx"]),
                "cell_id": cid,
                "batch_id": int(mrow["batch_id"]),
                "severson_split": str(mrow["severson_split"]),
                "policy_readable": str(mrow["policy_readable"]),
                "cycle_life": cl,
                "log10_cycle_life": float(mrow["log10_cycle_life"]),
                "n_cycles_used": n_cycles,
                "dq_log10_var": dq_log10_var,
                "dq_min": dq_min,
                "dq_mean": dq_mean,
                "dq_skew": dq_skew,
                "dq_kurt": dq_kurt,
                "q_c2": q_c2,
                "q_cN": q_cn,
                "q_max_minus_c2": q_max_minus_c2,
                "q_slope_tail": float(slope),
                "q_intercept_tail": float(intercept),
                "ir_mean": ir_mean,
                "ir_min": ir_min,
                "ir_diff": ir_diff,
                "temp_mean": temp_mean,
                "temp_max": temp_max,
                "chargetime_mean": ct_mean,
                "policy_c1": c1,
                "policy_soc_switch": soc,
                "policy_c2": c2,
                "policy_eff_c": eff_c,
            }
        )

    return pd.DataFrame(rows)


def compute_spearman_and_audit(feat_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-batch and pooled Spearman correlations and audit stability/batch shift."""
    corr_rows = []
    audit_rows = []

    for feat in ALL_FEATURES:
        per_batch_rho: dict[str, float] = {}
        for bid in (1, 2, 3):
            sub = feat_df[feat_df["batch_id"] == bid]
            rho, _ = spearmanr(sub[feat], sub["log10_cycle_life"])
            per_batch_rho[f"batch_{bid}"] = float(rho)

        pooled_rho, pooled_p = spearmanr(feat_df[feat], feat_df["log10_cycle_life"])
        pooled_rho = float(pooled_rho)

        b_rhos = [per_batch_rho["batch_1"], per_batch_rho["batch_2"], per_batch_rho["batch_3"]]
        all_pos = all(r > 0 for r in b_rhos)
        all_neg = all(r < 0 for r in b_rhos)
        sign_consistent_batches = all_pos or all_neg

        # Detect Simpson's paradox: consistent sign inside every batch, OPPOSITE sign when pooled
        simpsons_paradox = (all_pos and pooled_rho < -0.1) or (all_neg and pooled_rho > 0.1)

        std_all = float(feat_df[feat].std())
        n_missing = int(feat_df[feat].isna().sum())
        is_constant = std_all < 1e-12

        flags: list[str] = []
        if is_constant:
            flags.append("constant")
        if simpsons_paradox:
            flags.append("batch_shift_simpsons_paradox")
        elif not sign_consistent_batches:
            flags.append("sign_flips_across_batches")
        if abs(pooled_rho) < 0.15 and max(abs(r) for r in b_rhos) < 0.35:
            flags.append("weak_marginal_signal")
        if feat in POLICY_FEATURES:
            flags.append("policy_descriptor")

        flag_str = ";".join(flags) if flags else "stable_consistent"

        corr_rows.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS[feat],
                "feature_group": "policy" if feat in POLICY_FEATURES else "sensor",
                **per_batch_rho,
                "pooled_all_124": pooled_rho,
                "pooled_p_value": float(pooled_p),
                "flag": flag_str,
            }
        )
        audit_rows.append(
            {
                "feature": feat,
                "feature_group": "policy" if feat in POLICY_FEATURES else "sensor",
                "n_missing": n_missing,
                "std": round(std_all, 6),
                "batch_1_rho": round(per_batch_rho["batch_1"], 3),
                "batch_2_rho": round(per_batch_rho["batch_2"], 3),
                "batch_3_rho": round(per_batch_rho["batch_3"], 3),
                "pooled_rho": round(pooled_rho, 3),
                "sign_consistent_batches": sign_consistent_batches,
                "simpsons_paradox": simpsons_paradox,
                "flag": flag_str,
            }
        )

    corr_df = pd.DataFrame(corr_rows)
    audit_df = pd.DataFrame(audit_rows)
    return corr_df, audit_df


def plot_spearman_heatmap(
    corr_df: pd.DataFrame,
    n_cycles: int = DEFAULT_N_CYCLES,
    out_path: Path = FIGURES_DIR / "02_spearman_heatmap.png",
) -> None:
    """Plot per-batch and pooled Spearman correlation heatmap vs. log10(cycle_life)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Sort sensor features by |pooled_all_124| descending, followed by policy features
    sensors = corr_df[corr_df["feature_group"] == "sensor"].copy()
    sensors["abs_rho"] = sensors["pooled_all_124"].abs()
    sensors = sensors.sort_values("abs_rho", ascending=False)

    policies = corr_df[corr_df["feature_group"] == "policy"].copy()
    policies["abs_rho"] = policies["pooled_all_124"].abs()
    policies = policies.sort_values("abs_rho", ascending=False)

    ordered = pd.concat([sensors, policies], ignore_index=True)
    cols = ["batch_1", "batch_2", "batch_3", "pooled_all_124"]
    display_cols = ["Batch 1\n(n=41)", "Batch 2\n(n=43)", "Batch 3\n(n=40)", "All Cells\n(n=124)"]
    mat = ordered[cols].to_numpy(dtype=float)

    labels = [
        lbl.replace("N-10", f"{n_cycles}-10")
        .replace("N−20..N", f"{n_cycles - 20}..{n_cycles}")
        .replace("cycle N", f"cycle {n_cycles}")
        for lbl in ordered["label"].tolist()
    ]

    fig, ax = plt.subplots(figsize=(9.5, 8.8), dpi=200)
    sns.heatmap(
        mat,
        ax=ax,
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        annot=True,
        fmt="+.2f",
        annot_kws={"fontsize": 8.6, "fontweight": "bold"},
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Spearman Rank Correlation (ρ) with log10(Cycle Life)"},
        xticklabels=display_cols,
        yticklabels=labels,
    )

    ax.axhline(len(sensors), color="#111111", linewidth=2.2, linestyle="--")
    ax.axvline(3, color="#222222", linewidth=1.4, linestyle="-")

    ax.set_title(
        f"Stage 2: Spearman Correlation of Early-Cycle Features (Cycles ≤ {n_cycles}) with log10(Cycle Life)\n"
        "(Above dashed line: 16 sensor features | Below: 4 charge-policy descriptors)",
        fontsize=10.8,
        fontweight="bold",
        pad=12,
    )
    ax.tick_params(axis="y", labelsize=8.8)
    ax.tick_params(axis="x", labelsize=9.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_delta_q_curves(
    feat_df: pd.DataFrame,
    n_cycles: int = DEFAULT_N_CYCLES,
    base_cycle: int = BASE_COMPARE_CYCLE,
    processed_dir: Path = DATA_PROCESSED_DIR,
    out_path: Path = FIGURES_DIR / "02_delta_q_curves.png",
) -> None:
    """Plot DeltaQ_{N-10}(V) curves for short- vs. long-life cells and log10(Var) vs. cycle life."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    npz = np.load(processed_dir / "qdlin_tdlin.npz")
    cycles = npz["cycles"].tolist()
    vdlin = npz["Vdlin"].astype(float)
    qdlin = npz["Qdlin"].astype(float)
    dq_all = qdlin[:, cycles.index(n_cycles), :] - qdlin[:, cycles.index(base_cycle), :]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=200)

    # Panel 1: Stratified sample of 28 cells' DeltaQ(V) curves colored by cycle life
    ordered = feat_df.sort_values("cycle_life").reset_index(drop=True)
    pick = np.unique(np.linspace(0, len(ordered) - 1, 28).round().astype(int))
    sample = ordered.iloc[pick]

    cmap = plt.cm.viridis
    norm = mcolors.Normalize(
        vmin=float(feat_df["cycle_life"].min()),
        vmax=float(feat_df["cycle_life"].max()),
    )

    for _, row in sample.iterrows():
        cidx = int(row["cell_idx"])
        cl = float(row["cycle_life"])
        ax1.plot(dq_all[cidx], vdlin, color=cmap(norm(cl)), linewidth=1.4, alpha=0.88)

    ax1.axvline(0.0, color="#555555", linestyle="--", linewidth=1.0, alpha=0.7)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax1, pad=0.02)
    cbar.set_label("Cycle Life (cycles)", fontsize=9.5)

    ax1.annotate(
        "Short-life cells show a\npronounced voltage-curve\nshift by cycle 100",
        xy=(-0.065, 2.90),
        xytext=(-0.105, 2.20),
        fontsize=8.6,
        arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 1.2},
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#666666", "alpha": 0.94},
    )
    ax1.set_title(
        f"Discharge Voltage Curve Shift: $\\Delta Q_{{{n_cycles}-{base_cycle}}}(V)$\n(n = {len(sample)} stratified cells)",
        fontsize=10.8,
        fontweight="bold",
    )
    ax1.set_xlabel(
        f"$\\Delta Q_{{{n_cycles}-{base_cycle}}}(V) = Q_{{{n_cycles}}}(V) - Q_{{{base_cycle}}}(V)$ (Ah)",
        fontsize=9.8,
    )
    ax1.set_ylabel("Discharge Voltage (V)", fontsize=9.8)
    ax1.set_ylim(2.0, 3.55)
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Panel 2: Key predictor log10(Var(DeltaQ)) vs. log10(cycle_life), colored by batch
    batch_colors = {1: "#0072B2", 2: "#D55E00", 3: "#009E73"}
    batch_markers = {1: "o", 2: "s", 3: "^"}

    for bid in (1, 2, 3):
        sub = feat_df[feat_df["batch_id"] == bid]
        ax2.scatter(
            sub["dq_log10_var"],
            sub["cycle_life"],
            color=batch_colors[bid],
            marker=batch_markers[bid],
            edgecolor="white",
            linewidth=0.5,
            s=46,
            alpha=0.90,
            label=f"Batch {bid} (n={len(sub)})",
        )

    # Fit simple linear line in log10-log10 space on Severson train set
    tr = feat_df["severson_split"] == "train"
    m_slope, m_int = np.polyfit(
        feat_df.loc[tr, "dq_log10_var"],
        feat_df.loc[tr, "log10_cycle_life"],
        1,
    )
    x_grid = np.linspace(feat_df["dq_log10_var"].min() - 0.1, feat_df["dq_log10_var"].max() + 0.1, 100)
    ax2.plot(
        x_grid,
        10.0 ** (m_slope * x_grid + m_int),
        color="#111111",
        linestyle="--",
        linewidth=1.6,
        label="Train-set linear fit (log–log)",
    )

    rho_all, _ = spearmanr(feat_df["dq_log10_var"], feat_df["log10_cycle_life"])
    ax2.set_yscale("log")
    ax2.set_yticks([200, 400, 600, 1000, 1500, 2200])
    ax2.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_title(
        f"Strongest Single Feature vs. Cycle Life (Spearman ρ = {rho_all:+.3f})",
        fontsize=10.8,
        fontweight="bold",
    )
    ax2.set_xlabel(f"$\\log_{{10}}\\,\\mathrm{{Var}}(\\Delta Q_{{{n_cycles}-{base_cycle}}}(V))$", fontsize=9.8)
    ax2.set_ylabel("Cycle Life (log scale, cycles)", fontsize=9.8)
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower left", fontsize=8.6, framealpha=0.92)

    fig.suptitle(
        "Severson et al. Insight: Early Voltage-Curve Variance Predicts Cycle Life Before Capacity Fades",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_stage2(
    n_cycles: int = DEFAULT_N_CYCLES,
    mask_glitches: bool = MASK_EARLY_SUMMARY_GLITCHES,
    processed_dir: Path = DATA_PROCESSED_DIR,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, pd.DataFrame]:
    """Execute Stage 2 end-to-end: build features, compute Spearman audit, and plot."""
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    feat_df = build_feature_table(
        n_cycles=n_cycles,
        base_cycle=BASE_COMPARE_CYCLE,
        mask_glitches=mask_glitches,
        exclude_already_failed=True,
        processed_dir=processed_dir,
    )
    corr_df, audit_df = compute_spearman_and_audit(feat_df)

    feat_path = results_dir / f"features_N{n_cycles}.csv"
    feat_df.to_csv(feat_path, index=False)
    corr_df.to_csv(results_dir / "stage2_spearman_correlations.csv", index=False)
    audit_df.to_csv(results_dir / "stage2_feature_audit.csv", index=False)

    plot_spearman_heatmap(
        corr_df,
        n_cycles=n_cycles,
        out_path=figures_dir / "02_spearman_heatmap.png",
    )
    plot_delta_q_curves(
        feat_df,
        n_cycles=n_cycles,
        base_cycle=BASE_COMPARE_CYCLE,
        processed_dir=processed_dir,
        out_path=figures_dir / "02_delta_q_curves.png",
    )

    print(f"=== Stage 2 Complete (N = {n_cycles}, glitch_mask={mask_glitches}) ===")
    print(f"Saved {len(feat_df)} cells x {len(ALL_FEATURES)} features -> {feat_path.name}")
    print("\n--- Spearman Correlation with log10(Cycle Life) ---")
    print(
        corr_df[
            ["feature", "feature_group", "batch_1", "batch_2", "batch_3", "pooled_all_124", "flag"]
        ].to_string(index=False, float_format=lambda x: f"{x:+.3f}")
    )

    return {"features": feat_df, "correlations": corr_df, "audit": audit_df}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Early-cycle feature engineering.")
    parser.add_argument("--n-cycles", type=int, default=DEFAULT_N_CYCLES)
    parser.add_argument("--no-glitch-mask", action="store_true")
    args = parser.parse_args()
    run_stage2(n_cycles=args.n_cycles, mask_glitches=not args.no_glitch_mask)


if __name__ == "__main__":
    main()
