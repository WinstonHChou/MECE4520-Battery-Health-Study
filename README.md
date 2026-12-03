# MECE 4520 — Lithium-Ion Battery Degradation Analysis

Course project for **Columbia MECE 4520 (Data Science for Mechanical Systems)**.

## Research Question

From early-cycle charge/discharge sensor measurements (voltage, current, temperature), can simple, interpretable models predict a lithium-ion cell's future **State of Health (SOH)** and **Remaining Useful Life (RUL)**? Which simple model performs best across cells, and how many early cycles are needed before additional history stops improving predictions?

---

## Current Project Status

| Stage | Description | Status | Key Outputs |
| :--- | :--- | :---: | :--- |
| **Setup** | `uv` environment, locked deps, verified NASA `.mat` data | **Done** | `pyproject.toml`, `uv.lock`, `scripts/download_data.py`, `data/B00*.mat` |
| **Stage 1** | Load, clean, inspect raw cycles; define SOH & RUL; flag anomalies | **Done** | `src/01_load_clean.py`, `results/discharge_cycles_clean.csv`, `figures/01_capacity_fade.png` |
| **Stage 2** | Extract per-cycle health indicators & smoothed `−dQ/dV`; Spearman audit | **Done** | `src/02_features.py`, `results/features_per_cycle.csv`, `figures/02_spearman_heatmap.png`, `figures/02_ic_curves_example.png` |
| **Stage 3** | **Supervised Regression** (baselines, Ridge, LASSO, RF, GBR, SVR) under leak-free cell & chronological splits | **Next** | Planned: `src/03_models.py`, model comparison tables |
| **Stage 4** | Early-cycle sweep, **Unsupervised PCA**, feature importance, capacity regeneration error analysis, final summary & 5-slide outline | **Pending** | Planned: `src/04_analysis.py`, `results/summary.md` |

All automated checks currently pass (`6/6` pytest tests, `0` ruff lint warnings).

---

## Environment & How to Reproduce (`uv`)

This project uses **[`uv`](https://docs.astral.sh/uv/)** exclusively (no `pip`, `conda`, or bare `python`; no GPU or deep-learning libraries).

### 1. Clone and sync the locked environment

```bash
uv sync
```

This creates `.venv/` using Python 3.12 (`.python-version`) and installs the exact locked versions in `uv.lock`:
- **Core:** `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`
- **Dev:** `pytest`, `ruff`

### 2. Run the full pipeline from scratch

```bash
uv run python run_all.py
```

`run_all.py` automatically verifies (or downloads with SHA-256 checks) the four NASA `.mat` files into `data/`, then executes all completed stages in order to regenerate every CSV table in `results/` and PNG figure in `figures/`.

To override the default End-of-Life (EOL) threshold (e.g., 1.50 Ah = 75% of rated capacity):

```bash
uv run python run_all.py --eol-threshold 1.50
```

### 3. Run individual stages, tests, and linter

```bash
uv run python scripts/download_data.py   # Download & SHA-256 verify NASA .mat files
uv run python src/01_load_clean.py       # Stage 1: load, clean, SOH/RUL, capacity fade plot
uv run python src/02_features.py         # Stage 2: features, dQ/dV, Spearman heatmap
uv run pytest -v                         # Run unit tests (tests/test_stage1.py, test_stage2.py)
uv run ruff check src scripts tests run_all.py
```

---

## Dataset

- **Source:** NASA Prognostics Center of Excellence (PCoE) Li-ion Battery Aging Dataset (`1. BatteryAgingARC-FY08Q4`) — 18650 cells **B0005, B0006, B0007, B0018** cycled at 24 °C ambient temperature with constant-current 2 A discharge.
  - NASA Open Data Portal: https://data.nasa.gov/dataset/li-ion-battery-aging-datasets
  - NASA PCoE Repository: https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
- **Acquisition note:** NASA's legacy S3 archive (`phm-datasets.s3.amazonaws.com`) currently returns `403 AccessDenied`, so `scripts/download_data.py` fetches the raw `.mat` files from verified public mirrors and checks every file against its exact SHA-256 digest (cross-verified across two independent mirrors).
- **Sample-size caveat:** With only **$n = 4$ cells**, cross-cell metrics are inherently noisy; all results are reported per cell, not only as averages.

---

## Project Layout

```text
.
├── data/                         # NASA PCoE MATLAB files (B0005, B0006, B0007, B0018)
├── figures/                      # Generated publication-ready plots
│   ├── 01_capacity_fade.png      # Capacity (Ah) & SOH (%) fade curves with EOL crossings
│   ├── 02_spearman_heatmap.png   # Per-cell & pooled Spearman correlation heatmap
│   └── 02_ic_curves_example.png  # Smoothed incremental capacity (-dQ/dV) evolution (B0005)
├── results/                      # Generated CSV tables (and planned summary.md)
│   ├── all_cycles_raw.csv
│   ├── discharge_cycles_clean.csv
│   ├── stage1_cleaning_log.csv
│   ├── stage1_eol_summary.csv
│   ├── features_per_cycle.csv
│   ├── stage2_spearman_correlations.csv
│   └── stage2_feature_audit.csv
├── scripts/
│   └── download_data.py          # Reproducible download + SHA-256 verification
├── src/
│   ├── config.py                 # Central config flags (thresholds, seed, feature sets)
│   ├── 01_load_clean.py          # Stage 1 pipeline
│   └── 02_features.py            # Stage 2 pipeline
├── tests/
│   ├── test_stage1.py            # Stage 1 integrity & EOL tests
│   └── test_stage2.py            # Stage 2 completeness & Spearman audit tests
├── run_all.py                    # Master reproducible runner
├── pyproject.toml                # Project dependencies & tool config
├── uv.lock                       # Locked dependency graph
└── README.md
```

---

## Summary of Completed Work

### Stage 1 — Load, Clean, and Inspect (`src/01_load_clean.py`)

Parsed all 2,167 raw cycles across the 4 `.mat` files into a tidy cycle log (`results/all_cycles_raw.csv`), dropped 887 impedance cycles, separated 644 auxiliary charge cycles (pairing each discharge with its nearest clean preceding charge), and retained **636 valid discharge cycles** (`results/discharge_cycles_clean.csv`):

| Cell | Raw Cycles | Dropped Impedance | Auxiliary Charges | Kept Discharges | Cutoff Voltage | Initial Cap (SOH) | Min Cap (SOH) | EOL @ 1.40 Ah (70% rated) | EOL @ 1.50 Ah (75% rated) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B0005** | 616 | 278 | 170 | **168** | 2.7 V | 1.8565 Ah (92.8%) | 1.2875 Ah (64.4%) | Cycle 125 | Cycle 99 |
| **B0006** | 616 | 278 | 170 | **168** | 2.5 V | 2.0353 Ah (101.8%) | 1.1538 Ah (57.7%) | Cycle 109 | Cycle 76 |
| **B0007** | 616 | 278 | 170 | **168** | 2.2 V | 1.8911 Ah (94.6%) | **1.4005 Ah (70.0%)** | **Never reached** | Cycle 126 |
| **B0018** | 319 | 53 | 134 | **132** | 2.5 V | 1.8550 Ah (92.8%) | 1.3411 Ah (67.1%) | Cycle 97 | Cycle 70 |

**Data quality findings discovered & logged:**
1. **B0007 is right-censored at 1.40 Ah:** Its lowest measured capacity is **1.4005 Ah** at discharge cycle 166 (missing 1.40 Ah by 0.0005 Ah) before rebounding to 1.4325 Ah. Its RUL at 1.40 Ah is kept as `NaN` (never fabricated). All 4 cells cross the 1.50 Ah (75% rated) sensitivity threshold.
2. **Different discharge cutoffs across cells:** B0005 stops at 2.7 V, B0006/B0018 at 2.5 V, and B0007 at 2.2 V.
3. **12 raw charge-cycle anomalies flagged:**
   - Aborted 12.7 s trailing charge with voltage spike to ~4.99 V (`raw_idx=615` in B0005/6/7).
   - Partial top-off charge starting at 8.08–8.39 V (`raw_idx=84` in B0005/6/7); discharge #31 is paired with the clean full charge (`raw_idx=83`) instead.
   - Missing/unlogged charge before discharge #90 (`raw_idx=312` in B0005/6/7) after a 33-hour rest — charge features remain `NaN` on those 3 cycles and will be imputed inside training folds only.
   - Split charge with 2 NaN voltage samples on B0018 (`raw_idx=114–115`) and a partial top-off (`raw_idx=139`).
4. **Rest-induced capacity regeneration:** All 4 cells exhibit 21–47 upward capacity rebounds (`ΔC > 0`), with 7–11 large jumps (`ΔC > 0.02 Ah`) per cell. These are real electrochemical relaxation events, kept intact and tagged for Stage 4 error analysis.

![Capacity and SOH Fade](figures/01_capacity_fade.png)

---

### Stage 2 — Health-Indicator Features & Spearman Correlation (`src/02_features.py`)

Extracted **12 per-cycle health indicators** across all 636 discharge cycles (`results/features_per_cycle.csv`). Key engineering steps:
- Isolated **active discharge** (`Current_measured < -1.0 A`) to remove post-cutoff idle tails caused by NASA's synchronized 4-channel testbed.
- Computed **smoothed Incremental Capacity (`−dQ/dV`)** by integrating `|I(t)| dt`, interpolating `Q(V)` onto a uniform 0.005 V grid (`3.10–3.95 V`), and applying a Savitzky-Golay differentiating filter (`window=21` pts = 0.10 V, `polyorder=3`) over the `[3.25, 3.90] V` plateau.
- Evaluated per-cell and pooled **Spearman rank correlation** (exploratory statistics) with measured capacity (`results/stage2_spearman_correlations.csv`) and audited missingness, variance, and cross-cell sign consistency (`results/stage2_feature_audit.csv`).

**Result: 9 features kept, 3 flagged and dropped:**

| Feature | B0005 | B0006 | B0007 | B0018 | Pooled | Decision & Rationale |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `t_charge_to_4p2v_s` | +0.957 | +0.959 | +0.956 | +0.890 | +0.939 | **Keep** (0.6% missing: 3 unlogged-charge rows) |
| `t_charge_temp_peak_s` *(post-cooldown)* | +0.957 | +0.958 | +0.956 | +0.904 | +0.954 | **Keep** (thermal peak after initial cooldown trough) |
| `t_discharge_to_2p8v_s` | +0.999 | +1.000 | +0.999 | +1.000 | +0.999 | **Keep** (common voltage threshold reached by all 4 cells) |
| `t_discharge_temp_peak_s` | +1.000 | +1.000 | +0.999 | +0.999 | +0.997 | **Keep** |
| `v_discharge_mean_v` | +0.979 | +0.996 | +0.970 | +0.984 | +0.927 | **Keep** |
| `discharge_duration_s` | +1.000 | +1.000 | +0.999 | +1.000 | +0.997 | **Keep** (active load duration) |
| `ic_peak_height_ah_per_v` | +0.995 | +0.997 | +0.987 | +0.987 | +0.987 | **Keep** (smoothed `−dQ/dV` peak height) |
| `ic_peak_voltage_v` | +0.980 | +0.995 | +0.965 | +0.986 | +0.895 | **Keep** (smoothed `−dQ/dV` peak voltage) |
| `ic_area_ah` | +0.999 | +1.000 | +0.999 | +0.999 | +0.993 | **Keep** (smoothed `−dQ/dV` area on 3.25–3.90 V) |
| `t_charge_temp_peak_raw_s` | +0.455 | +0.416 | +0.445 | +0.215 | +0.374 | **Dropped** — raw `argmax(T)` hits residual discharge heat at `t = 0` (102/132 cycles on B0018) |
| `t_discharge_to_2p5v_s` | *N/A* | +1.000 | +0.999 | +1.000 | +0.999 | **Dropped** — 97.0% missing on B0005 (2.7 V cutoff); replaced by `t_discharge_to_2p8v_s` |
| `v_discharge_min_v` | −0.433 | −0.406 | −0.190 | +0.130 | −0.245 | **Dropped** — set by testbed cutoff voltage; flips sign across cells |

![Spearman Correlation Heatmap](figures/02_spearman_heatmap.png)

---

## Planned Methodology (Stages 3–4)

- **Learning types:**
  - **Exploratory Statistics (Stage 2):** Spearman rank correlation (non-parametric monotonic association).
  - **Supervised Regression (Stage 3):** Continuous targets — **SOH** (`capacity / 2.0 Ah`, primary headline target) and **RUL** (cycles to EOL). Models tested in order of complexity: Training Mean & Persistence baselines → Ridge (L2) & LASSO (L1) → Random Forest & Gradient Boosting → SVR (RBF).
  - **Unsupervised Learning (Stage 4):** PCA on standardized features (scree plot, PC1 vs. PC2 colored by cycle number, loadings table) for structural interpretation only.
- **Leak-free validation rules:**
  - Never shuffle cycles randomly across train/test.
  - **Protocol 1 (Leave-One-Cell-Out):** Train on 3 cells, test on the held-out cell.
  - **Protocol 2 (Chronological split per cell):** First 60% of cycles train, last 40% test.
  - All imputers, scalers, and hyperparameter CV fit strictly inside training folds.
- **Feature-set sensitivity (configured in `src/config.py`):**
  - `FEATURE_SET_FULL_CLEAN` (all 9 kept features) — note that under constant 2 A discharge, duration/area features are near-identities with capacity (`ρ ≈ 0.999`).
  - `FEATURE_SET_INDIRECT_ONLY` (5 non-duration features: `t_charge_to_4p2v_s`, `t_charge_temp_peak_s`, `v_discharge_mean_v`, `ic_peak_height_ah_per_v`, `ic_peak_voltage_v`) — tests whether health can be estimated without running a full discharge.

---

## Configurable Design Flags (`src/config.py`)

| Parameter | Default | Purpose |
| :--- | :--- | :--- |
| `RANDOM_SEED` | `42` | Fixed seed across all models and splits |
| `RATED_CAPACITY_AH` | `2.0` | Nominal cell capacity used for `SOH = capacity / 2.0` |
| `EOL_THRESHOLD_AH` | `1.40` | Default EOL threshold (70% of rated); override via `--eol-threshold` |
| `ALT_EOL_RATED_FRACTION_75` | `0.75` | Sensitivity EOL threshold (`1.50 Ah`), crossed by all 4 cells |
| `CHRONO_TRAIN_FRACTION` | `0.60` | Protocol 2 chronological train/test split ratio |
| `ACTIVE_DISCHARGE_CURRENT_A` | `-1.0` | Active constant-current discharge mask |
| `DISCHARGE_COMMON_THRESHOLD_V` | `2.8` | Common discharge voltage threshold reached by all 4 cells |
| `IC_SAVGOL_WINDOW` / `POLYORDER` | `21` / `3` | Savitzky-Golay filter for `−dQ/dV` smoothing (`0.10 V` window) |