# MECE 4520 — Early Prediction of Lithium-Ion Battery Cycle Life

Course project for **Columbia MECE 4520 (Data Science for Mechanical Systems)** using the **MATR / Severson et al. (2019)** fast-charging LFP/graphite battery dataset (124 commercial cells across 3 batches).

> *Note:* An earlier exploratory prototype on the 4-cell NASA PCoE dataset is preserved in git history (`8e7092d`). The active project uses the 124-cell MATR / Severson et al. (2019) benchmark.

---

## Research Question

Using only the first **$N$ cycles** of a cell's data (default $N = 100$, well before capacity degradation appears), can simple, interpretable models accurately predict its total **cycle life**? Which simple model generalizes best across unseen battery batches, which physical features matter most, and how many early cycles are needed before more data stops improving predictions?

---

## Current Project Status

| Stage | Description | Learning Type | Status | Key Outputs |
| :--- | :--- | :--- | :---: | :--- |
| **Stage 0** | Download/verify 3 raw HDF5 v7.3 `.mat` files (~7.7 GiB); inspect keys & counts | Data Access | **Done** | `scripts/download_data.py`, `src/00_inspect_raw.py`, `results/stage0_raw_inspection.csv` |
| **Stage 1** | Lazy `h5py` extraction, published batch fixes (140 → 124 cells), Parquet/NPZ cache | Preprocessing | **Done** | `src/01_extract.py`, `data/processed/*`, `figures/01_capacity_fade_sample.png`, `figures/01_cycle_life_histogram.png` |
| **Stage 2** | Early-cycle features ($\le N$ cycles), $\Delta Q_{N-10}(V)$ statistics, Spearman audit | Exploratory Statistics | **Done** | `src/02_features.py`, `results/features_N100.csv`, `figures/02_spearman_heatmap.png`, `figures/02_delta_q_curves.png` |
| **Stage 3** | 8 interpretable regressors across Severson, 25× Random 80/20, & Leave-One-Batch-Out splits | **SUPERVISED REGRESSION** | **Done** | `src/03_models.py`, `results/stage3_protocol*.csv`, `figures/03_model_comparison.png` |
| **Stage 4** | Early-cycle sweep ($N \in \{20\dots 150\}$), **UNSUPERVISED PCA**, feature importance, error analysis, `results/summary.md`, 5-slide outline | Mixed (**UNSUPERVISED** PCA + Evaluation) | **Next** | Planned: `src/04_analysis.py`, `results/summary.md` |

All automated checks currently pass (`10/10` pytest tests, `0` ruff lint warnings).

---

## Environment & How to Reproduce (`uv`)

This project uses **[`uv`](https://docs.astral.sh/uv/)** exclusively (no `pip`, `conda`, or bare `python`; no GPU or deep-learning libraries).

### 1. Sync the locked environment

```bash
uv sync
```

This creates `.venv/` using Python 3.12 (`.python-version`) and installs the exact locked dependencies in `uv.lock`:
- **Core:** `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, **`h5py`**, **`pyarrow`**
- **Dev:** `pytest`, `ruff`

### 2. Reproduce all tables and figures from the cached processed dataset

`data/processed/` (~10.4 MB) is committed to the repository so anyone can reproduce Stages 2–3 in ~35 seconds without downloading the 7.7 GiB raw `.mat` files:

```bash
uv run python run_all.py
```

### 3. Rebuild from raw HDF5 `.mat` files (optional)

Raw `.mat` files are git-ignored under `data/raw/`. To download and verify them automatically (requires $\ge 10$ GB free disk) and re-run Stages 0–1 from scratch:

```bash
uv run python scripts/download_data.py
uv run python run_all.py --reextract
```

Or place the three MATR HDF5 v7.3 files manually in `data/raw/`:
- `data/raw/2017-05-12_batchdata_updated_struct_errorcorrect.mat` (`3,025,320,241` bytes) — [Batch 1 download](https://data.matr.io/1/api/v1/file/5c86c0b5fa2ede00015ddf66/download)
- `data/raw/2017-06-30_batchdata_updated_struct_errorcorrect.mat` (`2,007,331,155` bytes) — [Batch 2 download](https://data.matr.io/1/api/v1/file/5c86bf13fa2ede00015ddd82/download)
- `data/raw/2018-04-12_batchdata_updated_struct_errorcorrect.mat` (`3,236,690,412` bytes) — [Batch 3 download](https://data.matr.io/1/api/v1/file/5c86bd64fa2ede00015ddbb2/download)

### 4. Run individual stages, tests, and linter

```bash
uv run python src/00_inspect_raw.py          # Stage 0: inspect raw HDF5 batches
uv run python src/01_extract.py              # Stage 1: lazy extract & cache to data/processed/
uv run python src/02_features.py             # Stage 2: features (default --n-cycles 100) & Spearman audit
uv run python src/03_models.py               # Stage 3: SUPERVISED REGRESSION across 3 protocols
uv run pytest -v                             # Run all unit tests (tests/test_stage0..3.py)
uv run ruff check src scripts tests run_all.py
```

---

## Dataset, Cleaning Rules & Exact Severson Split

- **Dataset:** MATR / Severson et al. (2019), *Data-driven prediction of battery cycle life before capacity degradation*, Nature Energy 4, 383–391.
  - Project page: https://data.matr.io/1/projects/5d80e633f405260001c0b60a (portal: https://data.matr.io/1/)
  - Reference code: https://github.com/rdbraatz/data-driven-prediction-of-battery-cycle-life-before-capacity-degradation
- **Raw → Cleaned Cohort (`140 → 124` cells)**, matching `Load Data.ipynb` / `LoadData.m` in the reference repository:
  1. **Drop 5 unfinished Batch 1 cells** that never reached 80% nominal capacity (`0.88 Ah`): `b1c8`, `b1c10`, `b1c12`, `b1c13`, `b1c22`.
  2. **Merge 5 Batch 2 continuations into Batch 1** (and remove them from Batch 2): `b2c7 → b1c0` (`+662`), `b2c8 → b1c1` (`+981`), `b2c9 → b1c2` (`+1060`), `b2c15 → b1c3` (`+208`), `b2c16 → b1c4` (`+482`), giving merged cycle lives `1852, 2160, 2237, 1434, 1709`.
  3. **Drop 6 noisy / incomplete Batch 3 channels**: `b3c2`, `b3c23`, `b3c32`, `b3c37`, `b3c42`, `b3c43`.

| Group | Cells | Train | Primary Test | Secondary Test | Cycle Life Min | Median | Max | Cells `< 100` / `< 150` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Batch 1** (`2017-05-12`) | 41 | 20 | 21 | 0 | 534 | 842.0 | 2,237 | 0 / 0 |
| **Batch 2** (`2017-06-30`) | 43 | 21 | 22 | 0 | 148 | 481.0 | 713 | 0 / 1 (`b2c1` = 148) |
| **Batch 3** (`2018-04-12`) | 40 | 0 | 0 | 40 | 541 | 964.5 | 1,935 | 0 / 0 |
| **Total** | **124** | **41** | **43** | **40** | **148** | **736.5** | **2,237** | **0 / 1** |

- **Exact Severson et al. (2019) split membership** on the concatenated `[Batch 1 (41), Batch 2 (43), Batch 3 (40)]` index (`0..123`):
  - **Train (`n = 41`):** odd indices `1, 3, 5, ..., 81` (`np.arange(1, 83, 2)` — 20 Batch 1 + 21 Batch 2 cells)
  - **Primary Test (`n = 43`):** even indices `0, 2, 4, ..., 82` plus index `83` (`np.hstack((np.arange(0, 84, 2), 83))` — 21 Batch 1 + 22 Batch 2 cells)
  - **Secondary Test (`n = 40`):** indices `84..123` (`np.arange(84, 124)` — all 40 Batch 3 cells)
- **Data quality quirks handled cleanly:**
  - All 41 Batch 1 cells have an empty placeholder cycle 1 (`idx = 0`); all summary features start at cycle 2, and $\Delta Q(V)$ uses cycle 10 as baseline.
  - 15 Batch 1 cells contain isolated single-cycle DAQ glitches in cycles 2–150 (`QDischarge` spikes on `b1c0@12`, `b1c18@40`; `IR = 0` on 10 cells at cycles 12–13; `chargetime ≈ 419 min` on `b1c5, 14, 15@13`). These are masked strictly per-cell using physical bounds (`MASK_EARLY_SUMMARY_GLITCHES = True`, zero cross-cell leakage).

---

## Project Layout

```text
.
├── data/
│   ├── raw/                                  # Git-ignored raw HDF5 v7.3 .mat files (~7.7 GiB)
│   └── processed/                            # Committed compact cache (~10.4 MB)
│       ├── cells_meta.parquet                # 124 cells: metadata, cycle_life, severson_split
│       ├── summary_cycles.parquet            # 100,501 per-cycle summary rows
│       └── qdlin_tdlin.npz                   # Vdlin (1000,) + Qdlin/Tdlin at 9 cached cycles
├── figures/
│   ├── 01_capacity_fade_sample.png           # Discharge capacity vs. cycle colored by cycle life
│   ├── 01_cycle_life_histogram.png           # Cycle-life distribution across the 3 batches
│   ├── 02_spearman_heatmap.png               # Per-batch & pooled Spearman rho heatmap (N=100)
│   ├── 02_delta_q_curves.png                 # DeltaQ_{100-10}(V) curves & log10(Var) scatter
│   └── 03_model_comparison.png               # Protocol 1 (Severson) vs. Protocol 2 (25x 80/20)
├── results/
│   ├── stage0_raw_inspection.csv             # Raw HDF5 verification & batch counts
│   ├── stage0_raw_cell_list.csv              # All 140 raw cell IDs and cycle lives
│   ├── stage1_batch_summary.csv              # Cleaned 124-cell batch & split statistics
│   ├── stage1_anomaly_log.csv                # Logged cleaning actions & DAQ glitches
│   ├── features_N100.csv                     # 124 x 20 feature matrix (cycles <= 100)
│   ├── stage2_spearman_correlations.csv      # Per-batch & pooled Spearman correlations
│   ├── stage2_feature_audit.csv              # Stability, Simpson's paradox, & batch-shift flags
│   ├── stage3_protocol1_severson.csv         # Protocol 1 metrics (sensor_only, 16 features)
│   ├── stage3_protocol1_policy_sensitivity.csv # Sensitivity check (full_with_policy, 20 features)
│   ├── stage3_protocol2_random8020.csv       # Protocol 2 (25x random 80/20 splits, mean +/- SD)
│   ├── stage3_protocol3_lobo.csv             # Protocol 3 (Leave-One-Batch-Out batch-shift test)
│   ├── stage3_severson_predictions.csv       # Per-cell predictions across all 8 models
│   └── stage3_linear_coefficients.csv        # Standardized Ridge, LASSO, & Elastic Net weights
├── scripts/
│   └── download_data.py                      # Reproducible MATR downloader + byte-size verification
├── src/
│   ├── config.py                             # Central config flags (N, seed, bounds, feature sets)
│   ├── 00_inspect_raw.py                     # Stage 0: raw HDF5 inspection
│   ├── 01_extract.py                         # Stage 1: lazy h5py extract, batch fixes, caching
│   ├── 02_features.py                        # Stage 2: early-cycle features & Spearman audit
│   └── 03_models.py                          # Stage 3: SUPERVISED REGRESSION (8 models, 3 protocols)
├── tests/
│   ├── test_stage0.py                        # Stage 0 checks (fresh-clone safe if data/raw empty)
│   ├── test_stage1.py                        # 124-cell cohort, splits, & NPZ integrity
│   ├── test_stage2.py                        # Feature completeness, signal strength, Simpson's flag
│   └── test_stage3.py                        # Benchmark sanity checks, protocols, & non-zero coefs
├── run_all.py                                # Master reproducible runner
├── pyproject.toml                            # Project dependencies & ruff/pytest config
├── uv.lock                                   # Locked dependency graph
└── README.md
```

---

## Summary of Completed Results (Stages 1–3)

### Stage 1 & 2 — Early Voltage-Curve Signal & Batch Shift *(Exploratory Statistics)*

- Early capacity shows virtually no pooled correlation with final cycle life (`q_c2`: $\rho = -0.087$, `q_cN`: $\rho = +0.014$).
- In contrast, the log-variance of the discharge voltage curve shift between cycles 10 and 100 (`dq_log10_var`) achieves **$\rho = -0.902$** across all 124 cells (`-0.882` B1, `-0.646` B2, `-0.759` B3).
- **Batch-shift warning (Simpson's paradox):** Internal resistance (`ir_mean`, `ir_min`) correlates *positively* with cycle life inside every individual batch (`+0.11` to `+0.29`), yet strongly *negatively* when pooled (`-0.603` / `-0.588`) because Batch 2 has higher baseline resistance and shorter life.

![DeltaQ Curves and Key Feature](figures/02_delta_q_curves.png)

### Stage 3 — **SUPERVISED REGRESSION** (Target = $\log_{10}(\text{cycle life})$, Errors in Cycles)

All scalers and 5-fold inner CV tuning are fitted strictly inside training folds (default: `sensor_only`, 16 features; `MPE` = $\frac{100}{n}\sum |y_i - \hat{y}_i| / y_i$).

| Model | Severson Primary RMSE (MPE) | Severson Secondary B3 RMSE (MPE) | 25× Random 80/20 RMSE (mean ± SD) | Leave-One-Batch-Out Mean RMSE |
| :--- | :---: | :---: | :---: | :---: |
| Constant (Train Mean) | 400.7 *(35.0%)* | 510.6 *(36.1%)* | 350.3 ± 78.2 | 477.5 |
| Single-Feature ($\log_{10}\mathrm{Var}\,\Delta Q$) | **137.9** *(14.7%)* | **195.9** *(11.4%)* | 142.9 ± 36.3 | 168.4 |
| Ridge (L2) | 161.2 *(12.4%)* | 272.7 *(15.4%)* | **113.1 ± 44.5** | 181.8 |
| LASSO (L1) *(6 non-zero)* | 108.1 *(11.8%)* | 231.8 *(12.6%)* | 114.6 ± 41.6 | **137.1** |
| Elastic Net *(8 non-zero)* | **104.6** *(11.5%)* | 230.2 *(12.4%)* | 114.5 ± 42.7 | **139.2** |
| Random Forest | 171.7 *(14.3%)* | 257.8 *(13.3%)* | 127.8 ± 42.0 | 196.6 |
| Gradient Boosting | **92.2** *(11.2%)* | 277.0 *(15.7%)* | 114.3 ± 41.6 | 220.5 |
| SVR (RBF) | 155.4 *(13.3%)* | 269.8 *(16.6%)* | 151.0 ± 76.3 | 223.5 |

**Key findings from Stage 3:**
1. **Matches Severson et al. (2019) benchmarks:** Constant (`400.7` vs. ~400), Single-Feature Variance (`137.9` / `195.9` vs. ~138 / ~196), and Elastic Net (`104.6` / `230.2` vs. ~100 / ~214).
2. **Batch shift favors simple linear models:** Just one feature (`dq_log10_var`) beats every multi-feature model on unseen Batch 3 (`195.9` vs. `230–277` cycles). Gradient Boosting fits the 41-cell training set tightly (`9.5` train / `92.2` primary RMSE) but degrades sharply under batch shift (`277.0` on Batch 3; `307.8` on held-out Batch 1 in LOBO).
3. **Sparse linear models (LASSO / Elastic Net) are the strongest all-rounders:** They tie Gradient Boosting on mixed-batch 80/20 splits (`~114` cycles, `10.6%` MPE) and dominate Leave-One-Batch-Out (`137–139` vs. `197–224` cycles for trees/SVR) because linear models extrapolate smoothly in $\log_{10}$ space.
4. **Sensor-only beats adding charge-policy descriptors:** Adding the 4 explicit policy features (`full_with_policy`) degrades Secondary Batch 3 RMSE across every multi-feature model (`+13` to `+62` cycles) because Batch 3 introduces unseen fast-charging schedules.

![Model Comparison](figures/03_model_comparison.png)

---

## Configurable Design Flags (`src/config.py`)

| Parameter | Default | Purpose |
| :--- | :--- | :--- |
| `RANDOM_SEED` | `42` | Fixed seed across all splits, CV folds, and models |
| `EXTRACT_CYCLES` | `[2, 10, 20, 30, 40, 50, 70, 100, 150]` | Cached `Qdlin`/`Tdlin` cycle horizons for Stage 2 & Stage 4 sweep |
| `DEFAULT_N_CYCLES` | `100` | Early-cycle observation horizon $N$ (CLI `--n-cycles`) |
| `BASE_COMPARE_CYCLE` | `10` | Baseline cycle for $\Delta Q_{N-10}(V)$ |
| `TARGET_TRANSFORM` | `"log10"` | Model $\log_{10}(\text{cycle life})$; invert via $10^{\hat{y}}$ for cycle metrics |
| `DEFAULT_FEATURE_SET` | `"sensor_only"` | 16 sensor features (`"full_with_policy"` adds 4 policy descriptors) |
| `MASK_EARLY_SUMMARY_GLITCHES` | `True` | Per-cell physical bounds masking of isolated Batch 1 DAQ glitches |
| `N_RANDOM_SPLITS` / `RANDOM_TEST_SIZE` | `25` / `0.20` | Protocol 2 repeated random 80/20 evaluation |