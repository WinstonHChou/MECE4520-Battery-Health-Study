"""Central configuration for the MECE 4520 MATR / Severson et al. (2019) Battery Study.

All design choices that affect downstream results (early-cycle horizon N, extracted
cycle grid, target transform, feature sets, split protocol, random seed) live here
as explicit configuration constants so every stage is reproducible and auditable.
"""

from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"

# Reproducibility
RANDOM_SEED = 42

# MATR / Severson et al. (2019) raw HDF5 v7.3 batch files
# Official portal: https://data.matr.io/1/projects/5d80e633f405260001c0b60a
BATCH_FILES = {
    1: {
        "name": "batch1",
        "filename": "2017-05-12_batchdata_updated_struct_errorcorrect.mat",
        "url": "https://data.matr.io/1/api/v1/file/5c86c0b5fa2ede00015ddf66/download",
        "expected_bytes": 3_025_320_241,
    },
    2: {
        "name": "batch2",
        "filename": "2017-06-30_batchdata_updated_struct_errorcorrect.mat",
        "url": "https://data.matr.io/1/api/v1/file/5c86bf13fa2ede00015ddd82/download",
        "expected_bytes": 2_007_331_155,
    },
    3: {
        "name": "batch3",
        "filename": "2018-04-12_batchdata_updated_struct_errorcorrect.mat",
        "url": "https://data.matr.io/1/api/v1/file/5c86bd64fa2ede00015ddbb2/download",
        "expected_bytes": 3_236_690_412,
    },
}

# Published data-cleaning rules from Severson et al. (2019) Load Data.ipynb / LoadData.m
# 1. Batch 1 cells that did not reach 80% capacity (excluded from the 124-cell benchmark)
BATCH1_DROP_INDICES = [8, 10, 12, 13, 22]

# 2. Batch 2 cells that were continuations of Batch 1 cells (merged into Batch 1, dropped from Batch 2)
#    Mapping: batch1_idx -> (batch2_idx, published_add_len)
BATCH2_CONTINUATION_MAP = {
    0: (7, 662),
    1: (8, 981),
    2: (9, 1060),
    3: (15, 208),
    4: (16, 482),
}

# 3. Batch 3 noisy / incomplete channels (excluded from the 124-cell benchmark)
BATCH3_DROP_INDICES = [2, 23, 32, 37, 42, 43]

# Stage 1: Configurable cycle indices to cache Qdlin / Tdlin (1-indexed cycle numbers)
# Includes base cycles (2, 10) and all Stage 4 early-cycle sweep horizons (20..150)
EXTRACT_CYCLES = [2, 10, 20, 30, 40, 50, 70, 100, 150]

# Stage 2-4 modeling defaults (overridable via CLI flags)
DEFAULT_N_CYCLES = 100
BASE_COMPARE_CYCLE = 10
SWEEP_N_VALUES = [20, 30, 40, 50, 70, 100, 150]
TARGET_TRANSFORM = "log10"  # Predict log10(cycle_life); report metrics back in cycles
N_RANDOM_SPLITS = 25
RANDOM_TEST_SIZE = 0.20

# Stage 2 physical glitch-masking flag (strictly per-cell inside cycles 2..N; zero leakage)
MASK_EARLY_SUMMARY_GLITCHES = True
VALID_QD_BOUNDS_AH = (0.70, 1.20)
VALID_IR_BOUNDS_OHM = (0.005, 0.05)
VALID_CHARGETIME_BOUNDS_MIN = (0.0, 60.0)

# Stage 2/3 feature sets (configurable flag)
SENSOR_FEATURES = [
    "dq_log10_var",
    "dq_min",
    "dq_mean",
    "dq_skew",
    "dq_kurt",
    "q_c2",
    "q_cN",
    "q_max_minus_c2",
    "q_slope_tail",
    "q_intercept_tail",
    "ir_mean",
    "ir_min",
    "ir_diff",
    "temp_mean",
    "temp_max",
    "chargetime_mean",
]

POLICY_FEATURES = [
    "policy_c1",
    "policy_soc_switch",
    "policy_c2",
    "policy_eff_c",
]

ALL_FEATURES = [*SENSOR_FEATURES, *POLICY_FEATURES]
DEFAULT_FEATURE_SET = "sensor_only"  # Matches Severson et al. (no explicit policy inputs); "full_with_policy" also benchmarked

