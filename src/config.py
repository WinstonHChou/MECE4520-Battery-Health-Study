"""Central configuration for the MECE 4520 Battery Health Study.

All design choices that affect downstream results (EOL threshold, rated capacity,
chronological split ratio, random seed, cell list) are defined here so they can
be inspected, overridden via CLI/config, and logged reproducibly.
"""

from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"

# Reproducibility
RANDOM_SEED = 42

# Dataset definition (NASA PCoE Li-ion Battery Aging Dataset, 18650 cells at 24 C)
CELL_IDS = ["B0005", "B0006", "B0007", "B0018"]

# Nominal / rated capacity (Ah) per NASA PCoE documentation
RATED_CAPACITY_AH = 2.0

# End-of-life (EOL) threshold configuration
# Default: 1.40 Ah, which equals 70% of the 2.0 Ah rated capacity.
EOL_THRESHOLD_AH = 1.40
EOL_THRESHOLD_RATED_FRACTION = 0.70  # 0.70 * 2.0 Ah = 1.40 Ah

# Sensitivity thresholds reported alongside the default in Stage 1
ALT_EOL_RATED_FRACTION_75 = 0.75  # 1.50 Ah (all 4 cells cross this threshold)
ALT_EOL_INITIAL_FRACTION_70 = 0.70  # 70% of each cell's cycle-1 measured capacity

# Validation split configuration (used in Stages 3-4)
CHRONO_TRAIN_FRACTION = 0.60

# Known nominal discharge cutoff voltages from NASA PCoE README (Volts)
NOMINAL_DISCHARGE_CUTOFF_V = {
    "B0005": 2.7,
    "B0006": 2.5,
    "B0007": 2.2,
    "B0018": 2.5,
}

# Stage 2: Feature extraction configuration
ACTIVE_DISCHARGE_CURRENT_A = -1.0  # Active load threshold (nominal discharge is -2.0 A)
CHARGE_COOLDOWN_MAX_WINDOW_S = 1800.0  # Window to locate post-discharge thermal trough
DISCHARGE_COMMON_THRESHOLD_V = 2.8  # Common voltage reached by 100% of cycles in all 4 cells

# Incremental capacity (dQ/dV) Savitzky-Golay smoothing parameters
IC_GRID_V_MIN = 3.10
IC_GRID_V_MAX = 3.95
IC_GRID_DV = 0.005
IC_PEAK_V_MIN = 3.25
IC_PEAK_V_MAX = 3.90
IC_SAVGOL_WINDOW = 21  # 21 * 0.005 V = 0.10 V smoothing window
IC_SAVGOL_POLYORDER = 3

# Feature sets for downstream modeling (configurable flag)
ALL_EXTRACTED_FEATURES = [
    "t_charge_to_4p2v_s",
    "t_charge_temp_peak_s",
    "t_charge_temp_peak_raw_s",
    "t_discharge_to_2p5v_s",
    "t_discharge_to_2p8v_s",
    "t_discharge_temp_peak_s",
    "v_discharge_mean_v",
    "v_discharge_min_v",
    "discharge_duration_s",
    "ic_peak_height_ah_per_v",
    "ic_peak_voltage_v",
    "ic_area_ah",
]

# Features flagged as unstable or cutoff-dependent and dropped from cross-cell modeling
DROPPED_FEATURES = {
    "t_discharge_to_2p5v_s": "97.0% missing on B0005 (nominal cutoff 2.7 V); replaced by t_discharge_to_2p8v_s",
    "v_discharge_min_v": "Controlled by testbed cutoff voltage (2.2-2.7 V); flips Spearman sign across cells",
    "t_charge_temp_peak_raw_s": "Corrupted by residual discharge heat at t=0 (102/132 cycles on B0018); replaced by post-cooldown peak",
}

# Clean modeling feature sets
FEATURE_SET_FULL_CLEAN = [f for f in ALL_EXTRACTED_FEATURES if f not in DROPPED_FEATURES]

# Non-duration / indirect feature subset (excludes features tightly tied to 2A * discharge_time)
FEATURE_SET_INDIRECT_ONLY = [
    "t_charge_to_4p2v_s",
    "t_charge_temp_peak_s",
    "v_discharge_mean_v",
    "ic_peak_height_ah_per_v",
    "ic_peak_voltage_v",
]

