"""Master reproducible runner for the MECE 4520 MATR / Severson et al. (2019) Battery Study.

Run with:
    uv run python run_all.py
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.download_data import ensure_matr_data
from src.config import DATA_PROCESSED_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MECE 4520 MATR battery analysis pipeline.")
    parser.add_argument(
        "--reextract",
        action="store_true",
        help="Re-run Stage 0 & Stage 1 from raw HDF5 .mat files even if data/processed/ cache exists.",
    )
    args = parser.parse_args()

    cache_ready = (
        (DATA_PROCESSED_DIR / "cells_meta.parquet").exists()
        and (DATA_PROCESSED_DIR / "summary_cycles.parquet").exists()
        and (DATA_PROCESSED_DIR / "qdlin_tdlin.npz").exists()
    )

    if args.reextract or not cache_ready:
        ensure_matr_data()
        stage0 = importlib.import_module("src.00_inspect_raw")
        stage0.run_stage0()
        stage1 = importlib.import_module("src.01_extract")
        stage1.run_stage1()
    else:
        print("[cache] Using cached data/processed/ files (pass --reextract to rebuild from HDF5).")

    stage2 = importlib.import_module("src.02_features")
    stage2.run_stage2()

    stage3 = importlib.import_module("src.03_models")
    stage3.run_stage3()


if __name__ == "__main__":
    main()
