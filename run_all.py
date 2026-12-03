"""Master reproducible runner for the MECE 4520 Battery Health Study.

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

from scripts.download_data import ensure_data
from src.config import EOL_THRESHOLD_AH


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MECE 4520 battery analysis pipeline.")
    parser.add_argument(
        "--eol-threshold",
        type=float,
        default=EOL_THRESHOLD_AH,
        help=f"EOL capacity threshold in Ah (default: {EOL_THRESHOLD_AH}).",
    )
    args = parser.parse_args()

    ensure_data()
    stage1 = importlib.import_module("src.01_load_clean")
    stage1.run_stage1(eol_threshold_ah=args.eol_threshold)

    stage2 = importlib.import_module("src.02_features")
    stage2.run_stage2()


if __name__ == "__main__":
    main()
