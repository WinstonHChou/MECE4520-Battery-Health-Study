"""Download and verify the three MATR / Severson et al. (2019) HDF5 .mat batch files.

Checks free disk space (>= 10 GB) before downloading and verifies exact byte sizes
against the official MATR API responses.
"""

from __future__ import annotations

import shutil
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BATCH_FILES, DATA_RAW_DIR

MIN_FREE_GB = 10.0


def ensure_matr_data(raw_dir: Path = DATA_RAW_DIR) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(raw_dir).free / (1024**3)
    print(f"[disk] Free space at {raw_dir}: {free_gb:.1f} GB")

    missing = []
    for batch_id, info in BATCH_FILES.items():
        dest = raw_dir / info["filename"]
        expected = info["expected_bytes"]
        if dest.exists() and dest.stat().st_size == expected:
            print(
                f"[ok] Batch {batch_id}: {info['filename']} "
                f"({expected / (1024**3):.2f} GiB) verified."
            )
        else:
            missing.append((batch_id, info, dest))

    if not missing:
        return

    if free_gb < MIN_FREE_GB:
        print(
            f"[error] Less than {MIN_FREE_GB:.0f} GB free ({free_gb:.1f} GB available). "
            "Free up space or place the files manually into data/raw/.",
            file=sys.stderr,
        )
        sys.exit(1)

    for batch_id, info, dest in missing:
        url = info["url"]
        expected = info["expected_bytes"]
        print(f"[download] Batch {batch_id}: {info['filename']} from {url} ...")
        try:
            urllib.request.urlretrieve(url, dest)
        except OSError as exc:
            print(
                f"[error] Download failed for {info['filename']}: {exc}\n"
                f"Please download manually from {url} and save to {dest}",
                file=sys.stderr,
            )
            sys.exit(1)

        actual = dest.stat().st_size
        if actual != expected:
            print(
                f"[error] Size mismatch for {info['filename']}: "
                f"expected {expected:,} bytes, got {actual:,} bytes.",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"[ok] Downloaded and verified {info['filename']} ({actual / (1024**3):.2f} GiB).")


if __name__ == "__main__":
    ensure_matr_data()
