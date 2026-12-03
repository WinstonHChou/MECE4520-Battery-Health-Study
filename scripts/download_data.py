"""Download and verify the four NASA PCoE Li-ion battery .mat files.

Official NASA PCoE archive:
  https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
  (Dataset #5: Battery Data Set -> 1. BatteryAgingARC-FY08Q4.zip)

Because the legacy NASA S3 bucket intermittently returns 403 AccessDenied,
this script tries verified public mirrors and validates every file against
its known SHA-256 digest before accepting it.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

EXPECTED_SHA256 = {
    "B0005.mat": "0eae4585baf3f200c09fe24c5ab884f1889679fc75206ca1aa19da704104f0b0",
    "B0006.mat": "fa818ab4db5db8ab21e910b6dd6c3e20d3761bb9672089e1a4de8f96074616c5",
    "B0007.mat": "d022afa086efaf54ab5b63f05220f5be178c8027e2fa8d68589db0e85a441a3b",
    "B0018.mat": "d1e6c923a43ea1c9666b3a90bbb521757a067fd60b4d17dbfaa49c50b179da69",
}

MIRROR_TEMPLATES = [
    "https://raw.githubusercontent.com/anirudhkhatry/SOH-prediction-using-NASA-Dataset/master/{filename}",
    "https://raw.githubusercontent.com/ShreyaShinde25/Data-Driven-Modelling-of-Lithium-ion-batteries/master/{filename}",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_data(data_dir: Path = DATA_DIR) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for filename, expected_hash in EXPECTED_SHA256.items():
        dest = data_dir / filename
        if dest.exists():
            actual = sha256_file(dest)
            if actual == expected_hash:
                print(f"[ok] {filename} already present and verified.")
                continue
            print(f"[warn] {filename} checksum mismatch ({actual}); re-downloading.")

        downloaded = False
        for template in MIRROR_TEMPLATES:
            url = template.format(filename=filename)
            try:
                print(f"[download] Fetching {filename} from {url} ...")
                urllib.request.urlretrieve(url, dest)
                actual = sha256_file(dest)
                if actual == expected_hash:
                    print(f"[ok] {filename} downloaded and verified ({actual[:12]}...).")
                    downloaded = True
                    break
                print(f"[warn] Checksum mismatch from {url}: got {actual}")
                dest.unlink(missing_ok=True)
            except OSError as exc:
                print(f"[warn] Failed {url}: {exc}")

        if not downloaded:
            print(
                f"[error] Could not download verified {filename}. "
                f"Please place {filename} into {data_dir}/ manually.",
                file=sys.stderr,
            )
            sys.exit(1)


if __name__ == "__main__":
    ensure_data()
