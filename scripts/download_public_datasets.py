#!/usr/bin/env python3
"""Download and extract verified public 4D mmWave Radar + Vision benchmark datasets.

Zero-approval direct Figshare downloads for S2R-Bench (Nature Scientific Data 2025):
  - S2R-C (Clean, 10.8 GB total): train.zip (8.59 GB), val.zip (1.11 GB), test.zip (1.14 GB)
  - S2R-R (Real Adverse Weather - Fog/Snow/Night/Glare/Tunnel, 35.8 GB total):
      train.zip (17.99 GB), val.zip (9.39 GB), test.zip (8.46 GB)

Usage examples:
  # Fast start: download S2R-C val + test (2.25 GB) to verify schema & pilot-train
  python3 scripts/download_public_datasets.py --dataset s2r_clean --splits val test

  # Full S2R-C clean benchmark (10.8 GB)
  python3 scripts/download_public_datasets.py --dataset s2r_clean --splits train val test

  # Full S2R-R real adverse-weather benchmark (fog/snow/night/glare)
  python3 scripts/download_public_datasets.py --dataset s2r_real --splits train val test
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]

S2R_BENCH_FILES: Dict[str, Dict[str, tuple[str, str, float]]] = {
    "s2r_clean": {
        "meta": ("meta_clean.csv", "https://ndownloader.figshare.com/files/51461618", 0.001),
        "val": ("clean_val.zip", "https://ndownloader.figshare.com/files/51461621", 1.11),
        "test": ("clean_test.zip", "https://ndownloader.figshare.com/files/51461624", 1.14),
        "train": ("clean_train.zip", "https://ndownloader.figshare.com/files/51461633", 8.59),
    },
    "s2r_real": {
        "train": ("real_train.zip", "https://ndownloader.figshare.com/files/51462080", 17.99),
        "val": ("real_val.zip", "https://ndownloader.figshare.com/files/51462059", 9.39),
        "test": ("real_test.zip", "https://ndownloader.figshare.com/files/51462056", 8.46),
    },
}


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024:
        print(f"[SKIP] Already exists: {dst} ({dst.stat().st_size / 1e9:.2f} GB)")
        return
    print(f"[GET ] {url} -> {dst}")
    # Use curl with resume (-C -) and retries for large scientific archives
    cmd = ["curl", "-L", "-C", "-", "--retry", "5", "--retry-delay", "3", "--progress-bar", url, "-o", str(dst)]
    subprocess.run(cmd, check=True)


def extract_zip(zip_path: Path, out_dir: Path) -> None:
    print(f"[UNZIP] {zip_path.name} -> {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public 4D Radar + Vision datasets (S2R-Bench)")
    parser.add_argument(
        "--dataset",
        choices=["s2r_clean", "s2r_real", "all_s2r"],
        default="s2r_clean",
        help="Which S2R-Bench subset to download",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "val", "test"],
        default=["val", "test"],
        help="Splits to download",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(PROJECT_ROOT / "data" / "s2r_bench"),
        help="Root output directory",
    )
    parser.add_argument("--no-extract", action="store_true", help="Only download zip files without extracting")
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    subsets: List[str] = ["s2r_clean", "s2r_real"] if args.dataset == "all_s2r" else [args.dataset]

    for subset in subsets:
        spec = S2R_BENCH_FILES[subset]
        sub_dir = out_root / subset
        if "meta" in spec:
            fname, url, _ = spec["meta"]
            download_file(url, sub_dir / fname)
        for sp in args.splits:
            if sp not in spec:
                continue
            fname, url, gb = spec[sp]
            print(f"\n=== {subset} / {sp} (~{gb:.2f} GB) ===")
            archive = sub_dir / fname
            download_file(url, archive)
            if not args.no_extract:
                extract_zip(archive, sub_dir / sp)

    print("\nDone! Next: run scripts/train_public_benchmark.py on the downloaded directory.")


if __name__ == "__main__":
    main()
