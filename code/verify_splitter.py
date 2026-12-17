#!/usr/bin/env python3
"""Verify the recovered original AMDNet23 splitter against the locked manifest.

This is an assignment/provenance check using the inventory already recorded in
split_manifest_v1.csv. It does not access or validate the underlying image bytes,
and it does not export/copy images or rerun the full dataset preparation job.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_MASTER_SHA256 = "ef3bca3c4493bf02562c24addfa06a8888e193370edbdfa3eabb6e5b08600659"
SEED = 11215
COMPARE_COLUMNS = [
    "split", "split_seed", "split_id", "sample_id", "split_relative_path"
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    manifest_path = ROOT / "data" / "manifest" / "split_manifest_v1.csv"
    actual_hash = sha256(manifest_path)
    if actual_hash != EXPECTED_MASTER_SHA256:
        raise SystemExit(
            f"FAIL: canonical manifest SHA-256 mismatch: {actual_hash} "
            f"!= {EXPECTED_MASTER_SHA256}"
        )

    master = pd.read_csv(
        manifest_path,
        dtype={"sample_id": str, "split_id": str},
    )
    required = {
        "original_relative_path", "original_partition",
        "original_partition_folder", "class", "class_index", "source_file",
        *COMPARE_COLUMNS,
    }
    missing = required.difference(master.columns)
    if missing:
        raise SystemExit(f"FAIL: manifest missing required columns: {sorted(missing)}")

    # Import the recovered historical implementation without modifying it.
    sys.path.insert(0, str(ROOT / "dataset_preparation"))
    from amd23_split_manifest import make_split  # noqa: E402

    inventory_columns = [
        "original_relative_path", "original_partition",
        "original_partition_folder", "class", "class_index", "source_file",
    ]
    inventory = master[inventory_columns].copy()
    reconstructed = make_split(inventory, seed=SEED)

    left = master.set_index("original_relative_path").sort_index()
    right = reconstructed.set_index("original_relative_path").sort_index()
    if set(left.index) != set(right.index):
        raise SystemExit("FAIL: reconstructed source-path inventory differs from canonical manifest")

    mismatches = {}
    for column in COMPARE_COLUMNS:
        a = left[column].astype(str)
        b = right[column].astype(str)
        count = int((a != b).sum())
        mismatches[column] = count
        if count:
            raise SystemExit(f"FAIL: {column} differs for {count} of {len(left)} rows")

    counts = master.groupby(["class", "split"]).size().unstack(fill_value=0)
    print("PASS: recovered original split algorithm reproduces all 1,994 locked assignments.")
    print(f"Canonical manifest SHA-256: {actual_hash}")
    print(f"Split seed: {SEED}")
    print(f"Split ID: {master['split_id'].iloc[0]}")
    print("Partition counts:")
    print(counts.to_string())
    print("Compared assignment fields:", ", ".join(COMPARE_COLUMNS))
    print("Mismatches:", mismatches)
    print("PASS: deterministic assignment verification completed for all 1,994 manifest records.")
    print("Verification basis: the source inventory and relative paths preserved in the canonical manifest.")


if __name__ == "__main__":
    main()
