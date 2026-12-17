#!/usr/bin/env python3
"""Test manifest-driven dataset preparation with a synthetic 1,994-file fixture.

No external fundus images are read or changed. Empty fixture files are created
using the canonical relative paths, then staged through the same public helper.
"""
from __future__ import annotations

import csv
import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dataset_preparation"))
from prepare_dataset_from_manifest import (  # noqa: E402
    DEFAULT_MANIFEST_DIR,
    MASTER_NAME,
    PARTITION_NAMES,
    prepare_from_manifest,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    master = DEFAULT_MANIFEST_DIR / MASTER_NAME
    with master.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))

    with tempfile.TemporaryDirectory(prefix="attnfusion_manifest_prepare_test_") as tmp:
        temp_root = Path(tmp)
        source_root = temp_root / "AMDNet23_fixture"
        output_root = temp_root / "Scenario_B_output"
        source_root.mkdir()

        # Create a unique small source file for every canonical source path.
        for row in rows:
            source = source_root / Path(row["original_relative_path"])
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(("fixture:" + row["sample_id"]).encode("utf-8"))

        result = prepare_from_manifest(source_root, output_root, DEFAULT_MANIFEST_DIR)
        assert result["status"] == "PASS"
        assert result["images_copied"] == 1994

        # Every output image must exist and be byte-identical to its source.
        for row in rows:
            source = source_root / Path(row["original_relative_path"])
            destination = output_root / "split_images" / Path(row["split_relative_path"])
            assert destination.is_file(), f"Missing staged image: {destination}"
            assert sha256(source) == sha256(destination), f"Image bytes changed: {row['sample_id']}"

        # All four manifests must be copied byte-for-byte.
        for name in (MASTER_NAME, *PARTITION_NAMES):
            original = DEFAULT_MANIFEST_DIR / name
            copied = output_root / name
            assert copied.is_file() and copied.read_bytes() == original.read_bytes(), name

        # The utility must refuse to overwrite a populated split tree by default.
        try:
            prepare_from_manifest(source_root, output_root, DEFAULT_MANIFEST_DIR)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Existing populated split_images/ was not protected")

    print("PASS: manifest-driven preparation staged all 1,994 fixture files.")
    print("PASS: source and destination image bytes matched for every fixture file.")
    print("PASS: all four canonical manifests were copied byte-for-byte.")
    print("PASS: existing populated split_images/ is protected unless --overwrite is used.")
    print("NOTE: synthetic fixture only; raw AMDNet23 image files were not accessed.")


if __name__ == "__main__":
    main()
