#!/usr/bin/env python3
"""Stage AMDNet23 images using the locked AttnFusion-AMD manifest.

This utility does NOT generate or modify a data split. It reads the canonical
1,994-row manifest shipped with the repository, copies each source image to
split_images/<split_relative_path>, and copies the four canonical CSV manifests
unchanged to the output root for compatibility with the archived notebooks.

Python 3.9+; standard library only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
from collections import Counter
from pathlib import Path, PurePosixPath

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_DIR = REPOSITORY_ROOT / "data" / "manifest"
MASTER_NAME = "split_manifest_v1.csv"
PARTITION_NAMES = ("train_manifest.csv", "validation_manifest.csv", "test_manifest.csv")
EXPECTED_MASTER_SHA256 = "ef3bca3c4493bf02562c24addfa06a8888e193370edbdfa3eabb6e5b08600659"
EXPECTED_ROWS = 1994
EXPECTED_SEED = "11215"
EXPECTED_SPLIT_ID = "attnfusion_holdout_11215_v1_seed11215"
EXPECTED_COUNTS = {
    ("AMD", "train"): 370, ("AMD", "validation"): 50, ("AMD", "test"): 74,
    ("Cataract", "train"): 375, ("Cataract", "validation"): 50, ("Cataract", "test"): 75,
    ("DR", "train"): 375, ("DR", "validation"): 50, ("DR", "test"): 75,
    ("Normal", "train"): 375, ("Normal", "validation"): 50, ("Normal", "test"): 75,
}
REQUIRED_COLUMNS = {
    "original_relative_path", "class", "split", "split_seed", "split_id",
    "sample_id", "split_relative_path",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_relative_path(value: str, field: str) -> Path:
    """Convert a manifest POSIX path to a safe relative local path."""
    posix = PurePosixPath(value)
    if not value or posix.is_absolute() or ".." in posix.parts or "\\" in value:
        raise ValueError(f"Unsafe {field} in canonical manifest: {value!r}")
    return Path(*posix.parts)


def load_and_validate_manifest(manifest_path: Path) -> list[dict[str, str]]:
    actual_sha = sha256_file(manifest_path)
    if actual_sha != EXPECTED_MASTER_SHA256:
        raise ValueError(
            "The supplied master manifest is not the byte-locked canonical file. "
            f"SHA-256={actual_sha}; expected {EXPECTED_MASTER_SHA256}."
        )

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED_COLUMNS.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Canonical manifest is missing columns: {sorted(missing)}")
        rows = list(reader)

    if len(rows) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} manifest rows; found {len(rows)}.")

    source_paths: set[str] = set()
    destination_paths: set[str] = set()
    counts: Counter[tuple[str, str]] = Counter()
    for row in rows:
        source_rel = row["original_relative_path"]
        destination_rel = row["split_relative_path"]
        safe_relative_path(source_rel, "original_relative_path")
        safe_relative_path(destination_rel, "split_relative_path")
        if source_rel in source_paths:
            raise ValueError(f"Duplicate original_relative_path: {source_rel}")
        if destination_rel in destination_paths:
            raise ValueError(f"Duplicate split_relative_path: {destination_rel}")
        source_paths.add(source_rel)
        destination_paths.add(destination_rel)

        if row["split_seed"] != EXPECTED_SEED:
            raise ValueError(f"Unexpected split_seed for {source_rel}: {row['split_seed']}")
        if row["split_id"] != EXPECTED_SPLIT_ID:
            raise ValueError(f"Unexpected split_id for {source_rel}: {row['split_id']}")
        if row["split"] not in {"train", "validation", "test"}:
            raise ValueError(f"Unexpected split label for {source_rel}: {row['split']}")
        if row["class"] not in {"AMD", "Cataract", "DR", "Normal"}:
            raise ValueError(f"Unexpected class label for {source_rel}: {row['class']}")
        counts[(row["class"], row["split"])] += 1

    if counts != Counter(EXPECTED_COUNTS):
        raise ValueError(f"Class-by-partition counts differ from the canonical protocol: {dict(counts)}")
    return rows


def prepare_from_manifest(
    source_root: Path,
    output_root: Path,
    manifest_dir: Path = DEFAULT_MANIFEST_DIR,
    overwrite: bool = False,
) -> dict[str, object]:
    source_root = source_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    manifest_dir = manifest_dir.expanduser().resolve()

    if not source_root.is_dir():
        raise FileNotFoundError(f"AMDNet23 source root does not exist or is not a directory: {source_root}")
    if output_root == source_root or output_root.is_relative_to(source_root):
        raise ValueError("Choose an output root outside the AMDNet23 source directory.")

    master_path = manifest_dir / MASTER_NAME
    rows = load_and_validate_manifest(master_path)
    manifest_paths = [master_path] + [manifest_dir / name for name in PARTITION_NAMES]
    missing_manifests = [str(path) for path in manifest_paths if not path.is_file()]
    if missing_manifests:
        raise FileNotFoundError("Required canonical manifest files are missing: " + ", ".join(missing_manifests))

    # Preflight every source file and destination before creating or replacing output.
    source_targets: list[tuple[Path, Path]] = []
    missing_images: list[str] = []
    for row in rows:
        rel_source = safe_relative_path(row["original_relative_path"], "original_relative_path")
        rel_destination = safe_relative_path(row["split_relative_path"], "split_relative_path")
        source = (source_root / rel_source).resolve()
        destination = (output_root / "split_images" / rel_destination).resolve()
        if not source.is_relative_to(source_root):
            raise ValueError(f"Source path escapes the dataset root: {row['original_relative_path']}")
        if not destination.is_relative_to((output_root / "split_images").resolve()):
            raise ValueError(f"Destination path escapes split_images: {row['split_relative_path']}")
        if not source.is_file():
            missing_images.append(row["original_relative_path"])
        source_targets.append((source, destination))

    if missing_images:
        preview = "\n  ".join(missing_images[:20])
        suffix = "" if len(missing_images) <= 20 else f"\n  ... and {len(missing_images) - 20} more"
        raise FileNotFoundError(
            f"{len(missing_images)} of {EXPECTED_ROWS} source images are missing under {source_root}:\n  "
            + preview + suffix
        )

    split_dir = output_root / "split_images"
    if split_dir.exists() and any(split_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"The destination already contains files: {split_dir}. Choose a new output root or use --overwrite."
        )

    for name in [MASTER_NAME, *PARTITION_NAMES]:
        target = output_root / name
        source_manifest = manifest_dir / name
        if target.exists() and target.read_bytes() != source_manifest.read_bytes() and not overwrite:
            raise FileExistsError(
                f"A different manifest already exists at {target}. Use a new output root or --overwrite."
            )

    output_root.mkdir(parents=True, exist_ok=True)
    if overwrite and split_dir.exists():
        shutil.rmtree(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)

    copied_bytes = 0
    for source, destination in source_targets:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        source_hash = sha256_file(source)
        destination_hash = sha256_file(destination)
        if source_hash != destination_hash:
            raise IOError(f"Copied image failed SHA-256 verification: {source} -> {destination}")
        copied_bytes += destination.stat().st_size

    for name in [MASTER_NAME, *PARTITION_NAMES]:
        shutil.copy2(manifest_dir / name, output_root / name)
        if (output_root / name).read_bytes() != (manifest_dir / name).read_bytes():
            raise IOError(f"Manifest copy is not byte-identical: {name}")

    return {
        "status": "PASS",
        "images_copied": len(source_targets),
        "bytes_copied": copied_bytes,
        "master_manifest_sha256": sha256_file(master_path),
        "output_root": str(output_root),
        "split_images_root": str(split_dir),
        "manifest_files_copied_unchanged": [MASTER_NAME, *PARTITION_NAMES],
        "split_counts": {f"{cls}/{split}": count for (cls, split), count in sorted(Counter(
            (row["class"], row["split"]) for row in rows
        ).items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Copy AMDNet23 images according to the locked AttnFusion-AMD manifest; do not create a new split."
    )
    parser.add_argument("--source-root", required=True, help="AMDNet23 directory containing the original train/ and valid/ folders")
    parser.add_argument("--output-root", required=True, help="Destination directory for the fixed split_images/ tree and four unchanged manifests")
    parser.add_argument("--manifest-dir", default=str(DEFAULT_MANIFEST_DIR), help="Directory containing the four canonical CSV manifests")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing split_images/ tree and manifest copies under the output root")
    args = parser.parse_args()

    result = prepare_from_manifest(
        Path(args.source_root), Path(args.output_root), Path(args.manifest_dir), overwrite=args.overwrite
    )
    print("PASS: fixed dataset tree prepared from the canonical manifest.")
    print(f"Images copied: {result['images_copied']}")
    print(f"Bytes copied: {result['bytes_copied']}")
    print(f"Master manifest SHA-256: {result['master_manifest_sha256']}")
    print(f"Output root: {result['output_root']}")
    print("The split assignments and all four manifest files were preserved unchanged.")


if __name__ == "__main__":
    main()
