"""AMDNet23 internal held-out split builder for LATAMT Submission 11215.

Makes deterministic class-stratified 75/10/15 train/validation/test split.
Original dataset split is recorded for provenance. Does not perform
patient-level, duplicate, near-duplicate, or leakage audit.

Python 3.9+; pandas required.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

LABELS = ("AMD", "Cataract", "DR", "Normal")
CLASS_TARGETS = {
    "AMD": {"train": 370, "validation": 50, "test": 74},
    "Cataract": {"train": 375, "validation": 50, "test": 75},
    "DR": {"train": 375, "validation": 50, "test": 75},
    "Normal": {"train": 375, "validation": 50, "test": 75},
}
EXPECTED_TOTALS = {k: sum(d.values()) for k, d in CLASS_TARGETS.items()}
ALLOWED_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SRC_SPLIT_ALIASES = {
    "train": "original_training", "training": "original_training", "trainingset": "original_training",
    "val": "original_validation", "valid": "original_validation", "validation": "original_validation",
    "validationset": "original_validation", "validasi": "original_validation",
    "test": "original_validation", "testing": "original_validation", "testset": "original_validation",
}
CLASS_ALIASES = {
    "amd": "AMD", "agerelatedmaculardegeneration": "AMD", "maculardegeneration": "AMD",
    "cataract": "Cataract", "cataracts": "Cataract",
    "diabetes": "DR", "diabeticretinopathy": "DR", "dr": "DR",
    "normal": "Normal", "healthy": "Normal", "control": "Normal",
}


def norm_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def detect_split_and_label(rel_path: Path):
    """Discover <original train/val/test>/<class>/<image> within nested roots."""
    dirs = list(rel_path.parts[:-1])
    for i, part in enumerate(dirs):
        split_name = norm_name(part)
        original_split = SRC_SPLIT_ALIASES.get(split_name)
        if not original_split:
            continue
        for later in dirs[i+1:]:
            label = CLASS_ALIASES.get(norm_name(later))
            if label:
                return original_split, part, label
    return None


def safe_unpack_zip(zip_path: Path, output_dir: Path) -> Path:
    """Extract a regular ZIP, reject absolute paths/traversal and symlinks."""
    dest = output_dir.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        members = zf.infolist()
        for member in members:
            target = (dest / member.filename).resolve()
            if not target.is_relative_to(dest):
                raise ValueError(f"Unsafe path in ZIP: {member.filename}")
            unix_type = (member.external_attr >> 16) & 0o170000
            if unix_type == 0o120000:
                raise ValueError(f"Symbolic link in ZIP is not allowed: {member.filename}")
        zf.extractall(dest)
    return dest


def discover_inventory(data_root: Path) -> pd.DataFrame:
    image_files = sorted((p for p in data_root.rglob("*") if p.is_file() and p.suffix.lower() in ALLOWED_EXT
                          and not any(x.startswith(".") or x == "__MACOSX" for x in p.relative_to(data_root).parts)),
                         key=lambda p: str(p).lower())
    rows = []
    unmatched = []
    for f in image_files:
        rel = f.relative_to(data_root)
        detected = detect_split_and_label(rel)
        if detected is None:
            unmatched.append(rel.as_posix())
            continue
        original_split, raw_split_name, label = detected
        rows.append({
            "original_relative_path": rel.as_posix(),
            "original_partition": original_split,
            "original_partition_folder": raw_split_name,
            "class": label,
            "class_index": LABELS.index(label),
            "source_file": str(f.resolve()),
        })
    if not rows:
        preview = "\n  ".join(str(x.relative_to(data_root)) for x in image_files[:12])
        raise ValueError("No images detected inside original split/class directory pattern. "
                         "Expected e.g. train/amd/img.jpg and validation/diabetes/img.jpg.\n" + preview)
    inv = pd.DataFrame(rows)
    actual = inv.groupby("class").size().to_dict()
    if actual != EXPECTED_TOTALS:
        raise ValueError(f"Unexpected class counts {actual}; expected {EXPECTED_TOTALS}. "
                         f"Recognized {len(inv)} of {len(image_files)} image files. "
                         f"Unmatched samples: {unmatched[:12]}. Check directory structure or class aliases.")
    actual_partitions = inv.groupby("original_partition").size().to_dict()
    if actual_partitions.get("original_training") != 1594 or actual_partitions.get("original_validation") != 400:
        raise ValueError(f"Unexpected source partitions {actual_partitions}; expected 1594 training and 400 validation. "
                         "If source uses unusual names, update SRC_SPLIT_ALIASES.")
    if inv["original_relative_path"].duplicated().any():
        raise ValueError("Duplicate source relative paths in inventory.")
    return inv.sort_values(["class", "original_relative_path"], kind="stable").reset_index(drop=True)


def _derived_seed(base_seed: int, cls: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{base_seed}|{cls}".encode("utf-8")).digest()[:8], "big")


def make_split(inv: pd.DataFrame, seed: int = 11215) -> pd.DataFrame:
    chunks = []
    for cls in LABELS:
        sub = inv.loc[inv["class"] == cls].sort_values("original_relative_path").copy().reset_index(drop=True)
        expected = EXPECTED_TOTALS[cls]
        if len(sub) != expected:
            raise ValueError(f"{cls}: found {len(sub)} images, expected {expected}")
        indices = list(range(len(sub)))
        random.Random(_derived_seed(seed, cls)).shuffle(indices)
        targets = CLASS_TARGETS[cls]
        split_list = ["train"] * targets["train"] + ["validation"] * targets["validation"] + ["test"] * targets["test"]
        assigned = [""] * len(sub)
        for idx, split in zip(indices, split_list):
            assigned[idx] = split
        sub["split"] = assigned
        chunks.append(sub)
    df = pd.concat(chunks, ignore_index=True)
    df["split_seed"] = seed
    df["split_id"] = f"attnfusion_holdout_11215_v1_seed{seed}"
    df["sample_id"] = df["original_relative_path"].apply(lambda x: hashlib.sha256(x.encode("utf-8")).hexdigest()[:16])
    df["split_relative_path"] = df.apply(lambda r: (
        f"{r['split']}/{r['class']}/{r['sample_id']}_{Path(r['original_relative_path']).name}"
    ), axis=1)
    # Only perform routine manifest integrity checks, not image-content or leakage auditing.
    assert len(df) == 1994
    assert not df["original_relative_path"].duplicated().any()
    assert df.groupby(["class", "split"]).size().to_dict() == {
        (cls, spl): n for cls, targets in CLASS_TARGETS.items() for spl, n in targets.items()
    }
    return df.sort_values(["split", "class", "original_relative_path"], kind="stable").reset_index(drop=True)


def write_split_files(df: pd.DataFrame, output_dir: Path, export_mode: str = "copy", overwrite: bool = False) -> pd.DataFrame:
    split_dir = output_dir / "split_images"
    if export_mode not in {"copy", "symlink", "manifest_only"}:
        raise ValueError(f"export_mode must be copy/symlink/manifest_only, got {export_mode}")
    if export_mode != "manifest_only":
        if split_dir.exists() and any(split_dir.rglob("*")) and not overwrite:
            raise FileExistsError(f"Split folder already has contents: {split_dir}. "
                                  "Set overwrite=True deliberately if you want to rebuild it.")
        if overwrite and split_dir.exists():
            shutil.rmtree(split_dir)
        split_dir.mkdir(parents=True, exist_ok=True)
    updated = df.copy()
    updated["image_path_for_training"] = updated["source_file"]
    if export_mode != "manifest_only":
        destpaths = []
        for rec in updated.itertuples(index=False):
            src = Path(rec.source_file)
            target = split_dir / rec.split_relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            if export_mode == "copy":
                shutil.copy2(src, target)
            else:
                target.symlink_to(src)
            destpaths.append(str(target.resolve() if export_mode == "copy" else target.absolute()))
        updated["image_path_for_training"] = destpaths
    return updated


def export_artifacts(df: pd.DataFrame, inv: pd.DataFrame, output_dir: Path, export_mode: str, seed: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    inv.to_csv(output_dir / "master_inventory_1994.csv", index=False, encoding="utf-8")
    df.to_csv(output_dir / "split_manifest_v1.csv", index=False, encoding="utf-8")
    for split in ("train", "validation", "test"):
        df.loc[df["split"] == split].to_csv(output_dir / f"{split}_manifest.csv", index=False, encoding="utf-8")
    summary = df.pivot_table(index="class", columns="split", values="sample_id", aggfunc="count", fill_value=0).reindex(index=LABELS,columns=["train","validation","test"])
    summary["total"] = summary.sum(axis=1)
    summary.loc["TOTAL"] = summary.sum(axis=0)
    summary.to_csv(output_dir / "split_counts.csv", encoding="utf-8")
    source_split = pd.crosstab([df["class"], df["original_partition"]], df["split"])
    source_split.to_csv(output_dir / "split_counts_by_original_partition.csv", encoding="utf-8")
    runplan = pd.DataFrame([{"model": model, "training_seed": seed_run, "split_id": f"attnfusion_holdout_11215_v1_seed{seed}", "status": "not_started"}
        for model in ("EfficientNet-B0", "ConvNeXt-Tiny", "Static feature fusion", "Independent CBAM", "AttnFusion-AMD")
        for seed_run in (42, 123, 2026)])
    runplan.to_csv(output_dir / "training_run_plan_15.csv", index=False)
    sha = hashlib.sha256((output_dir / "split_manifest_v1.csv").read_bytes()).hexdigest()
    (output_dir / "split_manifest_v1.sha256").write_text(sha + "  split_manifest_v1.csv\n", encoding="utf-8")
    metadata = {
        "project": "AttnFusion-AMD", "submission_id": "11215",
        "experiment": "additional_internal_held_out_test_retraining",
        "split_id": f"attnfusion_holdout_11215_v1_seed{seed}",
        "split_seed": seed, "ratios": {"train": .75, "validation": .10, "test": .15},
        "split_counts": {k: {a: int(b) for a,b in d.items()} for k,d in CLASS_TARGETS.items()},
        "total_images": len(df), "export_mode": export_mode,
        "image_integrity_audit": "not_performed_at_user_request",
        "patient_group_disjointness": "not_assessed",
        "source_partition_reused": "original 1594 training and 400 validation combined then redivided",
        "scope": "internal held-out test for the new training runs; not independent external validation",
        "test_usage": "never for early stopping, checkpoint selection, or hyperparameter tuning",
        "manifest_sha256": sha,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "split_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    note = """# AMDNet23 — Skenario B split, Submission ID 11215\n\nHasil split baru 75:10:15 dengan seed 11215. Gunakan `train_manifest.csv` untuk training,\n`validation_manifest.csv` untuk early stopping dan pemilihan checkpoint, dan\n`test_manifest.csv` hanya untuk evaluasi akhir setelah semua training serta aturan analisis terkunci.\n\nKolom `image_path_for_training` menunjuk lokasi file yang dapat dibaca langsung oleh Dataset/DataLoader.\nKolom `original_partition` menjaga asal pembagian dataset sebelum dilakukan resplit.\n`split_images/` berisi hasil copy/symlink jika dipilih.\n\nPERHATIAN: audit duplikasi/kemiripan gambar/identitas pasien dan audit leakage tidak dijalankan.\nMaka hanya dapat dinyatakan sebagai pemisahan antarfile (image-level), bukan pasien-independen,\ndan bukan pengujian eksternal yang sepenuhnya belum pernah memengaruhi pengembangan model.\n\nCheckpoint lama dari hasil AMDNet23 tidak boleh digunakan untuk mengetes pembagian baru ini.\nTraining Skenario B dimulai lagi dengan inisialisasi pretrained ImageNet dan head/gating baru.\n"""
    (output_dir / "README_HASIL_SPLIT.md").write_text(note, encoding="utf-8")
    print("\n=== HASIL PEMBAGIAN TRAIN / VALIDATION / TEST ===")
    print(summary.to_string())
    print(f"\nManifest: {output_dir / 'split_manifest_v1.csv'}")
    print(f"SHA256:  {sha}")
    print(f"Mode file: {export_mode}")
    print("Tidak dilakukan audit kebocoran data / duplikasi (sesuai permintaan).")


def run(data_source: str, output: str, seed: int = 11215, export_mode: str = "copy", overwrite: bool = False) -> tuple[pd.DataFrame, Path]:
    if not data_source or not data_source.strip():
        raise ValueError("Set DATASET_SOURCE to AMDNet23 root folder or a dataset ZIP path before running.")
    source = Path(data_source).expanduser()
    if not source.exists():
        raise FileNotFoundError(f"Dataset not found: {source}. Upload/mount the dataset and set DATASET_SOURCE.")
    output_dir = Path(output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if source.is_file():
        if source.suffix.lower() != ".zip":
            raise ValueError("DATASET_SOURCE must point to a directory or .zip archive")
        unpack_dir = output_dir / "_source_dataset_extracted"
        if unpack_dir.exists() and any(unpack_dir.iterdir()) and not overwrite:
            print(f"Reusing already extracted ZIP directory: {unpack_dir}")
            root = unpack_dir
        else:
            print(f"Extracting dataset ZIP to: {unpack_dir}")
            root = safe_unpack_zip(source, unpack_dir)
    elif source.is_dir():
        root = source.resolve()
        if root == output_dir or output_dir.is_relative_to(root):
            raise ValueError("OUTPUT_DIR cannot be equal to or nested inside source folder (avoids accidental rescanning split outputs)")
    else:
        raise ValueError("DATASET_SOURCE is not a regular folder or ZIP")
    inv = discover_inventory(root)
    df = make_split(inv, seed=seed)
    full = write_split_files(df, output_dir, export_mode=export_mode, overwrite=overwrite)
    export_artifacts(full, inv, output_dir, export_mode, seed)
    return full, output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate AMDNet23 stratified train/validation/test manifests and folders")
    parser.add_argument("--source", required=True, help="AMDNet23 source root directory or ZIP")
    parser.add_argument("--output", required=True, help="Output folder")
    parser.add_argument("--seed", type=int, default=11215)
    parser.add_argument("--export", choices=["copy", "symlink", "manifest_only"], default="copy")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run(args.source, args.output, args.seed, args.export, args.overwrite)
