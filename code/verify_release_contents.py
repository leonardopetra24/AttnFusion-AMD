#!/usr/bin/env python3
"""Check public repository structure, metadata, and documentation conventions."""
from pathlib import Path
import re
import json
import hashlib
import yaml

ROOT = Path(__file__).resolve().parents[1]
required = [
    "README.md", "LICENSE", "LICENSE-DATA.md", "CITATION.cff",
    "requirements.txt", ".gitattributes", "metadata/SHA256SUMS.txt",
    "docs/REPRODUCIBILITY_METADATA.json", "docs/REPRODUCIBILITY_SCOPE.md",
    "docs/TRAINING_AND_EVALUATION_WORKFLOWS.md",
    "dataset_preparation/amd23_split_manifest.py",
    "dataset_preparation/prepare_dataset_from_manifest.py",
    "dataset_preparation/SPLIT_NOTEBOOK_GUIDE.md",
    "code/verify_dataset_preparation.py",
    ".github/workflows/verify.yml",
    "dataset_preparation/AMD23_Skenario_B_Split_Manifest_ID11215.ipynb",
    "data/manifest/split_manifest_v1.csv",
    "data/manifest/train_manifest.csv",
    "data/manifest/validation_manifest.csv",
    "data/manifest/test_manifest.csv",
    "secondary/paired_comparisons/attnfusion_vs_secondary_exact_paired_comparisons.csv",
]
for item in required:
    assert (ROOT / item).is_file(), f"Required repository file is missing: {item}"

obsolete = [
    "LICENSE_PENDING.md", "docs/PACKAGE_STATUS.json",
    "docs/MISSING_COMPONENTS.md", "docs/PUBLISHING_CHECKLIST.md",
    "docs/BUILD_AND_VERIFICATION_REPORT_17Dec2026.md",
    "docs/DATASET_PREPARATION_AUDIT_17Dec2026.md",
    "docs/TRAINING_NOTEBOOK_GUIDE.md",
    "secondary/derived_reports/attnfusion_vs_secondary_exact_paired_audit.csv",
]
for item in obsolete:
    assert not (ROOT / item).exists(), f"Obsolete/internal report remains: {item}"

# Runtime bytecode is not part of the public source archive.
for path in ROOT.rglob("*"):
    assert path.name != "__pycache__", f"Python cache directory remains: {path.relative_to(ROOT)}"
    assert path.suffix not in {".pyc", ".pyo"}, f"Python bytecode remains: {path.relative_to(ROOT)}"

# Public documentation must not contain provisional release labels or PASS/FAIL status tables.
public_docs = [ROOT / "README.md", ROOT / "CITATION.cff", ROOT / "LICENSE-DATA.md"]
public_docs += sorted((ROOT / "docs").glob("*.md"))
public_docs += sorted((ROOT / "dataset_preparation").glob("*.md"))
blocked = re.compile(r"author[- ]review|\bdraft\b|\bpending\b|not public|not yet published|license_pending", re.I)
status_table = re.compile(r"^\s*\|.*\b(?:PASS|FAIL)\b.*\|\s*$", re.I | re.M)
for path in public_docs:
    text = path.read_text(encoding="utf-8")
    match = blocked.search(text)
    assert not match, f"Provisional release wording found in {path.relative_to(ROOT)}: {match.group(0)}"
    assert not status_table.search(text), f"PASS/FAIL status table found in {path.relative_to(ROOT)}"
    assert not re.search(r"^\s*STATUS\s*:", text, re.I | re.M), f"Internal status note found in {path.relative_to(ROOT)}"

citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
assert citation.get("version") == "1.0.4"
assert citation.get("license") == "MIT"
assert len(citation.get("authors", [])) == 8
assert "MIT License" in (ROOT / "LICENSE").read_text(encoding="utf-8")
assert "CC BY 4.0" in (ROOT / "LICENSE-DATA.md").read_text(encoding="utf-8")
assert "authors have approved public release" in (ROOT / "README.md").read_text(encoding="utf-8").lower()
metadata = json.loads((ROOT / "docs/REPRODUCIBILITY_METADATA.json").read_text(encoding="utf-8"))
assert metadata.get("repository_version") == "1.0.4"
for metadata_key, relative_path in [
    ("splitter_guide_sha256", "dataset_preparation/SPLIT_NOTEBOOK_GUIDE.md"),
    ("manifest_preparation_script_sha256", "dataset_preparation/prepare_dataset_from_manifest.py"),
    ("dataset_preparation_test_sha256", "code/verify_dataset_preparation.py"),
]:
    expected_hash = metadata.get(metadata_key)
    actual_hash = hashlib.sha256((ROOT / relative_path).read_bytes()).hexdigest()
    assert expected_hash == actual_hash, f"{relative_path} SHA-256 mismatch in reproducibility metadata"
workflow = (ROOT / ".github/workflows/verify.yml").read_text(encoding="utf-8")
assert "python code/verify_dataset_preparation.py" in workflow
assert not (ROOT / "dataset_preparation" / "PANDUAN_NOTEBOOK_SPLIT.md").exists()
for path in public_docs:
    assert "PANDUAN_NOTEBOOK_SPLIT.md" not in path.read_text(encoding="utf-8"), f"Obsolete Indonesian guide reference remains in {path.relative_to(ROOT)}"

print("Repository structure, release metadata, author-approved publication statement, licenses, and public documentation are consistent.")
