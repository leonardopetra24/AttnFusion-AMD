# AttnFusion-AMD GitHub Repository Verification Report

**Project:** AttnFusion-AMD  
**Journal:** IEEE Latin America Transactions  
**Submission ID:** 11215  
**Repository version:** 1.0.3  
**Verification date:** 17 December 2026

## Git byte-preservation policy

The root `.gitattributes` file sets `* -text` so Git does not perform automatic line-ending conversion on archived research artifacts. This preserves byte-level SHA-256 checks when the repository is cloned or checked out on Windows and other platforms. It is not a Git LFS configuration.

## Release hygiene

All Python bytecode (`*.pyc`) and `__pycache__` directories have been removed from the release archive and the frozen SHA-256 inventory. These are generated runtime artifacts and are not required for execution or statistical reproduction. The repository `.gitignore` excludes them from future commits.

## Verification results

| Command | Result | Scope |
|---|---|---|
| `python code/verify_release_contents.py` | PASS | Release metadata, documentation, and required files |
| `python code/verify_checksums.py` | PASS | 76 frozen SHA-256 entries |
| `python code/verify_manifest.py` | PASS | Master manifest and three exact partition subsets |
| `python code/verify_notebooks.py` | PASS | Four notebooks and source relationships |
| `python code/verify_splitter.py` | PASS | Original deterministic assignments; zero mismatches across 1,994 records |
| `python code/verify_dataset_preparation.py` | PASS | Manifest-driven preparation on a synthetic 1,994-file fixture |
| `python code/reproduce_all.py` | PASS | Primary and secondary metrics, confusion matrices, paired tests, Holm correction, and bootstrap outputs |

## Locked dataset partition

- Images: 1,994
- Training / validation / internal test: 1,495 / 200 / 299
- Seed: `11215`
- Split ID: `attnfusion_holdout_11215_v1_seed11215`
- Canonical manifest SHA-256: `ef3bca3c4493bf02562c24addfa06a8888e193370edbdfa3eabb6e5b08600659`
- Assignment mismatches against the recovered original splitter: **0**

The deterministic split check uses the source inventory and relative path information preserved in the canonical manifest. It is not a byte-level audit of the external raw image files.

## Statistical reproduction

- Primary predictions: 4,485 sample-level decisions (5 configurations × 3 seeds × 299 test images).
- Secondary predictions: 1,794 sample-level decisions (6 models × seed 42 × 299 test images).
- Primary paired comparisons and Holm correction were recomputed from archived predictions.
- Primary hierarchical paired-bootstrap outputs were recomputed from archived predictions.
- Secondary paired comparisons and 2,000-iteration paired-bootstrap intervals were recomputed from archived predictions.

The statistical scripts reproduce evaluation outputs from the archived sample-level predictions. They do not retrain the neural networks or regenerate model checkpoints.

## Dataset preparation scope

`dataset_preparation/prepare_dataset_from_manifest.py` stages source images using the canonical manifest. Its automated test uses a synthetic fixture and verifies source/destination byte equality and byte-for-byte preservation of all four manifest files. The external AMDNet23 raw image files were not accessed during this verification run.

## Archive integrity

The ZIP archive was created after the release checks passed, then reopened and tested for CRC integrity. It contains no `__pycache__` directories or `.pyc` files.
