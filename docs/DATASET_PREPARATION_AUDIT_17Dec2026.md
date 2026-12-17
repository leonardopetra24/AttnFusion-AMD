# Dataset split provenance and notebook compatibility audit

**Project:** AttnFusion-AMD  
**Submission:** IEEE Latin America Transactions, ID 11215  
**Audit date:** 17 December 2026

## Original split-generation source

The author-supplied archive `AMD23_Skenario_B_Notebook_Manifest_ID11215.zip` contains the original Colab notebook, Python implementation, operating guide, and expected-count reference. The original code and notebook are preserved under `dataset_preparation/`; the repository provides an English companion guide as `SPLIT_NOTEBOOK_GUIDE.md`.

The Python source and the notebook's splitter implementation cell are consistent. The Python source additionally provides a command-line entry point. The original deterministic assignment function is checked by `code/verify_splitter.py` against the inventory recorded in the canonical master manifest.

## Canonical master manifest

| Check | Result |
|---|---|
| Rows | 1,994 |
| Columns | 12 |
| Unique sample IDs | 1,994 |
| Unique destination paths | 1,994 |
| Split seed | 11215 throughout |
| Split ID | `attnfusion_holdout_11215_v1_seed11215` throughout |
| SHA-256 | `ef3bca3c4493bf02562c24addfa06a8888e193370edbdfa3eabb6e5b08600659` |
| Original provider training partition | 1,594 rows |
| Original provider validation partition | 400 rows |

## Partition manifests

| File | Rows | SHA-256 | Result |
|---|---:|---|---|
| `train_manifest.csv` | 1,495 | `a5e5db492fb7c251b28e3e677187cc50d41d5f21ebb6364efac59e48a7ed3fc1` | PASS |
| `validation_manifest.csv` | 200 | `baef70345ea7d1cb27c14a37f93dd14cef60e12973392b937fc824a6b96123cf` | PASS |
| `test_manifest.csv` | 299 | `672177e0246f5f712ce765a89ec691671b986a9b1e133db345c3a571e931c0e9` | PASS |

Each partition manifest is an exact ordered subset of its corresponding rows in the master manifest.

## Original algorithm-to-manifest verification

The recovered `make_split()` function reproduces all 1,994 assignments from the inventory fields recorded in the canonical manifest. The compared fields are `split`, `split_seed`, `split_id`, `sample_id`, and `split_relative_path`. All comparisons return zero mismatches, and the master manifest remains byte-identical.

## Notebook compatibility

- The primary training notebook reads the master manifest and uses the exported `split_images/` tree for training and validation.
- The primary final-test notebook uses the same locked manifest and evaluates the 299-image internal test partition.
- The secondary six-model notebook uses the master manifest and the three partition-specific manifests; all four manifests are included and cross-checked.

## Verification commands

The following commands pass in the repository environment:

- `python code/verify_checksums.py`
- `python code/verify_manifest.py`
- `python code/verify_notebooks.py`
- `python code/verify_splitter.py`
- `python code/verify_dataset_preparation.py`
- `python code/reproduce_all.py`

The splitter check validates deterministic assignment consistency from the recorded source inventory. The dataset-preparation test uses synthetic fixture files to test the manifest-driven copy utility; raw AMDNet23 image bytes are checked when the utility is run with the external dataset files in a local training environment.
