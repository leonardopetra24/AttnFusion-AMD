# AMDNet23 Scenario B — Split workflow and fixed-dataset preparation

**AttnFusion-AMD · IEEE Latin America Transactions · Submission ID 11215**

This guide explains how to use the archived split-generation artifacts and how to prepare the image directory required by the training notebooks. These are two different operations and must not be confused.

> **For the published AttnFusion-AMD experiment, keep the supplied canonical manifest unchanged.** The four CSV files in `data/manifest/` define the exact image assignments used in the reported experiments. Do not replace them with newly generated manifests.

## 1. Canonical experimental partition

The locked partition contains 1,994 fundus images. It is image-level and class-stratified.

| Class | Training | Validation | Internal test | Total |
|---|---:|---:|---:|---:|
| AMD | 370 | 50 | 74 | 494 |
| Cataract | 375 | 50 | 75 | 500 |
| DR | 375 | 50 | 75 | 500 |
| Normal | 375 | 50 | 75 | 500 |
| **Total** | **1,495** | **200** | **299** | **1,994** |

- Split seed: `11215`
- Split ID: `attnfusion_holdout_11215_v1_seed11215`
- Canonical master manifest: `data/manifest/split_manifest_v1.csv`
- Canonical master manifest SHA-256: `ef3bca3c4493bf02562c24addfa06a8888e193370edbdfa3eabb6e5b08600659`

The original provider partitions (1,594 images in `train/` and 400 in `valid/`) are source folders, not the experimental Scenario B partitions. The source class folder `diabetes/` maps to the experimental class `DR`.

## 2. Choose the operation you need

### A. Reproduce the archived evaluation statistics

This operation does **not** require the raw fundus images, the split-generation notebook, or a new split. From the repository root, install the listed dependencies and run:

```bash
python -m pip install -r requirements.txt
python code/verify_release_contents.py
python code/verify_checksums.py
python code/verify_manifest.py
python code/verify_notebooks.py
python code/verify_splitter.py
python code/verify_dataset_preparation.py
python code/reproduce_all.py
```

The evaluation scripts recompute the reported statistics from the included sample-level prediction files. They do not retrain neural networks or regenerate model checkpoints.

### B. Prepare the image directory for a training/evaluation notebook run

Use this operation only when you have obtained AMDNet23 v1 from [Mendeley Data](https://data.mendeley.com/datasets/yj35kjgrv3/1) and intend to run the original training/evaluation notebooks.

The repository includes `prepare_dataset_from_manifest.py`. It reads the locked master manifest, locates each source image using `original_relative_path`, and copies it to `split_images/<split_relative_path>`. It also copies the four canonical CSV manifests to the output root **byte-for-byte**.

The helper does **not** generate a new split, change labels, rewrite manifest rows, or alter the canonical files in the repository.

Expected source layout:

```text
AMDNet23 Dataset/
├── train/
│   ├── amd/
│   ├── cataract/
│   ├── diabetes/
│   └── normal/
└── valid/
    ├── amd/
    ├── cataract/
    ├── diabetes/
    └── normal/
```

Run from the repository root:

**Windows PowerShell**

```powershell
py dataset_preparation/prepare_dataset_from_manifest.py `
  --source-root "D:\Data\AMDNet23 Dataset" `
  --output-root "D:\Data\AMD23_SCENARIO_B_OUTPUT_ID11215"
```

**Linux, macOS, or Google Colab**

```bash
python dataset_preparation/prepare_dataset_from_manifest.py \
  --source-root "/path/to/AMDNet23 Dataset" \
  --output-root "/path/to/AMD23_SCENARIO_B_OUTPUT_ID11215"
```

The output directory contains:

```text
AMD23_SCENARIO_B_OUTPUT_ID11215/
├── split_manifest_v1.csv
├── train_manifest.csv
├── validation_manifest.csv
├── test_manifest.csv
└── split_images/
    ├── train/{AMD,Cataract,DR,Normal}/
    ├── validation/{AMD,Cataract,DR,Normal}/
    └── test/{AMD,Cataract,DR,Normal}/
```

The helper checks that all 1,994 source files exist, validates the canonical manifest hash and class-by-partition counts, copies the images, and compares source and destination SHA-256 values. If `split_images/` already contains files, the helper stops rather than replacing them. Use a new output directory for a fresh preparation. The `--overwrite` option deliberately replaces only the destination `split_images/` tree and the four manifest copies under the selected output root; it does not alter the repository's canonical manifests or the AMDNet23 source directory.

### C. Inspect or reproduce the historical split-generation algorithm

The following artifacts preserve the original split-generation workflow:

- `amd23_split_manifest.py` — original Python implementation and command-line entry point;
- `AMD23_Skenario_B_Split_Manifest_ID11215.ipynb` — archived original Google Colab notebook;
- `EXPECTED_COUNTS_REFERENCE.csv` — expected class-by-partition counts.

The archived Colab notebook is retained unchanged as supplied. This English guide is its companion documentation.

The original splitter is included for provenance and for examining the deterministic assignment procedure. It discovers the source inventory, creates a new set of manifests, and exports a new `split_images/` tree. It is **not** the routine preparation method for the canonical repository experiment. Running it on another computer writes local absolute paths and a new creation timestamp into generated metadata; therefore, the newly generated CSV files are not expected to be byte-identical to the historical canonical manifests even when the deterministic assignments agree.

If you intentionally need to run the historical generator, use a separate scratch output directory and preserve the canonical files in `data/manifest/`:

```bash
python dataset_preparation/amd23_split_manifest.py \
  --source "/path/to/AMDNet23 Dataset" \
  --output "/path/to/AMD23_SCENARIO_B_SPLIT_GENERATOR_CHECK" \
  --seed 11215 \
  --export copy
```

Do not copy the newly generated CSV files over `data/manifest/`. The repository's `code/verify_splitter.py` already checks the deterministic assignment function against the inventory recorded in the canonical master manifest; this check does not read the raw image bytes or create a new split.

## 3. Verification after image preparation

After the fixed image tree has been prepared, verify that:

1. The output root contains all four canonical manifest files.
2. `split_images/` contains 1,495 training, 200 validation, and 299 internal-test images.
3. Each class has the counts shown in Section 1.
4. The notebook's configured dataset root points to this output directory.

The primary training and final-test notebooks use the master manifest and the fixed `split_images/` tree. The secondary six-model notebook also reads the three partition-specific manifests.

## 4. Scientific scope

The split is image-level and class-stratified. It does not establish patient/eye-level disjointness, near-duplicate separation, patient-level independence, or external-cohort validation. The 299-image test partition is an internal held-out image-level test.
