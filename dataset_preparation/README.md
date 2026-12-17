# Dataset preparation artifacts

This directory contains the archived AMDNet23 Scenario B split-generation implementation and the utilities required to prepare the fixed experimental image tree for AttnFusion-AMD (IEEE LATAMT submission 11215).

## Files

| File | Purpose |
|---|---|
| `amd23_split_manifest.py` | Archived original Python split-generation implementation and command-line entry point. It creates a new split manifest and exported image tree. |
| `AMD23_Skenario_B_Split_Manifest_ID11215.ipynb` | Archived original Google Colab split-generation notebook, preserved unchanged. |
| `SPLIT_NOTEBOOK_GUIDE.md` | English operating guide explaining the difference between fixed-manifest preparation and optional historical split generation. |
| `prepare_dataset_from_manifest.py` | Recommended utility for copying source images according to the locked canonical manifest without generating or modifying a split. |
| `EXPECTED_COUNTS_REFERENCE.csv` | Expected class-by-partition counts for the canonical Scenario B assignment. |

The splitter function cell in the archived notebook matches the implementation in `amd23_split_manifest.py`; the Python file additionally contains the command-line entry point. `code/verify_notebooks.py` checks this source relationship. `code/verify_splitter.py` verifies deterministic assignments against the inventory recorded in the canonical master manifest.

## Canonical partition

- Master manifest: `../data/manifest/split_manifest_v1.csv`
- Seed: `11215`
- Split ID: `attnfusion_holdout_11215_v1_seed11215`
- Training: 1,495 images
- Validation: 200 images
- Internal held-out test: 299 images
- Total: 1,994 images

The master manifest is the authoritative assignment record. The three partition manifests in `../data/manifest/` are exact ordered subsets. Keep all four files unchanged.

## Recommended image preparation

When the raw AMDNet23 images are available and the archived training notebooks need to be run, use the fixed-manifest preparation utility from the repository root:

```bash
python dataset_preparation/prepare_dataset_from_manifest.py \
  --source-root "/path/to/AMDNet23 Dataset" \
  --output-root "/path/to/AMD23_SCENARIO_B_OUTPUT_ID11215"
```

This utility copies the 1,994 images to `split_images/<split_relative_path>` and copies the four canonical CSV files unchanged to the output root. It verifies the canonical master-manifest SHA-256, expected class-by-partition counts, source-file presence, and source/destination image SHA-256 equality. It does not create a new split or alter the canonical manifest files.

Read `SPLIT_NOTEBOOK_GUIDE.md` for the complete instructions, output layout, and the distinction between fixed-manifest preparation and the original split-generation workflow.

## Historical split generation

`amd23_split_manifest.py` and the archived Colab notebook are retained to document the original deterministic split-generation procedure. Run that generator only when intentionally examining the historical algorithm, and always use a separate scratch output directory. It writes newly generated manifests containing local absolute paths and a new metadata timestamp; do not use those generated files to replace the canonical manifests in this repository.

## Scientific scope

The experimental partition is image-level and class-stratified. It does not establish patient/eye grouping, exact or near-duplicate separation, patient-level independence, or external validation.
