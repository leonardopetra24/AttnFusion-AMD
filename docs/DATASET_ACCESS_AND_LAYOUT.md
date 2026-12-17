# Dataset access and fixed partition layout

**AttnFusion-AMD · IEEE Latin America Transactions · Submission 11215**

## 1. Dataset source

The study uses AMDNet23 version 1, distributed through [Mendeley Data](https://data.mendeley.com/datasets/yj35kjgrv3/1), DOI `10.17632/yj35kjgrv3.1`. Obtain the fundus images from the dataset provider and follow the provider's terms and attribution requirements. The image files are not duplicated in this repository.

## 2. Canonical manifest and fixed assignment

Use `data/manifest/split_manifest_v1.csv` as the canonical record of the Scenario B image-level partition.

- Rows: 1,994
- Split seed: `11215`
- Split ID: `attnfusion_holdout_11215_v1_seed11215`
- Master manifest SHA-256: `ef3bca3c4493bf02562c24addfa06a8888e193370edbdfa3eabb6e5b08600659`

| Class | Training | Validation | Internal test | Total |
|---|---:|---:|---:|---:|
| AMD | 370 | 50 | 74 | 494 |
| Cataract | 375 | 50 | 75 | 500 |
| DR | 375 | 50 | 75 | 500 |
| Normal | 375 | 50 | 75 | 500 |
| **Total** | **1,495** | **200** | **299** | **1,994** |

The master manifest and three author-supplied partition manifests are stored under `data/manifest/`. The partition manifests are exact ordered subsets of the master and are verified by `code/verify_manifest.py`.

Important fields:

- `original_relative_path`: source path relative to the AMDNet23 dataset root;
- `split_relative_path`: destination path relative to `split_images/`;
- `split`, `class`, `class_index`, `sample_id`, `split_seed`, and `split_id`: experimental assignment and identity.

The source dataset contains 1,594 images in its original `train/` partition and 400 in its original `valid/` partition. Those provider partitions are not the Scenario B experimental partitions. The source folder `diabetes/` maps to experimental class `DR`.

## 3. Expected source and experiment directories

The source root is the directory immediately containing `train/` and `valid/`:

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

The exported Scenario B directory is:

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

Each image resolves to `<Scenario-B-root>/split_images/<split_relative_path>`. Always use `split_relative_path` for the experimental directory layout; do not infer Scenario B membership from the provider's original `train/` and `valid/` names.

## 4. Prepare the image-copy tree from the canonical manifest

For a training or notebook rerun, use `dataset_preparation/prepare_dataset_from_manifest.py`. This utility reads the byte-locked canonical manifest, resolves each image from `original_relative_path`, and copies it to `split_images/<split_relative_path>`. It also copies the master and three partition manifests to the output root without changing their contents.

Run from the repository root:

```bash
python dataset_preparation/prepare_dataset_from_manifest.py \
  --source-root "/path/to/AMDNet23 Dataset" \
  --output-root "/path/to/AMD23_SCENARIO_B_OUTPUT_ID11215"
```

The helper checks the canonical master-manifest SHA-256, all 1,994 source paths, expected class-by-partition counts, safe relative paths, and SHA-256 equality for every copied image. It does not create a new split or rewrite any manifest. Use a new output directory; if an existing `split_images/` tree is present, the helper stops unless `--overwrite` is explicitly supplied.

## 5. Archived split-generation implementation

The original Python splitter and Colab notebook are retained under `dataset_preparation/` as historical research artifacts. They document how the Scenario B assignments were generated. The original splitter creates a new set of manifest files and an exported image tree; it is not the recommended method for preparing the canonical experiment directory. If intentionally running it to inspect the historical algorithm, use a separate scratch output directory and never replace the four canonical files under `data/manifest/`.

The original split assignments are deterministic for the same relative source paths and seed. The historical manifest retains absolute `source_file` and `image_path_for_training` values from the original Colab/Google Drive environment. When the original generator runs under different source/output roots, those absolute path columns and the raw CSV hash change; compare split membership, `sample_id`, `split_id`, and `split_relative_path` for portable assignment verification.

## 6. Notebook data requirements

The primary training and final-test notebooks consume the master manifest and exported `split_images/` tree. The secondary six-model notebook also requires the three partition-specific manifests. All four CSVs are included and checked as exact master/subset relationships.

See `NOTEBOOK_DATA_COMPATIBILITY.md` for notebook-specific requirements.

## 7. Reproduction and consistency commands

```bash
python code/verify_checksums.py
python code/verify_manifest.py
python code/verify_notebooks.py
python code/verify_splitter.py
python code/verify_dataset_preparation.py
python code/reproduce_all.py
```

These commands validate repository files, manifest relationships, notebook/source consistency, deterministic split assignments against the recorded source inventory, and evaluation statistics from archived sample-level predictions.

## 8. Reproducibility scope

This repository supports verification of the canonical split assignments and reproduction of reported evaluation statistics from archived sample-level predictions. The original split-generation code, notebooks, and manifests are preserved. The raw AMDNet23 images are obtained from the dataset provider. The training notebooks use the external dataset, exported image tree, and a compatible compute environment.
