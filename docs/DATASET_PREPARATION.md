# Dataset preparation — new replay only (C3)

The original retinal images are not included. Obtain AMDNet23 v1 from its provider (Mendeley Data, DOI `10.17632/yj35kjgrv3.1`, https://data.mendeley.com/datasets/yj35kjgrv3/1). C2 recorded the dataset license as CC BY 4.0; provide attribution and verify redistribution permissions separately. The source manifest is the fixed cohort of 1,994 images. Do not regenerate a random split, infer why six images are absent from the nominal 2,000-image dataset, or repeat gamma/CLAHE preprocessing. The original relative paths must match the extracted archive (for example `train/amd/1064_right.jpg`). If the archive structure differs, inspect its actual structure rather than guessing from basenames.

From the repository root (example Linux/Colab shell; replace the paths):

```bash
DATA_SOURCE=/content/drive/MyDrive/AMDNet23_original
DATASET=/content/drive/MyDrive/AMD11215_C3_dataset
python tools/prepare_dataset.py --source "$DATA_SOURCE" --dest "$DATASET"
```

This creates a new destination only. The default copies 1,495 training and 200 validation files, not test-image bytes. The master manifest is copied byte-for-byte. The companion CSV files are derived from the original rows in their original order; their provenance and SHA-256 are stored separately. The tool uses relative paths, not historical absolute paths. It verifies the exact set of staged image paths and source-to-copy SHA-256 equality; it neither decodes nor transforms the images and does not establish historical pixel equivalence, patient/eye independence, or absence of duplicates. If files are missing or extra in the staged directory, do not silently replace or resplit them. Extra source files outside the cohort are deliberately not selected.

After training has been frozen, stage the held-out files:

```bash
python tools/prepare_dataset.py --source "$DATA_SOURCE" --dest "$DATASET" --add-test
```

Alternatively, if permitted for logistical reasons, use `--include-test` during initial staging to copy all 1,994 files. This reads test bytes for copying/hashing, not for model inference. The training launchers inspect only training/validation image files, not test image bytes. They may read all manifest metadata. Do not run multiple staging/training/evaluation processes simultaneously against the same roots.

## Derived manifests only

```bash
python tools/derive_partition_manifests.py --dest /content/amd11215_derived_manifests
```

The packaged `data/derived_manifests/` contains 1,495 / 200 / 299 rows with the same column values as the master manifest and new SHA-256 hashes. These are not byte-identical historical companion files. The secondary lock incorporates the four manifest hashes, so a new secondary experiment digest is expected. The original historical absolute paths are preserved as metadata and must undergo the same release review as the master manifest.
