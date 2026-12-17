# Split provenance record — Scenario B

**Manuscript ID:** 11215  
**Canonical manifest:** `data/manifest/split_manifest_v1.csv`

## Locked partition identity

| Field | Recorded value |
|---|---|
| Split ID | `attnfusion_holdout_11215_v1_seed11215` |
| Split seed | `11215` |
| Manifest rows | `1,994` |
| Master manifest SHA-256 | `ef3bca3c4493bf02562c24addfa06a8888e193370edbdfa3eabb6e5b08600659` |
| Partitioning level | Image-level, class-stratified |
| Training | `1,495` |
| Validation | `200` |
| Internal held-out test | `299` |

## Class distribution

| Class | Training | Validation | Internal test | Total |
|---|---:|---:|---:|---:|
| AMD | 370 | 50 | 74 | 494 |
| Cataract | 375 | 50 | 75 | 500 |
| DR | 375 | 50 | 75 | 500 |
| Normal | 375 | 50 | 75 | 500 |
| **Total** | **1,495** | **200** | **299** | **1,994** |

## Recovered original split-generation artifacts

The original author archive `AMD23_Skenario_B_Notebook_Manifest_ID11215.zip` supplied the Colab notebook, Python source, operating notes, and expected-count reference. The original Python source and notebook are preserved under `dataset_preparation/`; the operating notes are presented in this repository as the English companion guide `SPLIT_NOTEBOOK_GUIDE.md`.

The notebook's splitter function cell is the same implementation as the Python source without the Python file's command-line entry point. SHA-256 values for the recovered source artifacts are listed in `metadata/SHA256SUMS.txt`.

## Manifest artifacts

The repository includes all four author-supplied CSV manifests:

| File | Rows | SHA-256 |
|---|---:|---|
| `split_manifest_v1.csv` | 1,994 | `ef3bca3c4493bf02562c24addfa06a8888e193370edbdfa3eabb6e5b08600659` |
| `train_manifest.csv` | 1,495 | `a5e5db492fb7c251b28e3e677187cc50d41d5f21ebb6364efac59e48a7ed3fc1` |
| `validation_manifest.csv` | 200 | `baef70345ea7d1cb27c14a37f93dd14cef60e12973392b937fc824a6b96123cf` |
| `test_manifest.csv` | 299 | `672177e0246f5f712ce765a89ec691671b986a9b1e133db345c3a571e931c0e9` |

The three partition manifests are exact ordered row subsets of the canonical master manifest. `code/verify_manifest.py` checks their byte hashes and row-level equality.

## Deterministic assignment verification

`code/verify_splitter.py` imports the recovered original `make_split()` function, rebuilds the assignment from the inventory columns recorded in the canonical master manifest, and compares `split`, `split_seed`, `split_id`, `sample_id`, and `split_relative_path` for all 1,994 source paths. All compared assignments match.

This is a deterministic algorithm-to-manifest check. It does **not** independently enumerate the raw Mendeley images, verify their bytes, or validate the local `split_images/` tree. The original source and output paths are embedded in the historical manifest; rerunning the splitter under different absolute paths changes path columns and the raw manifest hash even if assignments remain the same.

## Preparing the image tree without regenerating the split

`dataset_preparation/prepare_dataset_from_manifest.py` copies the source images to the relative destinations recorded in the canonical manifest. It copies the four canonical CSV files unchanged and checks the copied image bytes with SHA-256. This is the recommended preparation path for a new notebook run. The archived original splitter is retained to document the historical algorithm; running it creates a new set of manifests and should be done only in a separate scratch directory.

## Scientific scope and limitations

The split is image-level. The available manifest does not establish patient/eye-level grouping, exact or near-duplicate separation, or patient-level independence. The 299-image set is an internal held-out test, not independent external validation.
