# AttnFusion-AMD — Reproducibility Repository

**IEEE Latin America Transactions · Submission ID 11215 · Repository release 1.0.3**

This repository accompanies the manuscript **“AttnFusion-AMD: Bidirectional Cross-Guided ConvNeXt-EfficientNet Fusion for Multiclass Ocular Disease Classification From Fundus Images.”** It provides the original dataset-splitting source, locked image-level manifests, author-provided training and evaluation notebooks, sample-level predictions, and executable scripts that reproduce the reported evaluation statistics.

The authors have approved public release of the notebooks, source code, prediction tables, and split manifests included in this repository.

## Reproducibility at a glance

| Research artifact | Included material | Verification |
|---|---|---|
| Fixed dataset partition | Canonical manifest for 1,994 images and three partition manifests | PASS; exact hashes and ordered subset relationships |
| Original split-generation workflow | Original Python splitter and Google Colab notebook | PASS; deterministic assignments match all 1,994 records in the canonical manifest |
| Primary evaluation | 5 model configurations × 3 seeds × 299 test images = 4,485 sample-level predictions | PASS; metrics, confusion matrices, paired McNemar tests with Holm correction, and bootstrap summaries recomputed |
| Secondary evaluation | 6 models × seed 42 × 299 test images = 1,794 sample-level predictions | PASS; metrics, confusion matrices, paired comparisons, and 2,000-iteration paired bootstrap intervals recomputed |
| Training and evaluation workflows | Primary training, primary final-test, and secondary six-model notebooks | Included; notebook/source consistency verified |
| Integrity and automated checks | SHA-256 inventory, manifest checks, notebook checks, split-assignment checks, manifest-driven image-preparation test, and statistical reproduction scripts | PASS |

The primary three-seed mean accuracy is **96.99 ± 0.67%**. The seed-42 AttnFusion-AMD result is **292/299 (97.66%)**. Primary paired comparisons do not establish superiority after Holm correction. Secondary comparisons are post hoc, exploratory, and single-seed.

## Quick start — verify the repository

Requires Python 3.10 or later. Install the statistical reproduction dependencies and run the complete verification sequence:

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

`reproduce_all.py` recomputes the primary and secondary evaluation statistics from the included sample-level predictions. The full sequence also verifies the frozen files, the four manifests, the original notebook/source relationships, deterministic split assignments, and the manifest-driven image-preparation utility using a synthetic file fixture.

For a faster primary diagnostic that omits bootstrap recomputation:

```bash
python code/reproduce_primary.py --skip-bootstrap
```

This diagnostic is not a substitute for the complete verification sequence.

## Dataset source and canonical split

The fundus images are from **AMDNet23, version 1**, distributed through Mendeley Data: [AMDNet23 v1 — Mendeley Data](https://data.mendeley.com/datasets/yj35kjgrv3/1), DOI `10.17632/yj35kjgrv3.1`. The image files are obtained from the dataset provider and are not duplicated in this repository.

The canonical image-level, class-stratified split uses seed `11215` and split ID `attnfusion_holdout_11215_v1_seed11215`:

| Partition | Images |
|---|---:|
| Training | 1,495 |
| Validation | 200 |
| Internal held-out test | 299 |
| **Total** | **1,994** |

The class distribution is recorded in `data/manifest/split_manifest_v1.csv` and `dataset_preparation/EXPECTED_COUNTS_REFERENCE.csv`. The canonical manifest is the authoritative assignment record. Do not generate a different random split or alter its sample assignments.

The original provider `train/` and `valid/` folders are source partitions, not the Scenario B experimental partitions. The original `diabetes/` source folder maps to the experimental class `DR`. The exported experiment directory is built using each manifest row's `split_relative_path`.

### Original splitting artifacts

`dataset_preparation/` contains the recovered original files:

- `amd23_split_manifest.py` — original Python implementation and command-line entry point;
- `AMD23_Skenario_B_Split_Manifest_ID11215.ipynb` — original Google Colab notebook;
- `SPLIT_NOTEBOOK_GUIDE.md` — English guide distinguishing fixed-manifest preparation from optional historical split generation;
- `prepare_dataset_from_manifest.py` — copies source images according to the locked manifest without generating or changing assignments;
- `EXPECTED_COUNTS_REFERENCE.csv` — expected class-by-partition counts.

`python code/verify_splitter.py` imports the original deterministic assignment function and verifies all 1,994 assignments against the source inventory recorded in the canonical manifest. It compares the split, seed, split ID, sample ID, and relative destination path. The historical manifest also preserves absolute Colab/Google Drive path fields; those fields are retained as part of the author-supplied canonical record. When the splitter is run on another machine, absolute path columns naturally reflect that machine's source and output directories, while the deterministic assignments and relative paths remain the comparison targets.

To prepare the exported image-copy tree for a new training run, use `dataset_preparation/prepare_dataset_from_manifest.py`. This utility follows the canonical manifest and copies the four CSV files unchanged; it does not generate a new split. Read `dataset_preparation/SPLIT_NOTEBOOK_GUIDE.md` before preparing images. The archived `amd23_split_manifest.py` is retained to document the historical split-generation algorithm and should only be run intentionally in a separate scratch output directory.

## Training and evaluation notebooks

- `notebooks/AMD23_Scenario_B_Unattended_15_Run_DIGEST_FIXED_ID11215.ipynb` — primary five-configuration, three-seed training workflow;
- `notebooks/AMD23_Scenario_B_Final_Test_Evaluation_DIGEST_FIXED_ID11215.ipynb` — primary held-out test evaluation workflow;
- `notebooks/AMD23_Scenario_B_Secondary_6_Models_Seed42_ID11215.ipynb` — six-model, single-seed exploratory comparison.

The notebooks are configured for the study's Google Colab/Google Drive directory layout. They use the fixed manifests and `split_images/` tree. The original notebooks are preserved as supplied; their historical paths can be edited for a local environment without changing the canonical manifest or split assignments. The secondary notebook includes its historical final-test gate; follow its operating instructions and do not rerun final-test cells merely to inspect the notebook.

## Repository structure

| Path | Contents |
|---|---|
| `dataset_preparation/` | Archived split-generation source and notebook, English operating guide, fixed-manifest image-preparation utility, and expected counts |
| `notebooks/` | Primary training, primary final-test, and secondary six-model notebooks |
| `training/` | Extracted primary runner and verified safe-I/O module |
| `code/` | Integrity checks, manifest checks, notebook checks, split verification, fixed-manifest preparation test, and statistical reproduction |
| `data/manifest/` | Canonical master manifest and three partition manifests |
| `data/primary_original/` | Original primary sample-level predictions and reported summaries |
| `data/secondary_original/` | Original secondary sample-level predictions and reported summaries |
| `reproduction_outputs/` | Recomputed metrics and statistical outputs |
| `secondary/derived_reports/` | Paired audit outputs for secondary comparisons |
| `metadata/SHA256SUMS.txt` | SHA-256 inventory of frozen source and research input files |
| `docs/` | Dataset provenance, notebook compatibility, reproducibility scope, and verification report |
| `.github/workflows/verify.yml` | Automated verification on GitHub Actions |

## Reproducibility scope

This repository provides two directly executable forms of reproducibility:

1. **Split and provenance verification:** the original splitter is preserved, and its deterministic assignments are checked against all 1,994 records in the canonical manifest.
2. **Evaluation-statistics reproduction:** all reported primary and secondary evaluation statistics are recomputed from the included sample-level predictions.

The original training notebooks are included to document and run the model-training workflows with AMDNet23 and a compatible compute environment. Raw fundus image files and trained checkpoint binaries are obtained separately; they are not duplicated in this repository. The included statistical reproduction does not regenerate neural-network weights from raw images.

The partition is image-level. The available records do not establish patient/eye-disjoint separation, near-duplicate separation, or independent external-cohort validation. The 299-image test partition is an internal held-out image-level test.

## Licensing and citation

- Original code, notebooks, and scripts authored for this study: MIT License (`LICENSE`).
- Author-created manifests, sample-level prediction tables, recomputed result tables, and documentation: Creative Commons Attribution 4.0 International (`LICENSE-DATA.md`).
- AMDNet23 fundus images are distributed by their source provider and remain subject to the provider's terms and attribution requirements; the images are not relicensed or redistributed here.
- Third-party packages and pretrained model components retain their respective licenses.

Please cite the associated AttnFusion-AMD manuscript and this repository when using the code or research artifacts. Citation metadata is provided in `CITATION.cff`.
