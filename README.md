# AttnFusion-AMD — Code and Reproducibility Resources

**IEEE Latin America Transactions · Submission ID 11215 · Repository release 1.0.4**

This repository accompanies the manuscript **“AttnFusion-AMD: Bidirectional Cross-Guided ConvNeXt-EfficientNet Fusion for Multiclass Ocular Disease Classification From Fundus Images.”** It provides the original dataset-splitting implementation, the fixed image-level manifests, author-provided training and evaluation notebooks, sample-level predictions, and scripts for reproducing the reported evaluation statistics.

The authors have approved public release of the notebooks, source code, prediction tables, and split manifests included in this repository.

## Authors and affiliations

The authors are listed in the same order as in the manuscript.

| Author | Affiliation(s) |
|---|---|
| Sri Hartati (corresponding author) | Department of Computer Science and Electronics, Universitas Gadjah Mada, Yogyakarta, 55281, Indonesia |
| Leonardo Petra Refialy | Department of Computer Science and Electronics, Universitas Gadjah Mada, Yogyakarta, 55281, Indonesia; Department of Informatics, Universitas Kristen Indonesia Maluku, Maluku, Indonesia |
| Yasubumi Sakakibara | Department of Biosciences and Informatics, Kitasato University, Sagamihara, Japan |
| Anton Prabuwono | Department of Computing, Universiti Teknologi PETRONAS, 32610 Seri Iskandar, Perak Darul Ridzuan, Malaysia |
| Abdul Karim | Department of Computer and Information Science, Hallym University, Gangwon-do, South Korea |
| Afiahayati | Department of Computer Science and Electronics, Universitas Gadjah Mada, Yogyakarta, 55281, Indonesia |
| Supanji Supanji | Department of Ophthalmology, Universitas Gadjah Mada, Yogyakarta, 55281, Indonesia |
| Dyah Aruming Tyas | Department of Computer Science and Electronics, Universitas Gadjah Mada, Yogyakarta, 55281, Indonesia |

## Research artifacts

| Component | Contents |
|---|---|
| Dataset partition | Canonical manifest for 1,994 fundus images and three partition manifests for training, validation, and internal testing |
| Split-generation and preparation | Original Python splitter and Colab notebook, expected-count reference, and a utility that prepares the image tree from the fixed manifest |
| Training and evaluation notebooks | Primary 15-run training workflow, primary held-out-test evaluation, and six-model secondary evaluation |
| Primary sample-level predictions | 4,485 prediction records covering five configurations, three seeds, and 299 internal-test images |
| Secondary sample-level predictions | 1,794 prediction records covering six architectures, seed 42, and the same 299 internal-test images |
| Statistical outputs | Recomputed performance metrics, confusion matrices, paired McNemar comparisons with Holm correction, and paired-bootstrap summaries |
| Reproduction utilities | Scripts for checking file integrity and manifest relationships, examining notebook/source consistency, reconstructing split assignments, preparing images, and reproducing statistics |

## Principal evaluation results

The primary evaluation covers five configurations trained with three seeds (42, 123, and 2026). AttnFusion-AMD achieved a mean internal-test accuracy of **96.99 ± 0.67%** and a mean macro-F1 of **96.99 ± 0.68%**. The paired primary comparisons did not establish superiority over the comparator configurations after Holm correction.

The secondary suite contains six additional architecture-level comparisons evaluated at seed 42. AttnFusion-AMD correctly classified **292 of 299 images (97.66%)** in that seed-specific evaluation. These comparisons are post hoc and exploratory; the seed-42 result is not the three-seed primary mean.

## Reproduce the reported evaluation statistics

The statistical scripts operate on the archived sample-level predictions. They recompute the reported metrics, confusion matrices, paired comparisons, multiplicity adjustments, and bootstrap intervals. They do not retrain the neural networks or regenerate model checkpoints.

Use Python 3.10 or later. From the repository root:

```bash
python -m pip install -r requirements.txt
python code/reproduce_all.py
```

The primary and secondary analyses can also be run separately:

```bash
python code/reproduce_primary.py
python code/reproduce_secondary.py
```

### Repository consistency utilities

The repository also includes the following utilities for examining the archived files and experimental inputs:

```bash
python code/verify_release_contents.py
python code/verify_checksums.py
python code/verify_manifest.py
python code/verify_notebooks.py
python code/verify_splitter.py
python code/verify_dataset_preparation.py
```

These utilities check release metadata, frozen-file checksums, manifest relationships, notebook/source relationships, deterministic split assignments against the inventory recorded in the canonical manifest, and the manifest-driven image-preparation workflow. The GitHub Actions workflow runs the repository checks and statistical reproduction scripts when changes are pushed or a pull request is opened.

## Dataset source and fixed partition

The fundus images are from **AMDNet23, version 1**, distributed through [Mendeley Data](https://data.mendeley.com/datasets/yj35kjgrv3/1), DOI `10.17632/yj35kjgrv3.1`. The raw image files are obtained from the dataset provider and are not duplicated in this repository. Users should follow the provider's terms and attribution requirements.

The canonical image-level, class-stratified partition uses seed `11215` and split ID `attnfusion_holdout_11215_v1_seed11215`:

| Partition | Images |
|---|---:|
| Training | 1,495 |
| Validation | 200 |
| Internal held-out test | 299 |
| **Total** | **1,994** |

The authoritative assignment record is `data/manifest/split_manifest_v1.csv`. The three partition manifests are stored alongside it. Their class distribution is also documented in `docs/SPLIT_PROVENANCE.md` and `dataset_preparation/EXPECTED_COUNTS_REFERENCE.csv`. Do not generate a different random split or alter the canonical sample assignments when reproducing the reported experiment.

The AMDNet23 provider's original `train/` and `valid/` folders are source partitions, not the Scenario B experimental partitions. The provider's original `diabetes/` folder maps to the experimental class `DR`. The exported experiment directory is prepared using each manifest row's `split_relative_path`.

### Original split-generation and image preparation

`dataset_preparation/` contains the recovered original files:

- `amd23_split_manifest.py` — original Python split-generation implementation and command-line entry point;
- `AMD23_Skenario_B_Split_Manifest_ID11215.ipynb` — original Google Colab split-generation notebook;
- `SPLIT_NOTEBOOK_GUIDE.md` — guide distinguishing fixed-manifest image preparation from optional historical split generation;
- `prepare_dataset_from_manifest.py` — utility that copies source images according to the canonical manifest without generating or changing assignments;
- `EXPECTED_COUNTS_REFERENCE.csv` — expected class-by-partition counts.

For a new training or evaluation run, use `prepare_dataset_from_manifest.py` to stage the source images under `split_images/`. The archived splitter is retained to document the historical assignment procedure; run it only intentionally and in a separate scratch output directory. See `docs/DATASET_ACCESS_AND_LAYOUT.md` and `dataset_preparation/SPLIT_NOTEBOOK_GUIDE.md` for commands and directory layouts.

## Training and evaluation notebooks

- `notebooks/AMD23_Scenario_B_Unattended_15_Run_DIGEST_FIXED_ID11215.ipynb` — primary five-configuration, three-seed training workflow;
- `notebooks/AMD23_Scenario_B_Final_Test_Evaluation_DIGEST_FIXED_ID11215.ipynb` — primary held-out-test evaluation workflow;
- `notebooks/AMD23_Scenario_B_Secondary_6_Models_Seed42_ID11215.ipynb` — six-model, single-seed exploratory comparison.

The notebooks retain their author-provided workflow and are configured for the study's Google Colab/Google Drive directory layout. They use the fixed manifests and the exported `split_images/` tree. Historical paths may need to be adapted for another environment without changing the canonical manifest or its sample assignments. The secondary notebook includes its historical final-test gate; follow the notebook's operating instructions when conducting a new run.

## Repository structure

| Path | Contents |
|---|---|
| `dataset_preparation/` | Original split-generation source and notebook, English operating guide, fixed-manifest image-preparation utility, and expected counts |
| `notebooks/` | Primary training, primary final-test, and secondary six-model notebooks |
| `training/` | Primary training runner and safe-I/O module |
| `code/` | Statistical reproduction scripts and repository consistency utilities |
| `data/manifest/` | Canonical master manifest and three partition manifests |
| `data/primary_original/` | Original primary sample-level predictions and reported summaries |
| `data/secondary_original/` | Original secondary sample-level predictions and reported summaries |
| `reproduction_outputs/` | Recomputed metrics and statistical outputs |
| `secondary/paired_comparisons/` | Archived paired-comparison details for the secondary models |
| `metadata/SHA256SUMS.txt` | SHA-256 inventory of frozen source and research input files |
| `docs/` | Dataset access, source provenance, notebook compatibility, split provenance, and reproducibility documentation |
| `.github/workflows/verify.yml` | Automated repository checks and statistical reproduction workflow |

## Reproducibility scope and limitations

This repository supports two forms of reproducibility:

1. **Split and provenance reconstruction:** the original splitter is preserved, and its deterministic assignments can be compared with the 1,994 records in the canonical manifest.
2. **Evaluation-statistics reproduction:** the primary and secondary evaluation statistics can be recomputed from the included sample-level predictions.

The original training notebooks are provided for model-training workflows with AMDNet23 and a compatible compute environment. Raw fundus images and trained checkpoint binaries are not duplicated here. Recomputing the archived statistics does not regenerate neural-network weights from raw images.

The partition is image-level. The available records do not establish patient/eye-disjoint separation, near-duplicate separation, or independent external-cohort validation. The 299-image test partition is an internal held-out image-level test.

## Licensing and citation

- Original code, notebooks, and scripts authored for this study: MIT License (`LICENSE`).
- Author-created manifests, sample-level prediction tables, recomputed result tables, and documentation: Creative Commons Attribution 4.0 International (`LICENSE-DATA.md`).
- AMDNet23 fundus images remain subject to the dataset provider's terms and attribution requirements; they are not relicensed or redistributed here.
- Third-party packages and pretrained model components retain their respective licenses.

Please cite the associated AttnFusion-AMD manuscript and this repository when using the code or research artifacts. Citation metadata is provided in `CITATION.cff`.
