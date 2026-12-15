# AttnFusion-AMD

**Bidirectional Cross-Guided ConvNeXt-EfficientNet Fusion for Multiclass Ocular Disease Classification From Fundus Images**

Sri Hartati, Leonardo Petra Refialy, Yasubumi Sakakibara, Anton Prabuwono, Abdul Karim, Afiahayati, Supanji Supanji, and Dyah Aruming Tyas

*IEEE Latin America Transactions · Manuscript ID 11215*

## Overview

AttnFusion-AMD combines ConvNeXt-Tiny and EfficientNet-B0 through bidirectional cross-guided attention for four-class ocular disease classification from color fundus images. This repository accompanies the manuscript and provides the model implementations, original training and evaluation notebooks, fixed dataset partition, archived sample-level predictions, and statistical analysis code.

The primary study compares AttnFusion-AMD with EfficientNet-B0, ConvNeXt-Tiny, static feature fusion, and independent CBAM (Convolutional Block Attention Module). An additional exploratory evaluation compares six models with AttnFusion-AMD at seed 42.

## Dataset

The study uses [AMDNet23 v1](https://data.mendeley.com/datasets/yj35kjgrv3/1), available from Mendeley Data (DOI: [10.17632/yj35kjgrv3.1](https://doi.org/10.17632/yj35kjgrv3.1)). The fixed class-stratified partition used in the study comprises 1,994 images:

| Class | Training | Validation | Held-out test | Total |
| --- | ---: | ---: | ---: | ---: |
| AMD | 370 | 50 | 74 | 494 |
| Cataract | 375 | 50 | 75 | 500 |
| Diabetic retinopathy (DR) | 375 | 50 | 75 | 500 |
| Normal | 375 | 50 | 75 | 500 |
| **Total** | **1,495** | **200** | **299** | **1,994** |

The original [split manifest](data/manifest/split_manifest_v1.csv) records the partition. Retinal images are obtained separately from the dataset provider and are not redistributed in this repository.

## Experimental protocol and recorded results

The primary evaluation comprises five models and three training seeds (42, 123, and 2026). The secondary evaluation comprises ResNet50, VGG16, ViT-B/16, EfficientNet-B6, EfficientNet-B7, and a protocol-matched CNN–LSTM, each evaluated at seed 42. Both evaluations use the same 299 test images.

In the archived primary results, AttnFusion-AMD achieved a mean accuracy of **96.99% ± 0.67 percentage points** (mean ± sample standard deviation across three seeds) and a mean macro-F1 of **96.99%**. Its seed-42 accuracy was 292/299 (97.66%). None of the 12 primary exact McNemar comparisons reached statistical significance after Holm correction. The secondary comparisons are exploratory, post hoc, and limited to a single seed.

The evaluation is an internal image-level holdout, not an external clinical validation or a verified patient/eye-disjoint split. The full dataset had previously been used during architectural development. These results should be interpreted within that scope.

## Repository contents

| Component | Location and purpose |
| --- | --- |
| Model implementations and training | [`training/`](training/) — primary model definitions, training runner, storage utilities, and launchers for new experiments |
| Research notebooks | [`notebooks/`](notebooks/) — original primary training, primary final evaluation, and secondary training/evaluation notebooks |
| Dataset partition | [`data/manifest/`](data/manifest/) — original 1,994-image manifest; [`data/derived_manifests/`](data/derived_manifests/) — partition-specific CSVs derived from the original |
| Primary evaluation | [`data/primary_original/`](data/primary_original/) — 4,485 archived predictions, metrics, confusion matrices, and statistical comparisons |
| Secondary evaluation | [`data/secondary_original/`](data/secondary_original/) — 1,794 archived predictions and corresponding evaluation/statistical outputs |
| Reproduction scripts | [`code/`](code/) — metrics, confusion matrices, exact McNemar tests, Holm correction, paired bootstrap, and integrity checks |
| Dataset preparation and utilities | [`tools/`](tools/) — fixed-partition staging, manifest derivation, and checkpoint audit |
| Documentation | [`docs/`](docs/) — usage, environment, provenance, and reproducibility scope |
| Verification resources | [`metadata/`](metadata/), [`tests/`](tests/), [`audit_logs/`](audit_logs/) — checksums, software tests, and archived local verification logs |

## Installation and reproduction of archived evaluation results

Download or clone this repository, open a terminal in its root directory, and use Python 3.10 or later with a compatible dependency set. Python 3.11 is configured for the automated workflow.

```bash
python -m pip install -r requirements.txt
python code/verify_checksums.py
python code/verify_c3.py
python code/reproduce_all.py
```

The scripts independently recalculate evaluation metrics and statistical comparisons from the archived predictions, verify the fixed split and matching test-image identities, and check all 21 confusion matrices. They include the 12 primary and six secondary exact McNemar comparisons with Holm correction, the primary hierarchical paired bootstrap (2,000 iterations), and secondary paired-image bootstrap intervals (2,000 iterations). Generated outputs are written to `reproduction_outputs/`.

This workflow does not require fundus images, pretrained or trained weights, a GPU, or a Google Colab account. See [environment provenance](docs/HISTORICAL_ENVIRONMENT.md) for the locally tested dependency versions and [source provenance](docs/SOURCE_PROVENANCE.md) for artifact identities. Automated verification is configured in [GitHub Actions](.github/workflows/verify.yml); actual run outcomes are available in the repository's Actions tab.

## Dataset preparation and model training

For a new image-based experiment, obtain AMDNet23 from its provider and follow the [dataset preparation guide](docs/DATASET_PREPARATION.md) to reconstruct the fixed partition without resampling or applying additional image enhancement.

The original notebooks preserve the recorded Colab/Google Drive workflow. For a new run with separate output directories, see the [training and evaluation guide](docs/C3_REPLAY_GUIDE.md), [notebook guide](docs/TRAINING_NOTEBOOK_GUIDE.md), and [`requirements-training.txt`](requirements-training.txt). The derived partition manifests retain the original split membership but are not the original historical companion CSVs.

The optional [architecture verification](docs/ARCHITECTURE_VERIFICATION.md) uses CPU execution, randomly initialized weights, and synthetic inputs. It checks architecture construction and output dimensions, not trained-model accuracy.

## Reproducibility scope

The archived predictions support independent recalculation of the recorded numerical evaluation. The original notebooks and extracted training code are preserved for provenance. The original retinal images, trained checkpoints for the 21 model/seed configurations, original partition-specific companion manifests, and complete historical training environment are not bundled. End-to-end GPU retraining and inference using the historical checkpoints have not been independently verified. The new training launchers are provided for prospective use, not as evidence of a completed retraining experiment.

The [reproducibility scope and checkpoint provenance](docs/REPRODUCIBILITY_SCOPE.md) document the remaining limitations, including an unresolved historical checkpoint metadata discrepancy for AttnFusion-AMD at seed 42. The [historical artifacts guide](docs/MISSING_COMPONENTS.md) describes the unavailable materials.

## Citation and attribution

Please cite the associated AttnFusion-AMD manuscript and this repository when referring to the implementation or archived evaluation. Author metadata are available in [`CITATION.cff`](CITATION.cff). Journal publication details should be added when assigned.

The retinal image dataset is provided separately by AMDNet23's contributor through Mendeley Data; please cite the dataset and follow its applicable terms.

## License and data availability

No author-approved open-source license is assigned in this repository. See [rights and licensing](LICENSE_PENDING.md). Dataset licensing is separate from the rights applicable to the code and derived research artifacts.
