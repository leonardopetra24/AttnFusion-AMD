# Repository contents and use

This repository is the code and reproducibility companion to AttnFusion-AMD, IEEE Latin America Transactions submission 11215.

## Research artifacts

- Original AMDNet23 Scenario B split-generation Python source and Colab notebook, an English operating guide, and a manifest-driven image-preparation utility.
- Canonical master manifest containing 1,994 image records and three partition manifests.
- Primary training, primary held-out-test evaluation, and secondary six-model notebooks.
- Primary sample-level predictions (4,485 records) and secondary sample-level predictions (1,794 records).
- Recomputed performance metrics, confusion matrices, paired McNemar comparisons with Holm correction, and paired-bootstrap outputs.

## Reproduction utilities

The repository includes a SHA-256 inventory and executable utilities for examining file integrity, manifest relationships, notebook/source consistency, deterministic split assignments, and prediction-to-statistics reproduction. The root README lists the commands and describes their scope.

## Dataset and execution environment

AMDNet23 v1 is obtained from its [Mendeley Data source](https://data.mendeley.com/datasets/yj35kjgrv3/1). The notebooks use the fixed manifests and an exported `split_images/` tree. Dataset setup instructions are in `DATASET_ACCESS_AND_LAYOUT.md`, `dataset_preparation/README.md`, and `dataset_preparation/SPLIT_NOTEBOOK_GUIDE.md`. The training notebooks target Google Colab with a compatible PyTorch environment and GPU; statistical reproduction uses the dependencies in `requirements.txt`.

## Citation and licensing

Citation metadata is in `CITATION.cff`. Software is licensed under MIT; author-created research artifacts and documentation are licensed under CC BY 4.0. See `LICENSE` and `LICENSE-DATA.md`.
