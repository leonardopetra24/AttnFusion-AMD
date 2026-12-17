# Repository contents and use

This repository is the reproducibility companion to AttnFusion-AMD, IEEE Latin America Transactions submission 11215.

## Research artifacts

- Original AMDNet23 Scenario B split-generation Python source and Colab notebook, an English workflow guide, and a manifest-driven image-preparation utility.
- Canonical master manifest (1,994 image records) and three exact partition manifests.
- Original primary training, primary final-test, and secondary six-model notebooks.
- Primary sample-level predictions (4,485 rows) and secondary sample-level predictions (1,794 rows).
- Recomputed metrics, confusion matrices, McNemar/Holm comparisons, and paired bootstrap outputs.

## Verification

The repository includes a SHA-256 inventory and executable checks for file integrity, manifest consistency, notebook/source consistency, deterministic split assignments, and prediction-to-statistics reproduction. Run the commands listed in the root README.

## Dataset and execution environment

AMDNet23 v1 is obtained from its Mendeley Data source. The notebooks use the fixed manifests and an exported `split_images/` tree. Dataset setup instructions are in `DATASET_ACCESS_AND_LAYOUT.md`, `dataset_preparation/README.md`, and `dataset_preparation/SPLIT_NOTEBOOK_GUIDE.md`. The training notebooks target Google Colab with a compatible PyTorch/torchvision and GPU environment; statistical reproduction uses the dependencies in `requirements.txt`.

## Citation and licensing

Citation metadata is in `CITATION.cff`. Software is licensed under MIT; author-created research artifacts and documentation are licensed under CC BY 4.0. See `LICENSE` and `LICENSE-DATA.md`.
