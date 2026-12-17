# Notebook-to-dataset compatibility

This note records the dataset files and directory layout expected by the archived notebooks. The AMDNet23 images are obtained from the dataset provider and are not duplicated in this repository.

## Canonical dataset root

The notebooks historically use a Google Drive directory such as:

`/content/drive/MyDrive/AMD23_SCENARIO_B_OUTPUT_ID11215`

The root must contain:

- `split_manifest_v1.csv`
- `train_manifest.csv`
- `validation_manifest.csv`
- `test_manifest.csv`
- `split_images/train/{AMD,Cataract,DR,Normal}/...`
- `split_images/validation/{AMD,Cataract,DR,Normal}/...`
- `split_images/test/{AMD,Cataract,DR,Normal}/...`

The four CSV manifests are included in `data/manifest/`. Copy them to the dataset root when preparing a local/Colab run. The three partition manifests are exact subsets of the canonical master and are verified by `code/verify_manifest.py`.

## Fixed-manifest image preparation

To prepare `split_images/` for a training or evaluation rerun, use `dataset_preparation/prepare_dataset_from_manifest.py`. It stages source images according to the locked `split_manifest_v1.csv` and copies all four canonical manifests unchanged. It does not generate a new split. See `dataset_preparation/SPLIT_NOTEBOOK_GUIDE.md` for the command and expected output layout.

The archived `amd23_split_manifest.py` and Colab notebook document the historical split-generation algorithm. They are preserved for provenance and are not required for routine image preparation or for reproducing the archived statistics. If intentionally run, the generator writes new manifest files containing machine-specific absolute paths; do not replace the canonical manifests in this repository.

## Primary training notebook

`notebooks/AMD23_Scenario_B_Unattended_15_Run_DIGEST_FIXED_ID11215.ipynb`

- Reads the master manifest and verifies the fixed split metadata.
- Uses `split_images/<split_relative_path>` for image loading.
- Training and validation are used for model fitting and checkpoint selection.
- The held-out test partition is not used in training/checkpoint selection.

## Primary final-test notebook

`notebooks/AMD23_Scenario_B_Final_Test_Evaluation_DIGEST_FIXED_ID11215.ipynb`

- Uses the same dataset root, master manifest and runner source.
- Requires all 1,994 exported image paths to exist before final held-out evaluation.
- Evaluates the fixed 299-image internal test partition.

## Six-model secondary notebook

`notebooks/AMD23_Scenario_B_Secondary_6_Models_Seed42_ID11215.ipynb`

- Scans `split_images/{train,validation,test}` and checks the expected class counts.
- Requires the master manifest and the three partition-specific manifests at the dataset root.
- Those three author-supplied manifests are now included in `data/manifest/` and verified as exact subsets of the master.
- The notebook preserves its historical final-test gate. Follow the operating procedure in the notebook when conducting a new secondary run. The original 1,794 sample-level secondary predictions are included for statistical reproduction.

## External execution inputs

- The 1,994 raw fundus images.
- The selected primary and secondary model checkpoints.
- The exact historical GPU runtime and all checkpoint training logs.

The repository reproduces the archived numerical/statistical results from the included sample-level predictions. A new image-to-checkpoint training run uses the external dataset, the exported image tree, a compatible runtime, and the supplied training workflow.
