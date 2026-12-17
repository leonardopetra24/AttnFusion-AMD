# Training and evaluation workflows

The repository preserves the original split-generation workflow, the primary training and held-out-test notebooks, the secondary six-model notebook, and the archived sample-level predictions used for statistical reproduction.

## 1. Dataset split provenance

`dataset_preparation/` contains the original AMDNet23 Scenario B splitter and its Colab notebook. The canonical 1,994-row manifest under `data/manifest/` defines the experimental assignments. `python code/verify_splitter.py` reconstructs the deterministic assignment from the source-inventory fields recorded in that manifest; it does not read the raw image files or create a new partition.

## 2. Prepare the source images

Obtain AMDNet23 from the Mendeley Data source cited in the root README. Run the following command from the repository root:

```bash
python dataset_preparation/prepare_dataset_from_manifest.py \
  --source-root "/path/to/AMDNet23 Dataset" \
  --output-root "/path/to/AMD23_SCENARIO_B_OUTPUT_ID11215"
```

The utility stages the images using the canonical manifest and copies the four manifest files unchanged. Consult `dataset_preparation/SPLIT_NOTEBOOK_GUIDE.md` and `docs/DATASET_ACCESS_AND_LAYOUT.md` for the expected source and output layouts.

## 3. Primary training workflow

`notebooks/AMD23_Scenario_B_Unattended_15_Run_DIGEST_FIXED_ID11215.ipynb` contains the five-configuration, three-seed training workflow. It is configured for Google Colab with Google Drive mounted and uses the fixed manifest and prepared image tree. Training and validation data are used for model fitting and checkpoint selection.

## 4. Primary held-out-test evaluation

`notebooks/AMD23_Scenario_B_Final_Test_Evaluation_DIGEST_FIXED_ID11215.ipynb` evaluates the fixed 299-image internal-test partition after model training and checkpoint selection. It uses the same dataset root, master manifest, and training runner source.

## 5. Secondary architecture comparison

`notebooks/AMD23_Scenario_B_Secondary_6_Models_Seed42_ID11215.ipynb` contains the six-model, seed-42 comparison. It requires the master manifest, all three partition manifests, and the prepared image tree. Its interpretation is exploratory and single-seed. Follow the notebook's operating instructions and final-test gate when conducting a new run.

## 6. Recompute archived evaluation statistics

Run `python code/reproduce_all.py` to recompute the reported metrics and statistical comparisons from the included sample-level predictions. This process does not load raw fundus images, train neural networks, or regenerate checkpoint weights.

## 7. Compute environment and limitations

The original notebooks target a Google Colab/PyTorch environment with GPU support. Historical checkpoint binaries and the exact historical GPU runtime are not included. A new training run is therefore a fresh execution of the supplied workflow rather than a bit-for-bit reconstruction of the archived checkpoints. Use a new run/output directory and retain the archived prediction records unchanged.

The experimental split is image-level. The available identifiers do not establish patient/eye-level independence, near-duplicate separation, or independent external validation.
