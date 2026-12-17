# Training-code presence vs reproducibility

The package preserves the original split-generation notebook and Python source, the primary training/final-test notebooks, the secondary six-model notebook, archived predictions, and the statistical reproduction scripts.

1. **Dataset split provenance:** `dataset_preparation/` contains the recovered original AMDNet23 Scenario B splitter and notebook. The fixed 1,994-row manifest remains authoritative. `python code/verify_splitter.py` checks the recovered deterministic assignment function against the canonical manifest inventory; it does not read raw image files or generate a new split.
2. **Preparing raw images:** obtain AMDNet23 from the cited Mendeley Data source. Run `python dataset_preparation/prepare_dataset_from_manifest.py --source-root "/path/to/AMDNet23 Dataset" --output-root "/path/to/AMD23_SCENARIO_B_OUTPUT_ID11215"`. This stages images using the locked manifest and copies the four manifest files unchanged. Read `dataset_preparation/SPLIT_NOTEBOOK_GUIDE.md` and `docs/DATASET_ACCESS_AND_LAYOUT.md` for details.
3. **Primary training:** `notebooks/AMD23_Scenario_B_Unattended_15_Run_DIGEST_FIXED_ID11215.ipynb` is designed for Google Colab with Google Drive mounted. It consumes the fixed manifest and exported image tree.
4. **Primary final evaluation:** `notebooks/AMD23_Scenario_B_Final_Test_Evaluation_DIGEST_FIXED_ID11215.ipynb` evaluates the locked 299-image test partition after training/checkpoint selection is complete.
5. **Secondary models:** `notebooks/AMD23_Scenario_B_Secondary_6_Models_Seed42_ID11215.ipynb` requires the master manifest and the three partition manifests. All four manifests are included under `data/manifest/` and checked as exact subsets.
6. **Archived numerical results:** run `python code/reproduce_all.py` to recompute reported metrics and statistical comparisons from the frozen sample-level predictions. This does not retrain neural networks.
7. **Checkpoints and environment:** historical checkpoint files and the exact historical GPU runtime were not supplied. A fresh training run is not claimed to reproduce the archived weights bit-for-bit. If training is attempted, use a new run/output directory and do not overwrite the archived evidence.

The split is image-level. Patient/eye-level independence, near-duplicate separation and external validation are not established.
