# Source artifact provenance and checksums

The listed author-supplied source artifacts are preserved in the repository. Their SHA-256 values are recorded in `metadata/SHA256SUMS.txt`.

| Item | Author-supplied source | Repository location |
|---|---|---|
| Primary prediction CSV (4,485 rows) | `AMD23_AttnFusion_ID11215_Reproducibility_Internal_Prepublication_20261124.zip` | `data/primary_original/test_predictions_all_models.csv` |
| Primary training notebook | `AMD23_Scenario_B_Unattended_15_Run_DIGEST_FIXED_ID11215(1).ipynb` | `notebooks/AMD23_Scenario_B_Unattended_15_Run_DIGEST_FIXED_ID11215.ipynb` |
| Primary final-test notebook | `AMD23_Scenario_B_Final_Test_Evaluation_DIGEST_FIXED_ID11215(1).ipynb` | `notebooks/AMD23_Scenario_B_Final_Test_Evaluation_DIGEST_FIXED_ID11215.ipynb` |
| Secondary six-model notebook | `AMD23_Scenario_B_Secondary_6_Models_Seed42_ID11215(1).ipynb` | `notebooks/AMD23_Scenario_B_Secondary_6_Models_Seed42_ID11215.ipynb` |
| Original split archive | `AMD23_Skenario_B_Notebook_Manifest_ID11215.zip` | `dataset_preparation/` |
| Original split notebook | `AMD23_Skenario_B_Split_Manifest_ID11215.ipynb` | `dataset_preparation/AMD23_Skenario_B_Split_Manifest_ID11215.ipynb` |
| Original split Python source | `amd23_split_manifest.py` | `dataset_preparation/amd23_split_manifest.py` |
| Master split manifest | `split_manifest_v1.csv` | `data/manifest/split_manifest_v1.csv` |
| Partition manifests | Author-supplied `train_manifest.csv`, `validation_manifest.csv`, and `test_manifest.csv` | `data/manifest/` |
| Secondary held-out archive | `FINAL_HELD_OUT_TEST-20261110T134320Z-1-001(1).zip` | `data/secondary_original/` (prediction and statistical files) |

## Key source digests

- Original primary experiment digest (reported): `428dc3f6162ecd575d4ddd3419da6de3fe2b4acc48c314e9d884f3c9bc72ba01`.
- Canonical master manifest SHA-256: `ef3bca3c4493bf02562c24addfa06a8888e193370edbdfa3eabb6e5b08600659`.
- Primary runner SHA-256: `1c76083ea01f5eddb8122f8bded9b07ab2b3a1cbbb6144460f8daa6b7479a6eb`.
- Primary per-image prediction CSV SHA-256: `5fa5615d60a366adfeaeade18a11e2a5ed25e1fb42b2eb34319e975ab855e225`.

The four manifest hashes, recovered splitter-source hashes, and original splitter-notebook hash are listed in `metadata/SHA256SUMS.txt`. The secondary notebook preserves its historical final-test gate and is accompanied by the original sample-level predictions. The repository's statistical scripts recompute the reported evaluation statistics from those archived predictions; the original training workflows remain available in the notebooks for execution with AMDNet23 and a compatible GPU environment.
