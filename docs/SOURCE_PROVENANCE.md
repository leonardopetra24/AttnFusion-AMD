# Source evidence and digest verification

All uploaded originals were copied **without changing their bytes**.

| Item | Source author upload | Archive location |
| --- | --- | --- |
| Primary prediction CSV (4,485 rows) | `AMD23_AttnFusion_ID11215_Reproducibility_Internal_Prepublication_20261124.zip` | `data/primary_original/test_predictions_all_models.csv` |
| Primary original notebook | `AMD23_Scenario_B_Unattended_15_Run_DIGEST_FIXED_ID11215(1).ipynb` | `notebooks/AMD23_Scenario_B_Unattended_15_Run_DIGEST_FIXED_ID11215.ipynb` |
| Final-test original notebook | `AMD23_Scenario_B_Final_Test_Evaluation_DIGEST_FIXED_ID11215(1).ipynb` | `notebooks/AMD23_Scenario_B_Final_Test_Evaluation_DIGEST_FIXED_ID11215.ipynb` |
| Secondary original notebook | `AMD23_Scenario_B_Secondary_6_Models_Seed42_ID11215(1).ipynb` | `notebooks/AMD23_Scenario_B_Secondary_6_Models_Seed42_ID11215.ipynb` |
| Master split | `split_manifest_v1.csv` | `data/manifest/split_manifest_v1.csv` |
| Secondary held-out original archive | `FINAL_HELD_OUT_TEST-20261110T134320Z-1-001(1).zip` | `data/secondary_original/` (10 original files) |

Original primary experiment digest (reported): `428dc3f6162ecd575d4ddd3419da6de3fe2b4acc48c314e9d884f3c9bc72ba01`.  
Original **master manifest raw SHA-256 verified**: `ef3bca3c4493bf02562c24addfa06a8888e193370edbdfa3eabb6e5b08600659`.  
Original **primary runner SHA-256 verified from both notebooks**: `1c76083ea01f5eddb8122f8bded9b07ab2b3a1cbbb6144460f8daa6b7479a6eb`.  
Primary per-image CSV SHA-256: `5fa5615d60a366adfeaeade18a11e2a5ed25e1fb42b2eb34319e975ab855e225`.  

Note: the secondary original Jupyter notebook documents an explicitly unlocked
final-test stage in the saved historical executed copy. It must not be used
to tune the recorded result; a separate exploratory analysis is retained.
Only the locked evaluation stats were executed for this archive audit; GPU
training was **not** rerun.

## Derived reproduction utilities and documentation

Additional utilities, derived manifests, tests, and documentation are separate from archived research artifacts. `metadata/C3_SHA256SUMS.txt` retains its original filename for compatibility and records checksums of the supplemental files, including the updated documentation. `metadata/SHA256SUMS.txt` remains unchanged.
