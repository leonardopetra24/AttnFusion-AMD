# AttnFusion-AMD — locked training notebooks and prediction-to-statistics reproduction

> **IEEE Latin America Transactions | Manuscript ID 11215.**  
> **Code and reproducibility resources for AttnFusion-AMD.**  
> The included scripts reproducibly verify the *reported evaluation outputs*,
> while training replay requires the separate AMDNet23 image dataset and a compatible
> GPU environment; historical trained inference additionally requires original checkpoints.
> **Do not claim fresh image-to-result training runs were completed for this repository.**

## Manuscript

**AttnFusion-AMD: Bidirectional Cross-Guided ConvNeXt-EfficientNet Fusion for Multiclass Ocular Disease Classification From Fundus Images**  
Authors: Sri Hartati, Leonardo Petra Refialy, Yasubumi Sakakibara, Anton Prabuwono, Abdul Karim, Afiahayati, Supanji Supanji, and Dyah Aruming Tyas.  
Submitted to IEEE Latin America Transactions, ID 11215. No journal DOI is claimed.

## What is in this package

| Reproduction tier | What is included | Tested here? |
| --- | --- | --- |
| Fixed class-stratified split | Exact 1,994-row `split_manifest_v1.csv`, original SHA-256 verified | **PASS** |
| Primary frozen predictions | 5 models × 3 seeds × 299 images = **4,485 predictions** | **PASS**: all metrics, 15 confusion matrices, 12 McNemar–Holm tests, 2,000 paired hierarchical bootstrap |
| Secondary frozen predictions | 6 models × seed 42 × 299 images = **1,794 predictions** | **PASS**: 6 confusion matrices, probabilities/metrics, paired b/c, six exact McNemar–Holm tests, 2,000 paired-image bootstrap intervals |
| Original notebook code | Primary training, primary final test and exploratory six-model secondary training | Archived byte-for-byte; runner SHA-256 verified, **not GPU-rerun** |
| Original source retinal images | Published separately as AMDNet23 (Mendeley Data v1, DOI `10.17632/yj35kjgrv3.1`) | **Not redistributed** |
| Model checkpoints and historical training environment | Not included | **Not verified / not supplied** |

**Scientific interpretation:** This is a fixed **internal, image-level** held-out test,
not a patient-disjoint or external clinical validation. Primary three-seed mean
accuracy is 96.99 ± 0.67%; seed-42 AttnFusion-AMD accuracy is 292/299 (97.66%).
Primary superiority over strong fusion controls was not established after Holm correction.
The six secondary comparisons are post hoc, single seed, and must not be generalized.

## Reproduce every reported numerical comparison from frozen predictions

Requires Python **3.10+** with dependencies in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python code/verify_checksums.py
python code/reproduce_all.py
```

The programs also verify byte-exact identity of all three notebooks and extracted model code, and check the immutable 1,994-row manifest, primary/secondary sample-ID
agreement, all 21 prediction-group confusion matrices, primary and secondary metrics,
exact McNemar tests, Holm correction and both bootstrap procedures using the
locked source random streams. Detailed outputs are saved in `reproduction_outputs/`
(ignored by Git). No Colab account, GPU, model weights, or fundus images are needed
for this *predictions-to-statistics* reproduction.

For a shorter diagnostic only (does **not** reproduce the bootstrap intervals):

```bash
python code/reproduce_primary.py --skip-bootstrap
```

## Training and model definitions (CPU architecture tested; GPU replay not tested)

- `notebooks/AMD23_Scenario_B_Unattended_15_Run_DIGEST_FIXED_ID11215.ipynb`: original 15-run primary training source, including the original checkpoint-storage reliability patch.
- `notebooks/AMD23_Scenario_B_Final_Test_Evaluation_DIGEST_FIXED_ID11215.ipynb`: separate original final holdout evaluation notebook.
- `notebooks/AMD23_Scenario_B_Secondary_6_Models_Seed42_ID11215.ipynb`: original six-model exploratory notebook.
- `training/amd23_scenario_b_runner.py`: extracted **unchanged** from both original primary notebooks; SHA-256 `1c76083ea01f5eddb8122f8bded9b07ab2b3a1cbbb6144460f8daa6b7479a6eb`.
- `training/amd23_scenario_b_safe_io.py`: storage-only patch extracted unchanged from the primary training notebook.

These original notebooks use fixed **Google Drive/Colab** paths, require all
1,994 image files and pretrained weights and/or GPU, and may require the
original run lock and companion partition-specific manifests for resume. The
full 1,994-row raw manifest is included but train/validation/test companion
manifest files and 15+6 selected model checkpoints are not included, and the original
complete environment lock remains unavailable (partial versions are documented). They **cannot simply be executed end to end** in this ZIP.
The primary runner is a recorded/reconstructed protocol and is not proven
line-for-line identical to earlier research-development source.
See `docs/MISSING_COMPONENTS.md` and `docs/TRAINING_NOTEBOOK_GUIDE.md`.

## C3 additions: new isolated replay and verification

The original 44 checksum-listed artifacts are unchanged. New C3 utilities derive companion manifests, stage the fixed cohort with exact path and byte-copy checks, verify all 11 architectures on CPU, and provide separate GPU training/evaluation launchers. **These launchers are not end-to-end GPU tested.** The original companion manifests and checkpoints remain unavailable. A read-only checkpoint audit utility is supplied for the unresolved historical AttnFusion-AMD seed-42 metadata mismatch; it has been tested only with synthetic checkpoint fixtures.

See [`docs/C3_REPLAY_GUIDE.md`](docs/C3_REPLAY_GUIDE.md), [`docs/DATASET_PREPARATION.md`](docs/DATASET_PREPARATION.md), [`docs/HISTORICAL_ENVIRONMENT.md`](docs/HISTORICAL_ENVIRONMENT.md) and [`docs/REPRODUCIBILITY_SCOPE.md`](docs/REPRODUCIBILITY_SCOPE.md). Run `python code/verify_c3.py` to check C3-added/updated files separately from the historical checksum list.

## Repository layout

| Path | Contents |
| --- | --- |
| `code/` | Reproduction and integrity verification scripts |
| `data/manifest/` | Byte-exact 1,994-image original split manifest |
| `data/primary_original/` | 4,485 original primary predictions and summary artifacts |
| `data/secondary_original/` | 1,794 original secondary predictions, six confusion matrices, paired tests and metadata |
| `notebooks/` | Three original author-uploaded Jupyter notebooks |
| `training/` | Digest-preserving extracted Python runner / I/O patch |
| `metadata/SHA256SUMS.txt` | SHA-256 for source code and original evidence |
| `docs/` | Permissions, provenance, limitations, publication checklist |
| `.github/workflows/verify.yml` | Automatic predictions-to-statistics verification |

Additional C3 paths: `data/derived_manifests/`, `tests/`, `audit_logs/`, `training/launch_training.py`, `training/launch_secondary.py`, `tools/prepare_dataset.py`, and `tools/audit_primary_checkpoint.py`.

## Publication and licensing

**Before making this GitHub repository public:** coauthors must approve public
release; audit CSV fields containing original fundus image filenames and
historical absolute Google Drive paths; confirm rights to distribute derived
predictions, executable notebooks and any third-party code; select a license.
No permission to redistribute AMDNet23 images is asserted. See
[`LICENSE_PENDING.md`](LICENSE_PENDING.md) and
[`docs/PUBLISHING_CHECKLIST.md`](docs/PUBLISHING_CHECKLIST.md).


