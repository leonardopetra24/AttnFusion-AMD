# Remaining scope limits / omitted historical artifacts

The 2026-12 author uploads resolved **all three** previously missing artifact
categories required to verify the recorded results:

1. Primary training and final-test notebooks plus secondary training/final-test notebook: **INCLUDED** (`notebooks/`).
2. Byte-exact original master split manifest for all 1,994 images: **INCLUDED** (`data/manifest/split_manifest_v1.csv`; raw SHA-256 locked).
3. Six-model × 299 sample-level secondary predictions: **INCLUDED** (`data/secondary_original/secondary_predictions_1794.csv`).

**Still NOT included / NOT validated:**

- The underlying 1,994 retinal fundus images from the public AMDNet23 dataset
  (source Mendeley DOI `10.17632/yj35kjgrv3.1`), and images exported into the
  Scenario B split directory.
- Original partition-specific `train_manifest.csv`, `validation_manifest.csv`,
  `test_manifest.csv` required by the secondary notebook (can be derived for
  convenience, but reconstructed byte strings cannot be presented as original).
- Saved selected checkpoints for the 15 primary and six secondary training runs,
  epoch logs and all historical runtime/experiment-lock files; original SHA-256
  hashes in JSON are not a substitute for the actual checkpoint bytes.
- Historical exact GPU/CUDA/PyTorch dependencies needed to reproduce the same
  model training run; bitwise CUDA determinism was not enabled.
- Independent patient/eye identity metadata or external clinical cohort.
- Permission/authorization from all authors and approved software/data license.

**Validated scope:** sample-level original primary + secondary predictions ->
reported numbers, confusion counts, McNemar–Holm, bootstrap confidence intervals,
plus original split manifest byte identity. The locked runner code is present,
but a full image-to-checkpoint replay has **not** been run.

## C3 update

Derived companion manifests and a staging utility are now included; the originals remain missing. A CPU smoke test passed for all 11 architectures. New GPU launchers are included, but GPU training, historical weights, real image staging, and manuscript cross-audit remain unverified. See `REPRODUCIBILITY_SCOPE.md`.
