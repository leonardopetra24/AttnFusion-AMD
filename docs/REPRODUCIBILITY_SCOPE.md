# Reproducibility scope

## Included and verified

1. Original dataset split-generation Python source and Google Colab notebook, plus a fixed-manifest image-preparation utility.
2. Canonical 1,994-row master manifest and author-supplied training, validation, and test manifests.
3. Deterministic split assignments verified against the inventory recorded in the canonical master manifest, with zero mismatches across all 1,994 records. The raw image tree can be staged from the locked manifest without generating a new split.
4. Primary training and final-test notebooks and the secondary six-model notebook.
5. Primary sample-level predictions: 5 configurations × 3 seeds × 299 images = 4,485 records.
6. Secondary sample-level predictions: 6 models × seed 42 × 299 images = 1,794 records.
7. Recomputed metrics, confusion matrices, exact McNemar tests with Holm correction, and paired bootstrap results.

## Execution inputs

The raw AMDNet23 fundus image files are obtained from the dataset provider. A compatible Python/PyTorch/torchvision environment and GPU are used for model training. The repository preserves the original training workflows and the archived sample-level predictions used for the reported statistical reproduction. Historical checkpoint binaries and raw image files are not duplicated in this repository.

## Scientific interpretation

- The experimental partition is image-level and class-stratified.
- Patient/eye-level independence and near-duplicate separation are not established by the available manifest.
- The 299-image test partition is an internal held-out image-level test, not an independent external cohort.
- The primary comparison uses three training seeds.
- The six-model secondary comparison is post hoc, exploratory, and uses seed 42.
- The evaluation scripts recompute reported statistics from archived sample-level predictions; they do not regenerate neural-network weights.

These scope statements define exactly which artifacts and results can be reproduced from the repository and which external inputs are used by the original training workflows.
