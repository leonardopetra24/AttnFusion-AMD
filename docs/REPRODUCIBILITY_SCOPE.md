# Reproducibility scope

## Materials included in the repository

1. Original dataset split-generation Python source and Google Colab notebook, together with a fixed-manifest image-preparation utility.
2. Canonical 1,994-row master manifest and the author-supplied training, validation, and internal-test manifests.
3. Primary training and final-test notebooks and the secondary six-model notebook.
4. Primary sample-level predictions: five configurations × three seeds × 299 test images = 4,485 records.
5. Secondary sample-level predictions: six models × seed 42 × 299 test images = 1,794 records.
6. Scripts and outputs for performance metrics, confusion matrices, exact McNemar tests with Holm correction, and paired-bootstrap analyses.

## Analyses reproducible from the archived predictions

The included statistical scripts recompute the reported primary and secondary evaluation statistics from the sample-level prediction records. The primary analysis uses the three-seed evaluation; the secondary architecture comparison uses seed 42 and is exploratory. The scripts do not retrain neural networks or regenerate model checkpoints.

## Inputs required for a new training run

The raw AMDNet23 fundus images must be obtained from the dataset provider. The training notebooks use the fixed manifests, an image directory prepared according to `split_relative_path`, and a compatible Python/PyTorch environment with GPU support. The original notebooks preserve the study's training workflows; local or Colab paths may need to be adapted for the execution environment.

Historical checkpoint binaries and raw image files are not duplicated in this repository. A new training run therefore requires the external dataset and compute environment and is distinct from recomputing the archived statistical results.

## Experimental interpretation and limitations

- The experimental partition is image-level and class-stratified.
- The available manifest does not establish patient/eye-level independence or near-duplicate separation.
- The 299-image test partition is an internal held-out image-level test, not an independent external cohort.
- The primary comparison uses three training seeds.
- The six-model secondary comparison is post hoc, exploratory, and uses seed 42.

These boundaries distinguish the analyses that can be recomputed from the published repository contents from the external inputs required for a new image-to-checkpoint training run.
