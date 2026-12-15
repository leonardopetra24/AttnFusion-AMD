# Availability of historical research artifacts

The repository includes the original three training/evaluation notebooks, the byte-exact master split manifest for 1,994 images, and the archived primary and secondary sample-level predictions. These resources support recalculation of the recorded evaluation metrics and statistical analyses.

The following historical materials are not included:

- The 1,994 source retinal images (available separately through AMDNet23 v1, DOI `10.17632/yj35kjgrv3.1`) and the historical staged image directories.
- Original partition-specific `train_manifest.csv`, `validation_manifest.csv`, and `test_manifest.csv` used by the secondary notebook. Derived counterparts are included for new experiments; their byte identity with the historical CSVs is not established.
- The selected checkpoints for 15 primary and six secondary configurations, complete epoch histories, and original runtime/experiment-lock files. Recorded checkpoint hashes do not substitute for checkpoint files.
- A complete historical GPU/CUDA/PyTorch environment lock; bitwise CUDA determinism was not enabled.
- Independent patient/eye identity metadata or an external clinical cohort.

The original runner is available, and all 11 architectures were checked on CPU using synthetic inputs. The new dataset staging utilities were tested using synthetic filesystem fixtures; full image-based inference and GPU training were not executed. See [reproducibility scope](REPRODUCIBILITY_SCOPE.md) and [environment provenance](HISTORICAL_ENVIRONMENT.md).
