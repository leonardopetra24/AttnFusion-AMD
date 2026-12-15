# Training and evaluation guide for new experiments

**Scope:** Full GPU training has not been independently tested. The original three notebooks and runner remain unchanged, including their historical outputs. The new wrappers reuse the archived scientific protocol and adapt operational paths, lock handling, and test gates. Run in Colab/Linux with a CUDA GPU and sufficient storage; both primary and secondary should use the same Tesla T4 environment. Do not use the original notebook's unlocked test cells to launch a new experiment. Never load untrusted checkpoints.

First reproduce the archived evaluation (no dataset/GPU needed):

```bash
python -m pip install -r requirements.txt
python code/verify_checksums.py
python code/verify_c3.py
python code/reproduce_all.py
```

For new training, install GPU dependencies as described in `HISTORICAL_ENVIRONMENT.md`. Follow `DATASET_PREPARATION.md` to stage the fixed cohort. Example (replace paths; each root must be disjoint and outside the repository):

```bash
DATASET=/content/drive/MyDrive/AMD11215_C3_dataset
PRIMARY=/content/drive/MyDrive/AMD11215_C3_primary_NEW
SECONDARY=/content/drive/MyDrive/AMD11215_C3_secondary_NEW
python training/launch_training.py train --dataset "$DATASET" --run-root "$PRIMARY"
python training/launch_secondary.py train --dataset "$DATASET" --primary-root "$PRIMARY" --run-root "$SECONDARY"
```

Resume using the same commands, unchanged source/runtime, and the same new roots. The original primary safe-I/O patch reconciles local checkpoints/mirrors. The new launcher then requires strict completion checks for all 15 model/seed configurations. Secondary uses the original six-model seed-42 training cells, original T4 requirement and original lock/verification logic, but its source identity is now derived from the immutable notebook SHA plus the wrapper SHA. Primary cache copying is disabled to avoid stale size-only cache matches; images are read from verified staged paths. The secondary local staging path is isolated under the local temporary directory. These are operational changes for a new run, not scientific model changes. The wrappers do not train and evaluate in one command.

After both run plans are frozen, append test images if not initially staged, then explicitly request evaluation:

```bash
python training/launch_training.py evaluate --dataset "$DATASET" --run-root "$PRIMARY" --unlock-final-test
python training/launch_secondary.py evaluate --dataset "$DATASET" --primary-root "$PRIMARY" --run-root "$SECONDARY" --unlock-final-test
```

Primary evaluates only after strict checkpoint/model/seed/digest/epoch/loss verification for all 15, verifies the held-out exact file set and locks the test-byte hashes. Secondary requires six verified completions, the new primary run's strict checks and final report, the same staged test-byte hashes, and exact sample-ID/class/filename mapping before inference. It then compares against the **new primary** seed-42 predictions, not archived predictions. A historical guard requiring 97.66% was removed **only in the derived execution** because a new run is not guaranteed to achieve that value. The historical digest in the secondary final marker is replaced with the new primary digest. The original paired statistical method remains unchanged. New outputs must never overwrite or be represented as the manuscript's archived outputs.

The archive's historical notebooks are unchanged and remain the reference for the recorded experiment. Full GPU execution is not tested; if an incompatibility is encountered, record the error and adapt a new copy transparently rather than changing frozen evidence or forcing an existing lock. No concurrent runs sharing output roots are supported.

## Tests

```bash
python -m unittest discover -s tests -p 'test_c3.py' -v
python -m unittest discover -s tests -p 'test_secondary_mapping.py' -v
# With the torch/Pillow environment installed:
python -m unittest discover -s tests -p 'test_checkpoint_audit.py' -v
python code/verify_architectures.py
```

The filesystem tests use synthetic bytes (not retinal images). The sample-ID and pairing tests use metadata and temporary prediction fixtures, including an intentionally altered prediction solely to check that the new wrapper does not require the historical accuracy. No fixture results are included as research evidence. See `audit_logs/` for local execution output. GitHub Actions are configured for numerical and lightweight software tests. Consult the Actions tab for remote run outcomes.
