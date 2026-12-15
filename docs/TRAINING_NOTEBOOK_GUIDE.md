# Original research notebooks and training code

The uploaded Jupyter notebooks contain the model definitions, training loop,
split verification, checkpoint loading and final-test calculations.
They were copied unchanged, with the original code exported separately in
`training/` to make it more discoverable.

1. Consult the primary training notebook first. It was written for a Google
   Colab GPU with Google Drive mounted, and uses predefined root directories.
2. The exact 1,994-row split manifest is in `data/manifest/`. Do **not**
   regenerate a new random split; place the original in the proper Scenario B
   dataset root, together with the corresponding images.
3. Primary train and evaluation notebooks both write identical runner source
   (verified SHA-256) and retain a recorded experiment lock.
4. The secondary notebook requires partition-specific manifest CSVs that were
   not supplied as originals. It trains six exploratory models only for seed 42,
   with final-test evaluation unlocked in the historical executed notebook.
5. Historical checkpoint SHA-256 hashes are reported in archived final-test
   JSON/CSV, but full model-weight files were not uploaded to this package.
6. If training is attempted again, use a *new* run/output directory unless
   the original environment and exact original lock are restored, and do not
   treat a new run as a faithful replay of existing manuscript numbers.

**IMPORTANT:** The source runner was reconstructed to the stated protocol and
has not been established to be the byte-identical code from the earliest
study-development notebooks. Neither reproducibility with a new GPU nor
bitwise-identical weights is guaranteed.

## Executing new experiments

Use the separate launchers described in [the training and evaluation guide](C3_REPLAY_GUIDE.md) for a new run; preserve original notebook bytes. The three derived manifest files in `data/derived_manifests/` are not the historical companion manifests.
