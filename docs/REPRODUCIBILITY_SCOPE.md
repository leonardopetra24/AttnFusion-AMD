# Reproducibility scope and checkpoint provenance

| Scope | Verification coverage |
|---|---|
| Frozen predictions to evaluation and statistics (6,279 prediction rows on 299 test images) | Executed; PASS |
| Original master manifest and notebook/runner SHA-256 | Executed; PASS (44 archived checksums) |
| Deterministic companion manifest derivation | Executed; PASS; derived, not original |
| Architecture forward pass (all 11) | Executed; PASS; CPU with random weights |
| Dataset staging/identity guards | Tested with synthetic filesystem fixtures, not retinal images |
| Secondary sample-ID attachment and adapted pairing | Tested with metadata and temporary prediction fixtures, not new model predictions |
| New primary/secondary GPU launchers | Implemented; syntax and selected guards tested; not end-to-end GPU tested |
| Historical checkpoint validation | Audit utility provided; historical files not available; synthetic fixture tests only |
| Image-to-model inference and end-to-end training | Not executed |
| Final manuscript cross-check | Not performed in the recorded technical verification |

The reconstructed historical primary digest matched the archived digest; the original sources are preserved. The historical secondary digest remains unverified because three historical companion manifests and original lock are missing. New replays intentionally use separate roots, new operational provenance, and new secondary source identity. They are not evidence of reproduction of the original trained weights or reported accuracy.

## AttnFusion-AMD seed 42 historical checkpoint issue

The original training notebook records a `Best epoch and completion metadata disagree` error; subsequent cells report 15/15 complete. The archived evaluation lists epoch 17. The recorded predictions still reproduce the stored results; how the checkpoint mismatch was resolved remains unverified. Do not erase the traceback or regenerate historical metadata. The primary final marker also states that the original full dataset was previously used during architectural development, and patient overlap was not audited. Interpret the evaluation as internal image-level, not patient-disjoint or external clinical validation.

If the three original files are recovered, run this read-only audit against a local copy of the historical seed-42 folder (trusted own checkpoint only):

```bash
python tools/audit_primary_checkpoint.py --folder /path/to/runs/attnfusion_amd/seed_42
```

The tool uses weights-only loading, checks model/seed/digest, completion and epoch history, replays the primary minimum-validation-loss rule (`1e-12` improvement threshold, patience 5, max 50), and records hashes. It does not prove that the checkpoint generated the stored predictions. Compare the actual lock and any recovery/mirror history; confirm epoch 17 and, where possible, reevaluate the trusted selected checkpoint against the corresponding historical image cohort. Never supply untrusted serialized checkpoints to historical training loaders (some use `weights_only=False`).
