# Environment provenance

## Historically recorded, not independently restored

The saved notebook outputs record Python 3.13.16 (secondary), torch 2.14.1+cu130, torchvision 0.29.1+cu130 (secondary), CUDA build cu130, Google Colab and Tesla T4. These are transcribed observations from the archived notebooks and technical verification records, not a complete lock or a claim that the wheels can currently be installed. Full pip/driver/runtime locks are absent. Primary cuDNN benchmark=True; secondary benchmark=False. Bitwise replay is not guaranteed.

## Locally verified environments

- Statistical runtime: NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0 (`requirements-tested.txt`).
- Architecture runtime: torch 2.10.0+cpu, torchvision 0.25.0+cpu, Pillow 12.3.0, no CUDA. CPU, random weights, synthetic zero tensor. `requirements-architecture-tested.txt` describes these versions; install the CPU torch/torchvision pair separately using the PyTorch installation selector/CPU wheel index.
- New GPU replay dependencies: `requirements-training.txt`. Install a compatible CUDA-enabled PyTorch/torchvision pair for the platform first, then install the remaining requirements. The version ranges are proposed for new execution, not historical or GPU-tested pins. The original model definitions and pretrained weight enums are retained. Pretrained weight download, sufficient GPU RAM and disk space are required. Use the same Tesla T4 runtime configuration for primary and secondary if undertaking both new replays.

The launchers bind the new run root to the staged train/validation hashes, runtime versions, GPU name and launcher hash. They refuse an unrelated run root. This is an operational guard, not a full machine environment lock or protection against intentional edits. The primary storage patch still uses the original writable `/content/amd23_verified_checkpoint_stage` path (Colab); the secondary wrapper uses a per-run directory under the system temporary directory. Check disk capacity for weights, optimizer states and mirrors before starting. No end-to-end GPU replay has been executed.
