# Architecture verification

Run `python code/verify_architectures.py` with the CPU architecture dependencies installed. It verifies the secondary notebook SHA-256, extracts the original model-definition cells, uses the unmodified primary runner and instantiates models one at a time, without pretrained downloads. The check compares trainable parameter counts and confirms a finite `(1,4)` output for a synthetic `1x3x224x224` tensor.

| Model | Trainable parameters | Recorded local check |
|---|---:|---|
| EfficientNet-B0 | 4,012,672 | PASS |
| ConvNeXt-Tiny | 27,823,204 | PASS |
| Static feature fusion | 31,834,336 | PASS |
| Independent CBAM | 32,113,060 | PASS |
| AttnFusion-AMD | 36,030,690 | PASS |
| ResNet50 | 23,516,228 | PASS |
| VGG16 | 134,276,932 | PASS |
| ViT-B/16 | 85,801,732 | PASS |
| EfficientNet-B6 | 40,744,924 | PASS |
| EfficientNet-B7 | 63,797,204 | PASS |
| Matched CNN–LSTM | 16,550,052 | PASS |

This is an architecture executability test, not trained inference, model accuracy, performance benchmarking or validation of CUDA training. See `audit_logs/architecture.log`.
