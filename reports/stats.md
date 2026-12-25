# Statistics

Served model: convnext_tiny_finetune_seed1. Test photos: 2044, 2019 figure groups. Intervals: 95% group bootstrap, 2000 resamples.

| Model | Accuracy | Macro F1 | Named-theme accuracy |
|---|---|---|---|
| convnext_tiny_finetune_seed1 (served) | 0.855 (0.840 to 0.870) | 0.836 (0.817 to 0.853) | 0.885 (0.870 to 0.900) |
| convnext_tiny_finetune | 0.840 (0.823 to 0.855) | 0.822 (0.803 to 0.839) | 0.871 (0.854 to 0.887) |
| convnext_tiny_finetune_seed2 | 0.854 (0.838 to 0.869) | 0.837 (0.817 to 0.854) | 0.889 (0.874 to 0.904) |
| resnet18_finetune | 0.838 (0.821 to 0.853) | 0.817 (0.798 to 0.836) | 0.867 (0.851 to 0.883) |
| resnet18_probe | 0.648 (0.628 to 0.669) | 0.606 (0.583 to 0.629) | 0.740 (0.719 to 0.760) |

Exact McNemar tests against the served model (photos where only one of the two is right):

| Other run | Only served right | Only other right | p |
|---|---|---|---|
| convnext_tiny_finetune | 107 | 75 | 0.021 |
| convnext_tiny_finetune_seed2 | 64 | 61 | 0.858 |
| resnet18_finetune | 120 | 85 | 0.017 |
| resnet18_probe | 485 | 61 | <0.001 |

Over seeds (mean ± SD):

| Model | Runs | Accuracy | Macro F1 |
|---|---|---|---|
| convnext_tiny_finetune | 3 | 0.849 ± 0.009 | 0.832 ± 0.009 |

Calibration: temperature 0.83 fitted on the validation split. Expected calibration error on test 0.068 before, 0.025 after.

Held-out themes: 524 photos from themes never seen in training.

- AUROC, held-out vs named-theme test photos: 0.867
- 'Not sure' threshold, set on validation to keep 95.0% of named photos: 0.31
- Held-out photos flagged as Other theme or Not sure: 43.1% (called Other theme: 38.7%)
- Named-theme test photos kept: 93.8%, and 93.8% of those are right
