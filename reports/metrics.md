Test split: 2044 images, group split, classes: Castle, Collectible Minifigures, DUPLO, Friends, Harry Potter, Holiday & Event, NINJAGO, Star Wars, Super Heroes, Town, Other theme.

| Model | Valid macro F1 | Test accuracy | Test macro F1 | Balanced accuracy | Top-3 accuracy | Named-theme accuracy | Other recall |
|---|---|---|---|---|---|---|---|
| convnext_tiny_finetune_seed1 (served) | 0.840 | 0.855 | 0.836 | 0.833 | 0.950 | 0.885 | 0.741 |
| convnext_tiny_finetune_seed2 | 0.834 | 0.854 | 0.837 | 0.842 | 0.954 | 0.889 | 0.720 |
| convnext_tiny_finetune | 0.828 | 0.840 | 0.822 | 0.838 | 0.958 | 0.871 | 0.723 |
| resnet18_finetune | 0.813 | 0.838 | 0.817 | 0.818 | 0.959 | 0.867 | 0.730 |
| resnet18_probe | 0.601 | 0.648 | 0.606 | 0.644 | 0.900 | 0.740 | 0.301 |
| baseline: most common class | | 0.246 | 0.036 | 0.091 | 0.560 | 0.311 | 0.000 |

Held-out themes (524 photos, never seen in training): the served model calls 38.7% of them Other theme.

Per theme, served model (convnext_tiny_finetune_seed1):

| Theme | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| DUPLO | 0.97 | 0.99 | 0.98 | 141 |
| Friends | 0.93 | 0.99 | 0.96 | 127 |
| Star Wars | 0.92 | 0.92 | 0.92 | 213 |
| Town | 0.85 | 0.93 | 0.89 | 503 |
| Castle | 0.88 | 0.90 | 0.89 | 78 |
| Super Heroes | 0.91 | 0.84 | 0.87 | 159 |
| NINJAGO | 0.85 | 0.87 | 0.86 | 134 |
| Harry Potter | 0.81 | 0.90 | 0.85 | 91 |
| Other theme | 0.79 | 0.74 | 0.77 | 429 |
| Collectible Minifigures | 0.74 | 0.63 | 0.69 | 115 |
| Holiday & Event | 0.62 | 0.44 | 0.52 | 54 |
