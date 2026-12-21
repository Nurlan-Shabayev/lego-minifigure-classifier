Test split: 1616 images, group split.

| Model | Valid macro F1 | Test accuracy | Test macro F1 | Balanced accuracy | Top-3 accuracy |
|---|---|---|---|---|---|
| convnext_tiny_finetune (served) | 0.909 | 0.918 | 0.891 | 0.891 | 0.980 |
| resnet18_finetune | 0.886 | 0.910 | 0.885 | 0.885 | 0.980 |
| resnet18_probe | 0.684 | 0.759 | 0.696 | 0.696 | 0.937 |
| baseline: most common theme | | 0.311 | 0.047 | 0.100 | 0.541 |

Per theme, served model (convnext_tiny_finetune):

| Theme | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| Friends | 0.98 | 0.98 | 0.98 | 127 |
| DUPLO | 0.97 | 0.99 | 0.98 | 141 |
| Castle | 0.96 | 0.95 | 0.95 | 78 |
| NINJAGO | 0.95 | 0.93 | 0.94 | 135 |
| Star Wars | 0.95 | 0.93 | 0.94 | 214 |
| Town | 0.93 | 0.95 | 0.94 | 503 |
| Super Heroes | 0.91 | 0.85 | 0.88 | 158 |
| Harry Potter | 0.81 | 0.96 | 0.87 | 91 |
| Collectible Minifigures | 0.82 | 0.77 | 0.80 | 115 |
| Holiday & Event | 0.63 | 0.59 | 0.61 | 54 |
