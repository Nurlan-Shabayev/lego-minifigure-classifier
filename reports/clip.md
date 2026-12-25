# Zero-shot CLIP

Model openai/clip-vit-base-patch32, prompt "a photo of a LEGO <theme> minifigure", no training on these photos.

Named themes (1615 test photos): accuracy 0.490, macro F1 0.447, top-3 0.812.

Held-out themes (524 photos, choosing among all 118 themes): top-1 0.097, top-5 0.265.

| Held-out theme | Photos | CLIP top-1 |
|---|---|---|
| Adventurers | 51 | 0.00 |
| Agents | 32 | 0.00 |
| Avatar | 27 | 0.37 |
| FreeStyle | 15 | 0.07 |
| Ghostbusters | 16 | 0.25 |
| Monster Fighters | 22 | 0.00 |
| Space | 209 | 0.15 |
| The Hobbit and The Lord of the Rings | 152 | 0.03 |
