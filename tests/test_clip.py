"""CLIP comparison, with stand-in encoders so the test needs no download."""

import numpy as np
import pandas as pd

from minifig import config
from minifig.clip_baseline import PROMPT, run, write_reports


def test_zero_shot_scores_and_held_out_themes(tmp_path):
    old = config.ROOT
    config.set_root(tmp_path)
    try:
        table = pd.DataFrame(
            {
                "image": [f"{i}.png" for i in range(8)],
                "category": ["Castle", "Castle", "Star Wars", "Star Wars", "Other theme", "Other theme", "x", "x"],
                "theme": ["Castle", "Castle", "Star Wars", "Star Wars", "Ninjago", "Ninjago", "LOTR", "LOTR"],
                "label": [0, 0, 1, 1, 2, 2, -1, -1],
                "split": ["test"] * 6 + ["unknown"] * 2,
            }
        )
        # Each photo "looks like" its true theme, the second Castle photo like Star Wars.
        seen_as = ["Castle", "Star Wars", "Star Wars", "Star Wars", "-", "-", "LOTR", "LOTR"]
        looks_like = dict(zip(table["image"], seen_as))
        vocab = sorted(set(table["theme"]))

        def onehot(theme):
            v = np.zeros(len(vocab) + 1)
            v[vocab.index(theme) if theme in vocab else -1] = 1
            return v

        def images(paths):
            return np.array([onehot(looks_like[p.name]) for p in paths])

        def texts(prompts):
            return np.array([onehot(next(t for t in vocab if PROMPT.format(t) == s)) for s in prompts])

        out = run(images, texts, table)
        assert out["named_themes"]["n"] == 4  # Other theme photos are left out
        assert out["named_themes"]["accuracy"] == 0.75
        assert out["held_out_themes"]["top1_accuracy"] == 1.0
        assert out["held_out_themes"]["candidates"] == 4
        assert "LOTR" in write_reports(out)
        assert (tmp_path / "reports" / "clip.json").exists()
    finally:
        config.set_root(old)
