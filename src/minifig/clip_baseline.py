"""Zero-shot CLIP: how far a general model gets with no training on these photos.

    pip install -e ".[clip]"
    python -m minifig.clip_baseline            # writes reports/clip.json and reports/clip.md

Each photo is matched to the prompt "a photo of a LEGO {theme} minifigure".

- Named themes: CLIP picks among the same named themes as the fine-tuned
  model, on the same test photos.
- Held-out themes: CLIP picks among every theme in the data. The fine-tuned
  model cannot name these at all, so this shows what a text-image model
  adds for themes it was never trained on.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from minifig import config
from minifig.dataset import PadToSquare, load_image

MODEL_ID = "openai/clip-vit-base-patch32"
PROMPT = "a photo of a LEGO {} minifigure"
OTHER = "Other theme"

Encoder = Callable[[list], np.ndarray]


def load_clip(model_id: str = MODEL_ID, batch_size: int = 32) -> tuple[Encoder, Encoder]:
    """Image and text encoders that return L2-normalised embeddings."""
    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(model_id).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_id)
    pad = PadToSquare()

    def as_tensor(features):
        # transformers 4 returns the projected embeddings, transformers 5 an output object holding them
        return features if isinstance(features, torch.Tensor) else features.pooler_output

    @torch.no_grad()
    def images(paths: list) -> np.ndarray:
        out = []
        for i in range(0, len(paths), batch_size):
            batch = [pad(load_image(p)) for p in paths[i : i + batch_size]]
            x = processor(images=batch, return_tensors="pt").to(device)
            out.append(torch.nn.functional.normalize(as_tensor(model.get_image_features(**x)), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, model.config.projection_dim))

    @torch.no_grad()
    def texts(prompts: list[str]) -> np.ndarray:
        x = processor(text=prompts, return_tensors="pt", padding=True).to(device)
        return torch.nn.functional.normalize(as_tensor(model.get_text_features(**x)), dim=-1).cpu().numpy()

    return images, texts


def zero_shot(image_emb: np.ndarray, text_emb: np.ndarray) -> np.ndarray:
    """Similarity of every photo to every prompt."""
    return image_emb @ text_emb.T


def top_k_hit(scores: np.ndarray, truth: np.ndarray, k: int) -> float:
    top = np.argsort(-scores, axis=1)[:, :k]
    return float(np.mean([t in row for t, row in zip(truth, top)]))


def run(encode_images: Encoder, encode_texts: Encoder, table: pd.DataFrame | None = None) -> dict:
    table = pd.read_csv(config.SPLITS_FILE) if table is None else table
    theme_col = "theme" if "theme" in table else "category"
    named = sorted(c for c in table.loc[table.label >= 0, "category"].unique() if c != OTHER)

    test = table[(table.split == "test") & table.category.isin(named)]
    img = encode_images([config.RAW_DIR / p for p in test["image"]])
    scores = zero_shot(img, encode_texts([PROMPT.format(t) for t in named]))
    truth = test["category"].map({t: i for i, t in enumerate(named)}).to_numpy()
    pred = scores.argmax(1)
    out = {
        "model": MODEL_ID,
        "prompt": PROMPT,
        "named_themes": {
            "n": int(len(test)),
            "accuracy": float(np.mean(pred == truth)),
            "macro_f1": float(f1_score(truth, pred, labels=range(len(named)), average="macro", zero_division=0)),
            "top3_accuracy": top_k_hit(scores, truth, 3),
        },
    }

    unknown = table[table.split == "unknown"]
    if len(unknown):
        every = sorted(table[theme_col].dropna().unique())
        img_u = encode_images([config.RAW_DIR / p for p in unknown["image"]])
        scores_u = zero_shot(img_u, encode_texts([PROMPT.format(t) for t in every]))
        truth_u = unknown[theme_col].map({t: i for i, t in enumerate(every)}).to_numpy()
        per_theme = {}
        for theme in sorted(unknown[theme_col].unique()):
            m = (unknown[theme_col] == theme).to_numpy()
            per_theme[theme] = {"n": int(m.sum()), "top1": float(np.mean(scores_u[m].argmax(1) == truth_u[m]))}
        out["held_out_themes"] = {
            "n": int(len(unknown)),
            "candidates": len(every),
            "top1_accuracy": float(np.mean(scores_u.argmax(1) == truth_u)),
            "top5_accuracy": top_k_hit(scores_u, truth_u, 5),
            "per_theme": per_theme,
        }
    return out


def write_reports(out: dict) -> str:
    n = out["named_themes"]
    lines = [
        "# Zero-shot CLIP",
        "",
        f'Model {out["model"]}, prompt "{out["prompt"].format("<theme>")}", no training on these photos.',
        "",
        f"Named themes ({n['n']} test photos): accuracy {n['accuracy']:.3f}, macro F1 {n['macro_f1']:.3f}, "
        f"top-3 {n['top3_accuracy']:.3f}.",
    ]
    h = out.get("held_out_themes")
    if h:
        lines += [
            "",
            f"Held-out themes ({h['n']} photos, choosing among all {h['candidates']} themes): "
            f"top-1 {h['top1_accuracy']:.3f}, top-5 {h['top5_accuracy']:.3f}.",
            "",
            "| Held-out theme | Photos | CLIP top-1 |",
            "|---|---|---|",
        ]
        lines += [f"| {t} | {r['n']} | {r['top1']:.2f} |" for t, r in h["per_theme"].items()]
    text = "\n".join(lines) + "\n"
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORT_DIR / "clip.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (config.REPORT_DIR / "clip.md").write_text(text, encoding="utf-8")
    return text


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-id", default=MODEL_ID)
    a = p.parse_args(argv)
    images, texts = load_clip(a.model_id)
    out = run(images, texts)
    out["model"] = a.model_id
    print(write_reports(out))


if __name__ == "__main__":
    main()
