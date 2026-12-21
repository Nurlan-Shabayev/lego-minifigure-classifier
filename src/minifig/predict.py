"""Load a trained model and classify images.

python -m minifig.predict path/to/figure.jpg [more.jpg ...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from minifig import config
from minifig.dataset import eval_transform, load_image
from minifig.models import build_model


class Predictor:
    def __init__(self, model: torch.nn.Module, labels: list[str], image_size: int, name: str = ""):
        self.model = model.eval()
        self.labels = labels
        self.transform = eval_transform(image_size)
        self.name = name

    @classmethod
    def load(cls, path: str | Path | None = None) -> Predictor:
        path = Path(path or config.MODEL_FILE)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        model = build_model(cfg["arch"], len(ckpt["labels"]), pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        return cls(model, ckpt["labels"], cfg["image_size"], cfg.get("name", ""))

    @torch.no_grad()
    def probabilities(self, images: list[Image.Image]) -> torch.Tensor:
        batch = torch.stack([self.transform(img.convert("RGB")) for img in images])
        return self.model(batch).softmax(1)

    def predict(self, image: Image.Image | str | Path, top: int = 3) -> list[tuple[str, float]]:
        if not isinstance(image, Image.Image):
            image = load_image(image)
        probs = self.probabilities([image])[0]
        values, idx = probs.topk(min(top, len(self.labels)))
        return [(self.labels[i], float(v)) for v, i in zip(values, idx)]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--model", type=Path, default=None)
    p.add_argument("--top", type=int, default=3)
    a = p.parse_args(argv)
    predictor = Predictor.load(a.model)
    for path in a.images:
        guesses = ", ".join(f"{label} {prob:.0%}" for label, prob in predictor.predict(path, a.top))
        print(f"{path.name}: {guesses}")


if __name__ == "__main__":
    main()
