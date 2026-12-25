"""Load a trained model and classify images.

python -m minifig.predict path/to/figure.jpg [more.jpg ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from minifig import config
from minifig.dataset import eval_transform, load_image
from minifig.models import build_model

OTHER = "Other theme"


def load_calibration(name: str) -> dict:
    """Temperature and "Not sure" threshold from python -m minifig.stats, if they belong to this model."""
    if config.CALIBRATION_FILE.exists():
        cal = json.loads(config.CALIBRATION_FILE.read_text(encoding="utf-8"))
        if cal.get("model") == name:
            return cal
    return {}


class Predictor:
    def __init__(
        self,
        model: torch.nn.Module,
        labels: list[str],
        image_size: int,
        name: str = "",
        temperature: float = 1.0,
        threshold: float | None = None,
    ):
        self.model = model.eval()
        self.labels = labels
        self.transform = eval_transform(image_size)
        self.name = name
        self.temperature = temperature
        self.threshold = threshold

    @classmethod
    def load(cls, path: str | Path | None = None) -> Predictor:
        path = Path(path or config.MODEL_FILE)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        model = build_model(cfg["arch"], len(ckpt["labels"]), pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        name = cfg.get("name", "")
        cal = load_calibration(name)
        return cls(model, ckpt["labels"], cfg["image_size"], name, cal.get("temperature", 1.0), cal.get("threshold"))

    @torch.no_grad()
    def probabilities(self, images: list[Image.Image]) -> torch.Tensor:
        batch = torch.stack([self.transform(img.convert("RGB")) for img in images])
        return (self.model(batch) / self.temperature).softmax(1)

    def verdict(self, probs: dict[str, float]) -> str:
        """What the demo says: a theme, "Not one of my themes", or "Not sure"."""
        best = max(probs, key=probs.get)
        if best == OTHER:
            return "Not one of my named themes"
        named = max(v for k, v in probs.items() if k != OTHER)
        if self.threshold is not None and named < self.threshold:
            return f"Not sure, closest: {best}"
        return best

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
        probs = dict(predictor.predict(path, len(predictor.labels)))
        guesses = ", ".join(f"{label} {prob:.0%}" for label, prob in list(probs.items())[: a.top])
        print(f"{path.name}: {predictor.verdict(probs)} ({guesses})")


if __name__ == "__main__":
    main()
