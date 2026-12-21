"""Image loading and transforms. Training and serving share eval_transform."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from minifig import config


def load_image(path: str | Path) -> Image.Image:
    """Open as RGB. Transparent pixels become white, like the catalogue background."""
    image = Image.open(path)
    if image.mode in ("RGBA", "LA", "P"):
        image = image.convert("RGBA")
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, image)
    return image.convert("RGB")


class PadToSquare:
    """Pad with white instead of stretching. Minifigs are tall and thin."""

    def __call__(self, image: Image.Image) -> Image.Image:
        w, h = image.size
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), (255, 255, 255))
        canvas.paste(image, ((side - w) // 2, (side - h) // 2))
        return canvas


def train_transform(size: int = config.IMAGE_SIZE) -> transforms.Compose:
    return transforms.Compose(
        [
            PadToSquare(),
            transforms.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
        ]
    )


def eval_transform(size: int = config.IMAGE_SIZE) -> transforms.Compose:
    return transforms.Compose(
        [
            PadToSquare(),
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
        ]
    )


def denormalize(x: torch.Tensor) -> torch.Tensor:
    """Undo Normalize so a tensor can be shown with imshow."""
    mean = torch.tensor(config.IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(config.IMAGENET_STD).view(3, 1, 1)
    return (x.cpu() * std + mean).clamp(0, 1)


class MinifigDataset(Dataset):
    def __init__(self, table: pd.DataFrame, transform, root: Path | None = None):
        root = root or config.RAW_DIR
        self.paths = [root / p for p in table["image"]]
        self.labels = table["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        return self.transform(load_image(self.paths[idx])), self.labels[idx]
