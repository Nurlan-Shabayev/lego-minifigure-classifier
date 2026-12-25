"""Fake metadata and images with the real schema, to test the pipeline without downloads.

python -m minifig.synthetic
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from PIL import Image, ImageDraw

from minifig import config

THEMES = [
    "Town",
    "Star Wars",
    "Super Heroes",
    "DUPLO",
    "NINJAGO",
    "Friends",
    "Collectible Minifigures",
    "Harry Potter",
    "Castle",
    "Holiday & Event",
    "Space",
    "Pirates",
    "The Lord of the Rings",
    "Minecraft",
    "Disney",
    "Speed Champions",
    "Ideas",
]
COLORS = [
    (200, 40, 40),
    (40, 160, 60),
    (40, 70, 200),
    (230, 190, 30),
    (150, 50, 180),
    (240, 120, 160),
    (30, 170, 170),
    (110, 70, 30),
    (120, 120, 120),
    (250, 130, 20),
    (20, 20, 20),
    (90, 200, 120),
    (200, 160, 220),
    (60, 120, 40),
    (230, 60, 120),
    (100, 100, 200),
    (180, 180, 60),
]


def _draw(theme: int, rng: np.random.Generator) -> Image.Image:
    w, h = int(rng.integers(50, 70)), int(rng.integers(80, 110))
    img = Image.new("RGBA", (w, h), (255, 255, 255, 0 if theme % 3 == 0 else 255))
    d = ImageDraw.Draw(img)
    jitter = rng.integers(-25, 25, 3)
    color = tuple(int(np.clip(c + j, 0, 255)) for c, j in zip(COLORS[theme], jitter)) + (255,)
    x0, y0 = int(rng.integers(3, 12)), int(rng.integers(5, 20))
    x1, y1 = w - int(rng.integers(3, 12)), h - int(rng.integers(5, 20))
    shape = theme % 4
    if shape == 0:
        d.ellipse((x0, y0, x1, y1), fill=color)
    elif shape == 1:
        d.rectangle((x0, y0, x1, y1), fill=color)
    elif shape == 2:
        d.polygon([(w // 2, y0), (x0, y1), (x1, y1)], fill=color)
    else:
        d.rectangle((x0, y0, x1, (y0 + y1) // 2), fill=color)
        d.ellipse((x0, (y0 + y1) // 2, x1, y1), fill=color)
    return img


def make(n_largest: int = 40, seed: int = 0) -> int:
    rng = np.random.default_rng(seed)
    config.IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    rows, next_id = [], 1
    for t, theme in enumerate(THEMES):
        n = max(8, n_largest - 3 * t)
        k = 0
        while k < n:
            variants = 2 if rng.random() < 0.3 else 1
            base = f"syn{t:02d}{k:03d}"
            for v in range(variants):
                number = base + ("a" if v else "")
                ext = "png" if t % 3 == 0 else "jpg"
                rel = f"images/{number.upper()}.{ext}"
                img = _draw(t, rng)
                out = config.RAW_DIR / rel
                img.save(out) if ext == "png" else img.convert("RGB").save(out, quality=90)
                rows.append(
                    {
                        "id": next_id,
                        "name": f"{theme} - figure {number}",
                        "link": f"/minifigs/{number}",
                        "year": int(rng.integers(1978, 2025)),
                        "img_url": f"https://example.org/{number}.{ext}",
                        "minifig_number": number.upper(),
                        "category": theme,
                        "subcategory": "General",
                        "year_released": "2020",
                        "set_id": "1 set",
                        "current_value_new": "Not known",
                        "current_value_used": "Not known",
                        "character_name": None,
                        "img_local_path": rel,
                        "themes": theme,
                    }
                )
                next_id += 1
                k += 1
    rows.append(rows[0] | {"id": next_id, "img_local_path": None})
    rows.append(rows[0] | {"id": next_id + 1, "img_local_path": "images/MISSING.jpg"})
    config.METADATA_FILE.write_text(json.dumps(rows), encoding="utf-8")
    print(f"synthetic: {len(rows)} rows, {len(THEMES)} themes in {config.RAW_DIR}")
    return len(rows)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=40, help="images in the largest theme")
    make(p.parse_args(argv).n)


if __name__ == "__main__":
    main()
