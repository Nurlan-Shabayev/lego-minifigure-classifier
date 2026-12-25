"""Grad-CAM: which parts of the photo pushed the model to its answer.

    python -m minifig.gradcam        # writes reports/figures/gradcam.png

Shows correct predictions (one per theme), the most confident mistakes, and
photos from the held-out themes. The heat map explains the predicted class.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

from minifig import config  # noqa: E402
from minifig.dataset import PadToSquare, load_image  # noqa: E402
from minifig.predict import Predictor  # noqa: E402

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7})


def target_layer(model: torch.nn.Module) -> torch.nn.Module:
    """The last convolutional block: layer4 in ResNets, the last stage in ConvNeXt and EfficientNet."""
    return model.layer4 if hasattr(model, "layer4") else model.features[-1]


def grad_cam(predictor: Predictor, image: Image.Image, class_index: int | None = None) -> tuple[np.ndarray, int, float]:
    """Heat map in [0, 1] at input resolution, the explained class, and its probability."""
    model = predictor.model
    saved = {}

    def keep(_module, _inputs, output):
        saved["act"] = output
        output.register_hook(lambda g: saved.__setitem__("grad", g))

    handle = target_layer(model).register_forward_hook(keep)
    try:
        x = predictor.transform(image.convert("RGB")).unsqueeze(0).requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logits = model(x)
        probs = (logits / predictor.temperature).softmax(1)[0]
        idx = int(probs.argmax()) if class_index is None else class_index
        logits[0, idx].backward()
    finally:
        handle.remove()
    weights = saved["grad"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * saved["act"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].detach().numpy()
    cam = cam / cam.max() if cam.max() > 0 else cam
    return cam, idx, float(probs[idx].detach())


def pick_examples(table: pd.DataFrame, predictor: Predictor, n_right: int, n_wrong: int, n_unknown: int):
    test = table[table.split == "test"].reset_index(drop=True)
    images = [load_image(config.RAW_DIR / p) for p in test["image"]]
    probs = torch.cat([predictor.probabilities(images[i : i + 32]) for i in range(0, len(images), 32)]).numpy()
    pred, conf = probs.argmax(1), probs.max(1)
    right = test.assign(conf=conf)[pred == test["label"]].sort_values("conf", ascending=False)
    wrong = test.assign(conf=conf)[pred != test["label"]].sort_values("conf", ascending=False)
    picks = [("right", r) for _, r in right.groupby("label").head(1).head(n_right).iterrows()]
    picks += [("wrong", r) for _, r in wrong.groupby("label").head(2).head(n_wrong).iterrows()]
    unknown = table[table.split == "unknown"]
    if len(unknown):
        sample = unknown.groupby("theme").head(2).head(n_unknown)
        picks += [("unknown", r) for _, r in sample.iterrows()]
    return picks


def plot(predictor: Predictor, picks, path, cols: int = 6) -> None:
    rows = int(np.ceil(len(picks) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.75), layout="constrained", squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    size = predictor.transform.transforms[1].size
    for ax, (kind, row) in zip(axes.flat, picks):
        image = load_image(config.RAW_DIR / row["image"])
        cam, idx, p = grad_cam(predictor, image)
        base = np.asarray(PadToSquare()(image).resize(tuple(size)))
        ax.imshow(base)
        ax.imshow(cam, cmap="jet", alpha=0.4, vmin=0, vmax=1)
        truth = row["theme"] if kind == "unknown" else row["category"]
        guess = predictor.labels[idx]
        colour = {"right": "#2E7D32", "wrong": "#C62828", "unknown": "#6A1B9A"}[kind]
        ax.set_title(f"{truth}\n→ {guess} {p:.0%}", color=colour)
    fig.suptitle("Grad-CAM. Green: right. Red: wrong. Purple: theme never seen in training.", fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=None, help="checkpoint, default artifacts/model.pt")
    p.add_argument("--right", type=int, default=6)
    p.add_argument("--wrong", type=int, default=6)
    p.add_argument("--unknown", type=int, default=6)
    a = p.parse_args(argv)
    predictor = Predictor.load(a.model)
    table = pd.read_csv(config.SPLITS_FILE)
    picks = pick_examples(table, predictor, a.right, a.wrong, a.unknown)
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    out = config.FIGURE_DIR / "gradcam.png"
    plot(predictor, picks, out)
    print(f"saved {out} ({len(picks)} photos)")


if __name__ == "__main__":
    main()
