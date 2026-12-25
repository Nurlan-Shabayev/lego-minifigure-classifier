"""Gradio demo: upload a minifig photo, get the three most likely themes.

python app/app.py            # then open http://127.0.0.1:7860
"""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
import pandas as pd

from minifig import config
from minifig.predict import Predictor

MODEL_PATH = Path(os.environ.get("MINIFIG_MODEL", config.MODEL_FILE))
predictor = Predictor.load(MODEL_PATH)


def classify(image):
    if image is None:
        return {}, ""
    probs = dict(predictor.predict(image, top=len(predictor.labels)))
    return probs, predictor.verdict(probs)


def _examples(n: int = 6) -> list[str]:
    """A few test images, if the data folder is present."""
    if not config.SPLITS_FILE.exists():
        return []
    test = pd.read_csv(config.SPLITS_FILE).query("split == 'test'")
    picks = test.groupby("category").head(1).head(n)
    return [str(config.RAW_DIR / p) for p in picks["image"] if (config.RAW_DIR / p).exists()]


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="Minifig photo"),
    outputs=[gr.Label(num_top_classes=3, label="Probabilities"), gr.Textbox(label="Answer")],
    examples=_examples() or None,
    title="LEGO minifigure classifier",
    description=(
        f"Predicts which of {len(predictor.labels)} themes a minifigure belongs to. "
        "Works best on catalogue style photos: one figure, plain background."
    ),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("HOST", "127.0.0.1"), server_port=int(os.environ.get("PORT", 7860)))
