"""Paths and settings shared by every step.

Paths hang off ROOT, which is the current folder unless MINIFIG_ROOT is set.
Code reads them as config.X at call time, so set_root() changes them everywhere.
"""

import os
from pathlib import Path

METADATA_URL = os.environ.get("MINIFIG_METADATA_URL")  # or pass --metadata-url, or put the file in data/raw/

TOP_K = 10
VALID_SHARE = 0.15
TEST_SHARE = 0.15
RANDOM_STATE = 42

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_root(root: str | Path) -> None:
    global ROOT, DATA_DIR, RAW_DIR, IMAGE_DIR, METADATA_FILE, PROCESSED_DIR, SPLITS_FILE
    global ARTIFACT_DIR, RUN_DIR, MODEL_FILE, REPORT_DIR, FIGURE_DIR, METRICS_FILE, PREDICTION_DIR, CALIBRATION_FILE
    ROOT = Path(root)
    DATA_DIR = ROOT / "data"
    RAW_DIR = DATA_DIR / "raw"
    IMAGE_DIR = RAW_DIR / "images"
    METADATA_FILE = RAW_DIR / "minifigs.json"
    PROCESSED_DIR = DATA_DIR / "processed"
    SPLITS_FILE = PROCESSED_DIR / "splits.csv"
    ARTIFACT_DIR = ROOT / "artifacts"
    RUN_DIR = ARTIFACT_DIR / "runs"
    MODEL_FILE = ARTIFACT_DIR / "model.pt"
    PREDICTION_DIR = ARTIFACT_DIR / "predictions"
    CALIBRATION_FILE = ARTIFACT_DIR / "calibration.json"
    REPORT_DIR = ROOT / "reports"
    FIGURE_DIR = REPORT_DIR / "figures"
    METRICS_FILE = REPORT_DIR / "metrics.json"


def ensure_dirs() -> None:
    for d in (IMAGE_DIR, PROCESSED_DIR, RUN_DIR, FIGURE_DIR):
        d.mkdir(parents=True, exist_ok=True)


set_root(os.environ.get("MINIFIG_ROOT", Path.cwd()))
