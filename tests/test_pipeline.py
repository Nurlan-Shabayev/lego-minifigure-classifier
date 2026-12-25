"""End to end on synthetic images: data, train, evaluate, predict."""

import json

import pandas as pd
import pytest

from minifig import config, data, evaluate, stats, synthetic, train
from minifig.predict import Predictor


@pytest.fixture()
def root(tmp_path):
    old = config.ROOT
    config.set_root(tmp_path)
    config.ensure_dirs()
    yield tmp_path
    config.set_root(old)


def test_pipeline(root):
    synthetic.make(n_largest=24)
    data.main([])
    splits = pd.read_csv(config.SPLITS_FILE)
    assert splits["category"].nunique() == config.TOP_K
    assert (splits.groupby("group")["split"].nunique() == 1).all()

    args = ["--no-pretrained", "--image-size", "48", "--workers", "0", "--batch-size", "16"]
    train.main(args + ["--epochs", "2", "--warmup-epochs", "1"])
    train.main(args + ["--mode", "probe", "--epochs", "1"])
    results = evaluate.evaluate()

    assert set(results["runs"]) == {"resnet18_finetune", "resnet18_probe"}
    assert config.MODEL_FILE.exists()
    for name in ("confusion_matrix", "per_theme_f1", "training_history"):
        assert (config.FIGURE_DIR / f"{name}.png").exists()
    saved = json.loads(config.METRICS_FILE.read_text(encoding="utf-8"))
    assert saved["served"] in saved["runs"]
    assert "baseline" in (config.REPORT_DIR / "metrics.md").read_text(encoding="utf-8")

    out = stats.run_stats(n_boot=50)
    assert "resnet18_probe" in out["mcnemar"]
    assert "open_set" not in out  # no held-out themes in this run
    assert json.loads(config.CALIBRATION_FILE.read_text(encoding="utf-8"))["temperature"] > 0

    predictor = Predictor.load()
    image = config.RAW_DIR / splits["image"].iloc[0]
    guesses = predictor.predict(image, top=3)
    assert len(guesses) == 3
    assert abs(sum(p for _, p in predictor.predict(image, top=10)) - 1) < 1e-4


def test_pipeline_with_other_class_and_held_out_themes(root):
    synthetic.make(n_largest=40)
    data.main(["--other-class", "--holdout-count", "2"])
    splits = pd.read_csv(config.SPLITS_FILE)
    assert "Other theme" in set(splits["category"])
    unknown = splits.loc[splits.split == "unknown", "theme"]
    assert len(unknown) > 0 and "The Lord of the Rings" in set(unknown)

    args = ["--no-pretrained", "--image-size", "48", "--workers", "0", "--batch-size", "16"]
    train.main(args + ["--epochs", "2", "--warmup-epochs", "1"])
    train.main(args + ["--epochs", "2", "--warmup-epochs", "1", "--seed", "1"])
    results = evaluate.evaluate()
    assert set(results["runs"]) == {"resnet18_finetune", "resnet18_finetune_seed1"}
    assert "named_theme_accuracy" in results["runs"]["resnet18_finetune"]

    out = stats.run_stats(n_boot=50)
    assert "resnet18_finetune" in out["seeds"]
    assert 0 <= out["open_set"]["auroc"] <= 1
    cal = json.loads(config.CALIBRATION_FILE.read_text(encoding="utf-8"))
    assert cal["other_label"] == 10 and "threshold" in cal
