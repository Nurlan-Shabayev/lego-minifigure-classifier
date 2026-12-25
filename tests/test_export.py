"""ONNX export: the exported model must give the same answers as PyTorch."""

import json

import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

import torch  # noqa: E402

from minifig import config  # noqa: E402
from minifig.export import export  # noqa: E402
from minifig.models import build_model  # noqa: E402


@pytest.fixture()
def root(tmp_path):
    old = config.ROOT
    config.set_root(tmp_path)
    config.ensure_dirs()
    yield tmp_path
    config.set_root(old)


def test_export_matches_pytorch(root):
    torch.manual_seed(0)
    model = build_model("resnet18", 4, pretrained=False)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "labels": ["A", "B", "C", "Other theme"],
            "config": {"arch": "resnet18", "image_size": 64, "name": "test"},
            "best_epoch": 1,
            "valid_f1": 0.5,
            "split": "group",
        },
        config.MODEL_FILE,
    )
    config.CALIBRATION_FILE.write_text(
        json.dumps({"model": "test", "temperature": 1.5, "threshold": 0.4, "other_label": 3}), encoding="utf-8"
    )
    report = export()

    assert report["fp32"]["agreement"] == 1.0
    assert report["fp32"]["max_prob_gap"] < 1e-4
    assert report["int8"]["mb"] < report["fp32"]["mb"] / 2
    web = json.loads((root / "web" / "config.json").read_text(encoding="utf-8"))
    assert web["labels"] == ["A", "B", "C", "Other theme"]
    assert (web["temperature"], web["threshold"], web["other_label"]) == (1.5, 0.4, 3)
    assert web["image_size"] == 64
    assert (root / "web" / "model.onnx").exists()


def test_verdict_states():
    from minifig.predict import Predictor

    p = Predictor(build_model("resnet18", 3, pretrained=False), ["A", "B", "Other theme"], 32, threshold=0.5)
    assert p.verdict({"A": 0.8, "B": 0.1, "Other theme": 0.1}) == "A"
    assert p.verdict({"A": 0.2, "B": 0.1, "Other theme": 0.7}) == "Not one of my named themes"
    assert p.verdict({"A": 0.45, "B": 0.35, "Other theme": 0.2}) == "Not sure, closest: A"
