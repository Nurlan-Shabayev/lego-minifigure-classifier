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
            "labels": ["A", "B", "C", "D"],
            "config": {"arch": "resnet18", "image_size": 64, "name": "test"},
            "best_epoch": 1,
            "valid_f1": 0.5,
            "split": "group",
        },
        config.MODEL_FILE,
    )
    report = export()

    assert report["fp32"]["agreement"] == 1.0
    assert report["fp32"]["max_prob_gap"] < 1e-4
    assert report["int8"]["mb"] < report["fp32"]["mb"] / 2
    web = json.loads((root / "web" / "config.json").read_text(encoding="utf-8"))
    assert web["labels"] == ["A", "B", "C", "D"]
    assert web["image_size"] == 64
    assert (root / "web" / "model.onnx").exists()
