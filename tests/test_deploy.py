"""The deploy script uploads the page, config and examples, and the model only when asked."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "deploy_space.py"


@pytest.fixture()
def deploy(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("deploy_space", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    web = tmp_path / "web"
    (web / "examples").mkdir(parents=True)
    for name in ("index.html", "README.md", "model.onnx", "examples/examples.json"):
        (web / name).write_text("x", encoding="utf-8")
    monkeypatch.setattr(module, "WEB", web)
    return module, web


def test_model_only_when_asked(deploy):
    module, web = deploy
    assert "model.onnx" not in module.files_to_upload(False)
    assert set(module.files_to_upload(True)) == {"index.html", "README.md", "model.onnx", "examples/examples.json"}


def test_needs_config(deploy):
    module, web = deploy
    with pytest.raises(SystemExit):
        module.main(["--dry-run"])
    (web / "config.json").write_text(json.dumps({"labels": ["A", "B"]}), encoding="utf-8")
    module.main(["--dry-run"])
