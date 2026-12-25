"""Export the served model to ONNX for the in-browser demo.

    python -m minifig.export            # writes web/model.onnx and web/config.json

Writes a full-precision model and an int8 version (weights quantized, about a
quarter of the size), checks both against PyTorch, and puts the one to serve
in web/. The int8 model is used if it agrees with PyTorch on at least 99% of
the checked images.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from minifig import config
from minifig.dataset import load_image
from minifig.predict import Predictor

WEB_DIR_NAME = "web"
MIN_AGREEMENT = 0.99


def export_onnx(predictor: Predictor, path: Path, image_size: int) -> Path:
    model = predictor.model.eval()
    dummy = torch.zeros(1, 3, image_size, image_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (dummy,),
        str(path),
        input_names=["image"],
        output_names=["logits"],
        opset_version=18,
        dynamo=True,
        external_data=False,
    )
    # The exporter can leave stale intermediate shapes that break quantization.
    # ONNX Runtime infers them again on load, so they are safe to drop.
    import onnx

    model_proto = onnx.load(str(path))
    del model_proto.graph.value_info[:]
    onnx.save(model_proto, str(path))
    return path


def quantize(src: Path, dst: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QUInt8)
    return dst


def check_images(n: int) -> list[torch.Tensor] | None:
    """Up to n test images, if the data is on disk. Otherwise None."""
    if not config.SPLITS_FILE.exists():
        return None
    table = pd.read_csv(config.SPLITS_FILE)
    test = table[table.split == "test"]
    paths = [config.RAW_DIR / p for p in test["image"].head(n) if (config.RAW_DIR / p).exists()]
    return [load_image(p) for p in paths] or None


def compare(predictor: Predictor, onnx_path: Path, images, image_size: int, seed: int = 0) -> dict:
    """Top-1 agreement and largest probability gap between PyTorch and ONNX Runtime."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    if images is None:
        g = torch.Generator().manual_seed(seed)
        batches = [torch.randn(1, 3, image_size, image_size, generator=g) for _ in range(16)]
        source = "random inputs"
    else:
        batches = [predictor.transform(img).unsqueeze(0) for img in images]
        source = f"{len(batches)} test images"
    agree, max_gap = 0, 0.0
    with torch.no_grad():
        for x in batches:
            p_torch = predictor.model(x).softmax(1).numpy()[0]
            logits = session.run(["logits"], {"image": x.numpy()})[0][0]
            p_onnx = np.exp(logits - logits.max())
            p_onnx /= p_onnx.sum()
            agree += int(p_torch.argmax() == p_onnx.argmax())
            max_gap = max(max_gap, float(np.abs(p_torch - p_onnx).max()))
    return {"agreement": agree / len(batches), "max_prob_gap": max_gap, "checked_on": source}


def export(model_path: Path | None = None, n_check: int = 300, force_fp32: bool = False) -> dict:
    predictor = Predictor.load(model_path)
    ckpt = torch.load(model_path or config.MODEL_FILE, map_location="cpu", weights_only=False)
    size = ckpt["config"]["image_size"]
    web_dir = config.ROOT / WEB_DIR_NAME
    build = config.ARTIFACT_DIR / "onnx"

    fp32 = export_onnx(predictor, build / "model_fp32.onnx", size)
    int8 = quantize(fp32, build / "model_int8.onnx")
    images = check_images(n_check)
    report = {
        "fp32": compare(predictor, fp32, images, size) | {"mb": round(fp32.stat().st_size / 1e6, 1)},
        "int8": compare(predictor, int8, images, size) | {"mb": round(int8.stat().st_size / 1e6, 1)},
    }
    use_int8 = not force_fp32 and report["int8"]["agreement"] >= MIN_AGREEMENT
    chosen = "int8" if use_int8 else "fp32"
    for name, r in report.items():
        print(
            f"{name}: {r['mb']} MB, top-1 agreement with PyTorch {r['agreement']:.1%} "
            f"on {r['checked_on']}, largest probability gap {r['max_prob_gap']:.3f}"
        )

    web_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(int8 if use_int8 else fp32, web_dir / "model.onnx")
    metrics = {}
    if config.METRICS_FILE.exists():
        runs = json.loads(config.METRICS_FILE.read_text(encoding="utf-8"))
        served = runs.get("runs", {}).get(runs.get("served"), {})
        metrics = {k: round(served[k], 3) for k in ("accuracy", "macro_f1", "top3_accuracy") if k in served}
    web_config = {
        "labels": predictor.labels,
        "image_size": size,
        "mean": list(config.IMAGENET_MEAN),
        "std": list(config.IMAGENET_STD),
        "arch": ckpt["config"]["arch"],
        "precision": chosen,
        "model_mb": report[chosen]["mb"],
        "test_metrics": metrics,
        # Calibration from python -m minifig.stats: logits are divided by the temperature,
        # and a top named-theme probability below the threshold is shown as "Not sure".
        "temperature": round(predictor.temperature, 4),
        "threshold": None if predictor.threshold is None else round(predictor.threshold, 4),
        "other_label": predictor.labels.index("Other theme") if "Other theme" in predictor.labels else None,
    }
    (web_dir / "config.json").write_text(json.dumps(web_config, indent=2), encoding="utf-8")
    print(f"serving the {chosen} model: {web_dir / 'model.onnx'}")
    return report | {"chosen": chosen}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=None, help="checkpoint, default artifacts/model.pt")
    p.add_argument("--check-images", type=int, default=300, help="test images used for the parity check")
    p.add_argument("--fp32", action="store_true", help="serve the full-precision model")
    a = p.parse_args(argv)
    export(a.model, a.check_images, a.fp32)


if __name__ == "__main__":
    main()
