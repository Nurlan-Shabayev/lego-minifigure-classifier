# LEGO minifigure classifier

[![CI](https://github.com/Nurlan-Shabayev/lego-minifigure-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/Nurlan-Shabayev/lego-minifigure-classifier/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-transfer%20learning-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)
[![Live demo](https://img.shields.io/badge/demo-Hugging%20Face-yellow)](https://huggingface.co/spaces/NurlanShabayev/lego-minifigure-classifier)

Give it a catalogue photo of a LEGO minifigure and it tells you which theme the figure comes from: Star Wars, NINJAGO, Harry Potter, Town and so on. It covers the 10 most common themes, about 11,300 photos.

**Try it:** [live demo on Hugging Face](https://huggingface.co/spaces/NurlanShabayev/lego-minifigure-classifier). The model runs in your browser, so photos are never uploaded.

The pipeline goes from raw metadata to a served model: download, grouped split, transfer learning with PyTorch, evaluation on a held-out test set, an ONNX export that runs in the browser, and a Gradio app in Docker.

![App screenshot](docs/app.png)

## Results

Test split: 1,616 photos the model never saw during training or model choice. Variants of the same figure never cross splits.

| Model | Test accuracy | Test macro F1 | Top-3 accuracy |
|---|---|---|---|
| **ConvNeXt-Tiny, fine-tuned (served)** | **0.918** | **0.891** | **0.980** |
| ResNet18, fine-tuned | 0.910 | 0.885 | 0.980 |
| ResNet18, frozen backbone | 0.759 | 0.696 | 0.937 |
| Baseline: always the most common theme | 0.311 | 0.047 | 0.541 |

- Fine-tuning all layers is the big step: macro F1 goes from 0.70 to 0.89. A frozen ImageNet backbone doesn't know what separates a NINJAGO figure from a Town figure.
- ConvNeXt-Tiny adds a little on top of ResNet18 and was picked on validation F1 (0.909 vs 0.886).
- The right theme is in the top 3 for 98% of test photos.
- Training accuracy reaches 99%, so the model does overfit. Early stopping on validation F1 picks the epoch to keep.

| Theme | F1 | Test photos |
|---|---|---|
| Friends | 0.98 | 127 |
| DUPLO | 0.98 | 141 |
| Castle | 0.95 | 78 |
| NINJAGO | 0.94 | 135 |
| Star Wars | 0.94 | 214 |
| Town | 0.94 | 503 |
| Super Heroes | 0.88 | 158 |
| Harry Potter | 0.87 | 91 |
| Collectible Minifigures | 0.80 | 115 |
| Holiday & Event | 0.61 | 54 |

The weak themes are the ones defined by how a figure was sold, not by how it looks. A third of Holiday & Event figures are predicted as Town, and most of them are ordinary townspeople that came in a seasonal set. Many of the most confident mistakes are hard to call wrong: Marvel heroes also appeared in a Collectible Minifigures series, and a Collectible Minifigures witch looks very much like a Harry Potter figure.

<p align="center">
  <img src="reports/figures/confusion_matrix.png" width="49%">
  <img src="reports/figures/mistakes.png" width="49%">
</p>

Full numbers: [`reports/metrics.md`](reports/metrics.md).

## How it works

```mermaid
flowchart LR
    A[minifigs.json<br/>17,362 figures] --> B[Top 10 themes<br/>11,311 photos]
    I[images.zip] --> B
    B --> C[Grouped split<br/>train / valid / test]
    C --> D[Pad to square<br/>augment, normalize]
    D --> E[Pretrained CNN<br/>head warm-up, then full fine-tune]
    E --> F[Pick run by<br/>valid macro F1]
    F --> G[Test report<br/>and figures]
    F --> H[Gradio app<br/>in Docker]
```

1. **Data.** `minifig.data` reads the metadata, unpacks the images, keeps the 10 largest themes and splits them about 71 / 14 / 14.
2. **Grouped split.** Many figures come in variants that look almost the same, for example `OLD009` and `OLD009A`. They share a base number, and every variant of a figure goes to the same split. A random split would put near-copies in train and test and inflate the score.
3. **Preprocessing.** Photos are tall and thin, so they are padded to a square with white instead of being stretched. Training adds random crops, flips and color jitter. Inputs are normalized with ImageNet statistics, which the pretrained weights expect.
4. **Training.** Two stages: first only the new head is trained with the backbone frozen, then all layers with a lower learning rate and a cosine schedule. The loss uses label smoothing and class weights (square root of inverse frequency) so small themes count. Early stopping watches validation macro F1.
5. **Model choice.** Several runs are compared (frozen ResNet18, fine-tuned ResNet18, fine-tuned ConvNeXt-Tiny). The app serves the run with the best validation macro F1. The test split is only used for the final report.

## Design choices

| Problem | What the repo does |
|---|---|
| Pretrained networks expect inputs scaled like ImageNet | Normalize with ImageNet mean and std, in training and in the app |
| Minifig photos are tall and thin | Pad to a square with white, then resize, so figures are not stretched |
| Variants of one figure look almost the same | Grouped split by base figure number, checked for leaks |
| A frozen backbone does not know LEGO themes | Train the head first, then fine-tune all layers with early stopping |
| Some themes have few photos | Class weights and label smoothing, macro F1 as the main metric |
| Picking a model on the test set inflates the score | Several runs compared on validation, test used only for the final report |

## Quick start

```bash
pip install -e ".[app,export,dev]"

python -m minifig.data --metadata-url URL --images-zip path/to/images.zip
python -m minifig.train --arch resnet18 --mode probe --epochs 6
python -m minifig.train --arch resnet18 --mode finetune
python -m minifig.train --arch convnext_tiny --mode finetune --batch-size 16
python -m minifig.evaluate                                 # writes reports/ and artifacts/model.pt

python -m minifig.predict some_figure.jpg
python -m minifig.export                                   # ONNX model for the browser demo
python app/app.py                                          # http://127.0.0.1:7860
```

A GPU helps a lot. On a laptop RTX 3050 (4 GB) one epoch takes about 30 seconds for ResNet18 and 70 seconds for ConvNeXt-Tiny (use `--batch-size 16`). On a CPU it is much slower. `notebooks/train_colab.ipynb` runs the same steps on a free Colab GPU.

No data? `python -m minifig.synthetic && python -m minifig.data` makes fake images with the real schema, so every step can be tried in a minute.

### In-browser demo

`python -m minifig.export` converts the served model to ONNX and also makes an int8 version with quantized weights (ConvNeXt-Tiny: about 112 MB down to about 28 MB). Both are checked against PyTorch on test images, and the int8 model is used if it gives the same top prediction on at least 99% of them.

`web/index.html` runs that model with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) in the visitor's browser. The preprocessing (pad to a white square, resize, normalize) is the same as in training, so photos never leave the device and no server is needed. Try it locally with `cd web && python -m http.server 8000`, then open http://127.0.0.1:8000.

### Docker

```bash
docker build -t minifig-app .
docker run --rm -p 7860:7860 minifig-app
```

The image copies `artifacts/model.pt`, so train and evaluate first.

## Project layout

```
src/minifig/
  config.py      paths and settings
  data.py        metadata, images, top-k themes, grouped split
  dataset.py     image loading, pad to square, transforms
  models.py      pretrained backbones with a new head
  train.py       two-stage training, early stopping, checkpoints
  evaluate.py    test metrics, baseline, figures, served model
  predict.py     Predictor class and CLI
  export.py      ONNX export, int8 quantization, parity check
  synthetic.py   fake data for tests
app/app.py       Gradio demo
web/index.html   in-browser demo with ONNX Runtime Web
tests/           unit tests and an end-to-end run on synthetic images
```

## Data

The metadata lists 17,362 minifigures in 122 themes with name, year, catalogue number and image path. The photos are catalogue images from [BrickLink](https://www.bricklink.com) and [Brickset](https://brickset.com). Neither is stored in this repo. Put `minifigs.json` in `data/raw/` or pass `--metadata-url`. The images come from a zip (`--images-zip`) or from the image URLs in the metadata (`--download-images`).

## Limitations

- Some themes are about how a figure was sold, not how it looks. Collectible Minifigures and Holiday & Event contain figures that look like Town or Castle figures, so the model has little to go on there.
- Trained on clean catalogue photos with a plain background. Phone photos of real figures will be harder.
- Only the 10 largest themes. Any other figure is forced into one of them.
- Figures from other themes are still forced into one of the 10. Gandalf from Lord of the Rings comes out as Star Wars with 89% confidence, because the scores always add up to 100% across the known themes.

## License

MIT. The images belong to their owners and are not included.
