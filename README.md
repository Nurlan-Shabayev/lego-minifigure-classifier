# LEGO minifigure classifier

[![CI](https://github.com/Nurlan-Shabayev/lego-minifigure-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/Nurlan-Shabayev/lego-minifigure-classifier/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-transfer%20learning-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)
[![Live demo](https://img.shields.io/badge/demo-Hugging%20Face-yellow)](https://huggingface.co/spaces/NurlanShabayev/lego-minifigure-classifier)

Give it a catalogue photo of a LEGO minifigure and it tells you which theme the figure comes from: Star Wars, NINJAGO, Harry Potter, Town and so on. It names the 10 most common themes, and it says so when a figure looks like it comes from none of them.

**Try it:** [live demo on Hugging Face](https://huggingface.co/spaces/NurlanShabayev/lego-minifigure-classifier). The model runs in your browser, so photos are never uploaded.

The pipeline goes from raw metadata to a served model: grouped split, transfer learning with PyTorch, evaluation with confidence intervals and significance tests, calibration, a test on themes the model never saw, an ONNX export that runs in the browser, and automatic deploys from GitHub Actions.

![App screenshot](docs/app.png)

## Results

<!-- RESULTS: filled in from reports/metrics.md, reports/stats.md and reports/clip.md after the training run -->

Full numbers: [`reports/metrics.md`](reports/metrics.md), [`reports/stats.md`](reports/stats.md), [`reports/clip.md`](reports/clip.md).

## How it works

```mermaid
flowchart LR
    A[minifigs.json<br/>17,362 figures] --> B[10 named themes<br/>+ Other theme<br/>+ held-out themes]
    I[images.zip] --> B
    B --> C[Grouped split<br/>train / valid / test / unknown]
    C --> D[Pad to square<br/>augment, normalize]
    D --> E[Pretrained CNN<br/>head warm-up, then full fine-tune]
    E --> F[Pick run by<br/>valid macro F1]
    F --> G[Test report, bootstrap CIs<br/>McNemar, Grad-CAM]
    F --> K[Temperature and<br/>Not sure threshold<br/>fitted on valid]
    K --> H[ONNX in the browser<br/>deployed by Actions]
```

1. **Data.** `minifig.data` reads the metadata, unpacks the images, keeps the 10 largest themes and splits them about 71 / 14 / 14. With `--other-class`, figures from the remaining themes become an 11th class, "Other theme" (capped at 3,000 photos). A few whole themes are kept out of training altogether, always including The Lord of the Rings. They form the `unknown` split, an honest test of figures the model has never seen anything like.
2. **Grouped split.** Many figures come in variants that look almost the same, for example `OLD009` and `OLD009A`. They share a base number, and every variant of a figure goes to the same split. A random split would put near-copies in train and test and inflate the score.
3. **Preprocessing.** Photos are tall and thin, so they are padded to a square with white instead of being stretched. Training adds random crops, flips and color jitter. Inputs are normalized with ImageNet statistics, which the pretrained weights expect.
4. **Training.** Two stages: first only the new head is trained with the backbone frozen, then all layers with a lower learning rate and a cosine schedule. The loss uses label smoothing and class weights (square root of inverse frequency) so small themes count. Early stopping watches validation macro F1.
5. **Model choice.** Several runs are compared (frozen ResNet18, fine-tuned ResNet18, fine-tuned ConvNeXt-Tiny with three seeds). The app serves the run with the best validation macro F1. The test split is only used for the final report.
6. **Statistics.** `minifig.stats` resamples whole figure groups 2,000 times for 95% confidence intervals, runs exact McNemar tests between models on the same test photos, and reports the spread over seeds.
7. **Calibration and "Not sure".** A temperature is fitted on the validation split so that "80% confident" means right about 80% of the time (checked with expected calibration error and a reliability diagram). The "Not sure" threshold is the top named-theme probability that keeps 95% of validation photos from named themes. Both go into the browser demo.
8. **Unknown themes.** The held-out themes are scored with the same rule: how many come out as Other theme or Not sure, and how well the confidence separates them from named themes (AUROC).
9. **Comparisons.** `minifig.gradcam` shows which parts of a photo drove the answer. `minifig.clip_baseline` runs zero-shot CLIP on the same photos, which can also try to name the held-out themes.

## Design choices

| Problem | What the repo does |
|---|---|
| Pretrained networks expect inputs scaled like ImageNet | Normalize with ImageNet mean and std, in training and in the app |
| Minifig photos are tall and thin | Pad to a square with white, then resize, so figures are not stretched |
| Variants of one figure look almost the same | Grouped split by base figure number, checked for leaks |
| A frozen backbone does not know LEGO themes | Train the head first, then fine-tune all layers with early stopping |
| Some themes have few photos | Class weights and label smoothing, macro F1 as the main metric |
| Picking a model on the test set inflates the score | Several runs compared on validation, test used only for the final report |
| A small gap between two models may be noise | Group bootstrap intervals, exact McNemar test, three seeds |
| Softmax scores always add up to 100% over known themes | An Other theme class, a calibrated Not sure threshold, and themes held out completely for testing |
| Raw network confidence is often too high | Temperature scaling fitted on validation |

## Quick start

```bash
pip install -e ".[app,export,dev]"

python -m minifig.data --metadata-url URL --images-zip path/to/images.zip --other-class
python -m minifig.train --arch resnet18 --mode probe --epochs 6
python -m minifig.train --arch resnet18 --mode finetune
python -m minifig.train --arch convnext_tiny --mode finetune --batch-size 16            # seeds 1 and 2 too
python -m minifig.evaluate                     # test metrics, figures, artifacts/model.pt
python -m minifig.stats                        # intervals, tests, calibration, unknown themes
python -m minifig.gradcam                      # reports/figures/gradcam.png
python -m minifig.clip_baseline                # optional, needs pip install -e ".[clip]"

python -m minifig.predict some_figure.jpg
python -m minifig.export                       # ONNX model and config for the browser demo
python app/app.py                              # http://127.0.0.1:7860
```

A GPU helps a lot. On a laptop RTX 3050 (4 GB) one epoch takes about 30 seconds for ResNet18 and 70 seconds for ConvNeXt-Tiny (use `--batch-size 16`). On a CPU it is much slower. `notebooks/train_colab.ipynb` runs the same steps on a free Colab GPU.

`make all` runs the whole chain. No data? `make synthetic` makes fake images with the real schema, so every step can be tried in a few minutes.

### In-browser demo

`python -m minifig.export` converts the served model to ONNX and also makes an int8 version with quantized weights (ConvNeXt-Tiny: about 112 MB down to about 28 MB). Both are checked against PyTorch on test images, and the int8 model is used if it gives the same top prediction on at least 99% of them.

`web/index.html` runs that model with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) in the visitor's browser. The preprocessing (pad to a white square, resize, normalize) is the same as in training, so photos never leave the device and no server is needed. The temperature and the "Not sure" threshold come from `minifig.stats` through `web/config.json`. On phones there is a "Take a photo" button, and the page shows the small padded square the model actually sees. Try it locally with `cd web && python -m http.server 8000`, then open http://127.0.0.1:8000.

The `web/` folder is the Hugging Face Space. Every push that changes it runs `.github/workflows/deploy.yml`, which uploads it with `scripts/deploy_space.py` (needs a repository secret `HF_TOKEN`). The ONNX model is not in git, so after a retrain upload it once with `python scripts/deploy_space.py --model`.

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
  evaluate.py    test metrics, baseline, figures, saved logits, served model
  stats.py       bootstrap CIs, McNemar, seeds, calibration, unknown themes
  gradcam.py     Grad-CAM figure
  clip_baseline.py  zero-shot CLIP comparison
  predict.py     Predictor class, calibrated answers, CLI
  export.py      ONNX export, int8 quantization, parity check
  synthetic.py   fake data for tests
app/app.py       Gradio demo
web/             in-browser demo with ONNX Runtime Web, deployed as the Space
scripts/deploy_space.py  upload web/ to Hugging Face
tests/           unit tests and an end-to-end run on synthetic images
```

## Data

The metadata lists 17,362 minifigures in 122 themes with name, year, catalogue number and image path. The photos are catalogue images from [BrickLink](https://www.bricklink.com) and [Brickset](https://brickset.com). Neither is stored in this repo. Put `minifigs.json` in `data/raw/` or pass `--metadata-url`. The images come from a zip (`--images-zip`) or from the image URLs in the metadata (`--download-images`).

## Model card

- **What it does.** Names the theme of one LEGO minifigure in a photo, out of Castle, Collectible Minifigures, DUPLO, Friends, Harry Potter, Holiday & Event, NINJAGO, Star Wars, Super Heroes and Town. Otherwise it answers "Not one of my 10 themes" or "Not sure".
- **Model.** ConvNeXt-Tiny pretrained on ImageNet, fine-tuned on catalogue photos. Served as int8 ONNX in the browser.
- **Training data.** Catalogue photos from the metadata above: the 10 named themes, plus up to 3,000 photos from smaller themes as Other theme. A few themes are left out completely and used only for testing.
- **Evaluation.** Grouped test split, so variants of one figure are never on both sides. Results above, with 95% intervals.
- **Intended use.** A demo and a worked example of a full image classification pipeline. Not a tool for valuing or authenticating figures.
- **Out of scope.** Photos with several figures, custom or fake figures, and heavily cluttered backgrounds.

## Limitations

- Some themes are about how a figure was sold, not how it looks. Collectible Minifigures and Holiday & Event contain figures that look like Town or Castle figures, so the model has little to go on there.
- Trained on clean catalogue photos with a plain background. Phone photos of real figures will be harder.
- The Other theme class and the Not sure threshold catch many figures from unknown themes, but not all. A figure that looks a lot like a named theme can still be named with confidence.
- The threshold trades off: a higher one catches more unknown figures but also says "Not sure" more often for named ones.

## License

MIT. The images belong to their owners and are not included.
