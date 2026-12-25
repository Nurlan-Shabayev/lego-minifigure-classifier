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

Test split: 2,044 photos never used for training or model choice, 1,615 from the 10 named themes and 429 from Other theme. Variants of one figure never cross splits. Intervals are 95% bootstraps that resample whole figure groups.

| Model | Test accuracy | Test macro F1 | Named-theme accuracy | Top-3 accuracy |
|---|---|---|---|---|
| **ConvNeXt-Tiny, fine-tuned (served)** | **0.855** (0.840 to 0.870) | **0.836** (0.817 to 0.853) | **0.885** (0.870 to 0.900) | **0.950** |
| ConvNeXt-Tiny, mean of 3 seeds | 0.849 ± 0.009 | 0.832 ± 0.009 | | |
| ResNet18, fine-tuned | 0.838 (0.821 to 0.853) | 0.817 (0.798 to 0.836) | 0.867 | 0.959 |
| ResNet18, frozen backbone | 0.648 | 0.606 | 0.740 | 0.900 |
| Baseline: always the most common class | 0.246 | 0.036 | 0.311 | 0.560 |
| Zero-shot CLIP ViT-B/32, named themes only | | 0.447 | 0.490 | 0.812 |

- Fine-tuning all layers is the big step: macro F1 goes from 0.61 to 0.84. Zero-shot CLIP gets only 0.49 on the named themes, so a general image-text model does not know LEGO themes well.
- ConvNeXt-Tiny beats ResNet18 by about 1.5 points, and an exact McNemar test on the same photos gives p = 0.017. But two ConvNeXt seeds differ almost as much (p = 0.021), and the SD over seeds is 0.009. So the gap between the two networks is about the size of seed noise.
- The served model is the best of three seeds on validation, so its test score is a little optimistic. The mean over seeds, 0.849, is the fairer number.
- Adding the Other theme class costs about 3 points on named themes (0.885 here, 0.918 for the earlier 10-class model). Most of the loss is named figures that now go to Other theme, mainly Collectible Minifigures (19%) and Holiday & Event (13%).

| Theme | F1 | Test photos |
|---|---|---|
| DUPLO | 0.98 | 141 |
| Friends | 0.96 | 127 |
| Star Wars | 0.92 | 213 |
| Town | 0.89 | 503 |
| Castle | 0.89 | 78 |
| Super Heroes | 0.87 | 159 |
| NINJAGO | 0.86 | 134 |
| Harry Potter | 0.85 | 91 |
| Other theme | 0.77 | 429 |
| Collectible Minifigures | 0.69 | 115 |
| Holiday & Event | 0.52 | 54 |

The weak themes are the ones defined by how a figure was sold, not by how it looks. 39% of Holiday & Event figures are predicted as Town, and most of them are ordinary townspeople that came in a seasonal set. Many confident mistakes are hard to call wrong: Batman from a movie theme filed under Other theme comes out as Super Heroes, and a green ninja from the NINJAGO movie comes out as NINJAGO.

<p align="center">
  <img src="reports/figures/confusion_matrix.png" width="49%">
  <img src="reports/figures/mistakes.png" width="49%">
</p>

### Figures from themes the model has never seen

524 photos from 8 themes were kept out of training completely: Space, The Hobbit and The Lord of the Rings, Adventurers, Agents, Avatar, Monster Fighters, Ghostbusters and FreeStyle.

- 38.7% of them are called Other theme, and 43.1% are caught as Other theme or Not sure.
- The "Not sure" threshold (0.31) is set on validation photos. On test it keeps 93.8% of named-theme photos, and 93.8% of the kept ones are right.
- The calibrated confidence separates unseen themes from named ones with AUROC 0.867. A large group of unseen figures still gets over 90% for a named theme. These look a lot like it: FreeStyle figures come out as Town, and Saruman from The Lord of the Rings as Star Wars.
- Zero-shot CLIP cannot name these themes either. Choosing among all 118 themes it is right for 9.7% of them, and for 3% of the Lord of the Rings figures.

<p align="center">
  <img src="reports/figures/unknown_themes.png" width="55%">
  <img src="reports/figures/calibration.png" width="40%">
</p>

### Calibration

The fitted temperature is 0.83, so the raw model was a little underconfident, probably because of label smoothing. Scaling brings the expected calibration error on test from 0.068 to 0.025, so a "90% confident" answer is right about 90% of the time.

### What the model looks at

Grad-CAM mostly lights up the face and the torso print. On some photos it also lights up the small logo in the bottom-left corner, which suggests the model partly learned which website a photo came from.

![Grad-CAM](reports/figures/gradcam.png)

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
- The Other theme class and the Not sure threshold catch 43% of figures from unseen themes. A figure that looks a lot like a named theme can still be named with confidence.
- Some photos carry a site logo in the corner, and Grad-CAM shows the model sometimes uses it. Cropping or masking that corner would remove the shortcut.
- The threshold trades off: a higher one catches more unknown figures but also says "Not sure" more often for named ones.

## License

MIT. The images belong to their owners and are not included.
