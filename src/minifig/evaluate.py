"""Score every trained run on the test split and pick the model to serve.

    python -m minifig.evaluate            # all runs in artifacts/runs
    python -m minifig.evaluate --run resnet18_finetune

The served model (artifacts/model.pt) is the run with the best validation
macro F1, so the test split never decides which model wins.
"""

from __future__ import annotations

import argparse
import json
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader  # noqa: E402

from minifig import config  # noqa: E402
from minifig.dataset import MinifigDataset, denormalize, eval_transform  # noqa: E402
from minifig.predict import Predictor  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8})


@torch.no_grad()
def predict_split(predictor: Predictor, table: pd.DataFrame, batch_size: int = 64) -> np.ndarray:
    loader = DataLoader(MinifigDataset(table, predictor.transform), batch_size=batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = predictor.model.to(device).eval()
    out = [model(x.to(device)).softmax(1).cpu() for x, _ in loader]
    predictor.model.to("cpu")
    return torch.cat(out).numpy()


def score(y: np.ndarray, probs: np.ndarray) -> dict:
    pred = probs.argmax(1)
    top3 = np.argsort(-probs, axis=1)[:, :3]
    return {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "top3_accuracy": float(np.mean([t in row for t, row in zip(y, top3)])),
    }


def baseline(train: pd.DataFrame, y: np.ndarray, n_classes: int) -> dict:
    """Predict by training frequency: the most common theme first, then the next ones."""
    freq = np.bincount(train["label"], minlength=n_classes) / len(train)
    return score(y, np.tile(freq, (len(y), 1)))


def plot_confusion(y, pred, labels, path) -> None:
    cm = confusion_matrix(y, pred, labels=range(len(labels)), normalize="true")
    fig, ax = plt.subplots(figsize=(6.4, 5.4), layout="constrained")
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j] >= 0.01:
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:.0%}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="white" if cm[i, j] > 0.5 else "black",
                )
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted theme")
    ax.set_ylabel("True theme")
    ax.set_title("Confusion matrix on the test split (rows sum to 100%)")
    fig.colorbar(im, ax=ax, shrink=0.8, format=matplotlib.ticker.PercentFormatter(1.0))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_per_class(report: pd.DataFrame, path) -> None:
    r = report.sort_values("f1-score")
    fig, ax = plt.subplots(figsize=(5.6, 3.6), layout="constrained")
    ax.barh(r.index, r["f1-score"], color="#4C78A8")
    for i, (f1, n) in enumerate(zip(r["f1-score"], r["support"])):
        ax.text(f1 + 0.01, i, f"{f1:.2f}  (n={int(n)})", va="center", fontsize=6.5)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("F1 score on the test split")
    ax.set_title("Per-theme F1")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_history(run: str, path) -> None:
    file = config.REPORT_DIR / f"history_{run}.csv"
    if not file.exists():
        return
    h = pd.read_csv(file)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained")
    axes[0].plot(h.epoch, h.train_loss, label="train")
    axes[0].plot(h.epoch, h.valid_loss, label="valid")
    axes[0].set_title("Loss")
    axes[1].plot(h.epoch, h.valid_acc, label="valid accuracy")
    axes[1].plot(h.epoch, h.valid_f1, label="valid macro F1")
    axes[1].set_title("Validation scores")
    unfreeze = h.loc[h.stage == "full", "epoch"]
    for ax in axes:
        if len(unfreeze) and unfreeze.min() > 1:
            ax.axvline(unfreeze.min() - 0.5, color="grey", ls=":", lw=1)
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.legend(frameon=False)
    fig.suptitle(f"Training history: {run} (dotted line: backbone unfrozen)", fontsize=9)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_errors(table, probs, labels, path, n: int = 12) -> None:
    """The test images the model got wrong with the highest confidence."""
    y = table["label"].to_numpy()
    pred = probs.argmax(1)
    wrong = np.where(pred != y)[0]
    if len(wrong) == 0:
        return
    wrong = wrong[np.argsort(-probs[wrong, pred[wrong]])][:n]
    ds = MinifigDataset(table.iloc[wrong], eval_transform(160))
    cols = 6
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.3, rows * 1.9), layout="constrained")
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for k, (ax, i) in enumerate(zip(np.atleast_1d(axes).flat, wrong)):
        img, _ = ds[k]
        ax.imshow(denormalize(img).permute(1, 2, 0).numpy())
        ax.set_title(f"true: {labels[y[i]]}\npred: {labels[pred[i]]} {probs[i, pred[i]]:.0%}", fontsize=6)
    fig.suptitle("Most confident mistakes", fontsize=9)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_markdown(results: dict, report: pd.DataFrame, served: str) -> None:
    lines = [
        f"Test split: {results['n_test']} images, {results['split']} split.",
        "",
        "| Model | Valid macro F1 | Test accuracy | Test macro F1 | Balanced accuracy | Top-3 accuracy |",
        "|---|---|---|---|---|---|",
    ]
    runs = sorted(results["runs"].items(), key=lambda kv: -kv[1]["valid_macro_f1"])
    for name, m in runs:
        star = " (served)" if name == served else ""
        lines.append(
            f"| {name}{star} | {m['valid_macro_f1']:.3f} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} "
            f"| {m['balanced_accuracy']:.3f} | {m['top3_accuracy']:.3f} |"
        )
    b = results["baseline"]
    lines.append(
        f"| baseline: most common theme | | {b['accuracy']:.3f} | {b['macro_f1']:.3f} "
        f"| {b['balanced_accuracy']:.3f} | {b['top3_accuracy']:.3f} |"
    )
    lines += [
        "",
        f"Per theme, served model ({served}):",
        "",
        "| Theme | Precision | Recall | F1 | Test images |",
        "|---|---|---|---|---|",
    ]
    for theme, r in report.sort_values("f1-score", ascending=False).iterrows():
        lines.append(
            f"| {theme} | {r['precision']:.2f} | {r['recall']:.2f} | {r['f1-score']:.2f} | {int(r['support'])} |"
        )
    (config.REPORT_DIR / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate(runs: list[str] | None = None) -> dict:
    table = pd.read_csv(config.SPLITS_FILE)
    test = table[table.split == "test"].reset_index(drop=True)
    y = test["label"].to_numpy()
    paths = sorted(config.RUN_DIR.glob("*.pt"))
    if runs:
        paths = [p for p in paths if p.stem in runs]
    if not paths:
        raise SystemExit("no trained runs found in artifacts/runs, run python -m minifig.train first")

    results = json.loads(config.METRICS_FILE.read_text(encoding="utf-8")) if config.METRICS_FILE.exists() else {}
    results.setdefault("runs", {})
    probs_by_run = {}
    for path in paths:
        predictor = Predictor.load(path)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        probs = predict_split(predictor, test)
        probs_by_run[path.stem] = probs
        results["runs"][path.stem] = score(y, probs) | {
            "valid_macro_f1": ckpt["valid_f1"],
            "best_epoch": ckpt["best_epoch"],
        }
        m = results["runs"][path.stem]
        print(
            f"{path.stem}: test acc {m['accuracy']:.3f} macro F1 {m['macro_f1']:.3f} "
            f"(valid F1 {m['valid_macro_f1']:.3f})"
        )

    labels = predictor.labels
    results["runs"] = {k: v for k, v in results["runs"].items() if (config.RUN_DIR / f"{k}.pt").exists()}
    results["baseline"] = baseline(table[table.split == "train"], y, len(labels))
    results["n_test"] = int(len(test))
    results["split"] = ckpt["split"]
    served = max(results["runs"], key=lambda k: results["runs"][k]["valid_macro_f1"])
    results["served"] = served
    shutil.copyfile(config.RUN_DIR / f"{served}.pt", config.MODEL_FILE)

    probs = probs_by_run.get(served)
    if probs is None:
        probs = predict_split(Predictor.load(config.MODEL_FILE), test)
    pred = probs.argmax(1)
    report = pd.DataFrame(
        classification_report(
            y, pred, labels=range(len(labels)), target_names=labels, output_dict=True, zero_division=0
        )
    ).T.loc[labels]
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(config.REPORT_DIR / "per_theme.csv")
    plot_confusion(y, pred, labels, config.FIGURE_DIR / "confusion_matrix.png")
    plot_per_class(report, config.FIGURE_DIR / "per_theme_f1.png")
    plot_history(served, config.FIGURE_DIR / "training_history.png")
    plot_errors(test, probs, labels, config.FIGURE_DIR / "mistakes.png")

    config.METRICS_FILE.write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_markdown(results, report, served)
    print(f"served model: {served}, copied to {config.MODEL_FILE}")
    print((config.REPORT_DIR / "metrics.md").read_text(encoding="utf-8"))
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", help="run name, can be repeated. Default: all runs")
    evaluate(p.parse_args(argv).run)


if __name__ == "__main__":
    main()
