"""Score every trained run on the test split and pick the model to serve.

    python -m minifig.evaluate            # all runs in artifacts/runs
    python -m minifig.evaluate --run resnet18_finetune

The served model (artifacts/model.pt) is the run with the best validation
macro F1, so the test split never decides which model wins. Each run's logits
on the validation, test and held-out photos are saved to artifacts/predictions
for minifig.stats. Runs trained on another set of classes are skipped.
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
def predict_logits(predictor: Predictor, table: pd.DataFrame, batch_size: int = 64) -> np.ndarray:
    if len(table) == 0:
        return np.zeros((0, len(predictor.labels)), dtype=np.float32)
    loader = DataLoader(MinifigDataset(table, predictor.transform), batch_size=batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = predictor.model.to(device).eval()
    out = [model(x.to(device)).float().cpu() for x, _ in loader]
    predictor.model.to("cpu")
    return torch.cat(out).numpy()


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def class_names(table: pd.DataFrame) -> list[str]:
    known = table[table["label"] >= 0]
    return known.drop_duplicates("label").sort_values("label")["category"].tolist()


def score(y: np.ndarray, probs: np.ndarray, other: int | None = None) -> dict:
    """Test metrics. With an Other class, also accuracy on the named themes alone."""
    pred = probs.argmax(1)
    top3 = np.argsort(-probs, axis=1)[:, :3]
    out = {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "top3_accuracy": float(np.mean([t in row for t, row in zip(y, top3)])),
    }
    if other is not None:
        named = y != other
        out["named_theme_accuracy"] = float(np.mean(pred[named] == y[named]))
        out["other_recall"] = float(np.mean(pred[~named] == other)) if (~named).any() else float("nan")
    return out


def baseline(train: pd.DataFrame, y: np.ndarray, n_classes: int, other: int | None = None) -> dict:
    """Predict by training frequency: the most common class first, then the next ones."""
    freq = np.bincount(train["label"], minlength=n_classes) / len(train)
    return score(y, np.tile(freq, (len(y), 1)), other)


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
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.55, rows * 1.95), layout="constrained")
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
    has_other = "named_theme_accuracy" in results["baseline"]
    extra_head = " Named-theme accuracy | Other recall |" if has_other else ""
    lines = [
        f"Test split: {results['n_test']} images, {results['split']} split, classes: {', '.join(results['labels'])}.",
        "",
        "| Model | Valid macro F1 | Test accuracy | Test macro F1 | Balanced accuracy | Top-3 accuracy |" + extra_head,
        "|---|---|---|---|---|---|" + ("---|---|" if has_other else ""),
    ]

    def extra(m: dict) -> str:
        return f" {m['named_theme_accuracy']:.3f} | {m['other_recall']:.3f} |" if has_other else ""

    runs = sorted(results["runs"].items(), key=lambda kv: -kv[1]["valid_macro_f1"])
    for name, m in runs:
        star = " (served)" if name == served else ""
        lines.append(
            f"| {name}{star} | {m['valid_macro_f1']:.3f} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} "
            f"| {m['balanced_accuracy']:.3f} | {m['top3_accuracy']:.3f} |" + extra(m)
        )
    b = results["baseline"]
    lines.append(
        f"| baseline: most common class | | {b['accuracy']:.3f} | {b['macro_f1']:.3f} "
        f"| {b['balanced_accuracy']:.3f} | {b['top3_accuracy']:.3f} |" + extra(b)
    )
    if results.get("n_unknown"):
        m = results["runs"][served]
        lines += [
            "",
            f"Held-out themes ({results['n_unknown']} photos, never seen in training): "
            f"the served model calls {m['unknown_as_other']:.1%} of them Other theme.",
        ]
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
    labels = class_names(table)
    other = labels.index("Other theme") if "Other theme" in labels else None
    parts = {name: table[table.split == name].reset_index(drop=True) for name in ("valid", "test", "unknown")}
    test = parts["test"]
    y = test["label"].to_numpy()

    paths = sorted(config.RUN_DIR.glob("*.pt"))
    if runs:
        paths = [p for p in paths if p.stem in runs]
    results = json.loads(config.METRICS_FILE.read_text(encoding="utf-8")) if config.METRICS_FILE.exists() else {}
    if results.get("labels") != labels:
        results = {}  # the classes changed, so older scores no longer compare
    results.setdefault("runs", {})
    config.PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

    probs_by_run, kept = {}, []
    for path in paths:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if ckpt["labels"] != labels:
            print(f"{path.stem}: skipped, trained on other classes than the current splits")
            continue
        predictor = Predictor.load(path)
        logits = {name: predict_logits(predictor, part) for name, part in parts.items()}
        np.savez_compressed(
            config.PREDICTION_DIR / f"{path.stem}.npz",
            **{f"logits_{k}": v for k, v in logits.items()},
            **{f"y_{k}": part["label"].to_numpy() for k, part in parts.items()},
            group_test=np.asarray(test["group"].astype(str).tolist(), dtype="U"),
        )
        probs = softmax(logits["test"])
        probs_by_run[path.stem] = probs
        m = score(y, probs, other) | {"valid_macro_f1": ckpt["valid_f1"], "best_epoch": ckpt["best_epoch"]}
        if other is not None and len(parts["unknown"]):
            m["unknown_as_other"] = float(np.mean(logits["unknown"].argmax(1) == other))
        results["runs"][path.stem] = m
        kept.append(path)
        print(
            f"{path.stem}: test acc {m['accuracy']:.3f} macro F1 {m['macro_f1']:.3f} "
            f"(valid F1 {m['valid_macro_f1']:.3f})"
        )
    if not kept and not results["runs"]:
        raise SystemExit("no trained runs for the current splits in artifacts/runs, run python -m minifig.train first")

    results["runs"] = {k: v for k, v in results["runs"].items() if (config.RUN_DIR / f"{k}.pt").exists()}
    results["labels"] = labels
    results["baseline"] = baseline(table[table.split == "train"], y, len(labels), other)
    results["n_test"] = int(len(test))
    results["n_unknown"] = int(len(parts["unknown"]))
    results["split"] = "group" if (table.groupby("group")["split"].nunique() <= 1).all() else "random"
    served = max(results["runs"], key=lambda k: results["runs"][k]["valid_macro_f1"])
    results["served"] = served
    shutil.copyfile(config.RUN_DIR / f"{served}.pt", config.MODEL_FILE)

    probs = probs_by_run.get(served)
    if probs is None:
        probs = softmax(predict_logits(Predictor.load(config.MODEL_FILE), test))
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
