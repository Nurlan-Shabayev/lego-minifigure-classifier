"""Statistics on the evaluated runs: how sure we can be of the numbers.

    python -m minifig.stats          # after python -m minifig.evaluate

- Bootstrap confidence intervals, resampling whole figure groups, since the
  variants of one figure are not independent photos.
- Exact McNemar tests of the served model against every other run, on the
  same test photos.
- Mean and standard deviation over seeds, for runs trained more than once.
- Calibration: temperature scaling fitted on the validation split, expected
  calibration error before and after, and a reliability diagram.
- Unknown themes: how well the calibrated confidence separates the held-out
  themes from the named ones (AUROC), and a threshold for "Not sure" set on
  the validation split.

Writes reports/stats.md, reports/stats.json, two figures, and
artifacts/calibration.json, which the browser export reads.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402

from minifig import config  # noqa: E402
from minifig.evaluate import softmax  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8})

OTHER = "Other theme"
KEEP_SHARE = 0.95  # share of named-theme validation photos that the threshold lets through


@dataclass
class Run:
    name: str
    logits: dict
    y: dict
    groups: np.ndarray


def load_runs() -> tuple[dict[str, Run], dict]:
    metrics = json.loads(config.METRICS_FILE.read_text(encoding="utf-8"))
    runs = {}
    for name in metrics["runs"]:
        path = config.PREDICTION_DIR / f"{name}.npz"
        if not path.exists():
            continue
        d = np.load(path, allow_pickle=False)
        logits = {k[7:]: d[k] for k in d.files if k.startswith("logits_")}
        y = {k[2:]: d[k] for k in d.files if k.startswith("y_")}
        runs[name] = Run(name, logits, y, d["group_test"])
    if metrics["served"] not in runs:
        raise SystemExit("no saved predictions for the served model, run python -m minifig.evaluate first")
    return runs, metrics


# ---- confidence intervals -------------------------------------------------


def group_bootstrap(groups: np.ndarray, n_boot: int, seed: int) -> list[np.ndarray]:
    """Index sets for resamples that draw whole groups with replacement."""
    rng = np.random.default_rng(seed)
    uniq, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(uniq))]
    out = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(uniq), len(uniq))
        out.append(np.concatenate([members[g] for g in picked]))
    return out


def metric_fns(n_classes: int, other: int | None):
    labels = list(range(n_classes))

    def acc(y, p):
        return float(np.mean(y == p))

    def macro_f1(y, p):
        return float(f1_score(y, p, labels=labels, average="macro", zero_division=0))

    fns = {"accuracy": acc, "macro_f1": macro_f1}
    if other is not None:

        def named(y, p):
            m = y != other
            return float(np.mean(y[m] == p[m]))

        fns["named_theme_accuracy"] = named
    return fns


def bootstrap_ci(y, pred, resamples, fns, level: float = 0.95) -> dict:
    out = {}
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    for name, fn in fns.items():
        values = np.array([fn(y[idx], pred[idx]) for idx in resamples])
        out[name] = {
            "estimate": fn(y, pred),
            "lo": float(np.quantile(values, lo_q)),
            "hi": float(np.quantile(values, hi_q)),
        }
    return out


# ---- comparisons -----------------------------------------------------------


def mcnemar(y, pred_a, pred_b) -> dict:
    """Exact McNemar test: only the photos where exactly one model is right count."""
    a_right, b_right = pred_a == y, pred_b == y
    only_a, only_b = int(np.sum(a_right & ~b_right)), int(np.sum(~a_right & b_right))
    n = only_a + only_b
    p = binomtest(min(only_a, only_b), n, 0.5).pvalue if n else 1.0
    return {"only_served_right": only_a, "only_other_right": only_b, "p_value": float(p)}


def seed_summary(results: dict) -> dict:
    """Mean and SD for runs that differ only in their seed."""
    families: dict[str, list[str]] = {}
    for name in results:
        families.setdefault(re.sub(r"_seed\d+$", "", name), []).append(name)
    out = {}
    for family, names in families.items():
        if len(names) < 2:
            continue
        row = {"runs": sorted(names)}
        for key in ("accuracy", "macro_f1", "named_theme_accuracy"):
            vals = [results[n][key] for n in names if key in results[n]]
            if vals:
                row[key] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))}
        out[family] = row
    return out


# ---- calibration ------------------------------------------------------------


def nll(logits, y, temperature: float) -> float:
    p = softmax(logits, temperature)
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None))))


def fit_temperature(logits, y) -> float:
    res = minimize_scalar(lambda t: nll(logits, y, np.exp(t)), bounds=(np.log(0.05), np.log(20)), method="bounded")
    return float(np.exp(res.x))


def reliability(probs, y, n_bins: int = 15):
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    bins = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    rows, ece = [], 0.0
    for b in range(n_bins):
        m = bins == b
        if not m.any():
            continue
        acc, c = correct[m].mean(), conf[m].mean()
        ece += m.mean() * abs(acc - c)
        rows.append((c, acc, int(m.sum())))
    return float(ece), rows


def plot_reliability(before, after, temperature, path) -> None:
    fig, ax = plt.subplots(figsize=(4.4, 4.0), layout="constrained")
    ax.plot([0, 1], [0, 1], color="grey", ls=":", lw=1, label="perfect calibration")
    for (ece, rows), name, color in [
        (before, "before", "#E45756"),
        (after, f"after (T = {temperature:.2f})", "#4C78A8"),
    ]:
        c, a, _ = zip(*rows)
        ax.plot(c, a, marker="o", ms=3, color=color, label=f"{name}, ECE {ece:.3f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence of the top prediction")
    ax.set_ylabel("Share of those predictions that are right")
    ax.set_title("Calibration on the test split")
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---- unknown themes ---------------------------------------------------------


def known_score(probs: np.ndarray, other: int | None) -> np.ndarray:
    """How strongly a photo looks like one of the named themes: its top named-theme probability."""
    named = probs if other is None else np.delete(probs, other, axis=1)
    return named.max(1)


def open_set(run: Run, temperature: float, other: int | None) -> dict | None:
    if "unknown" not in run.logits or len(run.logits["unknown"]) == 0:
        return None
    pv, pt, pu = (softmax(run.logits[k], temperature) for k in ("valid", "test", "unknown"))
    yv, yt = run.y["valid"], run.y["test"]
    named_v = yv != other if other is not None else np.ones(len(yv), bool)
    named_t = yt != other if other is not None else np.ones(len(yt), bool)

    threshold = float(np.quantile(known_score(pv[named_v], other), 1 - KEEP_SHARE))

    def flagged(p):
        """'Other theme' or 'Not sure': anything the demo would not name as a theme."""
        is_other = p.argmax(1) == other if other is not None else np.zeros(len(p), bool)
        return is_other | (known_score(p, other) < threshold)

    s_known, s_unknown = known_score(pt[named_t], other), known_score(pu, other)
    auroc = roc_auc_score(np.r_[np.zeros(len(s_known)), np.ones(len(s_unknown))], np.r_[-s_known, -s_unknown])
    kept = ~flagged(pt[named_t])
    right = pt[named_t].argmax(1) == yt[named_t]
    return {
        "threshold": threshold,
        "auroc": float(auroc),
        "unknown_flagged": float(flagged(pu).mean()),
        "unknown_called_other": float((pu.argmax(1) == other).mean()) if other is not None else None,
        "named_kept": float(kept.mean()),
        "accuracy_when_kept": float(right[kept].mean()) if kept.any() else float("nan"),
        "n_unknown": int(len(pu)),
        "scores": (s_known, s_unknown),
    }


def plot_open_set(result: dict, path) -> None:
    s_known, s_unknown = result["scores"]
    fig, ax = plt.subplots(figsize=(5.6, 3.0), layout="constrained")
    bins = np.linspace(0, 1, 26)
    ax.hist(s_known, bins=bins, alpha=0.6, density=True, color="#4C78A8", label="named themes (test)")
    ax.hist(s_unknown, bins=bins, alpha=0.6, density=True, color="#E45756", label="held-out themes")
    ax.axvline(result["threshold"], color="black", ls="--", lw=1, label=f"'Not sure' below {result['threshold']:.2f}")
    ax.set_xlabel("Top named-theme probability after calibration")
    ax.set_ylabel("Density")
    ax.set_title(f"Telling unknown themes apart (AUROC {result['auroc']:.3f})")
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---- report -------------------------------------------------------------------


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def write_markdown(out: dict) -> str:
    s = out["served"]
    lines = [
        "# Statistics",
        "",
        f"Served model: {s}. Test photos: {out['n_test']}, "
        f"{out['n_groups']} figure groups. Intervals: 95% group bootstrap, {out['n_boot']} resamples.",
        "",
    ]
    names = {"accuracy": "Accuracy", "macro_f1": "Macro F1", "named_theme_accuracy": "Named-theme accuracy"}
    lines += ["| Model | " + " | ".join(names[k] for k in out["ci"][s]) + " |", "|---|" + "---|" * len(out["ci"][s])]
    for name, ci in out["ci"].items():
        cells = [f"{v['estimate']:.3f} ({v['lo']:.3f} to {v['hi']:.3f})" for v in ci.values()]
        lines.append(f"| {name}{' (served)' if name == s else ''} | " + " | ".join(cells) + " |")
    if out["mcnemar"]:
        lines += [
            "",
            "Exact McNemar tests against the served model (photos where only one of the two is right):",
            "",
            "| Other run | Only served right | Only other right | p |",
            "|---|---|---|---|",
        ]
        for name, m in out["mcnemar"].items():
            p = "<0.001" if m["p_value"] < 0.001 else f"{m['p_value']:.3f}"
            lines.append(f"| {name} | {m['only_served_right']} | {m['only_other_right']} | {p} |")
    if out["seeds"]:
        lines += ["", "Over seeds (mean ± SD):", "", "| Model | Runs | Accuracy | Macro F1 |", "|---|---|---|---|"]
        for fam, r in out["seeds"].items():
            lines.append(
                f"| {fam} | {len(r['runs'])} | {r['accuracy']['mean']:.3f} ± {r['accuracy']['sd']:.3f} "
                f"| {r['macro_f1']['mean']:.3f} ± {r['macro_f1']['sd']:.3f} |"
            )
    c = out["calibration"]
    lines += [
        "",
        f"Calibration: temperature {c['temperature']:.2f} fitted on the validation split. "
        f"Expected calibration error on test {c['ece_before']:.3f} before, {c['ece_after']:.3f} after.",
    ]
    o = out.get("open_set")
    if o:
        lines += [
            "",
            f"Held-out themes: {o['n_unknown']} photos from themes never seen in training.",
            "",
            f"- AUROC, held-out vs named-theme test photos: {o['auroc']:.3f}",
            f"- 'Not sure' threshold, set on validation to keep {pct(KEEP_SHARE)} of named photos: "
            f"{o['threshold']:.2f}",
            f"- Held-out photos flagged as Other theme or Not sure: {pct(o['unknown_flagged'])}"
            + (
                f" (called Other theme: {pct(o['unknown_called_other'])})"
                if o["unknown_called_other"] is not None
                else ""
            ),
            f"- Named-theme test photos kept: {pct(o['named_kept'])}, "
            f"and {pct(o['accuracy_when_kept'])} of those are right",
        ]
    text = "\n".join(lines) + "\n"
    (config.REPORT_DIR / "stats.md").write_text(text, encoding="utf-8")
    return text


def run_stats(n_boot: int = 2000, seed: int = config.RANDOM_STATE) -> dict:
    runs, metrics = load_runs()
    labels = metrics["labels"]
    other = labels.index(OTHER) if OTHER in labels else None
    served = runs[metrics["served"]]
    y = served.y["test"]
    resamples = group_bootstrap(served.groups, n_boot, seed)
    fns = metric_fns(len(labels), other)

    preds = {name: r.logits["test"].argmax(1) for name, r in runs.items()}
    order = [served.name] + sorted(n for n in runs if n != served.name)
    out = {
        "served": served.name,
        "n_test": int(len(y)),
        "n_groups": int(len(np.unique(served.groups))),
        "n_boot": n_boot,
        "ci": {n: bootstrap_ci(y, preds[n], resamples, fns) for n in order},
        "mcnemar": {n: mcnemar(y, preds[served.name], preds[n]) for n in order[1:]},
        "seeds": seed_summary(metrics["runs"]),
    }

    temperature = fit_temperature(served.logits["valid"], served.y["valid"])
    before = reliability(softmax(served.logits["test"]), y)
    after = reliability(softmax(served.logits["test"], temperature), y)
    out["calibration"] = {"temperature": temperature, "ece_before": before[0], "ece_after": after[0]}
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_reliability(before, after, temperature, config.FIGURE_DIR / "calibration.png")

    o = open_set(served, temperature, other)
    calibration = {"model": served.name, "temperature": temperature, "other_label": other}
    if o:
        plot_open_set(o, config.FIGURE_DIR / "unknown_themes.png")
        o.pop("scores")
        out["open_set"] = o
        calibration["threshold"] = o["threshold"]
    config.CALIBRATION_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.CALIBRATION_FILE.write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    (config.REPORT_DIR / "stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(write_markdown(out))
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bootstrap", type=int, default=2000, help="number of bootstrap resamples")
    run_stats(p.parse_args(argv).bootstrap)


if __name__ == "__main__":
    main()
