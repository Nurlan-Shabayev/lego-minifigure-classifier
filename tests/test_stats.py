import numpy as np

from minifig.evaluate import softmax
from minifig.stats import Run, fit_temperature, group_bootstrap, mcnemar, open_set, reliability, seed_summary


def test_group_bootstrap_keeps_groups_whole():
    groups = np.array(["a", "a", "b", "c", "c", "c"])
    for idx in group_bootstrap(groups, 50, seed=0):
        drawn = groups[idx]
        for g in "abc":
            assert np.sum(drawn == g) % np.sum(groups == g) == 0


def test_mcnemar_counts_disagreements_only():
    y = np.array([0, 1, 1, 0, 1, 0])
    a = np.array([0, 1, 1, 0, 0, 1])
    b = np.array([0, 0, 1, 1, 0, 1])
    m = mcnemar(y, a, b)
    assert (m["only_served_right"], m["only_other_right"]) == (2, 0)
    assert 0 < m["p_value"] <= 1


def test_temperature_scaling_recovers_overconfidence():
    rng = np.random.default_rng(0)
    true_logits = rng.normal(size=(4000, 5)) * 2
    y = np.array([rng.choice(5, p=p) for p in softmax(true_logits)])
    overconfident = true_logits * 3  # what a model that is 3x too sure would output
    t = fit_temperature(overconfident, y)
    assert 2.5 < t < 3.5
    ece_before, _ = reliability(softmax(overconfident), y)
    ece_after, _ = reliability(softmax(overconfident, t), y)
    assert ece_after < ece_before


def test_seed_summary_groups_by_name():
    results = {
        "m": {"accuracy": 0.9, "macro_f1": 0.8},
        "m_seed1": {"accuracy": 0.8, "macro_f1": 0.7},
        "x": {"accuracy": 1},
    }
    s = seed_summary(results)
    assert list(s) == ["m"]
    assert abs(s["m"]["accuracy"]["mean"] - 0.85) < 1e-9


def test_open_set_separates_confident_from_flat():
    rng = np.random.default_rng(1)
    other = 3

    def confident(n):
        y = rng.integers(0, 3, n)
        logits = rng.normal(size=(n, 4))
        logits[np.arange(n), y] += 6
        return logits, y

    lv, yv = confident(300)
    lt, yt = confident(300)
    lu = rng.normal(size=(100, 4)) * 0.3  # flat: looks like no named theme
    run = Run("m", {"valid": lv, "test": lt, "unknown": lu}, {"valid": yv, "test": yt}, np.arange(300).astype(str))
    o = open_set(run, 1.0, other)
    assert o["auroc"] > 0.95
    assert 0.9 < o["named_kept"] <= 1.0
    assert o["unknown_flagged"] > 0.8
