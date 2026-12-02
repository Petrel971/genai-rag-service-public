"""Statistiques de l'évaluation (cours S8) : intervalles de confiance et accord entre juges."""
import numpy as np


def bootstrap_ci(xs, n=10_000, seed=0, level=95):
    """Moyenne et intervalle de confiance bootstrap (percentiles) d'une liste de 0/1."""
    a = np.asarray(list(xs), float)
    if len(a) == 0:
        return None, (None, None)
    rng = np.random.default_rng(seed)
    means = a[rng.integers(0, len(a), size=(n, len(a)))].mean(axis=1)
    lo, hi = np.percentile(means, [(100 - level) / 2, 100 - (100 - level) / 2])
    return float(a.mean()), (float(lo), float(hi))


def bootstrap_diff(a, b, n=10_000, seed=0, level=95):
    """Différence appariée b − a sur les mêmes questions, avec son intervalle de confiance.

    Si l'intervalle contient 0, l'amélioration n'est pas démontrée."""
    a, b = np.asarray(list(a), float), np.asarray(list(b), float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    diffs = (b[idx] - a[idx]).mean(axis=1)
    lo, hi = np.percentile(diffs, [(100 - level) / 2, 100 - (100 - level) / 2])
    return float((b - a).mean()), (float(lo), float(hi))


def cohen_kappa(x, y):
    """Accord entre deux juges au-delà du hasard (κ de Cohen) sur des étiquettes."""
    x, y = list(x), list(y)
    n = len(x)
    if n == 0:
        return None
    po = sum(a == b for a, b in zip(x, y)) / n
    pe = sum((x.count(lab) / n) * (y.count(lab) / n) for lab in set(x) | set(y))
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)

