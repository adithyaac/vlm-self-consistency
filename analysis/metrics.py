"""Agreement statistics: Cohen's kappa, AUROC, and the bootstrap over images."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def cohen_kappa(a, b) -> float:
    """Chance-corrected agreement between two label sequences of equal length."""
    a, b = pd.Series(list(a), dtype=object), pd.Series(list(b), dtype=object)
    if len(a) == 0:
        return float("nan")
    cats = sorted(set(a) | set(b))
    p_o = float((a.values == b.values).mean())
    p_e = sum(float((a == c).mean()) * float((b == c).mean()) for c in cats)
    return float("nan") if p_e >= 1 else (p_o - p_e) / (1 - p_e)


def auroc(scores, positive) -> float:
    """Area under the ROC curve (Mann-Whitney), ties counted as half."""
    s = pd.Series(list(scores), dtype=float)
    y = pd.Series(list(positive), dtype=bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = s.rank(method="average")
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap_ci(per_image: pd.DataFrame, stat: Callable[[dict], float],
                 n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> tuple[float, float, float]:
    """Estimate and percentile interval of stat(column sums), resampling images.

    per_image has one row per image and columns of counts (numerators and
    denominators); stat turns a dict of column sums into the statistic. All the
    findings of one image stay together.
    """
    cols = list(per_image.columns)
    arr = per_image.to_numpy(dtype=float)
    estimate = stat(dict(zip(cols, arr.sum(axis=0))))
    if len(arr) == 0:
        return estimate, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    sums = arr[idx].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        vals = np.array([stat(dict(zip(cols, s))) for s in sums], dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return estimate, float("nan"), float("nan")
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(vals, [tail, 100 - tail])
    return estimate, float(lo), float(hi)


def safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else float("nan")
