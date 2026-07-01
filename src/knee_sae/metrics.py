"""Small metric helpers avoiding an extra dependency on patella internals."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import cohen_kappa_score


def quadratic_weighted_kappa(targets: np.ndarray, predictions: np.ndarray) -> float | None:
    value = float(cohen_kappa_score(targets, predictions, weights="quadratic"))
    if not np.isfinite(value):
        return None
    return value
