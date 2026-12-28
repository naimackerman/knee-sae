"""Rules that carry a latent family from one SAE dictionary to another."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

DEFAULT_THRESHOLD = 0.7


def decoder_cosine(reference, target) -> np.ndarray:
    """Cosine similarity of decoder directions, ``[reference, target]``."""
    a, b = (F.normalize(s.decoder.weight.detach().cpu().double(), dim=0) for s in (reference, target))
    return (a.T @ b).numpy()


@torch.no_grad()
def activation_correlation(reference, target, tokens: torch.Tensor, batch: int = 6272) -> np.ndarray:
    """Pearson correlation of latent activations over ``tokens``, ``[reference, target]``.

    Pairs that involve a latent that never varies get correlation -1.
    """
    device = reference.decoder.weight.device
    n_ref, n_tgt = reference.decoder.weight.shape[1], target.decoder.weight.shape[1]
    cross = torch.zeros(n_ref, n_tgt, device=device)
    sums = [torch.zeros(n, device=device) for n in (n_ref, n_ref, n_tgt, n_tgt)]
    for chunk in tokens.split(batch):
        x = chunk.to(device)
        r, t = reference.encode(x), target.encode(x)
        cross += r.T @ t
        for total, value in zip(sums, (r.sum(0), (r * r).sum(0), t.sum(0), (t * t).sum(0))):
            total += value
    cross, r1, r2, t1, t2 = ((v.cpu().double() / len(tokens)) for v in (cross, *sums))
    var_r, var_t = r2 - r1**2, t2 - t1**2
    corr = (cross - torch.outer(r1, t1)) / torch.sqrt(torch.outer(var_r.clamp_min(1e-12), var_t.clamp_min(1e-12)))
    corr[var_r <= 1e-10] = -1.0
    corr[:, var_t <= 1e-10] = -1.0
    return corr.numpy()


def match_best(similarity: np.ndarray, family, threshold: float | None = None) -> np.ndarray:
    """Most similar target of each family latent, without duplicates.

    With a ``threshold``, family latents without a close enough target are dropped.
    """
    rows = similarity[np.asarray(family, int)]
    best = rows.argmax(1)
    if threshold is not None:
        best = best[rows.max(1) >= threshold]
    return np.unique(best)


def match_one_to_one(similarity: np.ndarray, family) -> np.ndarray:
    """Targets of the one-to-one assignment with the highest total similarity."""
    return np.sort(linear_sum_assignment(-similarity[np.asarray(family, int)])[1])


def matching_rules(cosine: np.ndarray, correlation: np.ndarray,
                   threshold: float = DEFAULT_THRESHOLD) -> dict[str, Callable]:
    """All rules compared in the paper, as functions of a reference family."""
    return {
        "cosine": lambda f: match_best(cosine, f),
        "cosine_one_to_one": lambda f: match_one_to_one(cosine, f),
        "cosine_threshold": lambda f: match_best(cosine, f, threshold),
        "activation": lambda f: match_best(correlation, f),
        "activation_one_to_one": lambda f: match_one_to_one(correlation, f),
        "activation_threshold": lambda f: match_best(correlation, f, threshold),
    }
