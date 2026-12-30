from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch

from knee_sae.activations import flatten_activation, unflatten_activation


def load_feature_family(feature_groups_json: str | Path, stage: str, group: str) -> list[int]:
    groups = json.loads(Path(feature_groups_json).read_text())
    return sorted(int(i) for i in groups[stage][group]["feature_ids"])


def sae_hook(
    sae,
    mode: str | None = None,
    selected: Iterable[int] = (),
    means: np.ndarray | None = None,
    restore_error: bool = False,
    observe: Callable[[torch.Tensor], None] | None = None,
) -> Callable:
    """Replace a layer's output by its SAE reconstruction, with ``selected`` latents edited.

    ``mode`` is None (no edit), "zero" (necessity), "keep-only" (sufficiency) or
    "mean" (set to ``means``, one value per latent). ``observe`` receives the
    unedited latents.
    """
    if mode not in (None, "zero", "keep-only", "mean"):
        raise ValueError(f"unknown mode {mode!r}")
    ids = sorted(int(i) for i in selected)
    index = torch.tensor(ids, dtype=torch.long, device=sae.decoder.weight.device)
    if mode == "mean":
        values = torch.tensor(np.asarray(means)[ids], dtype=torch.float32, device=index.device)

    def hook(_module, _inputs, output):
        x = flatten_activation(output)[0].float()
        latents = sae.encode(x)
        if observe is not None:
            observe(latents)
        edited = latents
        if mode == "zero":
            edited = latents.index_fill(1, index, 0.0)
        elif mode == "keep-only":
            edited = torch.zeros_like(latents).index_copy(1, index, latents.index_select(1, index))
        elif mode == "mean":
            edited = latents.clone()
            edited[:, index] = values
        result = sae.decode(edited)
        if restore_error:
            result = result + (x - sae.decode(latents))
        return unflatten_activation(result.to(dtype=output.dtype), output.shape)

    return hook


@contextmanager
def hooked(module: torch.nn.Module, hook: Callable | None):
    """Attach ``hook`` for the duration of a ``with`` block. None leaves the model unchanged."""
    handle = None if hook is None else module.register_forward_hook(hook)
    try:
        yield
    finally:
        if handle is not None:
            handle.remove()


def energy_matched_controls(
    target_ids: Iterable[int],
    energy: np.ndarray,
    n_sets: int = 10,
    seed: int = 0,
    tol_pct: float = 5.0,
) -> list[np.ndarray]:
    """Random latent sets, disjoint from the targets, matched on energy percentile (+-``tol_pct``)."""
    energy = np.asarray(energy, float)
    targets = sorted(int(i) for i in target_ids)
    percentile = np.empty(len(energy))
    percentile[np.argsort(energy)] = np.linspace(0, 100, len(energy))
    pool = np.setdiff1d(np.arange(len(energy)), targets)
    gap = np.abs(percentile[pool][None, :] - percentile[targets][:, None])

    rng = np.random.default_rng(seed)
    sets = []
    for _ in range(n_sets):
        free = np.ones(len(pool), dtype=bool)
        for row in gap:
            candidates = np.flatnonzero(free & (row <= tol_pct))
            if len(candidates) == 0:
                raise ValueError("no unused latent within the energy window; increase tol_pct")
            free[rng.choice(candidates)] = False
        sets.append(pool[~free])
    return sets


def relative_effect(baseline: float, ablated: float) -> dict:
    delta = ablated - baseline
    return {
        "baseline": baseline,
        "ablated": ablated,
        "delta": delta,
        "relative": delta / baseline if baseline else float("nan"),
        "relative_pct": 100.0 * delta / baseline if baseline else float("nan"),
    }


def vs_reconstruction(delta: float, recon_gap: float) -> dict:
    return {
        "delta": delta,
        "recon_gap": recon_gap,
        "ratio": abs(delta) / abs(recon_gap) if recon_gap else float("inf"),
    }


def control_stats(target_delta: float, control_deltas: Iterable[float]) -> dict:
    c = np.asarray(list(control_deltas), float)
    mean = float(c.mean())
    sd = float(c.std(ddof=1)) if len(c) > 1 else 0.0
    return {
        "target_delta": target_delta,
        "control_mean": mean,
        "control_sd": sd,
        "control_min": float(c.min()),
        "control_max": float(c.max()),
        "ratio_to_mean": abs(target_delta) / abs(mean) if mean else float("inf"),
        "ratio_to_sd": abs(target_delta) / sd if sd else float("inf"),
        "n_control": int(len(c)),
    }


def sufficiency_contrast(
    keep_target_qwk: float, keep_random_qwks: Iterable[float], baseline: float
) -> dict:
    r = np.asarray(list(keep_random_qwks), float)

    def retained(x: float) -> float:
        return x / baseline if baseline else float("nan")

    rnd_mean = float(r.mean())
    return {
        "keep_target_qwk": keep_target_qwk,
        "keep_target_retained": retained(keep_target_qwk),
        "keep_random_mean_qwk": rnd_mean,
        "keep_random_retained": retained(rnd_mean),
        "keep_random_sd_qwk": float(r.std(ddof=1)) if len(r) > 1 else 0.0,
        "fold_advantage": retained(keep_target_qwk) / retained(rnd_mean)
        if retained(rnd_mean)
        else float("inf"),
    }


def classify_dose(sizes: Iterable[int], deltas: Iterable[float], control_sd: float) -> dict:
    # Steps smaller than two control SDs count as a plateau.
    sizes = np.asarray(list(sizes), float)
    deltas = np.asarray(list(deltas), float)
    o = np.argsort(sizes)
    sizes, deltas = sizes[o], deltas[o]
    band = 2.0 * control_sd
    steps = np.diff(np.abs(deltas))
    growing = steps > band
    plateaued = np.abs(steps) <= band
    if len(steps) and growing.all():
        label = "monotone"
    elif growing.any() and plateaued[len(plateaued) // 2 :].any():
        label = "increases then saturates"
    else:
        label = "flat/noisy"
    return {
        "label": label,
        "sizes": sizes.astype(int).tolist(),
        "abs_deltas": np.abs(deltas).tolist(),
        "control_band": band,
    }
