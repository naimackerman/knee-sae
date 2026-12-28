"""Shared building blocks for the causal-validation suite.

These helpers turn a semantically-labelled SAE feature family into causal
evidence that the downstream KL grader *uses* it: necessity (zero-ablation),
energy-matched random controls, sufficiency (keep-only), counterfactual
robustness (sparsity-respecting mean substitution), and dose-response.

The model-specific forward-pass mechanics live in
``scripts.evaluate_feature_ablation`` (loading, ``evaluate``); this module
supplies the intervention hook, control-set construction, and the effect-size
framing the paper reports. Kept dependency-light (numpy + torch) so it can
be imported by the orchestrator script and unit-tested in isolation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch

from knee_sae.activations import flatten_activation, unflatten_activation


# --------------------------------------------------------------------------- #
# Feature-family lookup
# --------------------------------------------------------------------------- #
def load_feature_family(
    feature_groups_json: str | Path, stage: str, group: str
) -> list[int]:
    """Return the sorted latent ids for one semantic group at one stage.

    ``feature_groups.json`` is nested by stage. Each group value is either a
    bare list of latent ids::

        {"stage4": {"joint_space_contour": [12, 44, ...], ...}, ...}

    or a dict carrying the ids under ``feature_ids`` alongside summary
    statistics (the format written by the annotation pipeline)::

        {"stage4": {"joint_space_contour":
            {"n": 102, "mean_max_activation": ..., "feature_ids": [12, 44, ...]}}}

    Both are accepted.
    """
    data = json.loads(Path(feature_groups_json).read_text())
    if stage not in data:
        raise KeyError(f"stage {stage!r} not in {list(data)}")
    if group not in data[stage]:
        raise KeyError(f"group {group!r} not in stage {stage}: {list(data[stage])}")
    entry = data[stage][group]
    if isinstance(entry, dict):
        if "feature_ids" not in entry:
            raise KeyError(
                f"group {group!r} is a dict without a 'feature_ids' key "
                f"(keys: {list(entry)})"
            )
        entry = entry["feature_ids"]
    return sorted(int(i) for i in entry)


# --------------------------------------------------------------------------- #
# Intervention hook (one factory, three modes)
# --------------------------------------------------------------------------- #
def make_modified_sae_hook(
    sae,
    mode: str,
    selected: torch.Tensor,
    mean_vals: torch.Tensor | None = None,
) -> Callable:
    """Build a forward hook that re-decodes the activation through the SAE with
    ``selected`` latents intervened on.

    mode:
      ``zero``      -- necessity: set the selected latents to 0.
      ``keep-only`` -- sufficiency: zero *everything except* the selected latents.
      ``mean``      -- counterfactual: replace the selected latents with
                       ``mean_vals`` (pass the mean magnitude over ALL tokens,
                       ``mean_mag_all``, for the sparsity-respecting variant;
                       passing mean-over-active forces constant firing and is
                       the destructive/invalid variant -- see the paper).
    """
    if mode == "mean" and mean_vals is None:
        raise ValueError("mode='mean' requires mean_vals (mean_mag_all[selected]).")

    def hook(_module, _inputs, output):
        flat, _ = flatten_activation(output)
        feats = sae.encode(flat.float()).clone()
        if mode == "zero":
            feats.index_fill_(dim=1, index=selected, value=0.0)
        elif mode == "keep-only":
            kept = torch.zeros_like(feats)
            kept.index_copy_(
                dim=1, index=selected, source=feats.index_select(dim=1, index=selected)
            )
            feats = kept
        elif mode == "mean":
            feats[:, selected] = mean_vals
        else:  # pragma: no cover - guarded by argparse choices
            raise ValueError(f"unknown mode {mode!r}")
        recon = sae.decode(feats)
        return unflatten_activation(recon.to(dtype=output.dtype), tuple(output.shape))

    return hook


# --------------------------------------------------------------------------- #
# Energy-matched random control sets
# --------------------------------------------------------------------------- #
def energy_matched_controls(
    target_ids: Iterable[int],
    energy: np.ndarray,
    n_sets: int = 10,
    seed: int = 0,
    tol_pct: float = 5.0,
) -> list[np.ndarray]:
    """Random latent sets of the same size as ``target_ids``, matched to the
    targets on per-latent energy percentile so a control-vs-target contrast is
    not confounded by how active the latents are.

    ``energy`` is indexed by latent id (len == latent_dim); ``mean_mag_all``
    (mean activation magnitude over all tokens) is the energy proxy used in the
    paper. Each returned set is disjoint from ``target_ids``.
    """
    energy = np.asarray(energy, float)
    target_ids = np.asarray(sorted(target_ids), int)
    L = len(energy)
    order = np.argsort(energy)
    pct = np.empty(L)
    pct[order] = np.linspace(0, 100, L)
    tgt = set(target_ids.tolist())
    pool = np.array([i for i in range(L) if i not in tgt])
    pool_pct = pct[pool]
    rng = np.random.default_rng(seed)
    sets: list[np.ndarray] = []
    for _ in range(n_sets):
        used: set[int] = set()
        chosen: list[int] = []
        for tid in target_ids:
            lo, hi = pct[tid] - tol_pct, pct[tid] + tol_pct
            cand = pool[(pool_pct >= lo) & (pool_pct <= hi)]
            cand = np.array([c for c in cand if c not in used])
            if len(cand) == 0:  # widen if the percentile window is empty
                nearest = pool[np.argsort(np.abs(pool_pct - pct[tid]))][:50]
                cand = np.array([c for c in nearest if c not in used])
            pick = int(rng.choice(cand))
            chosen.append(pick)
            used.add(pick)
        sets.append(np.array(sorted(chosen)))
    return sets


# --------------------------------------------------------------------------- #
# Effect-size framing (matches the paper's reporting rules)
# --------------------------------------------------------------------------- #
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
    """Ablation delta as a multiple of the SAE reconstruction fidelity gap."""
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
    """Label a dose-response curve honestly. A step whose change is inside the
    control band (2*control_sd) is a plateau, not a rise."""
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
