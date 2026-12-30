"""Inputs, statistics and output format shared by the study scripts."""

from __future__ import annotations

import json
import os
import re
from functools import cached_property
from pathlib import Path

import numpy as np
import torch

from knee_sae.causal_validation import energy_matched_controls
from knee_sae.metrics import quadratic_weighted_kappa
from knee_sae.pooled import GraderHead, PooledEvaluator, load_tokens, pooled_codes
from knee_sae.sae import load_sae

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
REFERENCE_SEED = 0


def _path(variable: str, default: str) -> Path:
    return Path(os.environ.get(variable, ROOT / default))


def sae_path(seed: int) -> Path:
    """Checkpoint of the dictionary trained with ``seed`` (0 is the annotated one)."""
    if seed == REFERENCE_SEED:
        return _path("KNEE_SAE_REFERENCE_SAE", "outputs/research_runs/cuda_stage4_cached_new/sae_runs/stage4_x8/best.pt")
    return _path("KNEE_SAE_SEED_ROOT", "outputs/seed_replication") / f"seed{seed}/sae_runs/stage4_x8/best.pt"


def clinician_family() -> list[int]:
    """The 102 latents labeled "tibiofemoral joint-space contour" by the surgeon."""
    groups = json.loads((RESULTS / "feature_groups.json").read_text())
    return groups["stage4"]["joint_space_contour"]["feature_ids"]


class Study:
    """Lazily loaded activations, grader head and dictionaries."""

    def __init__(self, device: str = "cpu", test_activations: str | Path | None = None) -> None:
        self.device = device
        self.test_path = Path(test_activations) if test_activations else _path(
            "KNEE_SAE_TEST_ACTS", "outputs/probe_baseline/test_stage4.h5")
        self.train_path = _path(
            "KNEE_SAE_TRAIN_ACTS", "outputs/research_runs/cuda_stage4_cached_new/activations/train_convnext_hooks.h5")

    @cached_property
    def test(self):
        return load_tokens(self.test_path)

    @cached_property
    def train(self):
        return load_tokens(self.train_path)

    @cached_property
    def head(self) -> GraderHead:
        return GraderHead.from_checkpoint(_path(
            "KNEE_SAE_CHECKPOINT", "kneexrai-fork/checkpoints/kl_sae_image/image-epoch=042-val_qwk=0.8339.ckpt"))

    def sae(self, seed: int):
        return load_sae(sae_path(seed), self.device)[0].requires_grad_(False)

    def evaluator(self, sae) -> PooledEvaluator:
        return PooledEvaluator(sae, self.head, *self.test)

    def train_codes(self, sae) -> torch.Tensor:
        """Image-mean training codes. Their column means are the latent energies."""
        return pooled_codes(sae, self.train[0])


def images_of_grades(labels, grades=range(5)) -> np.ndarray:
    """All images with one of ``grades``. Fails if a grade is absent, as in a slice of grade-sorted data."""
    missing = sorted(set(grades) - set(np.asarray(labels).tolist()))
    if missing:
        raise ValueError(f"no images with KL grade {missing}")
    return np.flatnonzero(np.isin(labels, list(grades)))


def random_families(family, energy: np.ndarray, n: int, seed: int) -> list[np.ndarray]:
    """Random latent sets matched to ``family`` on activation energy (+-5 percentile points)."""
    return energy_matched_controls(family, energy, n, seed)


def against_null(observed: float, null) -> dict:
    """Compare a QWK change with its null distribution (one-sided, more negative is stronger)."""
    null = np.asarray(null, float)
    return {
        "delta_qwk": float(observed), "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
        "null_min": float(null.min()), "n_null": int(len(null)),
        "z": float((observed - null.mean()) / null.std(ddof=1)),
        "p": float((1 + (null <= observed).sum()) / (1 + len(null))),
    }


def bootstrap_delta(labels, before, after, n: int = 5000, seed: int = 20260630) -> list[float]:
    """95% paired image-level bootstrap interval of the QWK change."""
    labels, before, after = (np.asarray(v, int) for v in (labels, before, after))
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n):
        i = rng.integers(len(labels), size=len(labels))
        deltas.append(quadratic_weighted_kappa(labels[i], after[i]) - quadratic_weighted_kappa(labels[i], before[i]))
    return [float(v) for v in np.percentile(deltas, [2.5, 97.5])]


def write_result(name: str, payload: dict) -> Path:
    """Write ``results/<name>.json`` with stable formatting."""
    def plain(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value))

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    text = json.dumps(payload, indent=1, default=plain)
    # Keep numeric lists on one line so that diffs stay readable.
    text = re.sub(r"\[\s+([-\d.e,\s]+?)\s+\]", lambda m: "[" + re.sub(r"\s+", " ", m.group(1)) + "]", text)
    path.write_text(text + "\n")
    print(f"wrote {path.relative_to(ROOT)}")
    return path
