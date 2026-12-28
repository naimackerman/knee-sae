"""Exact evaluation of Stage-4 SAE interventions from image-mean activations.

After Stage 4 the grader is global average pooling, LayerNorm and an MLP. SAE
decoding is linear, so an edit of the latent codes reaches the logits only
through the image-mean code. Every zero-ablation, keep-only or mean-substitution
result can therefore be computed exactly from pooled codes, without re-running
the backbone, and every condition sees the same preprocessed images.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from knee_sae.metrics import quadratic_weighted_kappa
from knee_sae.sae import SparseAutoencoder

TOKENS_PER_IMAGE = 49
ENCODE_BATCH = TOKENS_PER_IMAGE * 128
_HEAD_KEYS = {
    "norm_weight": "image_encoder.head.norm.weight",
    "norm_bias": "image_encoder.head.norm.bias",
    "fc1_weight": "classifier.1.weight",
    "fc1_bias": "classifier.1.bias",
    "fc2_weight": "classifier.4.weight",
    "fc2_bias": "classifier.4.bias",
}


def load_sae(path: str | Path, device: str | torch.device = "cpu") -> SparseAutoencoder:
    """Load a trained SAE checkpoint in evaluation mode."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sae = SparseAutoencoder(
        input_dim=ckpt["input_dim"], latent_dim=ckpt["latent_dim"],
        expansion_factor=ckpt["expansion_factor"], top_k=ckpt["top_k"],
    )
    sae.load_state_dict(ckpt["model_state_dict"])
    return sae.eval().requires_grad_(False).to(device)


def load_tokens(path: str | Path) -> tuple[torch.Tensor, np.ndarray]:
    """Return Stage-4 tokens ``[images * 49, 768]`` and the image labels."""
    with h5py.File(path, "r") as f:
        tokens = f["stage4/activations"][:].astype(np.float32)
        owner = f["stage4/image_index"][:].reshape(-1, TOKENS_PER_IMAGE)
        labels = f["labels"][:].astype(int)
    if not (owner == owner[:, :1]).all():
        raise ValueError(f"tokens in {path} are not grouped by image")
    return torch.from_numpy(tokens), labels


def pool(tokens: torch.Tensor) -> torch.Tensor:
    """Average tokens over each image."""
    return tokens.reshape(-1, TOKENS_PER_IMAGE, tokens.shape[-1]).mean(1)


@torch.no_grad()
def pooled_codes(sae: SparseAutoencoder, tokens: torch.Tensor) -> torch.Tensor:
    """Image-mean latent codes ``[images, latents]`` on the CPU."""
    device = sae.decoder.weight.device
    return torch.cat([pool(sae.encode(b.to(device))).cpu() for b in tokens.split(ENCODE_BATCH)])


@dataclass
class GraderHead:
    """The layers of the grader that follow global average pooling."""

    weights: dict[str, torch.Tensor]

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> "GraderHead":
        state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["state_dict"]
        found = {}
        for name, suffix in _HEAD_KEYS.items():
            matches = [k for k in state if k.endswith(suffix)]
            if len(matches) != 1:
                raise KeyError(f"expected one parameter ending in {suffix!r}, found {matches}")
            found[name] = state[matches[0]].float().clone()
        return cls(found)

    def __call__(self, pooled: torch.Tensor) -> torch.Tensor:
        w = self.weights
        h = F.layer_norm(pooled, pooled.shape[-1:], w["norm_weight"], w["norm_bias"], eps=1e-6)
        return F.linear(F.gelu(F.linear(h, w["fc1_weight"], w["fc1_bias"])), w["fc2_weight"], w["fc2_bias"])


class PooledEvaluator:
    """Grade predictions of one dictionary under interventions on its latents.

    ``restore_error=True`` adds the SAE reconstruction error back, so the
    unedited pass equals the original grader.
    """

    def __init__(self, sae, head: GraderHead, tokens: torch.Tensor, labels: np.ndarray) -> None:
        self.head = head
        self.labels = np.asarray(labels, int)
        self.codes = pooled_codes(sae, tokens)
        self.activations = pool(tokens)
        self.decoder = sae.decoder.weight.detach().cpu().float()
        self.reconstruction = self.codes @ self.decoder.T + sae.decoder.bias.detach().cpu().float()
        self.baseline = {r: self.predict((), restore_error=r) for r in (False, True)}

    def _start(self, restore_error: bool) -> torch.Tensor:
        return self.activations if restore_error else self.reconstruction

    def _predict(self, pooled: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            return self.head(pooled).argmax(1).numpy()

    def predict(self, latents, restore_error: bool = True) -> np.ndarray:
        """Predictions after zeroing ``latents``."""
        ids = torch.as_tensor(np.asarray(latents, dtype=int))
        return self._predict(self._start(restore_error) - self.codes[:, ids] @ self.decoder[:, ids].T)

    def predict_mean_substituted(self, latents, means: np.ndarray, restore_error: bool = False) -> np.ndarray:
        """Predictions after setting ``latents`` to their mean activation at every token."""
        ids = torch.as_tensor(np.asarray(latents, dtype=int))
        shift = torch.as_tensor(np.asarray(means)[ids.numpy()], dtype=torch.float32) - self.codes[:, ids]
        return self._predict(self._start(restore_error) + shift @ self.decoder[:, ids].T)

    def predict_keep_only(self, latents) -> np.ndarray:
        """Predictions when every latent except ``latents`` is zeroed."""
        others = np.setdiff1d(np.arange(self.codes.shape[1]), np.asarray(latents, int))
        return self.predict(others, restore_error=False)

    def qwk(self, predictions: np.ndarray) -> float:
        return quadratic_weighted_kappa(self.labels, predictions)

    def delta_qwk(self, latents, restore_error: bool = True) -> float:
        """Change in QWK caused by zeroing ``latents``."""
        return self.qwk(self.predict(latents, restore_error)) - self.qwk(self.baseline[restore_error])


def transition_matrix(before: np.ndarray, after: np.ndarray, grades: int = 5) -> np.ndarray:
    """Counts of predictions moving from grade ``row`` to grade ``column``."""
    matrix = np.zeros((grades, grades), int)
    np.add.at(matrix, (before, after), 1)
    return matrix


def boundary_accuracy(labels: np.ndarray, predictions: np.ndarray, grades: int = 5) -> np.ndarray:
    """Accuracy of the binary call "grade > k" for each boundary k | k+1."""
    return np.array([((predictions > k) == (labels > k)).mean() for k in range(grades - 1)])


def margin_attribution(evaluator: PooledEvaluator, codes: torch.Tensor, reconstruction: torch.Tensor,
                       lower_grade: int) -> np.ndarray:
    """|mean gradient x activation| of each latent for the margin between two adjacent grades."""
    pooled = reconstruction.clone().requires_grad_(True)
    logits = evaluator.head(pooled)
    (logits[:, lower_grade + 1] - logits[:, lower_grade]).sum().backward()
    return (codes * (pooled.grad @ evaluator.decoder)).mean(0).abs().numpy()
