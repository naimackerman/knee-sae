"""Top-K sparse autoencoder: model, training loss and checkpoint loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SAELoss:
    loss: torch.Tensor
    reconstruction_loss: torch.Tensor
    l1_loss: torch.Tensor
    l0: torch.Tensor


class SparseAutoencoder(nn.Module):
    """Sparse autoencoder of Equation 1 in the paper.

        f(x)  = TopK(ReLU(W_e x + b_e))
        x_hat = W_d f(x) + b_d

    ``top_k`` latents at most are active per token. The paper trains with the
    reconstruction error alone, because TopK already enforces sparsity. An L1
    penalty is available through ``l1_coefficient`` but is 0 in every config.
    Decoder columns are kept at unit norm, so a latent's activation is the length
    of its contribution to the reconstruction.
    """

    def __init__(
        self,
        input_dim: int,
        expansion_factor: int = 8,
        latent_dim: int | None = None,
        normalize_decoder: bool = True,
        top_k: int | None = None,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.expansion_factor = int(expansion_factor)
        self.latent_dim = int(latent_dim or self.input_dim * self.expansion_factor)
        self.normalize_decoder = bool(normalize_decoder)
        self.top_k = None if top_k is None else int(top_k)
        if self.top_k is not None and not (0 < self.top_k <= self.latent_dim):
            raise ValueError(f"top_k must be between 1 and latent_dim={self.latent_dim}, got {self.top_k}")

        self.encoder = nn.Linear(self.input_dim, self.latent_dim)
        self.decoder = nn.Linear(self.latent_dim, self.input_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.encoder.weight, a=5**0.5)
        nn.init.zeros_(self.encoder.bias)
        nn.init.kaiming_uniform_(self.decoder.weight, a=5**0.5)
        nn.init.zeros_(self.decoder.bias)
        self.normalize_decoder_weights()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Latent activations: the ``top_k`` largest per token, all others zero."""
        features = F.relu(self.encoder(x))
        if self.top_k is None or self.top_k >= self.latent_dim:
            return features
        values, indices = torch.topk(features, k=self.top_k, dim=-1)
        sparse_features = torch.zeros_like(features)
        return sparse_features.scatter(dim=-1, index=indices, src=values)

    def decode(self, features: torch.Tensor) -> torch.Tensor:
        return self.decoder(features)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encode(x)
        reconstruction = self.decode(features)
        return reconstruction, features

    def loss(self, x: torch.Tensor, l1_coefficient: float = 0.0) -> SAELoss:
        """Mean squared reconstruction error plus an optional L1 penalty."""
        reconstruction, features = self(x)
        reconstruction_loss = F.mse_loss(reconstruction, x, reduction="mean")
        l1_loss = features.abs().mean()
        l0 = (features > 0).float().sum(dim=-1).mean()
        total = reconstruction_loss + float(l1_coefficient) * l1_loss
        return SAELoss(
            loss=total,
            reconstruction_loss=reconstruction_loss.detach(),
            l1_loss=l1_loss.detach(),
            l0=l0.detach(),
        )

    @torch.no_grad()
    def normalize_decoder_weights(self) -> None:
        """Rescale decoder columns to unit norm. Call after every optimizer step."""
        if not self.normalize_decoder:
            return
        weight = self.decoder.weight.data
        norms = weight.norm(dim=0, keepdim=True).clamp_min(1.0e-8)
        weight.div_(norms)

    @torch.no_grad()
    def remove_decoder_gradient_parallel_component(self) -> None:
        """Drop the gradient part that only changes a decoder column's length.

        The unit-norm constraint would undo that part. Call before the optimizer step.
        """
        if not self.normalize_decoder or self.decoder.weight.grad is None:
            return
        weight = self.decoder.weight.data
        grad = self.decoder.weight.grad
        parallel = (grad * weight).sum(dim=0, keepdim=True) * weight
        grad.sub_(parallel)


def load_sae(path: str | Path, device: str | torch.device = "cpu") -> tuple[SparseAutoencoder, dict]:
    """Load a checkpoint written by ``train_sae.py``: the SAE in evaluation mode and its metadata.

    Weights keep ``requires_grad``, because attribution runs a backward pass through the SAE.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    sae = SparseAutoencoder(
        input_dim=checkpoint["input_dim"], latent_dim=checkpoint["latent_dim"],
        expansion_factor=checkpoint["expansion_factor"], top_k=checkpoint["top_k"],
    )
    sae.load_state_dict(checkpoint["model_state_dict"])
    return sae.eval().to(device), checkpoint
