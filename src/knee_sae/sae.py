"""Sparse autoencoder modules and objective."""

from __future__ import annotations

from dataclasses import dataclass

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
    """ReLU SAE with optional Top-K sparsity and an L1 sparsity penalty.

    The training objective is exactly:

        MSE(x, x_hat) + lambda * mean(abs(f(x)))

    Decoder columns are normalized after optimizer steps to prevent the
    encoder/decoder rescaling degeneracy that otherwise weakens the L1 term.
    If ``top_k`` is set, only the largest K ReLU activations per token are
    retained before decoding and computing the L1 term.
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
        self.top_k = None if top_k in (None, 0, "", "null", "None") else int(top_k)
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

    def loss(self, x: torch.Tensor, l1_coefficient: float) -> SAELoss:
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
        if not self.normalize_decoder:
            return
        weight = self.decoder.weight.data
        norms = weight.norm(dim=0, keepdim=True).clamp_min(1.0e-8)
        weight.div_(norms)

    @torch.no_grad()
    def remove_decoder_gradient_parallel_component(self) -> None:
        """Project decoder gradients away from current unit-norm directions."""
        if not self.normalize_decoder or self.decoder.weight.grad is None:
            return
        weight = self.decoder.weight.data
        grad = self.decoder.weight.grad
        parallel = (grad * weight).sum(dim=0, keepdim=True) * weight
        grad.sub_(parallel)
