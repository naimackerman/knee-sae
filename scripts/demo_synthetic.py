#!/usr/bin/env python3
"""End-to-end demonstration on synthetic activations (CPU, under one minute).

Tokens are sparse combinations of known directions, and a linear grader reads
its grade from the first few of them. Two SAEs are trained with different seeds.
The latents that the first SAE assigns to the graded directions are ablated,
matched to the second SAE by decoder cosine and by activation correlation, and
ablated there. No patient data is used, and the numbers are unrelated to the paper.
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F

from knee_sae.matching import activation_correlation, decoder_cosine, matching_rules
from knee_sae.metrics import quadratic_weighted_kappa
from knee_sae.sae import SparseAutoencoder

DIM, CONCEPTS, GRADED, LATENTS, TOP_K = 32, 64, 4, 128, 6


def make_tokens(n: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return tokens, their concept codes and the unit concept directions."""
    rng = torch.Generator().manual_seed(seed)
    directions = F.normalize(torch.randn(CONCEPTS, DIM, generator=rng), dim=1)
    present = torch.rand(n, CONCEPTS, generator=rng) < 0.05
    codes = present * (1 + torch.rand(n, CONCEPTS, generator=rng))
    return codes @ directions, codes, directions


def train(tokens: torch.Tensor, seed: int, steps: int) -> SparseAutoencoder:
    torch.manual_seed(seed)
    sae = SparseAutoencoder(input_dim=DIM, latent_dim=LATENTS, top_k=TOP_K)
    optimizer = torch.optim.Adam(sae.parameters(), lr=3e-3)
    for _ in range(steps):
        batch = tokens[torch.randint(len(tokens), (1024,))]
        optimizer.zero_grad()
        F.mse_loss(sae(batch)[0], batch).backward()
        sae.remove_decoder_gradient_parallel_component()
        optimizer.step()
        sae.normalize_decoder_weights()
    return sae.eval().requires_grad_(False)


def run(steps: int = 1500, n: int = 20000) -> dict:
    tokens, codes, directions = make_tokens(n)
    readout = torch.linalg.lstsq(tokens, codes[:, :GRADED].sum(1, keepdim=True)).solution
    edges = torch.quantile(tokens @ readout, torch.tensor([0.5, 0.7, 0.85, 0.95]))
    grade = lambda x: torch.bucketize((x @ readout).squeeze(1).contiguous(), edges).numpy()
    truth = grade(tokens)

    def effect(sae, latents) -> float:
        z = sae.encode(tokens)
        edited = z.clone()
        edited[:, torch.as_tensor(np.asarray(latents))] = 0
        x = tokens - sae.decode(z) + sae.decode(edited)  # reconstruction error restored
        return quadratic_weighted_kappa(truth, grade(x)) - 1.0

    first, second = train(tokens, 1, steps), train(tokens, 2, steps)
    alignment = directions[:GRADED] @ F.normalize(first.decoder.weight, dim=0)
    family = np.unique(alignment.argmax(1).numpy())
    rng = np.random.default_rng(0)
    others = np.setdiff1d(np.arange(LATENTS), family)
    result = {"family_size": len(family), "first_sae": effect(first, family),
              "random_latents": float(np.mean([effect(first, rng.choice(others, len(family), replace=False)) for _ in range(10)]))}
    rules = matching_rules(decoder_cosine(first, second), activation_correlation(first, second, tokens))
    for name in ("cosine", "activation"):
        result[f"second_sae_{name}"] = effect(second, rules[name](family))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1500)
    for key, value in run(parser.parse_args().steps).items():
        print(f"{key:24s} {value:+.3f}" if isinstance(value, float) else f"{key:24s} {value}")


if __name__ == "__main__":
    main()
