import numpy as np
import pytest
import torch
import torch.nn as nn

from knee_sae.causal_validation import energy_matched_controls, hooked, sae_hook
from knee_sae.sae import SparseAutoencoder

IDS = [1, 5, 17]


@pytest.fixture
def layer():
    torch.manual_seed(0)
    sae = SparseAutoencoder(input_dim=8, latent_dim=24, top_k=6).requires_grad_(False)
    x = torch.randn(3, 8, 7, 7)
    tokens = x.permute(0, 2, 3, 1).reshape(-1, 8)
    return sae, x, tokens, sae.encode(tokens)


def output(x, hook):
    module = nn.Identity()
    with hooked(module, hook):
        edited = module(x)
    assert torch.equal(module(x), x)
    return edited.permute(0, 2, 3, 1).reshape(-1, x.shape[1])


def test_each_mode_edits_only_the_intended_latents(layer):
    sae, x, _, codes = layer
    means = np.linspace(0, 1, 24)
    zeroed, kept, replaced = codes.clone(), torch.zeros_like(codes), codes.clone()
    zeroed[:, IDS] = 0
    kept[:, IDS] = codes[:, IDS]
    replaced[:, IDS] = torch.tensor(means[IDS], dtype=torch.float32)

    assert torch.equal(output(x, sae_hook(sae)), sae.decode(codes))
    assert torch.equal(output(x, sae_hook(sae, "zero", IDS)), sae.decode(zeroed))
    assert torch.equal(output(x, sae_hook(sae, "keep-only", IDS)), sae.decode(kept))
    assert torch.equal(output(x, sae_hook(sae, "mean", IDS, means)), sae.decode(replaced))


def test_restoring_the_error_recovers_the_original_activation(layer):
    sae, x, tokens, codes = layer
    removed = codes[:, IDS] @ sae.decoder.weight[:, IDS].T

    assert torch.allclose(output(x, sae_hook(sae, restore_error=True)), tokens, atol=1e-5)
    assert torch.allclose(output(x, sae_hook(sae, "zero", IDS, restore_error=True)), tokens - removed, atol=1e-5)


def test_hook_is_removed_after_an_error():
    module = nn.Identity()
    with pytest.raises(RuntimeError):
        with hooked(module, lambda *_: torch.zeros(1)):
            raise RuntimeError
    assert module(torch.ones(1)) == 1


def test_control_sets_are_matched_disjoint_and_reproducible():
    energy = np.random.default_rng(0).exponential(size=1000)
    percentile = np.empty(1000)
    percentile[np.argsort(energy)] = np.linspace(0, 100, 1000)
    targets = np.arange(0, 400, 10)
    sets = energy_matched_controls(targets, energy, n_sets=20, seed=3, tol_pct=5)

    for chosen in sets:
        assert len(set(chosen)) == len(targets) and not set(chosen) & set(targets)
        gap = np.sort(percentile[chosen]) - np.sort(percentile[targets])
        assert np.abs(gap).max() <= 5
    assert all(np.array_equal(a, b) for a, b in zip(sets, energy_matched_controls(targets, energy, 20, 3, 5)))


def test_control_sets_never_leave_the_window():
    with pytest.raises(ValueError):
        energy_matched_controls([0, 1, 2], np.arange(6.0), n_sets=1, tol_pct=1)
