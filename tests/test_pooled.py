import numpy as np
import pytest
import torch
import torch.nn as nn

from knee_sae.pooled import GraderHead, PooledEvaluator, boundary_accuracy, transition_matrix
from knee_sae.sae import SparseAutoencoder


@pytest.fixture
def setup():
    torch.manual_seed(0)
    dim, images = 12, 40
    norm, fc1, fc2 = nn.LayerNorm(dim, eps=1e-6), nn.Linear(dim, 7), nn.Linear(7, 5)
    norm.weight.data.uniform_(0.5, 1.5)
    head = GraderHead({"norm_weight": norm.weight.data, "norm_bias": norm.bias.data, "fc1_weight": fc1.weight.data,
                       "fc1_bias": fc1.bias.data, "fc2_weight": fc2.weight.data, "fc2_bias": fc2.bias.data})
    sae = SparseAutoencoder(input_dim=dim, latent_dim=30, top_k=6).requires_grad_(False)
    tokens = torch.randn(images * 49, dim) + torch.randn(images, dim).repeat_interleave(49, 0)
    layers = nn.Sequential(norm, fc1, nn.GELU(), fc2).requires_grad_(False)
    ev = PooledEvaluator(sae, head, tokens, np.arange(images) % 5)
    return ev, sae, layers, tokens


@pytest.mark.parametrize("restore_error", [False, True])
def test_pooled_ablation_equals_tokenwise_forward(setup, restore_error):
    ev, sae, layers, tokens = setup
    ids = [1, 5, 17, 22]
    codes = sae.encode(tokens)
    edited = codes.clone()
    edited[:, ids] = 0
    x = sae.decode(edited) + ((tokens - sae.decode(codes)) if restore_error else 0)
    expected = layers(x.reshape(-1, 49, x.shape[1]).mean(1)).argmax(1).numpy()
    assert (ev.predict(ids, restore_error) == expected).all()


def test_keep_only_and_mean_substitution(setup):
    ev, sae, layers, tokens = setup
    ids, means = [0, 3, 9], np.linspace(0, 1, 30)
    codes = sae.encode(tokens)
    kept = torch.zeros_like(codes)
    kept[:, ids] = codes[:, ids]
    replaced = codes.clone()
    replaced[:, ids] = torch.tensor(means[ids], dtype=torch.float32)
    run = lambda c: layers(sae.decode(c).reshape(-1, 49, 12).mean(1)).argmax(1).numpy()
    assert (ev.predict_keep_only(ids) == run(kept)).all()
    assert (ev.predict_mean_substituted(ids, means) == run(replaced)).all()


def test_empty_edit_with_error_restored_is_the_original_model(setup):
    ev, _, layers, tokens = setup
    assert (ev.baseline[True] == layers(tokens.reshape(-1, 49, 12).mean(1)).argmax(1).numpy()).all()
    assert ev.delta_qwk([]) == 0


def test_transition_and_boundary_counts():
    before, after = np.array([0, 0, 1, 4]), np.array([1, 0, 2, 4])
    m = transition_matrix(before, after)
    assert m[0, 1] == 1 and m[1, 2] == 1 and m.sum() == 4
    assert boundary_accuracy(np.array([0, 1]), np.array([1, 1])).tolist() == [0.5, 1, 1, 1]
