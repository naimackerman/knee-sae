import numpy as np
import torch

from knee_sae.matching import activation_correlation, decoder_cosine, match_best, match_one_to_one
from knee_sae.sae import SparseAutoencoder


def permuted_copy(sae, order):
    twin = SparseAutoencoder(input_dim=sae.input_dim, latent_dim=sae.latent_dim, top_k=sae.top_k)
    twin.encoder.weight.data = sae.encoder.weight.data[order]
    twin.encoder.bias.data = sae.encoder.bias.data[order]
    twin.decoder.weight.data = sae.decoder.weight.data[:, order]
    twin.decoder.bias.data = sae.decoder.bias.data
    return twin


def test_every_similarity_recovers_a_permutation():
    torch.manual_seed(0)
    sae = SparseAutoencoder(input_dim=8, latent_dim=16, top_k=4)
    order = torch.randperm(16)
    twin, tokens = permuted_copy(sae, order), torch.randn(2000, 8)
    expected = np.argsort(order.numpy())
    codes = sae.encode(tokens)
    alive = np.flatnonzero(codes.std(0).detach().numpy() > 0)
    assert (decoder_cosine(sae, twin).argmax(1) == expected).all()
    correlation = activation_correlation(sae, twin, tokens)
    assert (correlation[alive].argmax(1) == expected[alive]).all()
    np.testing.assert_allclose(correlation[alive, expected[alive]], 1.0, atol=1e-4)


def test_activation_correlation_matches_numpy():
    torch.manual_seed(1)
    a, b = (SparseAutoencoder(input_dim=6, latent_dim=10, top_k=5) for _ in range(2))
    x = torch.randn(500, 6)
    got = activation_correlation(a, b, x, batch=128)
    za, zb = a.encode(x).detach().numpy(), b.encode(x).detach().numpy()
    for i, j in ((0, 0), (3, 7), (9, 2)):
        if za[:, i].std() > 0 and zb[:, j].std() > 0:
            assert abs(got[i, j] - np.corrcoef(za[:, i], zb[:, j])[0, 1]) < 1e-3


def test_matching_rules():
    similarity = np.array([[0.9, 0.8, 0.1], [0.95, 0.2, 0.3], [0.1, 0.2, 0.4]])
    assert match_best(similarity, [0, 1, 2]).tolist() == [0, 2]
    assert match_best(similarity, [0, 1, 2], threshold=0.7).tolist() == [0]
    assert match_one_to_one(similarity, [0, 1, 2]).tolist() == [0, 1, 2]
