import torch
import torch.nn.functional as F

from knee_sae.activations import flatten_activation, unflatten_activation
from knee_sae.sae import SparseAutoencoder, load_sae


def test_sae_loss_is_mse_plus_l1():
    torch.manual_seed(0)
    sae = SparseAutoencoder(input_dim=4, latent_dim=6)
    x = torch.randn(5, 4)
    coefficient = 0.123

    reconstruction, features = sae(x)
    expected = F.mse_loss(reconstruction, x, reduction="mean") + coefficient * features.abs().mean()
    actual = sae.loss(x, l1_coefficient=coefficient)

    assert torch.allclose(actual.loss, expected)


def test_flatten_and_unflatten_spatial_activation_round_trip():
    x = torch.randn(2, 3, 4, 5)
    flat, meta = flatten_activation(x)
    restored = unflatten_activation(flat, meta["original_shape"])

    assert flat.shape == (40, 3)
    assert restored.shape == x.shape
    assert torch.allclose(restored, x)


def test_decoder_columns_are_unit_norm_after_initialization():
    sae = SparseAutoencoder(input_dim=8, latent_dim=16)
    norms = sae.decoder.weight.data.norm(dim=0)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1.0e-6)


def test_top_k_sae_limits_active_features():
    torch.manual_seed(0)
    sae = SparseAutoencoder(input_dim=4, latent_dim=12, top_k=3)
    x = torch.randn(5, 4)

    _, features = sae(x)
    active_per_token = (features > 0).sum(dim=-1)
    loss = sae.loss(x, l1_coefficient=0.0)

    assert torch.all(active_per_token <= 3)
    assert loss.l0 <= 3


def test_encode_keeps_the_largest_activations_unchanged():
    torch.manual_seed(0)
    sae = SparseAutoencoder(input_dim=4, latent_dim=12, top_k=3)
    x = torch.randn(5, 4)

    dense = F.relu(sae.encoder(x))
    sparse = sae.encode(x)
    expected = torch.where(dense >= dense.topk(3, dim=-1).values[:, -1:], dense, torch.zeros_like(dense))

    assert torch.equal(sparse, expected)


def test_gradient_projection_removes_only_the_length_change():
    torch.manual_seed(0)
    sae = SparseAutoencoder(input_dim=4, latent_dim=6, top_k=3)
    sae.loss(torch.randn(8, 4)).loss.backward()
    weight, before = sae.decoder.weight.data, sae.decoder.weight.grad.clone()

    sae.remove_decoder_gradient_parallel_component()
    after = sae.decoder.weight.grad
    removed = before - after

    assert torch.allclose((after * weight).sum(dim=0), torch.zeros(6), atol=1.0e-7)
    assert torch.allclose(removed, (removed * weight).sum(dim=0) * weight, atol=1.0e-7)


def test_load_sae_restores_the_saved_model(tmp_path):
    sae = SparseAutoencoder(input_dim=4, latent_dim=12, top_k=3)
    path = tmp_path / "sae.pt"
    torch.save({"model_state_dict": sae.state_dict(), "hook_name": "stage4", "input_dim": 4,
                "latent_dim": 12, "expansion_factor": 3, "top_k": 3}, path)
    x = torch.randn(5, 4)

    loaded, checkpoint = load_sae(path)

    assert torch.equal(loaded(x)[0], sae(x)[0])
    assert checkpoint["hook_name"] == "stage4"
    assert loaded.encoder.weight.requires_grad
