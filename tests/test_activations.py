import h5py
import numpy as np
import torch

from knee_sae.activations import (
    HDF5ActivationDataset,
    HDF5ActivationWriter,
    flatten_activation,
    iter_activation_chunks,
    unflatten_activation,
)


def write(path, activations):
    with HDF5ActivationWriter(path, hook_names=["stage4"], dtype="float32") as writer:
        first = 0
        for batch in activations:
            names = [f"image{first + i}" for i in range(len(batch))]
            writer.append_batch(names, names, np.arange(first, first + len(batch)), {"stage4": batch})
            first += len(batch)


def test_tokens_are_row_major_and_the_round_trip_is_exact():
    x = torch.randn(2, 3, 4, 5)
    tokens, shape = flatten_activation(x)

    assert tokens.shape == (40, 3)
    assert torch.equal(tokens[20 + 1 * 5 + 2], x[1, :, 1, 2])
    assert torch.equal(unflatten_activation(tokens, shape), x)


def test_stored_tokens_keep_their_image_and_position(tmp_path):
    batches = [torch.randn(2, 3, 4, 5), torch.randn(1, 3, 4, 5)]
    write(tmp_path / "a.h5", batches)
    images = torch.cat(batches)

    with h5py.File(tmp_path / "a.h5", "r") as file:
        group = file["stage4"]
        for row in (0, 7, 33, 59):
            image, y, x = (int(group[name][row]) for name in ("image_index", "grid_y", "grid_x"))
            assert np.array_equal(group["activations"][row], images[image, :, y, x].numpy())
        assert file["labels"][:].tolist() == [0, 1, 2]


def test_reading_returns_tokens_in_the_requested_order(tmp_path):
    batch = torch.randn(3, 3, 4, 5)
    write(tmp_path / "a.h5", [batch])
    tokens = flatten_activation(batch)[0]

    dataset = HDF5ActivationDataset(tmp_path / "a.h5", "stage4")
    chunks = [chunk for _, chunk in iter_activation_chunks(tmp_path / "a.h5", "stage4", 25)]
    subset = HDF5ActivationDataset(tmp_path / "a.h5", "stage4", max_tokens=10, seed=1)

    assert torch.equal(torch.stack(dataset.__getitems__([9, 2, 41])), tokens[[9, 2, 41]])
    assert np.array_equal(np.concatenate(chunks), tokens.numpy())
    assert len(subset) == 10 and torch.equal(subset[3], tokens[subset.indices[3]])
