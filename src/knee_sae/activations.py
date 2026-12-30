from __future__ import annotations

from pathlib import Path
from typing import Iterator, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def flatten_activation(activation: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    """``(B, C, H, W)`` to row-major tokens ``(B * H * W, C)``, plus the original shape."""
    batch, channels, height, width = activation.shape
    tokens = activation.permute(0, 2, 3, 1).reshape(batch * height * width, channels)
    return tokens, tuple(activation.shape)


def unflatten_activation(tokens: torch.Tensor, original_shape: Sequence[int]) -> torch.Tensor:
    batch, channels, height, width = original_shape
    return tokens.reshape(batch, height, width, channels).permute(0, 3, 1, 2).contiguous()


class HDF5ActivationWriter:
    def __init__(
        self,
        path: str | Path,
        hook_names: Sequence[str],
        dtype: str = "float16",
        compression: str | None = "gzip",
    ):
        if dtype not in ("float16", "float32"):
            raise ValueError(f"unsupported storage dtype: {dtype}")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.dtype = np.dtype(dtype)
        self.compression = None if compression in (None, "", "none") else compression
        self.image_count = 0
        self._token_counts = {name: 0 for name in hook_names}

        self.file = h5py.File(path, "w")
        text = h5py.string_dtype(encoding="utf-8")
        for name, kind in (("image_ids", text), ("image_paths", text), ("labels", "i8")):
            self.file.create_dataset(name, shape=(0,), maxshape=(None,), dtype=kind)

    def close(self) -> None:
        self.file.close()

    def __enter__(self) -> "HDF5ActivationWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def append_batch(
        self,
        image_ids: Sequence[str],
        image_paths: Sequence[str],
        labels: np.ndarray,
        activations: dict[str, torch.Tensor],
    ) -> None:
        first = self.image_count
        self.image_count += len(image_ids)
        for name, values in (
            ("image_ids", np.asarray(image_ids, dtype=object)),
            ("image_paths", np.asarray(image_paths, dtype=object)),
            ("labels", np.asarray(labels, dtype=np.int64)),
        ):
            self.file[name].resize((self.image_count,))
            self.file[name][first:] = values
        for hook_name, activation in activations.items():
            self._append_tokens(hook_name, activation.detach().cpu(), first, len(image_ids))

    def _hook_group(self, hook_name: str, channels: int, height: int, width: int) -> h5py.Group:
        if hook_name in self.file:
            return self.file[hook_name]
        per_image = height * width
        group = self.file.create_group(hook_name)
        group.attrs.update(channels=channels, height=height, width=width, tokens_per_image=per_image)
        rows = min(8192, per_image * 8)
        for name, kind, tail in (
            ("activations", self.dtype, (channels,)),
            ("image_index", "i4", ()),
            ("grid_y", "i2", ()),
            ("grid_x", "i2", ()),
        ):
            group.create_dataset(name, shape=(0, *tail), maxshape=(None, *tail), chunks=(rows, *tail),
                                 dtype=kind, compression=self.compression)
        return group

    def _append_tokens(self, hook_name: str, activation: torch.Tensor, first_image: int, images: int) -> None:
        tokens, (batch, channels, height, width) = flatten_activation(activation)
        if batch != images:
            raise ValueError(f"{hook_name} has {batch} activations for {images} images")
        group = self._hook_group(hook_name, channels, height, width)
        start = self._token_counts[hook_name]
        stop = start + len(tokens)
        grid_y, grid_x = np.divmod(np.arange(height * width), width)
        for name, values in (
            ("activations", tokens.numpy().astype(self.dtype, copy=False)),
            ("image_index", np.repeat(np.arange(first_image, first_image + batch), height * width)),
            ("grid_y", np.tile(grid_y, batch)),
            ("grid_x", np.tile(grid_x, batch)),
        ):
            group[name].resize(stop, axis=0)
            group[name][start:stop] = values
        self._token_counts[hook_name] = stop
        group.attrs["token_count"] = stop
        self.file.flush()


class HDF5ActivationDataset(Dataset):
    def __init__(
        self,
        path: str | Path,
        hook_name: str,
        max_tokens: int | None = None,
        seed: int = 42,
    ):
        self.path = Path(path)
        self.hook_name = hook_name
        self._file: h5py.File | None = None
        with h5py.File(self.path, "r") as file:
            if hook_name not in file:
                raise KeyError(f"hook {hook_name!r} is not in {self.path}")
            self.total_tokens, self.input_dim = map(int, file[hook_name]["activations"].shape)

        self.indices = None
        if max_tokens is not None and max_tokens < self.total_tokens:
            rng = np.random.default_rng(seed)
            self.indices = rng.choice(self.total_tokens, size=int(max_tokens), replace=False).astype(np.int64)

    def __len__(self) -> int:
        return self.total_tokens if self.indices is None else len(self.indices)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.__getitems__([idx])[0]

    def __getitems__(self, indices: Sequence[int]) -> list[torch.Tensor]:
        rows = np.asarray(indices, dtype=np.int64)
        if self.indices is not None:
            rows = self.indices[rows]
        if self._file is None:
            self._file = h5py.File(self.path, "r")
        # h5py only reads rows in increasing order.
        order = np.argsort(rows)
        batch = np.empty((len(rows), self.input_dim), dtype=np.float32)
        batch[order] = self._file[self.hook_name]["activations"][rows[order]]
        return list(torch.from_numpy(batch))


def iter_activation_chunks(path: str | Path, hook_name: str, chunk_size: int) -> Iterator[tuple[int, np.ndarray]]:
    with h5py.File(path, "r") as file:
        dataset = file[hook_name]["activations"]
        for start in range(0, len(dataset), chunk_size):
            yield start, dataset[start:start + chunk_size].astype(np.float32, copy=False)
