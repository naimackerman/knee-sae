"""Activation tensor transforms and HDF5-backed storage."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def flatten_activation(activation: torch.Tensor) -> tuple[torch.Tensor, dict[str, int | tuple[int, ...]]]:
    """Flatten common activation layouts into token rows.

    Returns ``(tokens, metadata)`` where tokens has shape ``(N_tokens, C)``.
    Supported layouts are ``(B, C, H, W)``, ``(B, T, C)``, and ``(B, C)``.
    """
    if activation.ndim == 4:
        batch, channels, height, width = activation.shape
        tokens = activation.permute(0, 2, 3, 1).reshape(batch * height * width, channels)
        return tokens, {
            "layout": 4,
            "original_shape": tuple(activation.shape),
            "batch": int(batch),
            "channels": int(channels),
            "height": int(height),
            "width": int(width),
            "tokens_per_image": int(height * width),
        }
    if activation.ndim == 3:
        batch, token_count, channels = activation.shape
        return activation.reshape(batch * token_count, channels), {
            "layout": 3,
            "original_shape": tuple(activation.shape),
            "batch": int(batch),
            "channels": int(channels),
            "height": 1,
            "width": int(token_count),
            "tokens_per_image": int(token_count),
        }
    if activation.ndim == 2:
        batch, channels = activation.shape
        return activation, {
            "layout": 2,
            "original_shape": tuple(activation.shape),
            "batch": int(batch),
            "channels": int(channels),
            "height": 1,
            "width": 1,
            "tokens_per_image": 1,
        }
    raise ValueError(f"Unsupported activation shape: {tuple(activation.shape)}")


def unflatten_activation(tokens: torch.Tensor, original_shape: Sequence[int]) -> torch.Tensor:
    """Restore flattened token rows to their original activation shape."""
    shape = tuple(int(dim) for dim in original_shape)
    if len(shape) == 4:
        batch, channels, height, width = shape
        return tokens.reshape(batch, height, width, channels).permute(0, 3, 1, 2).contiguous()
    if len(shape) == 3:
        batch, token_count, channels = shape
        return tokens.reshape(batch, token_count, channels)
    if len(shape) == 2:
        return tokens.reshape(shape)
    raise ValueError(f"Unsupported original shape: {shape}")


def _numpy_dtype(dtype_name: str) -> np.dtype:
    if str(dtype_name).lower() in {"float16", "fp16", "half"}:
        return np.dtype("float16")
    if str(dtype_name).lower() in {"float32", "fp32", "single"}:
        return np.dtype("float32")
    raise ValueError(f"Unsupported activation storage dtype: {dtype_name}")


class HDF5ActivationWriter:
    """Append-only HDF5 writer for ConvNeXt spatial activations."""

    def __init__(
        self,
        path: str | Path,
        hook_names: Sequence[str],
        dtype: str = "float16",
        compression: str | None = "gzip",
    ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.dtype = _numpy_dtype(dtype)
        self.hook_names = list(hook_names)
        self.file = h5py.File(self.path, "w")
        self.compression = None if compression in (None, "", "none") else compression
        self.image_count = 0
        self._token_counts = {name: 0 for name in self.hook_names}

        string_dtype = h5py.string_dtype(encoding="utf-8")
        self.file.create_dataset("image_ids", shape=(0,), maxshape=(None,), dtype=string_dtype)
        self.file.create_dataset("image_paths", shape=(0,), maxshape=(None,), dtype=string_dtype)
        self.file.create_dataset("labels", shape=(0,), maxshape=(None,), dtype="i8")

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
        """Append one image batch and captured hook activations."""
        batch_size = len(image_ids)
        image_start = self.image_count
        self._append_images(image_ids, image_paths, labels)

        for hook_name, activation in activations.items():
            tokens, meta = flatten_activation(activation.detach().cpu())
            token_array = tokens.numpy().astype(self.dtype, copy=False)
            self._append_hook_tokens(hook_name, token_array, meta, image_start, batch_size)

    def _append_images(self, image_ids: Sequence[str], image_paths: Sequence[str], labels: np.ndarray) -> None:
        next_count = self.image_count + len(image_ids)
        for dataset_name, values in {
            "image_ids": np.asarray(image_ids, dtype=object),
            "image_paths": np.asarray(image_paths, dtype=object),
            "labels": np.asarray(labels, dtype=np.int64),
        }.items():
            dataset = self.file[dataset_name]
            dataset.resize((next_count,))
            dataset[self.image_count:next_count] = values
        self.image_count = next_count

    def _ensure_hook_group(self, hook_name: str, channels: int, meta: dict[str, int | tuple[int, ...]]) -> h5py.Group:
        if hook_name in self.file:
            return self.file[hook_name]

        group = self.file.create_group(hook_name)
        group.attrs["channels"] = int(channels)
        group.attrs["height"] = int(meta["height"])
        group.attrs["width"] = int(meta["width"])
        group.attrs["tokens_per_image"] = int(meta["tokens_per_image"])
        chunk_rows = max(1, min(8192, int(meta["tokens_per_image"]) * 8))
        group.create_dataset(
            "activations",
            shape=(0, channels),
            maxshape=(None, channels),
            chunks=(chunk_rows, channels),
            dtype=self.dtype,
            compression=self.compression,
        )
        group.create_dataset(
            "image_index",
            shape=(0,),
            maxshape=(None,),
            chunks=(chunk_rows,),
            dtype="i4",
            compression=self.compression,
        )
        group.create_dataset(
            "grid_y",
            shape=(0,),
            maxshape=(None,),
            chunks=(chunk_rows,),
            dtype="i2",
            compression=self.compression,
        )
        group.create_dataset(
            "grid_x",
            shape=(0,),
            maxshape=(None,),
            chunks=(chunk_rows,),
            dtype="i2",
            compression=self.compression,
        )
        return group

    def _append_hook_tokens(
        self,
        hook_name: str,
        tokens: np.ndarray,
        meta: dict[str, int | tuple[int, ...]],
        image_start: int,
        batch_size: int,
    ) -> None:
        channels = int(meta["channels"])
        height = int(meta["height"])
        width = int(meta["width"])
        tokens_per_image = int(meta["tokens_per_image"])
        expected_rows = batch_size * tokens_per_image
        if tokens.shape != (expected_rows, channels):
            raise ValueError(
                f"{hook_name} flattened to {tokens.shape}, expected {(expected_rows, channels)}."
            )

        group = self._ensure_hook_group(hook_name, channels, meta)
        start = self._token_counts[hook_name]
        stop = start + tokens.shape[0]

        for dataset_name in ("activations", "image_index", "grid_y", "grid_x"):
            group[dataset_name].resize((stop,) if dataset_name != "activations" else (stop, channels))

        group["activations"][start:stop] = tokens
        image_indices = np.repeat(
            np.arange(image_start, image_start + batch_size, dtype=np.int32),
            tokens_per_image,
        )
        group["image_index"][start:stop] = image_indices
        group["grid_y"][start:stop] = np.tile(np.repeat(np.arange(height, dtype=np.int16), width), batch_size)
        group["grid_x"][start:stop] = np.tile(np.tile(np.arange(width, dtype=np.int16), height), batch_size)
        self._token_counts[hook_name] = stop
        group.attrs["token_count"] = stop
        self.file.flush()


class HDF5ActivationDataset(Dataset):
    """Torch Dataset over token rows in an HDF5 activation file."""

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
                raise KeyError(f"Hook {hook_name!r} not present in {self.path}.")
            self.total_tokens = int(file[hook_name]["activations"].shape[0])
            self.input_dim = int(file[hook_name]["activations"].shape[1])

        if max_tokens is not None and max_tokens < self.total_tokens:
            rng = np.random.default_rng(seed)
            self.indices = rng.choice(self.total_tokens, size=int(max_tokens), replace=False).astype(np.int64)
        else:
            self.indices = None

    def __len__(self) -> int:
        return int(len(self.indices) if self.indices is not None else self.total_tokens)

    def __getitem__(self, idx: int) -> torch.Tensor:
        row_idx = int(self.indices[idx]) if self.indices is not None else int(idx)
        dataset = self._activation_dataset()
        return torch.from_numpy(dataset[row_idx].astype(np.float32, copy=False))

    def __getitems__(self, indices: Sequence[int]) -> list[torch.Tensor]:
        """Vectorized batch fetch used by modern PyTorch DataLoader versions."""
        row_indices = np.asarray(
            [int(self.indices[idx]) if self.indices is not None else int(idx) for idx in indices],
            dtype=np.int64,
        )
        order = np.argsort(row_indices)
        sorted_rows = row_indices[order]
        dataset = self._activation_dataset()
        batch = dataset[sorted_rows].astype(np.float32, copy=False)
        inverse = np.empty_like(order)
        inverse[order] = np.arange(order.shape[0])
        batch = batch[inverse]
        return [torch.from_numpy(row) for row in batch]

    def _activation_dataset(self):
        if self._file is None:
            self._file = h5py.File(self.path, "r")
        return self._file[self.hook_name]["activations"]


def iter_activation_chunks(
    path: str | Path,
    hook_name: str,
    chunk_size: int,
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(start_index, activation_chunk)`` from an HDF5 activation group."""
    with h5py.File(Path(path), "r") as file:
        dataset = file[hook_name]["activations"]
        total = int(dataset.shape[0])
        for start in range(0, total, chunk_size):
            stop = min(start + chunk_size, total)
            yield start, dataset[start:stop].astype(np.float32, copy=False)
