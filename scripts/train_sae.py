#!/usr/bin/env python3
"""Train an L1 Sparse Autoencoder on stored ConvNeXt activation tokens."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from knee_sae.activations import HDF5ActivationDataset
from knee_sae.config import ensure_dir, expand_path, load_config, to_plain_container
from knee_sae.device import autocast_context, clear_memory, resolve_device
from knee_sae.sae import SparseAutoencoder


class TensorActivationDataset(torch.utils.data.Dataset):
    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor
        self.input_dim = int(tensor.shape[1])
        self.total_tokens = int(tensor.shape[0])

    def __len__(self) -> int:
        return int(self.tensor.shape[0])

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.tensor[idx]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=REPO_ROOT / "configs" / "local_mps.yaml")
    parser.add_argument("--hook", default=None, help="Hook group to train on, e.g. stage3.")
    parser.add_argument("--activation-path", default=None, help="HDF5 activation file.")
    parser.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides.")
    return parser.parse_args()


def save_checkpoint(
    path: Path,
    sae: SparseAutoencoder,
    cfg,
    hook_name: str,
    input_dim: int,
    optimizer_step: int,
) -> None:
    ensure_dir(path.parent)
    torch.save(
        {
            "model_state_dict": sae.state_dict(),
            "hook_name": hook_name,
            "input_dim": int(input_dim),
            "latent_dim": int(sae.latent_dim),
            "expansion_factor": int(sae.expansion_factor),
            "top_k": None if sae.top_k is None else int(sae.top_k),
            "optimizer_step": int(optimizer_step),
            "config": to_plain_container(cfg),
        },
        path,
    )


def load_cached_activations(
    activation_path: Path,
    hook_name: str,
    max_tokens: int | None,
    seed: int,
    cache_mode: str,
    device: torch.device,
) -> TensorActivationDataset:
    target_device = device if cache_mode == "cuda" else torch.device("cpu")
    with h5py.File(activation_path, "r") as file:
        dataset = file[hook_name]["activations"]
        total_tokens = int(dataset.shape[0])
        if max_tokens is not None and int(max_tokens) < total_tokens:
            rng = np.random.default_rng(seed)
            indices = rng.choice(total_tokens, size=int(max_tokens), replace=False).astype(np.int64)
            order = np.argsort(indices)
            sorted_indices = indices[order]
            array = dataset[sorted_indices].astype(np.float32, copy=False)
            inverse = np.empty_like(order)
            inverse[order] = np.arange(order.shape[0])
            array = array[inverse]
        else:
            array = dataset[:].astype(np.float32, copy=False)
    tensor = torch.from_numpy(np.ascontiguousarray(array)).to(target_device)
    return TensorActivationDataset(tensor)


def iter_cached_batches(dataset: TensorActivationDataset, batch_size: int, device: torch.device):
    total = len(dataset)
    usable = (total // batch_size) * batch_size
    if usable == 0:
        return
    if dataset.tensor.device.type == device.type:
        permutation = torch.randperm(total, device=device)[:usable]
        for start in range(0, usable, batch_size):
            yield dataset.tensor.index_select(0, permutation[start:start + batch_size])
    else:
        permutation = torch.randperm(total)[:usable]
        for start in range(0, usable, batch_size):
            batch = dataset.tensor.index_select(0, permutation[start:start + batch_size])
            yield batch.to(device, non_blocking=device.type == "cuda")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)

    output_dir = expand_path(cfg.output_dir)
    if output_dir is None:
        raise ValueError("output_dir must be configured.")
    hook_name = args.hook or str(cfg.sae.hook_name)
    activation_path = (
        expand_path(args.activation_path)
        if args.activation_path
        else expand_path(cfg.sae.get("activation_path")) or output_dir / "activations" / f"{cfg.extraction.split}_convnext_hooks.h5"
    )
    if activation_path is None or not activation_path.exists():
        raise FileNotFoundError(f"Activation file not found: {activation_path}")

    # Seeds the weight initialisation and the batch order.
    torch.manual_seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))

    device = resolve_device(str(cfg.device))
    torch.set_float32_matmul_precision(str(cfg.sae.get("matmul_precision", "high")))

    cache_mode = str(cfg.sae.get("cache_activations", "none")).lower()
    cached_batches = False
    if cache_mode in {"null", "none", "false", "0"}:
        dataset = HDF5ActivationDataset(
            activation_path,
            hook_name=hook_name,
            max_tokens=cfg.sae.get("max_tokens"),
            seed=int(cfg.seed),
        )
        loader = DataLoader(
            dataset,
            batch_size=int(cfg.sae.batch_size),
            shuffle=True,
            num_workers=int(cfg.sae.num_workers),
            pin_memory=device.type == "cuda",
            drop_last=True,
        )
    elif cache_mode in {"cpu", "cuda"}:
        dataset = load_cached_activations(
            activation_path=activation_path,
            hook_name=hook_name,
            max_tokens=cfg.sae.get("max_tokens"),
            seed=int(cfg.seed),
            cache_mode=cache_mode,
            device=device,
        )
        loader = None
        cached_batches = True
    else:
        raise ValueError("sae.cache_activations must be one of null/none/cpu/cuda.")
    batch_size = int(cfg.sae.batch_size)
    if (len(dataset) // batch_size) == 0:
        raise RuntimeError("No activation batches available; lower sae.batch_size or extract more activations.")

    latent_dim = cfg.sae.get("latent_dim")
    sae = SparseAutoencoder(
        input_dim=dataset.input_dim,
        expansion_factor=int(cfg.sae.expansion_factor),
        latent_dim=None if latent_dim in (None, "null") else int(latent_dim),
        normalize_decoder=bool(cfg.sae.get("normalize_decoder", True)),
        top_k=cfg.sae.get("top_k"),
    ).to(device)

    optimizer = torch.optim.AdamW(
        sae.parameters(),
        lr=float(cfg.sae.learning_rate),
        weight_decay=float(cfg.sae.weight_decay),
    )

    run_dir = ensure_dir(output_dir / "sae_runs" / f"{hook_name}_x{sae.expansion_factor}")
    log_path = run_dir / "metrics.jsonl"
    latest_path = run_dir / "latest.pt"
    best_path = run_dir / "best.pt"
    best_recon = float("inf")

    max_steps = int(cfg.sae.max_steps)
    grad_accum_steps = int(cfg.sae.grad_accum_steps)
    log_every = int(cfg.sae.log_every_steps)
    save_every = int(cfg.sae.save_every_steps)
    l1_coefficient = float(cfg.sae.l1_coefficient)
    use_amp = bool(cfg.sae.get("amp", False))
    grad_clip = float(cfg.sae.get("gradient_clip_norm", 1.0))

    print(
        f"Training SAE hook={hook_name} input_dim={dataset.input_dim} latent_dim={sae.latent_dim} "
        f"top_k={sae.top_k} tokens={len(dataset)}/{dataset.total_tokens} device={device} cache={cache_mode}"
    )

    optimizer_step = 0
    accum_count = 0
    started_at = time.monotonic()
    running = {"loss": 0.0, "reconstruction_loss": 0.0, "l1_loss": 0.0, "l0": 0.0, "count": 0}
    optimizer.zero_grad(set_to_none=True)

    with log_path.open("a", encoding="utf-8") as log_file:
        while optimizer_step < max_steps:
            batch_iterable = (
                iter_cached_batches(dataset, batch_size=batch_size, device=device)
                if cached_batches
                else loader
            )
            for batch in batch_iterable:
                if not cached_batches:
                    batch = batch.to(device, non_blocking=device.type == "cuda")
                with autocast_context(device, enabled=use_amp):
                    loss_parts = sae.loss(batch, l1_coefficient=l1_coefficient)
                    scaled_loss = loss_parts.loss / grad_accum_steps
                scaled_loss.backward()
                accum_count += 1

                running["loss"] += float(loss_parts.loss.detach().cpu())
                running["reconstruction_loss"] += float(loss_parts.reconstruction_loss.cpu())
                running["l1_loss"] += float(loss_parts.l1_loss.cpu())
                running["l0"] += float(loss_parts.l0.cpu())
                running["count"] += 1

                if accum_count % grad_accum_steps != 0:
                    continue

                sae.remove_decoder_gradient_parallel_component()
                torch.nn.utils.clip_grad_norm_(sae.parameters(), grad_clip)
                optimizer.step()
                sae.normalize_decoder_weights()
                optimizer.zero_grad(set_to_none=True)
                optimizer_step += 1

                if optimizer_step % log_every == 0:
                    count = max(1, running.pop("count"))
                    elapsed_seconds = time.monotonic() - started_at
                    steps_per_hour = optimizer_step / max(elapsed_seconds / 3600.0, 1.0e-9)
                    remaining_steps = max(0, max_steps - optimizer_step)
                    metrics = {
                        "step": optimizer_step,
                        "hook_name": hook_name,
                        "latent_dim": int(sae.latent_dim),
                        "top_k": None if sae.top_k is None else int(sae.top_k),
                        "l1_coefficient": l1_coefficient,
                        **{key: value / count for key, value in running.items()},
                    }
                    metrics["active_fraction"] = metrics["l0"] / float(sae.latent_dim)
                    metrics["l1_penalty"] = l1_coefficient * metrics["l1_loss"]
                    metrics["elapsed_seconds"] = elapsed_seconds
                    metrics["steps_per_hour"] = steps_per_hour
                    metrics["eta_hours"] = remaining_steps / max(steps_per_hour, 1.0e-9)
                    print(json.dumps(metrics))
                    log_file.write(json.dumps(metrics) + "\n")
                    log_file.flush()
                    if metrics["reconstruction_loss"] < best_recon:
                        best_recon = metrics["reconstruction_loss"]
                        save_checkpoint(best_path, sae, cfg, hook_name, dataset.input_dim, optimizer_step)
                    running = {"loss": 0.0, "reconstruction_loss": 0.0, "l1_loss": 0.0, "l0": 0.0, "count": 0}

                if optimizer_step % save_every == 0:
                    save_checkpoint(latest_path, sae, cfg, hook_name, dataset.input_dim, optimizer_step)
                    clear_memory(device)

                if optimizer_step >= max_steps:
                    break

    save_checkpoint(latest_path, sae, cfg, hook_name, dataset.input_dim, optimizer_step)
    print(f"Done. latest={latest_path} best={best_path if best_path.exists() else latest_path}")


if __name__ == "__main__":
    main()
