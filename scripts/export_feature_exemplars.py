#!/usr/bin/env python3
"""Export top-activating SAE feature exemplars for clinician review."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from knee_sae.activations import iter_activation_chunks
from knee_sae.config import ensure_dir, expand_path, load_config
from knee_sae.device import resolve_device
from knee_sae.sae import SparseAutoencoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=REPO_ROOT / "configs" / "local_mps.yaml")
    parser.add_argument("--sae-checkpoint", required=True)
    parser.add_argument("--activation-path", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--feature-ids", default=None, help="Comma/range list, e.g. 0,3,10-20. Defaults to all.")
    parser.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides.")
    return parser.parse_args()


def parse_feature_ids(raw: str | None, latent_dim: int) -> list[int]:
    if raw in (None, "", "all"):
        return list(range(latent_dim))
    ids: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if "-" in part:
            start, stop = part.split("-", 1)
            ids.extend(range(int(start), int(stop) + 1))
        else:
            ids.append(int(part))
    return sorted(set(feature_id for feature_id in ids if 0 <= feature_id < latent_dim))


def load_sae(path: Path, device: torch.device) -> tuple[SparseAutoencoder, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    sae = SparseAutoencoder(
        input_dim=int(checkpoint["input_dim"]),
        expansion_factor=int(checkpoint.get("expansion_factor", 1)),
        latent_dim=int(checkpoint["latent_dim"]),
        normalize_decoder=True,
        top_k=checkpoint.get("top_k"),
    )
    sae.load_state_dict(checkpoint["model_state_dict"])
    sae.eval().to(device)
    return sae, checkpoint


def merge_topk(
    top_values: np.ndarray,
    top_indices: np.ndarray,
    feature_row: int,
    new_values: np.ndarray,
    new_indices: np.ndarray,
    top_k: int,
) -> None:
    values = np.concatenate([top_values[feature_row], new_values])
    indices = np.concatenate([top_indices[feature_row], new_indices])
    order = np.argsort(-values)[:top_k]
    top_values[feature_row] = values[order]
    top_indices[feature_row] = indices[order]


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    device = resolve_device(str(cfg.device))
    output_dir = expand_path(cfg.output_dir)
    if output_dir is None:
        raise ValueError("output_dir must be configured.")

    sae_path = expand_path(args.sae_checkpoint)
    if sae_path is None:
        raise ValueError("--sae-checkpoint is required.")
    sae, sae_checkpoint = load_sae(sae_path, device)
    hook_name = str(sae_checkpoint["hook_name"])
    activation_path = (
        expand_path(args.activation_path)
        if args.activation_path
        else expand_path(cfg.exemplars.get("activation_path")) or output_dir / "activations" / f"{cfg.extraction.split}_convnext_hooks.h5"
    )
    if activation_path is None or not activation_path.exists():
        raise FileNotFoundError(f"Activation file not found: {activation_path}")

    feature_ids = parse_feature_ids(args.feature_ids, sae.latent_dim)
    top_k = int(args.top_k)
    top_values = np.full((len(feature_ids), top_k), -np.inf, dtype=np.float32)
    top_indices = np.full((len(feature_ids), top_k), -1, dtype=np.int64)
    selected_tensor = torch.tensor(feature_ids, dtype=torch.long, device=device)

    chunk_size = int(cfg.exemplars.chunk_size)
    with torch.inference_mode():
        for start, chunk in iter_activation_chunks(activation_path, hook_name, chunk_size=chunk_size):
            x = torch.from_numpy(chunk).to(device)
            latents = sae.encode(x)
            latents = latents.index_select(dim=1, index=selected_tensor)
            k = min(top_k, latents.shape[0])
            values, local_indices = torch.topk(latents, k=k, dim=0)
            values_np = values.detach().cpu().numpy().T
            indices_np = local_indices.detach().cpu().numpy().T.astype(np.int64) + start
            for row in range(len(feature_ids)):
                merge_topk(top_values, top_indices, row, values_np[row], indices_np[row], top_k)

    output_path = expand_path(args.output) if args.output else output_dir / "exemplars" / f"{hook_name}_topk.jsonl"
    if output_path is None:
        raise ValueError("Could not resolve output path.")
    ensure_dir(output_path.parent)

    prompt_template = str((REPO_ROOT / "templates" / "medgemma_feature_naming_prompt.md").resolve())
    with h5py.File(activation_path, "r") as file, output_path.open("w", encoding="utf-8") as out:
        group = file[hook_name]
        image_ids = file["image_ids"]
        image_paths = file["image_paths"]
        labels = file["labels"]
        image_index = group["image_index"]
        grid_y = group["grid_y"]
        grid_x = group["grid_x"]

        for row, feature_id in enumerate(feature_ids):
            examples = []
            for value, token_index in zip(top_values[row], top_indices[row]):
                if token_index < 0 or not np.isfinite(value):
                    continue
                img_idx = int(image_index[token_index])
                examples.append(
                    {
                        "activation_value": float(value),
                        "token_index": int(token_index),
                        "image_index": img_idx,
                        "image_id": image_ids[img_idx].decode("utf-8")
                        if isinstance(image_ids[img_idx], bytes)
                        else str(image_ids[img_idx]),
                        "image_path": image_paths[img_idx].decode("utf-8")
                        if isinstance(image_paths[img_idx], bytes)
                        else str(image_paths[img_idx]),
                        "kl_label": int(labels[img_idx]),
                        "grid_y": int(grid_y[token_index]),
                        "grid_x": int(grid_x[token_index]),
                    }
                )
            out.write(
                json.dumps(
                    {
                        "feature_id": int(feature_id),
                        "hook_name": hook_name,
                        "prompt_template": prompt_template,
                        "examples": examples,
                    }
                )
                + "\n"
            )

    print(f"Saved {len(feature_ids)} feature exemplar records to {output_path}")


if __name__ == "__main__":
    main()
