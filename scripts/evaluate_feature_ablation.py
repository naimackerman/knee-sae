#!/usr/bin/env python3
"""Evaluate downstream effects of ablating selected SAE latents at one hook."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from knee_sae.activations import flatten_activation, unflatten_activation
from knee_sae.config import ensure_dir, expand_path, load_config
from knee_sae.device import resolve_device
from knee_sae.hooks import resolve_hook_modules, specs_from_config
from knee_sae.metrics import quadratic_weighted_kappa
from knee_sae.patella_bridge import (
    add_patella_root,
    build_hybrid_dataset,
    build_image_dataset,
    load_hybrid_model,
    model_uses_external_features,
)
from knee_sae.sae import SparseAutoencoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=REPO_ROOT / "configs" / "local_mps.yaml")
    parser.add_argument("--sae-checkpoint", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--feature-ids", required=True, help="Comma/range list, for example 7,12,20-24.")
    parser.add_argument("--mode", choices=["zero", "keep-only", "scale"], default="zero")
    parser.add_argument("--scale", type=float, default=0.0, help="Scale factor for selected latents when --mode scale.")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--save-per-example",
        action="store_true",
        help="Store per-image targets and predictions for paired bootstrap confidence intervals.",
    )
    parser.add_argument(
        "--save-example-paths",
        action="store_true",
        help="When --save-per-example is set, also store dataset paths for auditing.",
    )
    parser.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides.")
    return parser.parse_args()


def parse_feature_ids(raw: str, latent_dim: int) -> list[int]:
    ids: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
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


def predict_from_logits(logits: torch.Tensor) -> torch.Tensor:
    if logits.shape[1] == 4:
        return torch.sigmoid(logits).round().sum(dim=1).long().clamp(0, 4)
    return logits.argmax(dim=1)


def build_criterion(patella_root: Path, checkpoint: dict, device: torch.device):
    add_patella_root(patella_root)
    loss_type = str(checkpoint["hyper_parameters"]["model"].get("loss_type", "soft_label")).lower()
    if loss_type == "corn":
        from src.losses.corn_loss import CORNLoss

        return CORNLoss(num_classes=5).to(device)
    from src.losses.soft_label import SoftLabelCELoss

    return SoftLabelCELoss(num_classes=5, sigma=0.5).to(device)


def evaluate(
    model,
    loader,
    criterion,
    device: torch.device,
    uses_external_features: bool,
    save_per_example: bool = False,
    save_example_paths: bool = False,
) -> dict[str, float | int | list[int] | dict[str, list[int] | list[str]]]:
    losses: list[float] = []
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    paths: list[str] = []
    with torch.inference_mode():
        for batch in loader:
            if uses_external_features:
                images, features, labels = batch
                batch_paths = None
            else:
                images, labels, batch_paths = batch
                features = None
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            if uses_external_features:
                features = features.to(device, non_blocking=device.type == "cuda")
                logits = model(images, features)
            else:
                logits = model(images)
            loss = criterion(logits, labels)
            losses.append(float(loss.detach().cpu()))
            predictions.append(predict_from_logits(logits).detach().cpu().numpy())
            targets.append(labels.detach().cpu().numpy())
            if save_per_example and save_example_paths and batch_paths is not None:
                paths.extend(str(path) for path in batch_paths)

    y_pred = np.concatenate(predictions)
    y_true = np.concatenate(targets)
    metrics: dict[str, float | int | list[int] | dict[str, list[int] | list[str]]] = {
        "loss": float(np.mean(losses)),
        "qwk": quadratic_weighted_kappa(y_true, y_pred),
        "accuracy": float((y_true == y_pred).mean()),
        "n": int(y_true.shape[0]),
        "prediction_counts": np.bincount(y_pred, minlength=5).astype(int).tolist(),
        "target_counts": np.bincount(y_true, minlength=5).astype(int).tolist(),
    }
    if save_per_example:
        per_example: dict[str, list[int] | list[str]] = {
            "targets": y_true.astype(int).tolist(),
            "predictions": y_pred.astype(int).tolist(),
        }
        if paths:
            per_example["paths"] = paths
        metrics["per_example"] = per_example
    return metrics


def build_loader(cfg, checkpoint: dict, model_cfg, split: str, max_images: int | None, device: torch.device):
    patella_root = expand_path(cfg.patella_root)
    data_root = expand_path(cfg.data_root)
    feature_dir = expand_path(cfg.feature_dir)
    if patella_root is None or data_root is None:
        raise ValueError("patella_root and data_root are required.")
    uses_external_features = model_uses_external_features(model_cfg)
    if uses_external_features:
        if feature_dir is None:
            raise ValueError("feature_dir is required for hybrid checkpoints that use external features.")
        dataset = build_hybrid_dataset(
            patella_root=patella_root,
            checkpoint=checkpoint,
            data_root=data_root,
            split=split,
            features_npz=feature_dir / f"{split}_features.npz",
            normalizer_stats_path=feature_dir / "normalizer_stats.npz",
        )
    else:
        dataset = build_image_dataset(
            patella_root=patella_root,
            checkpoint=checkpoint,
            data_root=data_root,
            split=split,
            use_train_transforms=False,
        )
    if max_images is not None:
        dataset = Subset(dataset, range(min(max_images, len(dataset))))
    loader = DataLoader(
        dataset,
        batch_size=int(cfg.loss_recovery.batch_size),
        shuffle=False,
        num_workers=int(cfg.loss_recovery.num_workers),
        pin_memory=device.type == "cuda",
    )
    return loader, uses_external_features


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    device = resolve_device(str(cfg.device))

    patella_root = expand_path(cfg.patella_root)
    checkpoint_path = expand_path(cfg.checkpoint_path)
    output_dir = expand_path(cfg.output_dir)
    if None in (patella_root, checkpoint_path, output_dir):
        raise ValueError("patella_root, checkpoint_path, and output_dir are required.")

    model, checkpoint, model_cfg, _ = load_hybrid_model(patella_root, checkpoint_path, device)
    criterion = build_criterion(patella_root, checkpoint, device)
    loader, uses_external_features = build_loader(cfg, checkpoint, model_cfg, args.split, args.max_images, device)

    sae_path = expand_path(args.sae_checkpoint)
    if sae_path is None:
        raise ValueError("--sae-checkpoint is required.")
    sae, sae_checkpoint = load_sae(sae_path, device)
    hook_name = str(sae_checkpoint["hook_name"])
    feature_ids = parse_feature_ids(args.feature_ids, sae.latent_dim)
    if not feature_ids:
        raise ValueError(f"No valid feature ids from {args.feature_ids!r} for latent_dim={sae.latent_dim}.")
    selected = torch.tensor(feature_ids, dtype=torch.long, device=device)

    hook_specs = specs_from_config(cfg.hooks)
    module_path, module = resolve_hook_modules(model.image_encoder, {hook_name: hook_specs[hook_name]})[hook_name]
    print(f"Evaluating feature {args.mode} at image_encoder.{module_path} features={feature_ids}")

    full_metrics = evaluate(
        model,
        loader,
        criterion,
        device,
        uses_external_features,
        args.save_per_example,
        args.save_example_paths,
    )

    def replace_with_sae_reconstruction(_module, _inputs, output):
        flat, _ = flatten_activation(output)
        reconstruction = sae.decode(sae.encode(flat.float()))
        return unflatten_activation(reconstruction.to(dtype=output.dtype), tuple(output.shape))

    handle = module.register_forward_hook(replace_with_sae_reconstruction)
    try:
        sae_reconstruction_metrics = evaluate(
            model,
            loader,
            criterion,
            device,
            uses_external_features,
            args.save_per_example,
            args.save_example_paths,
        )
    finally:
        handle.remove()

    def replace_with_modified_sae(_module, _inputs, output):
        flat, _ = flatten_activation(output)
        features = sae.encode(flat.float())
        modified = features.clone()
        if args.mode == "zero":
            modified.index_fill_(dim=1, index=selected, value=0.0)
        elif args.mode == "keep-only":
            kept = torch.zeros_like(modified)
            kept.index_copy_(dim=1, index=selected, source=modified.index_select(dim=1, index=selected))
            modified = kept
        elif args.mode == "scale":
            modified[:, selected] *= float(args.scale)
        reconstruction = sae.decode(modified)
        return unflatten_activation(reconstruction.to(dtype=output.dtype), tuple(output.shape))

    handle = module.register_forward_hook(replace_with_modified_sae)
    try:
        ablated_metrics = evaluate(
            model,
            loader,
            criterion,
            device,
            uses_external_features,
            args.save_per_example,
            args.save_example_paths,
        )
    finally:
        handle.remove()

    result = {
        "checkpoint": str(checkpoint_path),
        "sae_checkpoint": str(sae_path),
        "hook_name": hook_name,
        "split": args.split,
        "mode": args.mode,
        "scale": args.scale if args.mode == "scale" else None,
        "feature_ids": feature_ids,
        "full": full_metrics,
        "sae_reconstruction": sae_reconstruction_metrics,
        "modified_sae_reconstruction": ablated_metrics,
        "loss_delta_vs_full": float(ablated_metrics["loss"] - full_metrics["loss"]),
        "qwk_delta_vs_full": float(ablated_metrics["qwk"] - full_metrics["qwk"])
        if ablated_metrics["qwk"] is not None and full_metrics["qwk"] is not None
        else None,
        "accuracy_delta_vs_full": float(ablated_metrics["accuracy"] - full_metrics["accuracy"]),
        "loss_delta_vs_sae_reconstruction": float(ablated_metrics["loss"] - sae_reconstruction_metrics["loss"]),
        "qwk_delta_vs_sae_reconstruction": float(ablated_metrics["qwk"] - sae_reconstruction_metrics["qwk"])
        if ablated_metrics["qwk"] is not None and sae_reconstruction_metrics["qwk"] is not None
        else None,
        "accuracy_delta_vs_sae_reconstruction": float(ablated_metrics["accuracy"] - sae_reconstruction_metrics["accuracy"]),
        # Backward-compatible aliases for older summaries. Prefer *_vs_full and
        # *_vs_sae_reconstruction fields in new analysis.
        "loss_delta": float(ablated_metrics["loss"] - full_metrics["loss"]),
        "qwk_delta": float(ablated_metrics["qwk"] - full_metrics["qwk"])
        if ablated_metrics["qwk"] is not None and full_metrics["qwk"] is not None
        else None,
        "accuracy_delta": float(ablated_metrics["accuracy"] - full_metrics["accuracy"]),
    }

    safe_features = args.feature_ids.replace(",", "_").replace("-", "to")
    output_path = (
        expand_path(args.output)
        if args.output
        else output_dir / "feature_ablation" / f"{args.split}_{hook_name}_{args.mode}_{safe_features}.json"
    )
    if output_path is None:
        raise ValueError("Could not resolve output path.")
    ensure_dir(output_path.parent)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
