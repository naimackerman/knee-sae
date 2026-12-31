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

from knee_sae.causal_validation import hooked, sae_hook
from knee_sae.config import ensure_dir, expand_path, load_config
from knee_sae.device import resolve_device
from knee_sae.hooks import resolve_hook_modules, specs_from_config
from knee_sae.metrics import quadratic_weighted_kappa
from knee_sae.patella_bridge import (
    add_patella_root,
    build_image_dataset,
    load_grader,
)
from knee_sae.sae import load_sae


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=REPO_ROOT / "configs" / "local_mps.yaml")
    parser.add_argument("--sae-checkpoint", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--feature-ids", required=True, help="Comma/range list, for example 7,12,20-24.")
    parser.add_argument("--mode", choices=["zero", "keep-only"], default="zero")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--save-per-example",
        action="store_true",
        help="Store per-image targets and predictions for paired bootstrap confidence intervals.",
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


def qwk_change(after: dict, before: dict) -> float | None:
    """None if QWK is undefined, as when every image has the same grade."""
    return None if None in (after["qwk"], before["qwk"]) else float(after["qwk"] - before["qwk"])


def evaluate(
    model,
    loader,
    criterion,
    device: torch.device,
    save_per_example: bool = False,
) -> dict:
    losses: list[float] = []
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.inference_mode():
        for images, labels, _paths in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            logits = model(images)
            loss = criterion(logits, labels)
            losses.append(float(loss.detach().cpu()))
            predictions.append(predict_from_logits(logits).detach().cpu().numpy())
            targets.append(labels.detach().cpu().numpy())

    y_pred = np.concatenate(predictions)
    y_true = np.concatenate(targets)
    metrics = {
        "loss": float(np.mean(losses)),
        "qwk": quadratic_weighted_kappa(y_true, y_pred),
        "accuracy": float((y_true == y_pred).mean()),
        "n": int(y_true.shape[0]),
        "prediction_counts": np.bincount(y_pred, minlength=5).astype(int).tolist(),
        "target_counts": np.bincount(y_true, minlength=5).astype(int).tolist(),
    }
    if save_per_example:
        metrics["per_example"] = {
            "targets": y_true.astype(int).tolist(),
            "predictions": y_pred.astype(int).tolist(),
        }
    return metrics


def build_loader(cfg, checkpoint: dict, split: str, max_images: int | None, device: torch.device):
    patella_root = expand_path(cfg.patella_root)
    data_root = expand_path(cfg.data_root)
    if patella_root is None or data_root is None:
        raise ValueError("patella_root and data_root are required.")
    dataset = build_image_dataset(
        patella_root=patella_root,
        checkpoint=checkpoint,
        data_root=data_root,
        split=split,
        use_train_transforms=False,
    )
    if max_images is not None:
        dataset = Subset(dataset, range(min(max_images, len(dataset))))
    return DataLoader(
        dataset,
        batch_size=int(cfg.loss_recovery.batch_size),
        shuffle=False,
        num_workers=int(cfg.loss_recovery.num_workers),
        pin_memory=device.type == "cuda",
    )


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    device = resolve_device(str(cfg.device))

    patella_root = expand_path(cfg.patella_root)
    checkpoint_path = expand_path(cfg.checkpoint_path)
    output_dir = expand_path(cfg.output_dir)
    if None in (patella_root, checkpoint_path, output_dir):
        raise ValueError("patella_root, checkpoint_path, and output_dir are required.")

    model, checkpoint = load_grader(patella_root, checkpoint_path, device)
    criterion = build_criterion(patella_root, checkpoint, device)
    loader = build_loader(cfg, checkpoint, args.split, args.max_images, device)

    sae_path = expand_path(args.sae_checkpoint)
    if sae_path is None:
        raise ValueError("--sae-checkpoint is required.")
    sae, sae_checkpoint = load_sae(sae_path, device)
    hook_name = str(sae_checkpoint["hook_name"])
    feature_ids = parse_feature_ids(args.feature_ids, sae.latent_dim)
    if not feature_ids:
        raise ValueError(f"No valid feature ids from {args.feature_ids!r} for latent_dim={sae.latent_dim}.")

    hook_specs = specs_from_config(cfg.hooks)
    module_path, module = resolve_hook_modules(model.image_encoder, {hook_name: hook_specs[hook_name]})[hook_name]
    print(f"Evaluating feature {args.mode} at image_encoder.{module_path} features={feature_ids}")

    full_metrics = evaluate(model, loader, criterion, device, args.save_per_example)

    with hooked(module, sae_hook(sae)):
        sae_reconstruction_metrics = evaluate(model, loader, criterion, device, args.save_per_example)
    with hooked(module, sae_hook(sae, args.mode, feature_ids)):
        ablated_metrics = evaluate(model, loader, criterion, device, args.save_per_example)

    result = {
        "checkpoint": str(checkpoint_path),
        "sae_checkpoint": str(sae_path),
        "hook_name": hook_name,
        "split": args.split,
        "mode": args.mode,
        "feature_ids": feature_ids,
        "full": full_metrics,
        "sae_reconstruction": sae_reconstruction_metrics,
        "modified_sae_reconstruction": ablated_metrics,
        "loss_delta_vs_full": float(ablated_metrics["loss"] - full_metrics["loss"]),
        "qwk_delta_vs_full": qwk_change(ablated_metrics, full_metrics),
        "accuracy_delta_vs_full": float(ablated_metrics["accuracy"] - full_metrics["accuracy"]),
        "loss_delta_vs_sae_reconstruction": float(ablated_metrics["loss"] - sae_reconstruction_metrics["loss"]),
        "qwk_delta_vs_sae_reconstruction": qwk_change(ablated_metrics, sae_reconstruction_metrics),
        "accuracy_delta_vs_sae_reconstruction": float(ablated_metrics["accuracy"] - sae_reconstruction_metrics["accuracy"]),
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
