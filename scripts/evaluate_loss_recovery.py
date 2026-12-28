#!/usr/bin/env python3
"""Evaluate downstream KL recovery when a hook activation is replaced by SAE reconstruction."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

# Must be set before any CUDA/cuBLAS init for deterministic matmuls.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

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
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides.")
    return parser.parse_args()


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
) -> dict[str, float | int | None]:
    losses: list[float] = []
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in loader:
            if uses_external_features:
                images, features, labels = batch
            else:
                images, labels, _paths = batch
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

    y_pred = np.concatenate(predictions)
    y_true = np.concatenate(targets)
    return {
        "loss": float(np.mean(losses)),
        "qwk": quadratic_weighted_kappa(y_true, y_pred),
        "accuracy": float((y_true == y_pred).mean()),
        "n": int(y_true.shape[0]),
    }


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    device = resolve_device(str(cfg.device))

    # ---- lock determinism so fidelity QWK matches the causal-test baseline
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    patella_root = expand_path(cfg.patella_root)
    checkpoint_path = expand_path(cfg.checkpoint_path)
    data_root = expand_path(cfg.data_root)
    feature_dir = expand_path(cfg.feature_dir)
    output_dir = expand_path(cfg.output_dir)
    if None in (patella_root, checkpoint_path, data_root, output_dir):
        raise ValueError("patella_root, checkpoint_path, data_root, and output_dir are required.")

    model, checkpoint, model_cfg, _ = load_hybrid_model(patella_root, checkpoint_path, device)
    uses_external_features = model_uses_external_features(model_cfg)
    criterion = build_criterion(patella_root, checkpoint, device)
    if uses_external_features:
        if feature_dir is None:
            raise ValueError("feature_dir is required for hybrid checkpoints that use external features.")
        features_npz = feature_dir / f"{args.split}_features.npz"
        normalizer_stats = feature_dir / "normalizer_stats.npz"
        dataset = build_hybrid_dataset(
            patella_root=patella_root,
            checkpoint=checkpoint,
            data_root=data_root,
            split=args.split,
            features_npz=features_npz,
            normalizer_stats_path=normalizer_stats,
        )
    else:
        dataset = build_image_dataset(
            patella_root=patella_root,
            checkpoint=checkpoint,
            data_root=data_root,
            split=args.split,
            use_train_transforms=False,
        )
    if args.max_images is not None:
        dataset = Subset(dataset, range(min(args.max_images, len(dataset))))
    loader = DataLoader(
        dataset,
        batch_size=int(cfg.loss_recovery.batch_size),
        shuffle=False,
        num_workers=int(cfg.loss_recovery.num_workers),
        pin_memory=device.type == "cuda",
    )

    sae_path = expand_path(args.sae_checkpoint)
    if sae_path is None:
        raise ValueError("--sae-checkpoint is required.")
    sae, sae_checkpoint = load_sae(sae_path, device)
    hook_name = str(sae_checkpoint["hook_name"])
    hook_specs = specs_from_config(cfg.hooks)
    module_path, module = resolve_hook_modules(model.image_encoder, {hook_name: hook_specs[hook_name]})[hook_name]
    print(f"Evaluating SAE replacement at image_encoder.{module_path}")

    full_metrics = evaluate(model, loader, criterion, device, uses_external_features)

    def replace_with_sae_reconstruction(_module, _inputs, output):
        flat, _ = flatten_activation(output)
        reconstruction, _features = sae(flat.float())
        return unflatten_activation(reconstruction.to(dtype=output.dtype), tuple(output.shape))

    handle = module.register_forward_hook(replace_with_sae_reconstruction)
    try:
        reconstructed_metrics = evaluate(model, loader, criterion, device, uses_external_features)
    finally:
        handle.remove()

    qwk_delta = None
    if full_metrics["qwk"] is not None and reconstructed_metrics["qwk"] is not None:
        qwk_delta = float(reconstructed_metrics["qwk"] - full_metrics["qwk"])

    result = {
        "checkpoint": str(checkpoint_path),
        "sae_checkpoint": str(sae_path),
        "hook_name": hook_name,
        "split": args.split,
        "full": full_metrics,
        "sae_reconstruction": reconstructed_metrics,
        "loss_recovery_ratio": float(full_metrics["loss"] / reconstructed_metrics["loss"])
        if reconstructed_metrics["loss"] > 0
        else None,
        "qwk_delta": qwk_delta,
    }

    result_dir = ensure_dir(output_dir / "loss_recovery")
    result_path = result_dir / f"{args.split}_{hook_name}_loss_recovery.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved {result_path}")


if __name__ == "__main__":
    main()
