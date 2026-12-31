#!/usr/bin/env python3
"""Compare the grader with and without its activations replaced by the SAE reconstruction."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

# Must be set before CUDA starts.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from knee_sae.causal_validation import hooked, sae_hook
from knee_sae.config import ensure_dir, expand_path, load_config
from knee_sae.device import resolve_device
from knee_sae.hooks import resolve_hook_modules, specs_from_config
from knee_sae.patella_bridge import load_grader
from knee_sae.sae import load_sae
from scripts.evaluate_feature_ablation import build_criterion, build_loader, evaluate, qwk_change


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=REPO_ROOT / "configs" / "local_mps.yaml")
    parser.add_argument("--sae-checkpoint", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    device = resolve_device(str(cfg.device))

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
    hook_specs = specs_from_config(cfg.hooks)
    module_path, module = resolve_hook_modules(model.image_encoder, {hook_name: hook_specs[hook_name]})[hook_name]
    print(f"Evaluating SAE replacement at image_encoder.{module_path}")

    def measure() -> dict:
        metrics = evaluate(model, loader, criterion, device)
        return {key: metrics[key] for key in ("loss", "qwk", "accuracy", "n")}

    full_metrics = measure()

    with hooked(module, sae_hook(sae)):
        reconstructed_metrics = measure()

    result = {
        "checkpoint": str(checkpoint_path),
        "sae_checkpoint": str(sae_path),
        "hook_name": hook_name,
        "split": args.split,
        "full": full_metrics,
        "sae_reconstruction": reconstructed_metrics,
        "loss_recovery_ratio": float(full_metrics["loss"] / reconstructed_metrics["loss"]),
        "qwk_delta": qwk_change(reconstructed_metrics, full_metrics),
    }

    result_dir = ensure_dir(output_dir / "loss_recovery")
    result_path = result_dir / f"{args.split}_{hook_name}_loss_recovery.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved {result_path}")


if __name__ == "__main__":
    main()
