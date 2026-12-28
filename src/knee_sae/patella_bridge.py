"""Compatibility layer for the upstream Knee-xRAI fork codebase."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf


def add_patella_root(patella_root: str | Path) -> Path:
    """Make the upstream Knee-xRAI fork importable."""
    root = Path(patella_root).expanduser().resolve()
    if not (root / "src").exists():
        raise FileNotFoundError(f"Knee-xRAI fork src directory not found under {root}")
    root_str = str(root)
    if root_str in sys.path:
        sys.path.remove(root_str)
    sys.path.insert(0, root_str)
    return root


def _checkpoint_model_cfg(checkpoint: dict[str, Any]) -> DictConfig:
    hparams = checkpoint.get("hyper_parameters", {})
    model_cfg = hparams.get("model")
    if model_cfg is None:
        raise KeyError("Checkpoint does not contain hyper_parameters.model.")
    cfg = OmegaConf.create(model_cfg)
    cfg.pretrained = False
    cfg.gradient_checkpointing = False
    return cfg


def model_uses_external_features(model_cfg: DictConfig) -> bool:
    """Return whether the checkpoint model expects handcrafted feature vectors."""
    architecture = str(model_cfg.get("architecture", "")).lower()
    if architecture == "image_only":
        return False
    return "feature_dim" in model_cfg


def load_hybrid_model(
    patella_root: str | Path,
    checkpoint_path: str | Path,
    device: torch.device,
    strict: bool = True,
):
    """Load a trained KL checkpoint with pretrained fetch disabled."""
    add_patella_root(patella_root)
    from src.utils.checkpoints import extract_model_state_dict, load_checkpoint

    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    model_cfg = _checkpoint_model_cfg(checkpoint)
    if model_uses_external_features(model_cfg):
        from src.models.kl_hybrid import HybridKLClassifier

        model = HybridKLClassifier(model_cfg)
    else:
        from src.models.kl_image import ImageOnlyKLClassifier

        model = ImageOnlyKLClassifier(model_cfg)
    state_dict = extract_model_state_dict(checkpoint)
    load_result = model.load_state_dict(state_dict, strict=strict)
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model, checkpoint, model_cfg, load_result


def build_image_dataset(
    patella_root: str | Path,
    checkpoint: dict[str, Any],
    data_root: str | Path,
    split: str,
    use_train_transforms: bool = False,
    eval_clip_limit: float | None = None,
):
    """Build the upstream KLDataset with checkpoint-compatible preprocessing.

    ``eval_clip_limit`` overrides the fixed CLAHE clip limit used at evaluation.
    """
    add_patella_root(patella_root)
    from src.data.kl_dataset import KLDataset
    from src.data.transforms import get_eval_transforms, get_train_transforms

    preprocess_cfg = OmegaConf.create({"preprocessing": checkpoint["hyper_parameters"]["preprocessing"]})
    if eval_clip_limit is not None:
        preprocess_cfg.preprocessing.clahe.eval_clip_limit = float(eval_clip_limit)
    transform = get_train_transforms(preprocess_cfg) if use_train_transforms else get_eval_transforms(preprocess_cfg)
    return KLDataset(str(data_root), split=split, transform=transform)


def build_hybrid_dataset(
    patella_root: str | Path,
    checkpoint: dict[str, Any],
    data_root: str | Path,
    split: str,
    features_npz: str | Path,
    normalizer_stats_path: str | Path | None = None,
):
    """Build the upstream KLHybridDataset for downstream loss recovery."""
    add_patella_root(patella_root)
    from src.data.kl_dataset import KLHybridDataset
    from src.data.transforms import get_eval_transforms

    preprocess_cfg = OmegaConf.create({"preprocessing": checkpoint["hyper_parameters"]["preprocessing"]})
    transform = get_eval_transforms(preprocess_cfg)
    return KLHybridDataset(
        str(data_root),
        split=split,
        features_npz=str(features_npz),
        transform=transform,
        normalize_features=True,
        normalizer_stats_path=normalizer_stats_path,
    )
