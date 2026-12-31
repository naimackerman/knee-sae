"""Load the KL grader and its images from the Knee-xRAI fork."""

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


def load_grader(
    patella_root: str | Path,
    checkpoint_path: str | Path,
    device: torch.device,
):
    """Load the trained image-only grader, frozen and in evaluation mode."""
    add_patella_root(patella_root)
    from src.models.kl_image import ImageOnlyKLClassifier
    from src.utils.checkpoints import extract_model_state_dict, load_checkpoint

    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    model_cfg = _checkpoint_model_cfg(checkpoint)
    if model_cfg.get("architecture") != "image_only":
        raise ValueError("only the image-only grader is supported")
    model = ImageOnlyKLClassifier(model_cfg)
    model.load_state_dict(extract_model_state_dict(checkpoint))
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model, checkpoint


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
