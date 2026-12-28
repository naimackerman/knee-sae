import sys
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kneexrai-fork"))
from src.data.transforms import get_eval_transforms


def test_evaluation_preprocessing_is_deterministic():
    """A scalar CLAHE limit makes Albumentations draw a random limit per image."""
    cfg = OmegaConf.create({"preprocessing": {
        "clahe": {"clip_limit": 3.0, "tile_grid_size": [8, 8]},
        "normalize": {"mean": [0.5], "std": [0.25]},
    }})
    transform = get_eval_transforms(cfg)
    image = np.random.default_rng(0).integers(0, 255, (64, 64), dtype=np.uint8)
    first = transform(image=image)["image"]
    assert all(np.array_equal(first, transform(image=image)["image"]) for _ in range(10))
