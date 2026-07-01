"""Configuration helpers for script entrypoints."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

from omegaconf import DictConfig, OmegaConf


def load_config(config_path: str | Path, overrides: Iterable[str] | None = None) -> DictConfig:
    """Load a YAML config and apply Hydra-style dotlist overrides."""
    cfg = OmegaConf.load(Path(config_path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return cfg


def expand_path(path_like: str | Path | None, base_dir: str | Path | None = None) -> Path | None:
    """Expand env/user variables and optionally resolve a relative path against base_dir."""
    if path_like in (None, "", "null", "None"):
        return None
    raw = os.path.expandvars(os.path.expanduser(str(path_like)))
    path = Path(raw)
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    return path.resolve()


def ensure_dir(path: str | Path) -> Path:
    """Create and return a directory."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def to_plain_container(cfg: DictConfig) -> dict:
    """Convert OmegaConf config to checkpoint-safe primitive containers."""
    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]

