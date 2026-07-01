"""ConvNeXt hook-point resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch.nn as nn


@dataclass(frozen=True)
class HookSpec:
    """A final-block ConvNeXt hook specification.

    stage uses the paper-facing 1-based stage number. ConvNeXt internals use
    zero-based ``stages`` indices, so stage 3 maps to ``stages.2``.
    """

    name: str
    stage: int
    block: int = -1


DEFAULT_HOOK_SPECS = {
    "stage3": HookSpec(name="stage3", stage=3, block=-1),
    "stage4": HookSpec(name="stage4", stage=4, block=-1),
}


def resolve_stage_block(image_encoder: nn.Module, spec: HookSpec) -> tuple[str, nn.Module]:
    """Resolve a ConvNeXt residual block module from a HookSpec."""
    if not hasattr(image_encoder, "stages"):
        raise ValueError("Expected a timm ConvNeXt-like encoder with a .stages attribute.")

    stage_index = spec.stage - 1
    stages = image_encoder.stages
    if stage_index < 0 or stage_index >= len(stages):
        raise IndexError(f"Stage {spec.stage} is out of range for {len(stages)} ConvNeXt stages.")

    stage = stages[stage_index]
    if not hasattr(stage, "blocks"):
        raise ValueError(f"ConvNeXt stage {spec.stage} does not expose a .blocks module list.")

    blocks = stage.blocks
    block_index = spec.block
    if block_index < 0:
        block_index = len(blocks) + block_index
    if block_index < 0 or block_index >= len(blocks):
        raise IndexError(
            f"Block {spec.block} is out of range for ConvNeXt stage {spec.stage} "
            f"with {len(blocks)} blocks."
        )

    module_path = f"stages.{stage_index}.blocks.{block_index}"
    return module_path, blocks[block_index]


def specs_from_config(hook_cfg: Mapping | None) -> dict[str, HookSpec]:
    """Build hook specs from config, falling back to stage3/stage4 final blocks."""
    if not hook_cfg:
        return dict(DEFAULT_HOOK_SPECS)

    specs: dict[str, HookSpec] = {}
    for name, value in hook_cfg.items():
        if isinstance(value, HookSpec):
            specs[name] = value
            continue
        stage = int(value.get("stage"))
        block = int(value.get("block", -1))
        specs[name] = HookSpec(name=str(name), stage=stage, block=block)
    return specs


def resolve_hook_modules(
    image_encoder: nn.Module,
    hook_specs: Mapping[str, HookSpec],
) -> dict[str, tuple[str, nn.Module]]:
    """Resolve a mapping of hook name to ``(module_path, module)``."""
    return {
        name: resolve_stage_block(image_encoder, spec)
        for name, spec in hook_specs.items()
    }

