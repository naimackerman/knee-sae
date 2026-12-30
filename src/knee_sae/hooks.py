from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch.nn as nn


@dataclass(frozen=True)
class HookSpec:
    """``stage`` counts from 1 as in the paper; timm's ``stages`` count from 0."""

    stage: int
    block: int = -1


def resolve_stage_block(image_encoder: nn.Module, spec: HookSpec) -> tuple[str, nn.Module]:
    stages = image_encoder.stages
    if not 1 <= spec.stage <= len(stages):
        raise IndexError(f"stage {spec.stage} is out of range for {len(stages)} stages")
    blocks = stages[spec.stage - 1].blocks
    index = spec.block + len(blocks) if spec.block < 0 else spec.block
    if not 0 <= index < len(blocks):
        raise IndexError(f"block {spec.block} is out of range for stage {spec.stage} with {len(blocks)} blocks")
    return f"stages.{spec.stage - 1}.blocks.{index}", blocks[index]


def specs_from_config(hook_cfg: Mapping) -> dict[str, HookSpec]:
    return {str(name): HookSpec(stage=int(value["stage"]), block=int(value.get("block", -1)))
            for name, value in hook_cfg.items()}


def resolve_hook_modules(
    image_encoder: nn.Module,
    hook_specs: Mapping[str, HookSpec],
) -> dict[str, tuple[str, nn.Module]]:
    return {name: resolve_stage_block(image_encoder, spec) for name, spec in hook_specs.items()}
