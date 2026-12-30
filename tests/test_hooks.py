import pytest
import torch.nn as nn

from knee_sae.hooks import HookSpec, resolve_stage_block, specs_from_config


class FakeStage(nn.Module):
    def __init__(self, block_count: int):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Identity() for _ in range(block_count))


class FakeConvNeXt(nn.Module):
    def __init__(self):
        super().__init__()
        self.stages = nn.ModuleList(
            [
                FakeStage(3),
                FakeStage(3),
                FakeStage(27),
                FakeStage(3),
            ]
        )


def test_stage3_final_block_resolves_to_zero_based_timm_path():
    model = FakeConvNeXt()
    path, module = resolve_stage_block(model, HookSpec(stage=3, block=-1))
    assert path == "stages.2.blocks.26"
    assert module is model.stages[2].blocks[26]


def test_stage4_final_block_resolves_to_zero_based_timm_path():
    model = FakeConvNeXt()
    path, module = resolve_stage_block(model, HookSpec(stage=4, block=-1))
    assert path == "stages.3.blocks.2"
    assert module is model.stages[3].blocks[2]


def test_out_of_range_stage_or_block_is_rejected():
    model = FakeConvNeXt()
    for spec in (HookSpec(stage=0), HookSpec(stage=5), HookSpec(stage=4, block=3), HookSpec(stage=4, block=-4)):
        with pytest.raises(IndexError):
            resolve_stage_block(model, spec)


def test_block_defaults_to_the_last_one():
    assert specs_from_config({"stage4": {"stage": 4}}) == {"stage4": HookSpec(stage=4, block=-1)}
