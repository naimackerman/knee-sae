import torch.nn as nn

from knee_sae.hooks import HookSpec, resolve_stage_block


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
    path, module = resolve_stage_block(model, HookSpec(name="stage3", stage=3, block=-1))
    assert path == "stages.2.blocks.26"
    assert module is model.stages[2].blocks[26]


def test_stage4_final_block_resolves_to_zero_based_timm_path():
    model = FakeConvNeXt()
    path, module = resolve_stage_block(model, HookSpec(name="stage4", stage=4, block=-1))
    assert path == "stages.3.blocks.2"
    assert module is model.stages[3].blocks[2]

