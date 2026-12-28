import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.demo_synthetic import run


def test_ablating_the_graded_latents_hurts_more_than_random_latents():
    result = run(steps=600, n=8000)
    assert result["first_sae"] < result["random_latents"] - 0.05
    assert result["second_sae_activation"] < result["random_latents"] - 0.05
