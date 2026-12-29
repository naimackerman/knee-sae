import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.crop_radiographs import crop, fingerprint


def test_crop_keeps_the_rows_and_pads_with_black():
    image = np.tile(np.arange(1, 225, dtype=np.uint8)[:, None], (1, 224))
    out = crop(image, 60, 160)
    assert out.shape == (224, 224)
    assert (out[62:162] == image[60:160]).all()
    assert out[:62].max() == 0 and out[162:].max() == 0


def test_fingerprint_depends_on_the_pixels():
    image = np.zeros((4, 4), np.uint8)
    changed = image.copy()
    changed[0, 0] = 1
    assert fingerprint(image) == fingerprint(image.copy()) != fingerprint(changed)
