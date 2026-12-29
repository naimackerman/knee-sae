#!/usr/bin/env python3
"""Recreate the joint-line crops used in the paper from the public dataset.

Download KneeXrayData.zip from https://doi.org/10.17632/56rmx5bjcr.1 and pass the
folder that holds train/, val/ and test/:

    python scripts/crop_radiographs.py --input KneeXrayData/ClsKLData/kneeKL224

The crop rows were predicted by the joint-space segmentation model of Knee-xRAI.
They are stored in data/crop_rows.json under a fingerprint of the image pixels,
so no segmentation model is needed and no image identifiers are published.
"""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIZE = 224


def fingerprint(image: np.ndarray) -> str:
    """Identify an image by its pixels, independent of file name and format."""
    return hashlib.sha256(repr(image.shape).encode() + image.tobytes()).hexdigest()[:16]


def crop(image: np.ndarray, top: int, bottom: int) -> np.ndarray:
    """Keep rows top:bottom, scale to fit SIZE x SIZE, and pad with black."""
    part = image[top:bottom]
    height, width = part.shape
    scale = min(SIZE / width, SIZE / height)
    new_width, new_height = (max(1, round(v * scale)) for v in (width, height))
    part = cv2.resize(part, (new_width, new_height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    out = np.zeros((SIZE, SIZE), np.uint8)
    y, x = (SIZE - new_height) // 2, (SIZE - new_width) // 2
    out[y:y + new_height, x:x + new_width] = part
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="folder with train/, val/ and test/")
    parser.add_argument("--output", type=Path, default=ROOT / "kneexrai-fork/KneeXrayData/ClsKLData/kneeKL224_jsn_crop")
    args = parser.parse_args()

    rows = json.loads((ROOT / "data/crop_rows.json").read_text())
    written, unknown = 0, 0
    for path in sorted(p for split in ("train", "val", "test") for p in (args.input / split).glob("[0-4]/*.png")):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        bounds = None if image is None else rows.get(fingerprint(image))
        if bounds is None:
            unknown += 1
            continue
        target = args.output / path.relative_to(args.input)
        target.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(target), crop(image, *bounds))
        written += 1
    print(f"wrote {written} of {len(rows)} expected crops to {args.output}; {unknown} images not recognized")
    return int(unknown > 0 or written != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
