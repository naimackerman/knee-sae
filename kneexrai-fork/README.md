# Grader code

The parts of [Knee-xRAI](https://doi.org/10.48550/arXiv.2604.23435) needed to
define the ConvNeXt-Tiny KL grader, load its checkpoint and preprocess images.
`configs/kl_sae_image.yaml` is the configuration the grader was trained with, and
`src/modules/kl_image_module.py` is its training module. The Knee-xRAI training
launcher and joint-space segmentation model are not included.

Change from the original: `src/data/transforms.py` uses a fixed CLAHE limit at
evaluation (see `docs/REPRODUCIBILITY.md`).
