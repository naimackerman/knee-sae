# Data and model files

This repository stores no dataset images, image identifiers or model weights. The only
X-rays in it are the small thumbnails in the README pipeline figure.

## Radiographs

The images are the 224 × 224 KL-grading images of the
[Knee Osteoarthritis Severity Grading Dataset](https://doi.org/10.17632/56rmx5bjcr.1)
by Chen et al., which they prepared from the Osteoarthritis Initiative (OAI). The
dataset is published on Mendeley Data under CC BY 4.0. Please cite Chen et al. and
acknowledge the OAI when you use it.

1. Download `KneeXrayData.zip` (7.2 GB) from the link above and unpack it.
2. Recreate our crops (about 1 minute):

   ```bash
   make crops INPUT=/path/to/KneeXrayData/ClsKLData/kneeKL224
   ```

   The command ends with `wrote 8260 of 8260 expected crops`.

We use the split supplied by the dataset. The `auto_test` folder is not used. No
patient appears in two splits.

| Split | KL0 | KL1 | KL2 | KL3 | KL4 | Images | Patients |
|---|---|---|---|---|---|---|---|
| train | 2,286 | 1,046 | 1,516 | 757 | 173 | 5,778 | 2,889 |
| val | 328 | 153 | 212 | 106 | 27 | 826 | 413 |
| test | 639 | 296 | 447 | 223 | 51 | 1,656 | 828 |

## Preprocessing

1. **Joint-line crop.** Each image is cropped around the joint line and padded back
   to 224 × 224 by `scripts/crop_radiographs.py`. The crop rows were predicted by the
   joint-space segmentation model of
   [Knee-xRAI](https://doi.org/10.48550/arXiv.2604.23435). They are stored in
   `data/crop_rows.json`, so the segmentation model is not needed. Images are
   identified there by a fingerprint of their pixels, not by their OAI identifier.
2. **Contrast and normalization.** CLAHE and intensity normalization are applied
   by `kneexrai-fork/src/data/transforms.py`.

Expected layout:

```text
kneexrai-fork/KneeXrayData/ClsKLData/kneeKL224_jsn_crop/{train,val,test}/{0,1,2,3,4}/*.png
```

## Model files

`make models` downloads the trained models from [Zenodo](https://doi.org/10.5281/zenodo.25761483)
(244 MB, CC BY 4.0), checks them and puts them in the default locations. Files that
already exist are kept. `make activations` then computes the cached activations.

| File | Default location | How to get it |
|---|---|---|
| KL grader (112 MB) | `kneexrai-fork/checkpoints/kl_sae_image/image-epoch=042-val_qwk=0.8339.ckpt` | `make models` |
| Original SAE (38 MB) | `outputs/research_runs/cuda_stage4_cached_new/sae_runs/stage4_x8/best.pt` | `make models` |
| Retrained SAEs (38 MB each) | `outputs/seed_replication/seed{1,2,3}/sae_runs/stage4_x8/` | `make models`, or train new ones with `make seeds` (1 h each on an Apple M4) |
| Training activations | `outputs/research_runs/cuda_stage4_cached_new/activations/train_convnext_hooks.h5` | `make activations` |
| Test activations | `outputs/probe_baseline/test_stage4.h5` | `make activations` |

The grader's training configuration and module are in `kneexrai-fork/`.

Other locations can be set with environment variables:

| Variable | Points to |
|---|---|
| `KNEE_SAE_DATA_ROOT` | cropped radiographs |
| `KNEE_SAE_CHECKPOINT` | KL grader |
| `KNEE_SAE_PATELLA_ROOT` | `kneexrai-fork` |
| `KNEE_SAE_OUTPUT_DIR` | generated files |
| `KNEE_SAE_REFERENCE_SAE`, `KNEE_SAE_SEED_ROOT` | original and retrained SAEs (`study_*.py`) |
| `KNEE_SAE_TRAIN_ACTS`, `KNEE_SAE_TEST_ACTS` | cached activations (`study_*.py`) |

## Without access to the data

`make verify` checks the reported numbers from stored predictions, and `make demo`
runs training, matching and ablation on synthetic activations.
