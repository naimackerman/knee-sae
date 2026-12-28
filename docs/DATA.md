# Data and model files

No radiographs, image identifiers or model weights are stored in this repository.

## Radiographs

The images come from the Osteoarthritis Initiative (OAI), as curated by Chen et
al. and published as the
[Knee Osteoarthritis Severity Grading Dataset](https://doi.org/10.17632/56rmx5bjcr.1).
Follow the terms given there and by the OAI. We use the 224 × 224 KL-grading
images with the split supplied by the dataset. No patient appears in two splits.

| Split | KL0 | KL1 | KL2 | KL3 | KL4 | Images | Patients |
|---|---|---|---|---|---|---|---|
| train | 2,286 | 1,046 | 1,516 | 757 | 173 | 5,778 | 2,889 |
| val | 328 | 153 | 212 | 106 | 27 | 826 | 413 |
| test | 639 | 296 | 447 | 223 | 51 | 1,656 | 828 |

## Preprocessing

1. **Joint-line crop.** Each image is cropped around the joint line with the
   joint-space segmentation model of
   [Knee-xRAI](https://doi.org/10.48550/arXiv.2604.23435) and padded back to
   224 × 224. The cropping script and segmentation weights belong to that project
   and are not included here. Our crop coordinates are listed per OAI image, so
   they are available on request to people with access to the dataset.
2. **Contrast and normalization.** CLAHE and intensity normalization are applied
   by `kneexrai-fork/src/data/transforms.py`.

Expected layout:

```text
kneexrai-fork/KneeXrayData/ClsKLData/kneeKL224_jsn_crop/{train,val,test}/{0,1,2,3,4}/*.png
```

## Model files

| File | Default location | How to get it |
|---|---|---|
| KL grader (336 MB) | `kneexrai-fork/checkpoints/kl_sae_image/image-epoch=042-val_qwk=0.8339.ckpt` | on request (open an issue) |
| Original SAE (38 MB) | `outputs/research_runs/cuda_stage4_cached_new/sae_runs/stage4_x8/best.pt` | on request |
| Retrained SAEs (38 MB each) | `outputs/seed_replication/seed{1,2,3}/sae_runs/stage4_x8/` | on request, or train new ones with `make seeds` |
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
