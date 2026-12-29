# Reproducibility

## Environment

| | Published runs | Local runs and checks |
|---|---|---|
| Used for | original SAE, `results/predictions/` | retrained SAEs, all other results |
| Hardware | NVIDIA GPU (CUDA) | Apple M4, MPS backend |
| Python | not recorded | 3.13 |
| Packages | not recorded | `requirements-lock.txt` |

The exact CUDA and package versions of the published GPU run were not recorded.
`requirements-lock.txt` pins an environment in which `make verify` passes.

## Settings

| Setting | Value |
|---|---|
| Hook | last block of ConvNeXt-Tiny stage 4, 49 tokens × 768 per image |
| SAE | Top-K, 6,144 latents, 64 active per token |
| Training | 5,000 steps, batch 16,384, learning rate 3e-4 |
| Control sets | seed 0, 10 sets matched in activation energy |
| Bootstrap | seed 20260630, 5,000 paired resamples |

`configs/paper_sae_stage4.yaml` holds the complete SAE training settings.

## Sources of variation

1. **Random contrast limit.** With a single CLAHE limit of 3.0, the image library
   draws a limit between 1 and 3 for each image. This also happened at evaluation
   in the published runs, so the unedited and the ablated pass saw slightly
   different images. `get_eval_transforms` now uses a fixed limit. On shared
   inputs the family effect is −0.062, or −0.058 with the reconstruction error
   restored, against −0.0560 and −0.0602 in the published runs.
2. **Unseeded SAE training.** `train_sae.py` did not set the PyTorch seed for the
   published SAEs. "Seed 1, 2, 3" are three independent runs, and rerunning them
   gives different dictionaries. The seed is now set.
3. **Hardware.** Floating-point differences between devices move QWK by about 0.001.

## Result files

| File in `results/` | Written by |
|---|---|
| `predictions/causal_validation_*.json` | `run_causal_validation.py` |
| `predictions/necessity_ci_*.json` | `bootstrap_necessity_ci.py` |
| `predictions/fidelity_*.json` | `evaluate_loss_recovery.py` |
| `mechanism_checks/` | `run_mechanism_checks.py` |
| `attribution/` | `run_attribution_family_test.py` |
| `seed_replication/seed_replication.json` | `run_seed_replication.py` |
| `seed_replication/denovo_*.json` | `run_denovo_family_test.py` |
| `subspace/` | `run_principal_angles.py`, `compute_transfer_null.py` |
| `probe_baseline/` | `run_probe_baseline.py`, `run_probe_decoding_tokenwise.py` |
| `spatial_reid.json`, `energy_match_ks.json` | `make_spatial_reid_figure.py`, `compute_energy_ks.py` |
| `original_dictionary.json` | `study_original_dictionary.py` |
| `matching_seed*.json` | `study_matching_rules.py` |
| `grade_boundaries.json` | `study_grade_boundaries.py` |
| `feature_groups.json` | clinician annotation (latent numbers only) |
| `latent_stats.npz`, `control_sets.json`, `causal_validation.json` | inputs shared by the experiments |

`canonical_numbers.json` is built from `predictions/` by `make canonical`.
`make verify` recomputes it from the stored predictions, then compares every other
reported number with its file.

The `study_*.py` scripts use the fact that everything after stage 4 depends on the
image-mean activation only. They compute each ablation exactly from cached
activations, so all conditions share the same inputs. `tests/test_pooled.py` checks
this against a full forward pass.
