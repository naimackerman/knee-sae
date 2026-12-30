# Reproducibility

## Environment

| | Published runs | Local runs and checks |
|---|---|---|
| Used for | original SAE, `results/predictions/` | retrained SAEs, all other results |
| Hardware | NVIDIA GPU (CUDA) | Apple M4, MPS backend |
| Python | not recorded | 3.13 |
| Packages | PyTorch 2.4.1 (CUDA 12.4), timm 1.0.27, NumPy 2.4.4, albumentations 2.0.8, scikit-learn 1.8.0 | `requirements-lock.txt` |

The GPU versions are those saved when the original SAE was trained. They were not saved
separately for `results/predictions/`.
`requirements-lock.txt` pins an environment in which `make verify` passes.

## Settings

| Setting | Value |
|---|---|
| Hook | last block of ConvNeXt-Tiny stage 4, 49 tokens × 768 per image |
| SAE | Top-K, 6,144 latents, 64 active per token |
| Training | 5,000 steps, batch 16,384, learning rate 3e-4 |
| Control sets | seed 0, 10 sets matched in energy percentile: ±10 points in the main run (`make reproduce`), ±5 in all other experiments; 1,000 sets at ±5 for the attribution sets |
| Bootstrap | seed 20260630, 5,000 paired resamples |

`configs/paper_sae_stage4.yaml` holds the complete SAE training settings.
The original SAE was trained with the CUDA profile `configs/cuda_tiny_image.yaml`
and the overrides listed there. `scripts/run_research_pipeline.py` ran that training.
`scripts/train_seed_saes.sh` trains further SAEs with the settings of seeds 1–3.
Activations are cached in half precision (float16), which changes the family effect
by less than 0.001. Before each optimizer step, the gradient component parallel to
each decoder column is removed, because the unit-norm constraint would undo it.
Latents that never activate are not revived: 651 of the 6,144 latents of the
original SAE are inactive on the training images.

## Commands and run times

`make verify` prints every number in the paper, the stored value, its file, and the
command that reruns the experiment. It does not run the models. `make experiments`
runs the commands below in order, in about 1.1 hours on an Apple M4, plus 1 hour for
each SAE that has to be trained.

| Paper | Experiment | Command | Results | Needs | Time |
|---|---|---|---|---|---|
| Section IV-A, Fig. 3 | Reconstruction, necessity, sufficiency, behavioral signature | `make reproduce` | `predictions/` | A, B, C | 15 min |
| Table I, left | Decoder cosine matching in seeds 1–3 | `make seeds` | `seed_replication/` | A, B, C, D | 5 min per seed, or 1 h if the SAE must be trained |
| Table I, right; Section IV | Attribution sets for every grade boundary, expected-grade check | `make attribution` | `attribution_all_grades.json`, `expected_grade.json` | A, B, D | 8 min |
| Section IV | Error-restored family effect, subspace overlap of the family | `make mechanism` | `mechanism_checks/`, `subspace/` | A, B, C | 20 min |
| Table II | Matching rules, 200 random sets, few-latent check | `make matching` | `matching_seed*.json`, `original_dictionary.json` | A, B, D | 5 min |
| Superseded | Attribution sets selected on KL0 images only | `make attribution-kl0` | `attribution/`, `grade_boundaries.json` | A, B, C, D | 15 min |
| Section IV-A | Supervised probe | `make probe` | `probe_baseline/` | A, B, C, D | 6 min |
| Section V, Fig. 2 caption | Spatial score, energy match, centrally active sets | `make spatial` | `spatial_reid.json`, `energy_match_ks.json`, `seed_replication/denovo_*` | A, B, C, D | 10 min |

Results are written to `results/`. Times are for an Apple M4.
A = grader checkpoint, B = SAE checkpoints, C = cropped radiographs, D = cached
activations (see [DATA.md](DATA.md)).

`make figures` draws Fig. 3 from the stored results. Fig. 1 is a drawn schematic.
`make exemplar-figure` draws Fig. 2 and needs A to D. `make sheets` renders the contact
sheets of the 512 most strongly activating latents with the settings used for the
annotation. In our rerun, 438 of them were the annotated ones, because the activations now
use a fixed contrast limit. `make latent-stats`
recomputes `latent_stats.npz`.
To train an SAE, run
`python scripts/train_sae.py --config configs/paper_sae_stage4.yaml seed=1`.

After a rerun, `make verify` reports mismatches, because it compares at the precision
printed in the paper. Use `git diff results` to see the changes and
`git restore results canonical_numbers.json` to return to the published values.

## Sources of variation

QWK varies by up to 0.003 within one run and 0.008 between runs. Treat changes below
about 0.01 as noise.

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

## What a rerun gives

We ran every `make` command below from a clean copy of the repository, starting from the
public dataset and the Zenodo models (Apple M4, about 1.1 hours for `make experiments`).

| Quantity | Published | Rerun |
|---|---|---|
| Family ablation, main test | −0.0560 (CI −0.069 to −0.043) | −0.0608 (CI −0.074 to −0.048) |
| Matched controls, main test | −0.0004 ± 0.0024 | +0.0009 ± 0.0028 |
| Family ablation, error restored | −0.0602 | −0.0579 |
| Keep-only family, QWK | 0.707 (83.3%) | 0.703 (83.0%) |
| Changed predictions, KL0→KL1 | 354 of 447 (79%) | 358 of 455 (79%) |
| 200 random sets kept alone, mean / maximum QWK | 0.06 / 0.35 | 0.05 / 0.34 |
| Seeds 1–3, cosine matching, main test | +0.0041, −0.0037, −0.0008 | −0.0032, −0.0076, +0.0002 |
| Seeds 1–3, cosine matching, shared inputs, p | 0.54, 0.17, 0.28 | 0.36, 0.13, 0.41 |
| Seeds 1–3, activation matching, r ≥ 0.7 | −0.053, −0.054, −0.052 | −0.057, −0.053, −0.050 |
| Attribution sets, error restored, seeds 0–3 | −0.036, −0.034, −0.027, −0.025 | −0.031, −0.031, −0.026, −0.023 |
| Probe, three directions removed | −0.0597 | −0.0566 |
| Active latents | 5,493 | 5,763 |

The conclusions are the same. The numbers are not identical, because the activations
are now computed with a fixed contrast limit instead of a random one. `make verify`
therefore reports mismatches after a rerun. Ratios to the control SD vary most: with
three control sets, the ratio for cosine matching in seed 2 went from 1.6 to 17 while
the effect stayed below 0.01.

## Known issues

- One grader, one architecture and one data source (OAI). No external test set.
- One surgeon labeled the latents and could see the KL grades. Agreement between
  readers was not measured, and the retrained SAEs were not annotated.
- Activation matching restores the size of the effect in all three retrained
  SAEs, but in seed 3 most changed predictions are not KL0→KL1.
- The effect depends strongly on latent 5264. Sparing it reduces the effect from
  −0.058 to −0.006, although ablating it alone changes QWK by only −0.014.
- The first version of the attribution analysis used the first 2,000 training images.
  The files are sorted by grade, so all of them were KL0. `study_attribution.py` uses
  all 5,778 images and stops if a grade is missing. The old results are kept in
  `attribution/`, `grade_boundaries.json` and the attribution entries of
  `mechanism_checks/`, and `make verify` lists them as superseded.
- The KL0→KL1 share of the changed predictions is weak evidence of a shared mechanism.
  Random activation shifts that change as many predictions have a median share of
  6% to 12%, but single shifts reach 92%.
- The family responds at the joint line, but so do most latents in these
  joint-centered crops. A label-free spatial score separates the family from other
  latents only weakly (AUROC 0.61).
- Keep-only controls vary widely. Five random sets retain a QWK of 0.002, but over
  200 sets the mean is 0.06 and the largest value 0.35, against 0.71 for the
  clinician family.
- The published runs drew a random contrast (CLAHE) limit per image at
  evaluation. The code now fixes it.
- The SAE training script did not set the PyTorch seed when the published SAEs
  were trained. They are independent runs, but only their checkpoints reproduce
  them exactly. The code now sets it.
- Without the r ≥ 0.7 threshold, activation matching gives similar effects (−0.054 to
  −0.055), but the evidence is weaker (p = 0.02 to 0.09), because the rule also gives
  some random families an effect.

## Result files

| File in `results/` | Written by |
|---|---|
| `predictions/causal_validation_*.json` | `run_causal_validation.py` |
| `predictions/necessity_ci_*.json` | `bootstrap_necessity_ci.py` |
| `predictions/fidelity_*.json` | `evaluate_loss_recovery.py` |
| `mechanism_checks/` | `run_mechanism_checks.py` |
| `attribution_all_grades.json` | `study_attribution.py` |
| `expected_grade.json` | `study_expected_grade.py` |
| `attribution/` (superseded) | `run_attribution_family_test.py` |
| `seed_replication/seed_replication.json` | `run_seed_replication.py` |
| `seed_replication/denovo_*.json` | `run_denovo_family_test.py` |
| `subspace/` | `run_principal_angles.py` |
| `probe_baseline/` | `run_probe_baseline.py`, `run_probe_decoding_tokenwise.py` |
| `spatial_reid.json`, `energy_match_ks.json` | `make_spatial_reid_figure.py`, `compute_energy_ks.py` |
| `original_dictionary.json` | `study_original_dictionary.py` |
| `matching_seed*.json` | `study_matching_rules.py` |
| `grade_boundaries.json` (superseded) | `study_grade_boundaries.py` |
| `feature_groups.json` | clinician annotation (latent numbers only) |
| `label_groups.json` | `evaluate_feature_ablation.py`, once per label group |
| `latent_stats.npz`, `control_sets.json`, `causal_validation.json` | inputs shared by the experiments |

`canonical_numbers.json` is built from `predictions/` by `make canonical`.
`make verify` recomputes it from the stored predictions, then compares every other
reported number with its file.

The `study_*.py` scripts use the fact that everything after stage 4 depends on the
image-mean activation only. They compute each ablation exactly from cached
activations, so all conditions share the same inputs. `tests/test_pooled.py` checks
this against a full forward pass.
