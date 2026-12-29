# KneeSAE

[![Tests](https://github.com/naimackerman/knee-sae/actions/workflows/tests.yml/badge.svg)](https://github.com/naimackerman/knee-sae/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Code and results for

> N. A. Khatim, A. A. Irfan, and M. M. Arief, "KneeSAE: Causal Validation and
> Cross-Seed Replication of Clinician-Annotated Sparse Autoencoder Features in
> Knee Osteoarthritis Grading," arXiv preprint, 2026.
> *(The arXiv link will be added here once the preprint is posted.)*

An extended abstract of this work was accepted at BioBIS 2027.

A sparse autoencoder (SAE) splits the internal activations of a neural network
into sparse units called latents. An orthopedic surgeon labeled 102 latents of a
ConvNeXt-Tiny Kellgren–Lawrence (KL) grader as the *tibiofemoral joint-space
contour*. This repository tests whether the grader uses those latents, and
whether that finding survives when the SAE is retrained with another seed.

"Causal" here refers only to interventions inside the trained model, not to
disease mechanisms.

## Quick start

No GPU, model weights or patient data are needed.

```bash
git clone https://github.com/naimackerman/knee-sae.git
cd knee-sae
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

make verify   # show every number in the paper and check it (about 1 min)
make demo     # train, match and ablate two small SAEs on synthetic data (about 10 s)
make test     # unit tests
```

`make verify` ends with `0 mismatches`.

## Main results

Test set of 1,656 knees. ΔQWK is the change in quadratic weighted kappa when
latents are set to zero, so more negative means a larger effect.

| Dictionary | Clinician family, matched by decoder cosine | Clinician family, matched by activation correlation (r ≥ 0.7)* | Label-free attribution set |
|---|---|---|---|
| Original (seed 0) | −0.058 (no matching needed) | −0.058 (no matching needed) | −0.0401 |
| Seed 1 | −0.001 (p = 0.54) | −0.053 (p = 0.005) | −0.0339 |
| Seed 2 | −0.006 (p = 0.17) | −0.054 (p = 0.005) | −0.0163 |
| Seed 3 | −0.002 (p = 0.28) | −0.052 (p = 0.005) | −0.0421 |

All effects are measured with the SAE reconstruction error restored. The two
clinician-family columns use the same SAEs and the same cached test activations,
so only the matching rule differs. The attribution column comes from a separate run.

\* Exploratory. This rule was chosen after the first results were known. Without the
r ≥ 0.7 threshold the effects are similar (−0.054 to −0.055) but the evidence is
weaker (p = 0.02 to 0.09), because the rule also gives some random families an effect.

- In the main runs (reconstruction only), ablating the family changes QWK by −0.0560
  in the original SAE and by −0.0001 ± 0.0039 in the retrained SAEs under cosine matching.
- Random latent sets matched in size and activation energy change QWK by −0.0004 ± 0.0024.
- Ablation changes 447 predictions, each by one grade: 354 KL0→KL1, 50 KL1→KL2, 35 KL3→KL2 and 8 KL2→KL1.
- Decoder cosine similarity alone cannot show that a feature family is lost.

## Reproducing the paper

There are two levels.

| You want to | Command | Needs | Time |
|---|---|---|---|
| **See every number in the paper** and check it against the stored results | `make verify` | nothing | 1 min, CPU |
| **Rerun every experiment** from the images and models | `make experiments` | data and model files | about 1.5 h, plus 1 h for each SAE that has to be trained |

`make verify` prints each number, the value reported in the paper, the file it
comes from, and the command that reruns that experiment. It does not run the models.

`make experiments` runs the commands below in order. You can also run one at a time.

| Paper | Experiment | Command | Results | Needs | Time |
|---|---|---|---|---|---|
| Section IV-A, Fig. 3 | Reconstruction, necessity, sufficiency, behavioral signature | `make reproduce` | `predictions/` | A, B, C | GPU |
| Table I, left | Decoder cosine matching in seeds 1–3 | `make seeds` | `seed_replication/` | A, B, C, D | 5 min per seed, or 1 h if the SAE must be trained |
| Table I, right | Selection of the attribution sets | `make attribution` | `attribution/` | A, B, C | 2 min per SAE |
| Table I, right | Error-restored effects, behavioral signatures, subspace overlap | `make mechanism` | `mechanism_checks/`, `subspace/` | A, B, C | 20 min |
| Table II | Matching rules, 200 random sets, few-latent check | `make matching` | `matching_seed*.json`, `original_dictionary.json` | A, B, D | 5 min |
| Section IV-A | KL1/KL2 and KL2/KL3 boundaries | `make boundaries` | `grade_boundaries.json` | A, B, D | 5 min |
| Section IV-A | Supervised probe | `make probe` | `probe_baseline/` | A, B, C, D | 6 min |
| Section V, Fig. 2 caption | Spatial score, energy match, centrally active sets | `make spatial` | `spatial_reid.json`, `energy_match_ks.json`, `seed_replication/denovo_*` | A, B, C, D | 10 min |

Results are written to `results/`. Times are for an Apple M4 unless marked GPU. The
needed files are A = grader checkpoint, B = SAE checkpoints, C = cropped radiographs
and D = cached activations. None of them is in this repository. To set them up:

1. Download the [dataset by Chen et al.](https://doi.org/10.17632/56rmx5bjcr.1)
   from Mendeley Data (CC BY 4.0) and run
   `make crops INPUT=/path/to/KneeXrayData/ClsKLData/kneeKL224`.
2. Run `make models` to download the grader and the four SAEs from
   [Zenodo](https://doi.org/10.5281/zenodo.25761483) (244 MB, CC BY 4.0).
3. Run `make activations`.

[docs/DATA.md](docs/DATA.md) gives the details.

**Figures.** `make figures` draws Fig. 3 from the stored results. Fig. 1 is a drawn
schematic. Fig. 2 needs the radiographs
(`python scripts/make_paper_figures.py --only exemplars`).

**SAE training.** `configs/paper_sae_stage4.yaml` holds the settings, for example
`python scripts/train_sae.py --config configs/paper_sae_stage4.yaml seed=1`.

**After a rerun,** `make verify` reports mismatches, because it compares at the precision
printed in the paper. [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) shows typical
differences. Use `git diff results` to see the changes and
`git restore results canonical_numbers.json` to return to the published values.

**Expected variation.** Repeated evaluations differ by up to ±0.003 QWK within a
run and ±0.008 between runs. Treat |ΔQWK| below about 0.01 as noise. The causes
are described in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Repository layout

```text
src/knee_sae/     library: SAE, hooks, interventions, matching rules, metrics
scripts/          one script per pipeline stage, experiment or check
configs/          saved run configurations (local MPS, CUDA, small test run)
data/             crop rows of the radiographs (no images, no identifiers)
results/          stored result files behind every reported number
docs/             data access, reproducibility, annotation guide
tests/            unit tests, also run by GitHub Actions
kneexrai-fork/    the grader's model and data-loading code (from Knee-xRAI)
```

## Limitations and known issues

- One grader, one architecture and one data source (OAI). No external test set.
- One surgeon labeled the latents and could see the KL grades. Agreement between
  readers was not measured, and the retrained SAEs were not annotated.
- Activation matching restores the size of the effect in all three retrained
  SAEs, but in seed 3 most changed predictions are not KL0→KL1.
- The effect rests on few latents. Sparing the three with the highest training
  attribution reduces it from −0.058 to −0.009.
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
- Not for clinical use.

## Citation

Please cite the paper:

```bibtex
@misc{khatim2026kneesae,
  title         = {{KneeSAE}: Causal Validation and Cross-Seed Replication of Clinician-Annotated
                   Sparse Autoencoder Features in Knee Osteoarthritis Grading},
  author        = {Khatim, Nur Ahmad and Irfan, Ahmad Azmul A. and Arief, Mansur M.},
  year          = {2026},
  howpublished  = {arXiv preprint},
  note          = {arXiv identifier to be added}
}
```

If you use the trained models, please also cite their Zenodo record,
[10.5281/zenodo.25761483](https://doi.org/10.5281/zenodo.25761483).

Software metadata is in [CITATION.cff](CITATION.cff). Code is released under the
[MIT License](LICENSE). The trained models on Zenodo are
released under CC BY 4.0. The radiographs are not covered by either license.
