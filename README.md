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

make verify   # check every reported number against the stored results (about 1 min)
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

## Reproducing each result

| Result | Command | Output | Needs | Time |
|---|---|---|---|---|
| All reported numbers | `make verify` | terminal | nothing | 1 min, CPU |
| Transition matrix and other single-dictionary figures | `make figures` | `outputs/figures/` | nothing | 10 s, CPU |
| Necessity, controls, sufficiency, fidelity | `make reproduce` | `results/predictions/` | A, B, C | GPU |
| Error-restored effects, attribution effects and overlap (table above) | `make mechanism` | `results/mechanism_checks/`, `results/subspace/` | A, B, C | 20 min, M4 |
| Selection of the attribution sets | `make attribution` | `results/attribution/` | A, B, C | 2 min per seed, M4 |
| Sets chosen only for central activation | `make spatial` | `results/seed_replication/denovo_*.json` | A, B, C, D | 7 min, M4 |
| Retrained SAEs, cosine matching | `make seeds` | `outputs/seed_replication/` | A, B, C, D | 1 h per seed, M4 |
| Supervised probe | `make probe` | `outputs/probe_baseline/` | A, B, C, D | 5 min, M4 |
| Matching rules (exploratory) | `make matching` | `results/matching_seed*.json` | A, B, D | 5 min per seed, M4 |
| KL1/KL2 and KL2/KL3 boundaries (exploratory) | `make boundaries` | `results/grade_boundaries.json` | A, B, D | 5 min, M4 |

In the paper, Table I comes from `make seeds` and `make mechanism`, Table II from
`make matching`, and Fig. 3 from `make figures`. Fig. 1 is a drawn schematic. Fig. 2
needs the radiographs (`python scripts/make_paper_figures.py --only exemplars`).
`configs/paper_sae_stage4.yaml` holds the SAE training settings.

A = grader checkpoint, B = SAE checkpoints, C = cropped radiographs, D = cached
activations. See [docs/DATA.md](docs/DATA.md) for how to obtain or rebuild them.
"M4" is an Apple M4 with the MPS backend.

**Expected variation.** Repeated evaluations differ by up to ±0.003 QWK within a
run and ±0.008 between runs. Treat |ΔQWK| below about 0.01 as noise. The causes
are described in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Repository layout

```text
src/knee_sae/     library: SAE, hooks, interventions, matching rules, metrics
scripts/          one script per pipeline stage, experiment or check
configs/          saved run configurations (local MPS, CUDA, small test run)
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

Software metadata is in [CITATION.cff](CITATION.cff). Code is released under the
[MIT License](LICENSE). The radiographs are not covered by it.
