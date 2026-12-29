# KneeSAE

[![Tests](https://github.com/naimackerman/knee-sae/actions/workflows/tests.yml/badge.svg)](https://github.com/naimackerman/knee-sae/actions/workflows/tests.yml)
[![Models: Zenodo](https://img.shields.io/badge/models-Zenodo-blue)](https://doi.org/10.5281/zenodo.25761483)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Code and results for **"KneeSAE: Causal Validation and Cross-Seed Replication of
Clinician-Annotated Sparse Autoencoder Features in Knee Osteoarthritis Grading"**
by Nur Ahmad Khatim, Azmul A. Irfan, and Mansur M. Arief.
*Paper: arXiv link to be added. Extended abstract accepted at BioBIS 2027.*

A sparse autoencoder (SAE) splits the activations of a neural network into
features that a clinician can label. In a knee X-ray grading model, an orthopedic
surgeon labeled 102 such features as the *joint-space contour*. We ask two questions:

1. Does the model really use these features?
2. Does the answer hold when the SAE is trained again?

## Method

![Pipeline: grading model, SAE training, feature selection, interventions, replication](docs/assets/pipeline.png)

*We train SAEs on the activations of a frozen grading model, select features with a
clinician or without labels, switch them off, and repeat the test in retrained SAEs.
X-ray thumbnails: [Chen et al.](https://doi.org/10.17632/56rmx5bjcr.1), CC BY 4.0, modified.*

## Results

![Drop in QWK after ablation in three retrained SAEs](docs/assets/matching.svg)

*Drop in quadratic weighted kappa (QWK) on 1,656 test knees when the labeled
features, or their matches in a retrained SAE, are switched off. Taller bars mean a
larger effect. The SAE reconstruction error is restored here, so the values differ
slightly from the main result below.*

- **The model uses the features.** Switching them off lowers QWK from 0.849 to
  0.793. Random features of similar activity change it by less than 0.001 on average.
- **They matter most between healthy and doubtful knees.** 79% of the changed
  predictions move from grade 0 to grade 1.
- **Replication depends on how features are matched.** After retraining, the effect
  seems to vanish when features are matched by decoder cosine similarity, the usual
  method. It largely returns when they are matched by when they activate.

**What this means:** one failed match does not show that a feature is lost, and one
validated SAE does not show that a feature is stable. Matching by activation was an
exploratory check, chosen after the first results were known.

## Quick start

These commands need no GPU, images or trained models.

```bash
git clone https://github.com/naimackerman/knee-sae.git && cd knee-sae
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

make verify   # check every number in the paper against the stored results (1 min)
make demo     # try the method on synthetic data (10 s)
```

## Reproduce the experiments

Download the [knee X-ray dataset](https://doi.org/10.17632/56rmx5bjcr.1) (Chen et
al., CC BY 4.0), then run:

```bash
make crops INPUT=/path/to/KneeXrayData/ClsKLData/kneeKL224   # crop the X-rays
make models        # download the trained models from Zenodo (244 MB)
make activations   # cache the model activations
make experiments   # rerun everything (about 1.5 h on an Apple M4)
```

To rerun one part of the paper:

| Paper | Command |
|---|---|
| Necessity, sufficiency, Fig. 3 | `make reproduce` |
| Table I | `make seeds attribution mechanism` |
| Table II | `make matching` |
| Higher grade boundaries | `make boundaries` |
| Supervised probe | `make probe` |
| Spatial checks | `make spatial` |

A rerun gives the same conclusions but slightly different numbers.
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) explains why and lists run times
and known issues. [docs/DATA.md](docs/DATA.md) covers the data and models.

## Repository

```text
src/knee_sae/     SAE, interventions, matching rules, metrics
scripts/          one script per experiment
configs/          training and run settings
results/          stored results behind every number in the paper
data/             crop positions (no images or patient identifiers)
docs/             data, reproducibility and annotation guides
kneexrai-fork/    grading model, from Knee-xRAI
tests/            unit tests
```

## Limitations

The study covers one grading model, one dataset and one annotator. Interventions
show what the model uses, not what causes the disease. Not for clinical use.

## Citation

```bibtex
@misc{khatim2026kneesae,
  title        = {{KneeSAE}: Causal Validation and Cross-Seed Replication of Clinician-Annotated
                  Sparse Autoencoder Features in Knee Osteoarthritis Grading},
  author       = {Khatim, Nur Ahmad and Irfan, Azmul A. and Arief, Mansur M.},
  year         = {2026},
  howpublished = {arXiv preprint},
  note         = {arXiv identifier to be added}
}
```

Code: [MIT](LICENSE). Trained models: CC BY 4.0, please also cite
[10.5281/zenodo.25761483](https://doi.org/10.5281/zenodo.25761483).
