# Knee-SAE Reproducibility Guide

This repository is intended to be reusable as a research toolkit and reproducible as a full Knee-SAE experiment pipeline. The Python package contains reusable SAE, hook, activation, metric, and bridging utilities; the scripts and configs reproduce the project workflow around the upstream Knee-xRAI Path B model.

## Scope

The reproducible unit is the complete mechanistic-interpretability workflow:

1. Load a compatible Knee-xRAI Path B ConvNeXt checkpoint.
2. Extract Stage 3 and Stage 4 hook activations.
3. Train sparse autoencoders on those activations.
4. Evaluate downstream loss and QWK recovery with SAE reconstructions.
5. Export top-activating examples.
6. Render contact sheets and create a ranked clinician annotation table.
7. Run selected-latent ablations for clinician-reviewed feature groups.

Feature labels are assigned by clinician review. MedGemma or another language model is not part of the final feature-labeling workflow unless a future study explicitly adds it; any draft-label script should be treated as optional assistance only.

## Install

Create an isolated environment, then install the repository in editable mode:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Install optional MedGemma dependencies only if you intentionally want to run draft-label experiments:

```bash
python -m pip install -e ".[medgemma]"
```

## Data and Checkpoints

The full experiment requires data and checkpoints that are not packaged in the repository:

- A compatible Knee-xRAI Path B ConvNeXt checkpoint.
- The knee radiograph split directories used by the upstream model.
- Any feature side-data required by the checkpoint profile.
- Permission to use the imaging dataset under its license, IRB, or data-use agreement.

Set paths with environment variables so commands are portable across machines:

```bash
export KNEE_SAE_PATELLA_ROOT=/path/to/kneexrai-fork
export KNEE_SAE_CHECKPOINT=/path/to/kneexrai-fork/checkpoints/kl_sae_image/image-epoch=042-val_qwk=0.8339.ckpt
export KNEE_SAE_DATA_ROOT=/path/to/kneexrai-fork/KneeXrayData/ClsKLData/kneeKL224_jsn_crop
export KNEE_SAE_OUTPUT_DIR=/path/to/knee-sae/outputs
```

The bundled `kneexrai-fork` image-only profile does not use handcrafted feature vectors. Only set `KNEE_SAE_FEATURE_DIR` when reproducing an external legacy hybrid checkpoint that requires aggregated features:

```bash
export KNEE_SAE_FEATURE_DIR=/path/to/legacy/features/aggregated
```

## Verify the Environment

Run tests first:

```bash
pytest
```

Then run a preflight check:

```bash
knee-sae-pipeline --config configs/local_mps.yaml --preflight-only
```

On CUDA, use:

```bash
knee-sae-pipeline --config configs/cuda_tiny_image.yaml --preflight-only
```

The preflight report is written to:

```text
outputs/research_runs/<run-name>/preflight_report.json
```

## Smoke Run

A smoke run verifies the code path without reproducing the full study:

```bash
knee-sae-pipeline \
  --config configs/local_mps.yaml \
  --smoke \
  --run-name pipeline_smoke \
  --force \
  --eval-splits val \
  --feature-ids 0-2 \
  --top-k 2
```

Expected outputs include:

- `outputs/research_runs/pipeline_smoke/pipeline_summary.json`
- activation HDF5 files
- SAE checkpoints and metrics
- loss-recovery JSON files
- exemplar JSONL files

## Full CUDA Reproduction Pattern

The CUDA profile is the preferred path for reproducing the Stage 3 and Stage 4 experiments:

```bash
knee-sae-pipeline \
  --config configs/cuda_tiny_image.yaml \
  --run-name cuda_tiny_image_stage3_stage4 \
  --hooks stage3 stage4 \
  --eval-splits val test \
  --feature-ids 0-255 \
  --top-k 16 \
  --contact-sheets \
  --annotation-table
```

This writes a versioned run directory under:

```text
outputs/research_runs/cuda_tiny_image_stage3_stage4/
```

Key reproducibility artifacts:

- `pipeline_summary.json`
- `preflight_report.json`
- `sae_runs/<hook>_x8/metrics.jsonl`
- `sae_runs/<hook>_x8/latest.pt`
- `loss_recovery/*_loss_recovery.json`
- `exemplars/*.jsonl`
- `contact_sheets/<hook>/manifest.json`
- `contact_sheets/<hook>/feature_annotations_ranked.csv`

## Clinician Annotation

Use the generated `feature_annotations_ranked.csv` as the review table. The intended study workflow is:

1. Clinician reviewer inspects feature contact sheets.
2. Reviewer assigns anatomical or radiographic labels.
3. A second reader adjudicates uncertain or high-impact labels where applicable.
4. Inter-reviewer reliability is analyzed for the manuscript.
5. Final labels, not draft model suggestions, define feature groups for downstream ablation summaries.

Do not report draft model output as final feature labels.

## Selected-Latent Ablation

After clinician-reviewed feature groups are available, run ablations for selected feature IDs:

```bash
knee-sae-ablate \
  --config configs/cuda_tiny_image.yaml \
  --sae-checkpoint outputs/research_runs/cuda_tiny_image_stage3_stage4/sae_runs/stage4_x8/latest.pt \
  --split val \
  --feature-ids 7 \
  --mode zero
```

Record the exact feature IDs, reviewed label group, split, checkpoint, and ablation mode in the manuscript or release notes.

## Release Bundle

For external reuse, publish code separately from controlled data:

1. Tag the Git commit used for the paper.
2. Archive public metadata and non-sensitive outputs on Zenodo or OSF.
3. Include SHA256 checksums for released checkpoints, SAE weights, CSVs, JSONL files, and manifests.
4. Release imaging data only through the original dataset provider or an approved controlled-access process.
5. Include this file and the exact config used for each run.

Create a lightweight bundle:

```bash
knee-sae-bundle \
  --run-dir outputs/research_runs/cuda_tiny_image_stage3_stage4 \
  --output outputs/cuda_bundles/knee_sae_cuda_bundle.tar.gz
```

Use `--include-large` only when the recipient is allowed to receive activation files and SAE checkpoints.

## Minimum Reuse Contract

External users should be able to:

- Install the package with `pip install -e .`.
- Run `pytest`.
- Run a preflight check against their configured checkpoint and data paths.
- Run the smoke pipeline.
- Inspect a complete run directory with a `pipeline_summary.json`.
- Reproduce feature contact sheets from exemplar JSONL records.

If those steps work, the repository is reusable even before a formal PyPI release.
