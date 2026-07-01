# Knee-SAE

[![Tests][tests-badge]][tests-link]
[![Paper][paper-badge]][paper-link]
[![DOI][doi-badge]][doi-link]
![Python][python-badge]
![Reproducibility][reproducibility-badge]
![License][license-badge]

Knee-SAE is a research toolkit for sparse-autoencoder interpretability of Knee-xRAI Path B ConvNeXt models for knee osteoarthritis grading. It extracts ConvNeXt hook activations, trains sparse autoencoders, evaluates downstream loss/QWK recovery, exports top-activating exemplars, renders contact sheets, and prepares clinician-review annotation tables.

For the full reproducibility workflow, see [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). For module and script documentation, see [docs/CODE_REFERENCE.md](docs/CODE_REFERENCE.md).

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Optional draft-label tooling requires extra model dependencies:

```bash
python -m pip install -e ".[medgemma]"
```

Final feature labels should come from clinician review, not from MedGemma or another automated labeler.

## Configure Paths

The full pipeline depends on upstream data and checkpoints that are not stored in this repository. Configure them with environment variables:

```bash
export KNEE_SAE_PATELLA_ROOT=/path/to/kneexrai-fork
export KNEE_SAE_CHECKPOINT=/path/to/kneexrai-fork/checkpoints/kl_sae_image/image-epoch=042-val_qwk=0.8339.ckpt
export KNEE_SAE_DATA_ROOT=/path/to/kneexrai-fork/KneeXrayData/ClsKLData/kneeKL224_jsn_crop
export KNEE_SAE_OUTPUT_DIR=/path/to/knee-sae/outputs
```

The bundled `kneexrai-fork` image-only profile does not use handcrafted feature vectors. Only set `KNEE_SAE_FEATURE_DIR` if you intentionally run an external legacy hybrid checkpoint that requires aggregated features:

```bash
export KNEE_SAE_FEATURE_DIR=/path/to/legacy/features/aggregated
```

## Hook Points

- `stage3`: `image_encoder.stages.2.blocks[-1]`
- `stage4`: `image_encoder.stages.3.blocks[-1]`

For the ConvNeXt-Small hybrid checkpoint these shapes are `(B, 384, 14, 14)` and `(B, 768, 7, 7)` for 224x224 input. ConvNeXt-Tiny checkpoints can be used through the Tiny configs.

## Command Line Tools

Editable installation exposes these commands:

- `knee-sae-extract`
- `knee-sae-train`
- `knee-sae-loss-recovery`
- `knee-sae-exemplars`
- `knee-sae-render-sheets`
- `knee-sae-annotate`
- `knee-sae-ablate`
- `knee-sae-pipeline`
- `knee-sae-bundle`
- `knee-sae-analyze`

The original Python scripts remain available under `scripts/`.

## Verify

```bash
pytest
knee-sae-pipeline --config configs/local_mps.yaml --preflight-only
```

Use CUDA when reproducing the Stage 3/Stage 4 study runs:

```bash
knee-sae-pipeline --config configs/cuda_tiny_image.yaml --preflight-only
```

## Local Smoke Run

Extract a small activation file:

```bash
knee-sae-extract --config configs/local_mps.yaml --max-images 16
```

Train a small Stage 3 SAE:

```bash
knee-sae-train --config configs/local_mps.yaml sae.max_steps=20 sae.max_tokens=20000
```

Run loss recovery on validation images:

```bash
knee-sae-loss-recovery \
  --config configs/local_mps.yaml \
  --sae-checkpoint outputs/sae_runs/stage3_x8/latest.pt \
  --max-images 64
```

Export top-activating feature records for clinician review:

```bash
knee-sae-exemplars \
  --config configs/local_mps.yaml \
  --sae-checkpoint outputs/sae_runs/stage3_x8/latest.pt \
  --feature-ids 0-31
```

Render contact sheets:

```bash
knee-sae-render-sheets \
  --exemplar-jsonl outputs/research_runs/local_stage3_topk64_debug/exemplars/stage3_topk.jsonl \
  --output-dir outputs/research_runs/local_stage3_topk64_debug/exemplars/contact_sheets
```

Create a ranked annotation table:

```bash
knee-sae-annotate \
  --manifest outputs/research_runs/local_stage3_topk64_debug/exemplars/contact_sheets_all_active/manifest.json \
  --output outputs/research_runs/local_stage3_topk64_debug/exemplars/feature_annotations_ranked.csv
```

## Pipeline Runner

Run a tiny end-to-end smoke pipeline:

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

Run the CUDA profile after copying or mounting the checkpoint and data to the configured paths:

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

The runner writes `preflight_report.json` and `pipeline_summary.json` under `outputs/research_runs/<run-name>/`.

## Release Bundle

Create a lightweight CUDA bundle from a completed run:

```bash
knee-sae-bundle \
  --run-dir outputs/research_runs/cuda_tiny_image_stage3_stage4 \
  --output outputs/cuda_bundles/knee_sae_cuda_bundle.tar.gz
```

Use `--include-large` only when activation HDF5 files and SAE checkpoints can be shared under the relevant data-use agreements.

## Current Limits

The implemented pipeline covers activation extraction, SAE training, loss/QWK recovery, exemplar export, full-image/patch contact-sheet rendering, annotation CSV creation, optional draft-label experiments, and selected-latent SAE ablation. It does not package controlled imaging data, upstream Path B checkpoints, a clinician adjudication UI, longitudinal analysis, or SAE-NO experiments.

[tests-badge]: https://github.com/naimackerman/knee-sae/actions/workflows/tests.yml/badge.svg
[tests-link]: https://github.com/naimackerman/knee-sae/actions/workflows/tests.yml
[paper-badge]: https://img.shields.io/badge/paper-TBD-lightgrey
[paper-link]: PAPER_URL
[doi-badge]: https://img.shields.io/badge/DOI-TBD-lightgrey
[doi-link]: DOI_URL
[python-badge]: https://img.shields.io/badge/python-3.10%2B-blue
[reproducibility-badge]: https://img.shields.io/badge/reproducibility-documented-success
[license-badge]: https://img.shields.io/badge/license-MIT-green

<!-- Replace PAPER_URL and DOI_URL after publishing the paper and archive. -->
