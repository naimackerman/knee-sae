# Knee-SAE Code Reference

This document explains how the code is organized, how the main pipeline moves data through the project, and where to make changes safely. For exact reproduction commands, use `docs/REPRODUCIBILITY.md`.

## High-Level Architecture

Knee-SAE is split into three layers:

1. `src/knee_sae/`: reusable Python library code.
2. `scripts/`: command-line research stages and analysis utilities.
3. `configs/`: environment-specific run profiles.

The default workflow uses the bundled `kneexrai-fork` assets:

```text
kneexrai-fork/
  checkpoints/kl_sae_image/image-epoch=042-val_qwk=0.8339.ckpt
  KneeXrayData/ClsKLData/kneeKL224_jsn_crop/
```

The pipeline writes generated artifacts under:

```text
outputs/research_runs/<run-name>/
```

## Data Flow

```text
Knee-xRAI checkpoint and data
  -> extract_activations.py
  -> activations/<split>_convnext_hooks.h5
  -> train_sae.py
  -> sae_runs/<hook>_x<expansion>/{latest.pt,best.pt,metrics.jsonl}
  -> evaluate_loss_recovery.py
  -> loss_recovery/<split>_<hook>_loss_recovery.json
  -> export_feature_exemplars.py
  -> exemplars/<hook>_topk.jsonl
  -> render_feature_contact_sheets.py
  -> contact_sheets/<hook>/{feature_*.png,index.html,manifest.json}
  -> create_feature_annotation_table.py
  -> contact_sheets/<hook>/feature_annotations_ranked.csv
  -> clinician review
  -> evaluate_feature_ablation.py
  -> feature_ablation/*.json
```

Feature labels are part of the clinician-review workflow. `draft_medgemma_labels.py` is optional draft-label tooling only and should not be treated as producing final labels.

## Library Modules

### `knee_sae.config`

Owns configuration loading and path normalization.

Key functions:

- `load_config(config_path, overrides=None)`: loads an OmegaConf YAML file and merges dotlist overrides such as `sae.max_steps=20`.
- `expand_path(path_like, base_dir=None)`: expands `~`, environment variables, and optional relative paths.
- `ensure_dir(path)`: creates a directory and returns it as a `Path`.
- `to_plain_container(cfg)`: converts OmegaConf config to primitive Python containers for checkpoint metadata.

Use this module from scripts instead of hand-parsing config paths.

### `knee_sae.device`

Owns device selection and accelerator cleanup.

Key functions:

- `resolve_device("auto" | "cuda" | "mps" | "cpu")`: selects the runtime device.
- `autocast_context(device, enabled=False)`: enables CUDA autocast only when requested and supported.
- `clear_memory(device)`: clears CUDA or MPS caches after heavy stages.

Use this module whenever a script needs device logic.

### `knee_sae.hooks`

Owns ConvNeXt hook-point resolution.

Key objects:

- `HookSpec`: paper-facing hook spec with 1-based ConvNeXt stage numbers.
- `DEFAULT_HOOK_SPECS`: `stage3` and `stage4` final blocks.
- `specs_from_config(hook_cfg)`: builds hook specs from config YAML.
- `resolve_hook_modules(image_encoder, hook_specs)`: returns hook-name to `(module_path, module)`.

Stage numbering is intentionally paper-facing: `stage3` maps to `image_encoder.stages.2.blocks[-1]`, and `stage4` maps to `image_encoder.stages.3.blocks[-1]`.

### `knee_sae.activations`

Owns activation tensor flattening and HDF5-backed activation storage.

Key functions and classes:

- `flatten_activation(activation)`: converts `(B, C, H, W)`, `(B, T, C)`, or `(B, C)` tensors into token rows shaped `(N_tokens, C)`.
- `unflatten_activation(tokens, original_shape)`: restores flattened rows to the original hook output shape.
- `HDF5ActivationWriter`: append-only writer used by extraction.
- `HDF5ActivationDataset`: token-row dataset used by SAE training.
- `iter_activation_chunks(path, hook_name, chunk_size)`: chunked reader used by exemplar export.

HDF5 files contain global image metadata plus one group per hook:

```text
image_ids
image_paths
labels
stage3/
  activations
  image_index
  grid_y
  grid_x
stage4/
  activations
  image_index
  grid_y
  grid_x
```

### `knee_sae.sae`

Owns the sparse autoencoder model and objective.

Key objects:

- `SparseAutoencoder`: ReLU SAE with optional Top-K sparsity.
- `SAELoss`: dataclass containing total loss, reconstruction loss, L1 loss, and L0.

Training objective:

```text
MSE(x, x_hat) + lambda * mean(abs(f(x)))
```

Decoder columns are normalized after optimizer steps to reduce encoder/decoder rescaling degeneracy. If `top_k` is set, only the largest K feature activations per token are retained before decoding.

### `knee_sae.patella_bridge`

Owns compatibility with the upstream Knee-xRAI fork.

Key functions:

- `add_patella_root(patella_root)`: inserts the fork root into `sys.path`.
- `load_hybrid_model(...)`: loads either image-only or hybrid KL classifiers from a checkpoint.
- `build_image_dataset(...)`: builds the upstream image-only `KLDataset`.
- `build_hybrid_dataset(...)`: builds the upstream hybrid dataset for legacy checkpoints.
- `model_uses_external_features(model_cfg)`: determines whether a checkpoint expects handcrafted features.

Despite the legacy `load_hybrid_model` name, this function handles the current image-only ConvNeXt-Tiny checkpoint by loading `ImageOnlyKLClassifier`.

### `knee_sae.metrics`

Small metric helpers.

Key function:

- `quadratic_weighted_kappa(targets, predictions)`: wraps scikit-learn QWK and returns `None` for non-finite values.

### `knee_sae.cli`

Maps installed console commands to the existing script `main()` functions. This keeps command names stable after `pip install -e .` without duplicating script logic.

## Script Entry Points

After editable install, these console commands are available.

| Command | Script | Purpose | Main outputs |
| --- | --- | --- | --- |
| `knee-sae-pipeline` | `scripts/run_research_pipeline.py` | Orchestrates preflight, extraction, SAE training, recovery, exemplars, sheets, and annotation table creation. | `preflight_report.json`, `pipeline_summary.json`, staged artifacts |
| `knee-sae-extract` | `scripts/extract_activations.py` | Captures frozen ConvNeXt hook activations. | `activations/<split>_convnext_hooks.h5` |
| `knee-sae-train` | `scripts/train_sae.py` | Trains a sparse autoencoder on stored activation tokens. | `sae_runs/<hook>_x<expansion>/latest.pt`, `best.pt`, `metrics.jsonl` |
| `knee-sae-loss-recovery` | `scripts/evaluate_loss_recovery.py` | Replaces a live hook activation with SAE reconstruction and evaluates downstream recovery. | `loss_recovery/<split>_<hook>_loss_recovery.json` |
| `knee-sae-exemplars` | `scripts/export_feature_exemplars.py` | Exports top-activating image/token examples per SAE feature. | `exemplars/<hook>_topk.jsonl` |
| `knee-sae-render-sheets` | `scripts/render_feature_contact_sheets.py` | Renders visual feature contact sheets from exemplar JSONL. | `feature_*.png`, `index.html`, `manifest.json` |
| `knee-sae-annotate` | `scripts/create_feature_annotation_table.py` | Creates a ranked clinician-review CSV from rendered sheets. | `feature_annotations_ranked.csv` |
| `knee-sae-ablate` | `scripts/evaluate_feature_ablation.py` | Evaluates downstream effect of zeroing, keeping, or scaling selected SAE latents. | `feature_ablation/*.json` |
| `knee-sae-analyze` | `scripts/analyze_sae_training.py` | Summarizes SAE training logs and flags dense or slow runs. | console report, optional JSON report |
| `knee-sae-bundle` | `scripts/prepare_cuda_bundle.py` | Builds a portable CUDA run bundle. | `outputs/cuda_bundles/*.tar.gz` |
| `knee-sae-label-draft` | `scripts/draft_medgemma_labels.py` | Optional MedGemma draft-label experiment. | `*_medgemma_draft.csv` |

Additional analysis scripts:

- `scripts/summarize_stage4_control_ablation.py`: summarizes Stage 4 semantic and matched-control ablation JSONs.
- `scripts/bootstrap_stage4_control_ablation.py`: bootstraps confidence intervals for Stage 4 val/test ablation deltas.

## Config Profiles

### `configs/local_mps.yaml`

Default local profile. Uses:

- `./kneexrai-fork`
- image-only ConvNeXt-Tiny checkpoint
- JSN-cropped KL data
- `device: auto`
- `top_k: 64`
- no handcrafted features

Use this for local preflight and smoke runs.

### `configs/local_tiny_image_mps.yaml`

Small local image-only profile with shorter SAE defaults. Use this for debugging or quick iteration.

### `configs/cuda_tiny_image.yaml`

CUDA profile for full Stage 3/Stage 4 image-only reproduction. Defaults to:

```text
/content/knee-sae/kneexrai-fork
```

Override with `KNEE_SAE_*` environment variables on a workstation.

### `configs/cuda_wide.yaml`

Legacy hybrid ConvNeXt-Small profile. It is not runnable from the bundled `kneexrai-fork` because that fork contains the image-only ConvNeXt-Tiny checkpoint and JSN-cropped data. Keep this only for reproducing older hybrid runs with external legacy assets.

## Important Artifact Formats

### Activation HDF5

Produced by `knee-sae-extract`. Used by `knee-sae-train` and `knee-sae-exemplars`.

Each hook group stores flattened token activations and token-to-image/grid metadata. The `grid_y` and `grid_x` arrays are needed to localize top activations when rendering patch or inset contact sheets.

### SAE Checkpoint

Produced by `knee-sae-train`.

Important fields include:

- `model_state_dict`
- `input_dim`
- `latent_dim`
- `expansion_factor`
- `top_k`
- `hook_name`
- `config`

Downstream scripts load this checkpoint with `torch.load(..., weights_only=False)` because metadata is stored beside tensors.

### Exemplar JSONL

Produced by `knee-sae-exemplars`.

Each line is a feature record with a feature ID, max activation, hook metadata, and top example records. These records are the source of truth for contact-sheet rendering.

### Contact-Sheet Manifest

Produced by `knee-sae-render-sheets`.

`manifest.json` records rendered features, sheet paths, max activations, image/grid metadata, and output directory. `knee-sae-annotate` reads this manifest to build the clinician-review CSV.

### Annotation CSV

Produced by `knee-sae-annotate`.

This file is a review table, not a model output. Human-reviewed columns should be treated as the final feature-label source for manuscript claims and downstream grouped ablations.

## Extension Points

### Add a New Hook

1. Add a hook entry under `hooks:` in the config.
2. Use paper-facing stage numbering, for example `stage: 3`.
3. Run preflight to verify module resolution and shape.
4. Run extraction and training for that hook.

The hook resolver assumes a timm ConvNeXt-style `image_encoder.stages[*].blocks[*]` structure.

### Add a New SAE Variant

Start in `src/knee_sae/sae.py`. Keep checkpoint metadata compatible with `train_sae.py`, `evaluate_loss_recovery.py`, `export_feature_exemplars.py`, and `evaluate_feature_ablation.py`.

If the encoder output semantics change, update:

- `SparseAutoencoder.encode`
- checkpoint save/load fields in `scripts/train_sae.py`
- downstream reconstruction or ablation logic

### Add a New Evaluation Metric

Add reusable metric code to `src/knee_sae/metrics.py`, then call it from the evaluation scripts. Keep per-example predictions available when the metric needs bootstrapping or subgroup analysis.

### Add a New Artifact

Write it under `outputs/research_runs/<run-name>/...` and record it in `pipeline_summary.json` if it is part of the main pipeline. Prefer JSON, JSONL, CSV, PNG, or HTML so artifacts remain inspectable without custom tooling.

## Development Checks

Run these after code changes:

```bash
python3 -m pytest
python3 scripts/run_research_pipeline.py --config configs/local_mps.yaml --preflight-only --run-name preflight_check
```

For packaging or CLI changes:

```bash
python3 -c 'import tomllib; tomllib.load(open("pyproject.toml", "rb"))'
python3 -c 'import sys; sys.path[:0] = ["src", "."]; import knee_sae.cli; print("imports ok")'
```

If `pytest` is not installed, install the development extra:

```bash
python -m pip install -e ".[dev]"
```

## Naming Notes

Some internal function names still use `patella` or `hybrid` for historical compatibility. Current default configs use `kneexrai-fork` and the image-only ConvNeXt-Tiny checkpoint. Avoid adding new public documentation that describes the final feature-labeling process as automated; clinician review is the accepted labeling workflow.
