#!/usr/bin/env python3
"""Create a CUDA migration bundle for Knee-SAE.

The default bundle is intentionally lightweight: source code, configs,
requirements, templates, and review artifacts from a run directory. It excludes
large activation HDF5 files and SAE checkpoints unless --include-large is used.
"""

from __future__ import annotations

import argparse
import tarfile
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CODE_PATHS = [
    "src",
    "scripts",
    "configs",
    "templates",
    "tests",
    "README.md",
    "requirements.txt",
    "pyproject.toml",
]
LIGHTWEIGHT_RUN_PATHS = [
    "preflight_report.json",
    "pipeline_summary.json",
    "loss_recovery",
    "exemplars",
    "contact_sheets",
    "contact_sheets_active",
]
LARGE_RUN_PATHS = [
    "activations",
    "sae_runs",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default=None, help="Optional outputs/research_runs/<name> directory to include.")
    parser.add_argument("--output", default=None, help="Output .tar.gz path.")
    parser.add_argument("--include-large", action="store_true", help="Include activation HDF5 files and SAE checkpoints.")
    parser.add_argument("--no-code", action="store_true", help="Only package run artifacts.")
    return parser.parse_args()


def tar_filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    parts = Path(info.name).parts
    if "__pycache__" in parts:
        return None
    if info.name.endswith((".pyc", ".pyo", ".DS_Store")):
        return None
    return info


def add_path(tar: tarfile.TarFile, path: Path, arcname: Path) -> None:
    if not path.exists():
        return
    tar.add(path, arcname=str(arcname), recursive=True, filter=tar_filter)


def write_runbook(path: Path, run_dir_name: str | None) -> None:
    run_hint = run_dir_name or "<run-name>"
    text = f"""# Knee-SAE CUDA Bundle

## Setup

```bash
cd /content/knee-sae
python3 -m pip install -r requirements.txt
huggingface-cli login
```

Place or mount the upstream Knee-xRAI fork at `/content/knee-sae/kneexrai-fork`, including:

- `/content/knee-sae/kneexrai-fork/checkpoints/kl_sae_image/image-epoch=042-val_qwk=0.8339.ckpt`
- `/content/knee-sae/kneexrai-fork/KneeXrayData/ClsKLData/kneeKL224_jsn_crop`

## Preflight

```bash
python3 scripts/run_research_pipeline.py \\
  --config configs/cuda_tiny_image.yaml \\
  --run-name cuda_preflight \\
  --preflight-only
```

## Full CUDA SAE Pipeline

```bash
python3 scripts/run_research_pipeline.py \\
  --config configs/cuda_tiny_image.yaml \\
  --run-name cuda_tiny_image_stage3_stage4 \\
  --hooks stage3 stage4 \\
  --eval-splits val test \\
  --feature-ids 0-255 \\
  --top-k 16 \\
  --contact-sheets \\
  --annotation-table
```

## MedGemma Draft Labels On CUDA

```bash
python3 scripts/draft_medgemma_labels.py \\
  --input-csv outputs/research_runs/{run_hint}/contact_sheets/stage4/feature_annotations_ranked.csv \\
  --output-csv outputs/research_runs/{run_hint}/contact_sheets/stage4/feature_annotations_ranked_medgemma_draft.csv \\
  --backend direct \\
  --device cuda \\
  --torch-dtype bfloat16 \\
  --max-rows 20 \\
  --max-new-tokens 192 \\
  --min-new-tokens 32 \\
  --fill-review-columns
```

Use MedGemma output as draft labels only. Keep the human-reviewed columns as
the final labels for research claims.
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else REPO_ROOT / "outputs" / "cuda_bundles" / f"knee_sae_cuda_bundle_{timestamp}.tar.gz"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    run_dir = Path(args.run_dir).expanduser().resolve() if args.run_dir else None
    run_dir_name = run_dir.name if run_dir else None
    temp_runbook = output_path.parent / f".{output_path.stem}_CUDA_RUNBOOK.md"
    write_runbook(temp_runbook, run_dir_name)

    root_name = Path("knee-sae")
    try:
        with tarfile.open(output_path, "w:gz") as tar:
            if not args.no_code:
                for relative in DEFAULT_CODE_PATHS:
                    add_path(tar, REPO_ROOT / relative, root_name / relative)
            add_path(tar, temp_runbook, root_name / "CUDA_RUNBOOK.md")

            if run_dir is not None:
                artifact_root = root_name / "outputs" / "research_runs" / run_dir.name
                for relative in LIGHTWEIGHT_RUN_PATHS:
                    add_path(tar, run_dir / relative, artifact_root / relative)
                if args.include_large:
                    for relative in LARGE_RUN_PATHS:
                        add_path(tar, run_dir / relative, artifact_root / relative)
    finally:
        temp_runbook.unlink(missing_ok=True)

    print(f"Wrote CUDA bundle: {output_path}")
    print("Large activations/checkpoints were included." if args.include_large else "Large activations/checkpoints were excluded.")


if __name__ == "__main__":
    main()
