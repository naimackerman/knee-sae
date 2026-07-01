#!/usr/bin/env python3
"""Run the implemented Knee-SAE research pipeline with preflight verification.

Implemented stages:
1. Preflight verification against the upstream Knee-xRAI fork checkpoint/data.
2. Train-split ConvNeXt activation extraction for Stage 3 and Stage 4 hooks.
3. Per-hook SAE training.
4. Per-hook downstream loss/QWK recovery on validation/test splits.
5. Per-hook top-activating exemplar JSONL export for clinician review.
6. Optional contact-sheet rendering, annotation-table creation, and MedGemma draft-label experiments.

This runner intentionally reports research stages that are not implemented yet
instead of pretending the full Knee-SAE research agenda is complete.
MedGemma draft labeling is available as a separate optional post-processing script.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from knee_sae.config import ensure_dir, expand_path, load_config
from knee_sae.device import resolve_device
from knee_sae.hooks import resolve_hook_modules, specs_from_config
from knee_sae.patella_bridge import build_image_dataset, load_hybrid_model, model_uses_external_features


IMPLEMENTED_RESEARCH_STAGES = [
    "Path B checkpoint-compatible preprocessing bridge to the Knee-xRAI fork",
    "Frozen ConvNeXt Stage 3 and Stage 4 final-block hook extraction",
    "HDF5-backed activation storage for local memory efficiency",
    "L1 Sparse Autoencoder training objective: MSE(x, x_hat) + lambda * mean(abs(f(x)))",
    "Gradient accumulation and MPS/CUDA/CPU device selection",
    "Downstream loss/QWK recovery by replacing a live hook activation with SAE reconstruction",
    "Top-activating SAE feature exemplar metadata export for clinician review",
    "Full-image and patch-crop contact-sheet rendering with ranked annotation CSV creation",
    "Separate MedGemma contact-sheet draft labeling script",
    "Selected SAE latent ablation/keep-only causal screening script",
]

MISSING_RESEARCH_STAGES = [
    "Formal clinician adjudication interface for feature labels",
    "CaFE/effective-receptive-field causal patch attribution",
    "Expert-in-the-loop annotation UI and adjudication workflow",
    "Longitudinal progression, pain/function, or treatment-response correlation analysis",
    "SAE-NO or resolution-robust neural-operator SAE experiments",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=REPO_ROOT / "configs" / "local_mps.yaml")
    parser.add_argument("--run-name", default=None, help="Run directory name under output_dir/research_runs.")
    parser.add_argument("--run-dir", default=None, help="Explicit run directory; overrides --run-name.")
    parser.add_argument("--hooks", nargs="+", default=["stage3", "stage4"])
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--eval-splits", nargs="+", default=["val", "test"])
    parser.add_argument("--skip-existing", action="store_true", help="Reuse existing stage artifacts when present.")
    parser.add_argument("--force", action="store_true", help="Run stages even when outputs already exist.")
    parser.add_argument("--dry-run", action="store_true", help="Only verify and print planned commands.")
    parser.add_argument("--preflight-only", action="store_true", help="Only run verification.")
    parser.add_argument("--no-exemplars", action="store_true", help="Skip exemplar export.")
    parser.add_argument("--contact-sheets", action=argparse.BooleanOptionalAction, default=None, help="Render contact sheets after exemplar export.")
    parser.add_argument("--annotation-table", action=argparse.BooleanOptionalAction, default=None, help="Create ranked annotation CSVs after contact sheets.")
    parser.add_argument("--medgemma-labels", action=argparse.BooleanOptionalAction, default=None, help="Run MedGemma draft labeling after annotation CSV creation.")
    parser.add_argument("--medgemma-max-rows", type=int, default=None, help="Override medgemma.max_rows for draft labeling.")
    parser.add_argument("--smoke", action="store_true", help="Use tiny max-images/max-steps settings for CI/local checks.")
    parser.add_argument("--max-images", type=int, default=None, help="Optional extraction/evaluation image cap.")
    parser.add_argument("--sae-max-steps", type=int, default=None, help="Override sae.max_steps.")
    parser.add_argument("--sae-max-tokens", type=int, default=None, help="Override sae.max_tokens.")
    parser.add_argument("--feature-ids", default="0-63", help="Feature ids for exemplar export; use 'all' for all latents.")
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides forwarded to child scripts.")
    return parser.parse_args()


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Size):
        return list(value)
    if isinstance(value, dict):
        return {str(key): json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def command_to_string(command: list[str]) -> str:
    return " ".join(str(part) for part in command)


def run_command(command: list[str], dry_run: bool) -> None:
    print(f"\n$ {command_to_string(command)}")
    if dry_run:
        return
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def resolve_run_dir(cfg, args: argparse.Namespace) -> Path:
    if args.run_dir:
        return ensure_dir(expand_path(args.run_dir) or Path(args.run_dir))
    output_dir = expand_path(cfg.output_dir)
    if output_dir is None:
        raise ValueError("output_dir must be configured.")
    run_name = args.run_name
    if run_name is None:
        suffix = "smoke" if args.smoke else datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"knee_sae_{suffix}"
    return ensure_dir(output_dir / "research_runs" / run_name)


def check_python_imports() -> dict[str, str]:
    required = [
        "torch",
        "timm",
        "h5py",
        "numpy",
        "omegaconf",
        "albumentations",
        "cv2",
        "sklearn",
    ]
    results: dict[str, str] = {}
    for module_name in required:
        try:
            module = importlib.import_module(module_name)
            results[module_name] = str(getattr(module, "__version__", "installed"))
        except Exception as exc:  # pragma: no cover - report path
            results[module_name] = f"missing or failed import: {exc}"
    return results


def count_split_images(data_root: Path, split: str) -> int:
    split_dir = data_root / split
    return sum(1 for grade in range(5) for _ in (split_dir / str(grade)).glob("*.png"))


def inspect_feature_file(feature_dir: Path, split: str) -> dict[str, Any]:
    path = feature_dir / f"{split}_features.npz"
    result: dict[str, Any] = {"path": path, "exists": path.exists()}
    if path.exists():
        data = np.load(path)
        result["features_shape"] = tuple(data["features"].shape)
        result["image_ids_shape"] = tuple(data["image_ids"].shape)
        result["labels_shape"] = tuple(data["labels"].shape) if "labels" in data.files else None
    return result


def capture_hook_shapes(model, hook_specs, device: torch.device) -> dict[str, Any]:
    hook_modules = resolve_hook_modules(model.image_encoder, hook_specs)
    shapes: dict[str, Any] = {}
    handles = []
    for hook_name, (module_path, module) in hook_modules.items():
        shapes[hook_name] = {"module_path": f"image_encoder.{module_path}", "shape": None}

        def capture(_module, _inputs, output, name=hook_name):
            shapes[name]["shape"] = tuple(output.shape)
            return None

        handles.append(module.register_forward_hook(capture))
    try:
        in_chans = int(getattr(model.image_encoder, "stem")[0].in_channels)
        with torch.inference_mode():
            _ = model.image_encoder(torch.zeros(1, in_chans, 224, 224, device=device))
    finally:
        for handle in handles:
            handle.remove()
    return shapes


def preflight(cfg, args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    patella_root = expand_path(cfg.patella_root)
    checkpoint_path = expand_path(cfg.checkpoint_path)
    data_root = expand_path(cfg.data_root)
    feature_dir = expand_path(cfg.feature_dir)
    if None in (patella_root, checkpoint_path, data_root):
        raise ValueError("patella_root, checkpoint_path, and data_root must be configured.")

    report: dict[str, Any] = {
        "run_dir": run_dir,
        "implemented_research_stages": IMPLEMENTED_RESEARCH_STAGES,
        "missing_research_stages": MISSING_RESEARCH_STAGES,
        "python_imports": check_python_imports(),
        "paths": {
            "patella_root": patella_root,
            "checkpoint_path": checkpoint_path,
            "data_root": data_root,
            "feature_dir": feature_dir,
        },
        "path_checks": {
            "patella_root_exists": patella_root.exists(),
            "patella_src_exists": (patella_root / "src").exists(),
            "checkpoint_exists": checkpoint_path.exists(),
            "data_root_exists": data_root.exists(),
            "feature_dir_exists": feature_dir.exists() if feature_dir is not None else None,
            "normalizer_stats_exists": (feature_dir / "normalizer_stats.npz").exists() if feature_dir is not None else None,
        },
        "splits": {},
        "features": {},
        "status": "unknown",
        "warnings": [],
    }

    device = resolve_device(str(cfg.device))
    report["device"] = str(device)
    model, checkpoint, model_cfg, _ = load_hybrid_model(patella_root, checkpoint_path, device)
    uses_external_features = model_uses_external_features(model_cfg)

    for split in sorted(set([args.train_split, *args.eval_splits])):
        report["splits"][split] = {"image_count": count_split_images(data_root, split)}
        if uses_external_features and feature_dir is not None:
            report["features"][split] = inspect_feature_file(feature_dir, split)

    checkpoint_model = {
        "backbone": str(model_cfg.backbone),
        "name": str(model_cfg.name),
        "in_channels": int(model_cfg.in_channels),
        "num_classes": int(model_cfg.num_classes),
        "uses_external_features": bool(uses_external_features),
        "loss_type": str(model_cfg.get("loss_type", "soft_label")),
    }
    if uses_external_features:
        checkpoint_model["feature_dim"] = int(model_cfg.feature_dim)
    report["checkpoint_model"] = checkpoint_model
    report["checkpoint_epoch"] = checkpoint.get("epoch")
    report["checkpoint_global_step"] = checkpoint.get("global_step")

    hook_specs = specs_from_config(cfg.hooks)
    requested_hook_specs = {hook: hook_specs[hook] for hook in args.hooks}
    report["hook_shapes"] = capture_hook_shapes(model, requested_hook_specs, device)

    if str(model_cfg.backbone) != "convnext_tiny":
        report["warnings"].append(
            "The available checkpoint backbone is not ConvNeXt-Tiny; it is "
            f"{model_cfg.backbone}. This is correct for preserving the current Path B checkpoint, "
            "but it does not satisfy the prompt's Tiny wording unless a Tiny checkpoint is supplied."
        )

    train_count = report["splits"][args.train_split]["image_count"]
    if train_count != 5778:
        report["warnings"].append(
            f"Expected 5,778 train images from the research plan; found {train_count} under {data_root / args.train_split}."
        )

    missing_required = [
        key for key, ok in report["path_checks"].items()
        if key not in {"normalizer_stats_exists", "feature_dir_exists"} and not ok
    ]
    if uses_external_features and not report["path_checks"]["feature_dir_exists"]:
        missing_required.append("feature_dir_exists")
    missing_features = [
        split for split, info in report["features"].items()
        if not bool(info["exists"])
    ]
    bad_imports = [
        module for module, version in report["python_imports"].items()
        if version.startswith("missing")
    ]
    if missing_required or missing_features or bad_imports:
        report["status"] = "blocked"
        report["blocked_reasons"] = {
            "missing_required_paths": missing_required,
            "missing_feature_splits": missing_features,
            "bad_imports": bad_imports,
        }
    else:
        report["status"] = "runnable_with_gaps"

    report_path = run_dir / "preflight_report.json"
    report_path.write_text(json.dumps(json_safe(report), indent=2) + "\n", encoding="utf-8")
    print("\nPreflight status:", report["status"])
    print(f"Preflight report: {report_path}")
    for warning in report["warnings"]:
        print("WARNING:", warning)
    return report


def activation_file_is_complete(path: Path, hooks: list[str]) -> bool:
    if not path.exists():
        return False
    try:
        with h5py.File(path, "r") as file:
            return all(hook in file and int(file[hook]["activations"].shape[0]) > 0 for hook in hooks)
    except OSError:
        return False


def build_common_overrides(cfg, run_dir: Path, extra_overrides: list[str]) -> list[str]:
    forwarded_overrides = [
        override for override in extra_overrides
        if override.split("=", 1)[0] != "output_dir"
    ]
    return [
        *forwarded_overrides,
        f"output_dir={run_dir}",
    ]


def child_base_command(script_name: str, cfg_path: Path | str) -> list[str]:
    return [sys.executable, str(REPO_ROOT / "scripts" / script_name), "--config", str(cfg_path)]


def section_enabled(cfg, section_name: str, cli_value: bool | None) -> bool:
    if cli_value is not None:
        return bool(cli_value)
    section = cfg.get(section_name, {})
    return bool(section.get("enabled", False))


def cfg_value(cfg, section_name: str, key: str, default=None):
    section = cfg.get(section_name, {})
    return section.get(key, default)


def append_optional(command: list[str], option: str, value) -> None:
    if value is not None:
        command.extend([option, str(value)])


def run_pipeline(cfg, args: argparse.Namespace, run_dir: Path, preflight_report: dict[str, Any]) -> dict[str, Any]:
    if preflight_report["status"] == "blocked":
        raise RuntimeError(f"Preflight is blocked: {preflight_report.get('blocked_reasons')}")

    common_overrides = build_common_overrides(cfg, run_dir, args.overrides)
    stage_records: list[dict[str, Any]] = []
    dry_run = bool(args.dry_run)

    max_images = args.max_images
    sae_max_steps = args.sae_max_steps
    sae_max_tokens = args.sae_max_tokens
    feature_ids = args.feature_ids
    top_k = args.top_k
    if args.smoke:
        max_images = max_images or 4
        sae_max_steps = sae_max_steps or 2
        sae_max_tokens = sae_max_tokens or 4096
        feature_ids = args.feature_ids if args.feature_ids != "0-63" else "0-7"
        top_k = min(top_k, 4)
    smoke_overrides = []
    if args.smoke:
        smoke_overrides = [
            "extraction.batch_size=2",
            "sae.batch_size=64",
            "sae.grad_accum_steps=1",
            "loss_recovery.batch_size=2",
            "exemplars.chunk_size=64",
        ]

    activation_path = run_dir / "activations" / f"{args.train_split}_convnext_hooks.h5"
    extract_needed = args.force or not args.skip_existing or not activation_file_is_complete(activation_path, args.hooks)
    if extract_needed:
        command = [
            *child_base_command("extract_activations.py", args.config),
            "--split",
            args.train_split,
            "--output",
            str(activation_path),
            "--hooks",
            *args.hooks,
        ]
        if max_images is not None:
            command.extend(["--max-images", str(max_images)])
        command.extend(common_overrides)
        command.extend(smoke_overrides)
        run_command(command, dry_run)
        stage_records.append({"stage": "extract_activations", "status": "planned" if dry_run else "ran", "output": activation_path})
    else:
        print(f"Skipping activation extraction; found {activation_path}")
        stage_records.append({"stage": "extract_activations", "status": "skipped", "output": activation_path})

    sae_checkpoints: dict[str, Path] = {}
    for hook in args.hooks:
        sae_dir = run_dir / "sae_runs" / f"{hook}_x{int(cfg.sae.expansion_factor)}"
        sae_checkpoint = sae_dir / "latest.pt"
        sae_checkpoints[hook] = sae_checkpoint
        train_needed = args.force or not args.skip_existing or not sae_checkpoint.exists()
        if train_needed:
            command = [
                *child_base_command("train_sae.py", args.config),
                "--hook",
                hook,
                "--activation-path",
                str(activation_path),
                *common_overrides,
                f"sae.hook_name={hook}",
            ]
            if sae_max_steps is not None:
                command.append(f"sae.max_steps={sae_max_steps}")
            if sae_max_tokens is not None:
                command.append(f"sae.max_tokens={sae_max_tokens}")
            command.extend(smoke_overrides)
            run_command(command, dry_run)
            stage_records.append({"stage": "train_sae", "hook": hook, "status": "planned" if dry_run else "ran", "output": sae_checkpoint})
        else:
            print(f"Skipping SAE training for {hook}; found {sae_checkpoint}")
            stage_records.append({"stage": "train_sae", "hook": hook, "status": "skipped", "output": sae_checkpoint})

    for hook, sae_checkpoint in sae_checkpoints.items():
        for split in args.eval_splits:
            result_path = run_dir / "loss_recovery" / f"{split}_{hook}_loss_recovery.json"
            eval_needed = args.force or not args.skip_existing or not result_path.exists()
            if eval_needed:
                command = [
                    *child_base_command("evaluate_loss_recovery.py", args.config),
                    "--sae-checkpoint",
                    str(sae_checkpoint),
                    "--split",
                    split,
                ]
                if max_images is not None:
                    command.extend(["--max-images", str(max_images)])
                command.extend(common_overrides)
                command.extend(smoke_overrides)
                run_command(command, dry_run)
                stage_records.append(
                    {
                        "stage": "evaluate_loss_recovery",
                        "hook": hook,
                        "split": split,
                        "status": "planned" if dry_run else "ran",
                        "output": result_path,
                    }
                )
            else:
                print(f"Skipping loss recovery for {hook}/{split}; found {result_path}")
                stage_records.append(
                    {"stage": "evaluate_loss_recovery", "hook": hook, "split": split, "status": "skipped", "output": result_path}
                )

    if not args.no_exemplars:
        for hook, sae_checkpoint in sae_checkpoints.items():
            output_path = run_dir / "exemplars" / f"{hook}_topk.jsonl"
            exemplar_needed = args.force or not args.skip_existing or not output_path.exists()
            if exemplar_needed:
                command = [
                    *child_base_command("export_feature_exemplars.py", args.config),
                    "--sae-checkpoint",
                    str(sae_checkpoint),
                    "--activation-path",
                    str(activation_path),
                    "--output",
                    str(output_path),
                    "--feature-ids",
                    feature_ids,
                    "--top-k",
                    str(top_k),
                    *common_overrides,
                ]
                command.extend(smoke_overrides)
                run_command(command, dry_run)
                stage_records.append({"stage": "export_feature_exemplars", "hook": hook, "status": "planned" if dry_run else "ran", "output": output_path})
            else:
                print(f"Skipping exemplars for {hook}; found {output_path}")
                stage_records.append({"stage": "export_feature_exemplars", "hook": hook, "status": "skipped", "output": output_path})

            contact_sheets_enabled = section_enabled(cfg, "contact_sheets", args.contact_sheets)
            annotation_enabled = section_enabled(cfg, "annotation_table", args.annotation_table)
            medgemma_enabled = section_enabled(cfg, "medgemma", args.medgemma_labels)
            if medgemma_enabled:
                annotation_enabled = True
                contact_sheets_enabled = True
            if annotation_enabled:
                contact_sheets_enabled = True

            contact_dir = run_dir / "contact_sheets" / hook
            manifest_path = contact_dir / "manifest.json"
            annotation_csv = contact_dir / "feature_annotations_ranked.csv"

            if contact_sheets_enabled:
                render_needed = args.force or not args.skip_existing or not manifest_path.exists()
                if render_needed:
                    command = [
                        sys.executable,
                        str(REPO_ROOT / "scripts" / "render_feature_contact_sheets.py"),
                        "--exemplar-jsonl",
                        str(output_path),
                        "--output-dir",
                        str(contact_dir),
                    ]
                    append_optional(command, "--max-examples", cfg_value(cfg, "contact_sheets", "max_examples"))
                    append_optional(command, "--columns", cfg_value(cfg, "contact_sheets", "columns"))
                    append_optional(command, "--image-size", cfg_value(cfg, "contact_sheets", "image_size"))
                    append_optional(command, "--tile-mode", cfg_value(cfg, "contact_sheets", "tile_mode"))
                    append_optional(command, "--patch-scale", cfg_value(cfg, "contact_sheets", "patch_scale"))
                    append_optional(command, "--inset-size", cfg_value(cfg, "contact_sheets", "inset_size"))
                    append_optional(command, "--example-selection", cfg_value(cfg, "contact_sheets", "example_selection"))
                    append_optional(command, "--min-activation", cfg_value(cfg, "contact_sheets", "min_activation"))
                    append_optional(command, "--border-margin", cfg_value(cfg, "contact_sheets", "border_margin"))
                    if bool(cfg_value(cfg, "contact_sheets", "skip_inactive", False)):
                        command.append("--skip-inactive")
                    if bool(cfg_value(cfg, "contact_sheets", "skip_empty_features", False)):
                        command.append("--skip-empty-features")
                    run_command(command, dry_run)
                    stage_records.append({"stage": "render_contact_sheets", "hook": hook, "status": "planned" if dry_run else "ran", "output": manifest_path})
                else:
                    print(f"Skipping contact sheets for {hook}; found {manifest_path}")
                    stage_records.append({"stage": "render_contact_sheets", "hook": hook, "status": "skipped", "output": manifest_path})

            if annotation_enabled:
                annotation_needed = args.force or not args.skip_existing or not annotation_csv.exists()
                if annotation_needed:
                    command = [
                        sys.executable,
                        str(REPO_ROOT / "scripts" / "create_feature_annotation_table.py"),
                        "--manifest",
                        str(manifest_path),
                    ]
                    append_optional(command, "--top-n", cfg_value(cfg, "annotation_table", "top_n"))
                    run_command(command, dry_run)
                    stage_records.append({"stage": "create_annotation_table", "hook": hook, "status": "planned" if dry_run else "ran", "output": annotation_csv})
                else:
                    print(f"Skipping annotation table for {hook}; found {annotation_csv}")
                    stage_records.append({"stage": "create_annotation_table", "hook": hook, "status": "skipped", "output": annotation_csv})

            if medgemma_enabled:
                medgemma_output = contact_dir / "feature_annotations_ranked_medgemma_draft.csv"
                medgemma_needed = args.force or not args.skip_existing or not medgemma_output.exists()
                if medgemma_needed:
                    command = [
                        sys.executable,
                        str(REPO_ROOT / "scripts" / "draft_medgemma_labels.py"),
                        "--input-csv",
                        str(annotation_csv),
                        "--output-csv",
                        str(medgemma_output),
                        "--model",
                        str(cfg_value(cfg, "medgemma", "model", "google/medgemma-4b-it")),
                        "--backend",
                        str(cfg_value(cfg, "medgemma", "backend", "direct")),
                        "--device",
                        str(cfg_value(cfg, "medgemma", "device", "cuda")),
                        "--torch-dtype",
                        str(cfg_value(cfg, "medgemma", "torch_dtype", "bfloat16")),
                    ]
                    max_rows_value = args.medgemma_max_rows if args.medgemma_max_rows is not None else cfg_value(cfg, "medgemma", "max_rows")
                    append_optional(command, "--max-rows", max_rows_value)
                    append_optional(command, "--start-rank", cfg_value(cfg, "medgemma", "start_rank"))
                    append_optional(command, "--max-new-tokens", cfg_value(cfg, "medgemma", "max_new_tokens"))
                    append_optional(command, "--min-new-tokens", cfg_value(cfg, "medgemma", "min_new_tokens"))
                    append_optional(command, "--temperature", cfg_value(cfg, "medgemma", "temperature"))
                    if bool(cfg_value(cfg, "medgemma", "fill_review_columns", True)):
                        command.append("--fill-review-columns")
                    run_command(command, dry_run)
                    stage_records.append({"stage": "draft_medgemma_labels", "hook": hook, "status": "planned" if dry_run else "ran", "output": medgemma_output})
                else:
                    print(f"Skipping MedGemma labels for {hook}; found {medgemma_output}")
                    stage_records.append({"stage": "draft_medgemma_labels", "hook": hook, "status": "skipped", "output": medgemma_output})

    summary = {
        "run_dir": run_dir,
        "status": "planned" if dry_run else "completed",
        "smoke": args.smoke,
        "stages": stage_records,
        "implemented_research_stages": IMPLEMENTED_RESEARCH_STAGES,
        "missing_research_stages": MISSING_RESEARCH_STAGES,
    }
    summary_path = run_dir / "pipeline_summary.json"
    summary_path.write_text(json.dumps(json_safe(summary), indent=2) + "\n", encoding="utf-8")
    print(f"\nPipeline summary: {summary_path}")
    return summary


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    run_dir = resolve_run_dir(cfg, args)

    print(f"Run directory: {run_dir}")
    preflight_report = preflight(cfg, args, run_dir)
    if args.preflight_only:
        return
    run_pipeline(cfg, args, run_dir, preflight_report)

    print("\nResearch implementation status:")
    print("- Runnable through SAE training, loss recovery, exemplars, contact sheets, and annotation tables.")
    print("- MedGemma draft labeling is available as a separate post-processing script.")
    print("- Feature-level SAE latent ablation is available as a separate causal screening script.")
    print("- Not fully implemented for a clinician adjudication UI, CaFE/ERF patch attribution, or expert/HITL workflow automation.")


if __name__ == "__main__":
    main()
