#!/usr/bin/env python3
"""Extract frozen ConvNeXt hook activations from the trained Path B checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from knee_sae.activations import HDF5ActivationWriter
from knee_sae.config import expand_path, load_config
from knee_sae.device import clear_memory, resolve_device
from knee_sae.hooks import resolve_hook_modules, specs_from_config
from knee_sae.patella_bridge import build_image_dataset, load_hybrid_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=REPO_ROOT / "configs" / "local_mps.yaml")
    parser.add_argument("--split", default=None, help="Dataset split to extract; defaults to config.extraction.split.")
    parser.add_argument("--output", default=None, help="Output HDF5 path.")
    parser.add_argument("--max-images", type=int, default=None, help="Optional smoke-test cap.")
    parser.add_argument("--hooks", nargs="*", default=None, help="Hook names to extract, e.g. stage3 stage4.")
    parser.add_argument("--eval-clip-limit", type=float, default=None,
                        help="Fixed CLAHE clip limit for evaluation images (default: 2.0, the midpoint of the training range).")
    parser.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides, e.g. device=cuda.")
    args = parser.parse_args()
    if args.hooks:
        hooks = []
        leaked_overrides = []
        for token in args.hooks:
            if "=" in token:
                leaked_overrides.append(token)
            else:
                hooks.append(token)
        args.hooks = hooks
        args.overrides = leaked_overrides + args.overrides
    return args


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)

    patella_root = expand_path(cfg.patella_root)
    checkpoint_path = expand_path(cfg.checkpoint_path)
    data_root = expand_path(cfg.data_root)
    output_dir = expand_path(cfg.output_dir)
    if patella_root is None or checkpoint_path is None or data_root is None or output_dir is None:
        raise ValueError("patella_root, checkpoint_path, data_root, and output_dir must be configured.")

    split = args.split or str(cfg.extraction.split)
    output_path = expand_path(args.output) if args.output else output_dir / "activations" / f"{split}_convnext_hooks.h5"
    max_images = args.max_images if args.max_images is not None else cfg.extraction.get("max_images")
    device = resolve_device(str(cfg.device))

    model, checkpoint, model_cfg, _ = load_hybrid_model(patella_root, checkpoint_path, device)
    dataset = build_image_dataset(
        patella_root=patella_root,
        checkpoint=checkpoint,
        data_root=data_root,
        split=split,
        use_train_transforms=bool(cfg.extraction.get("use_train_transforms", False)),
        eval_clip_limit=args.eval_clip_limit,
    )
    if max_images not in (None, "null"):
        dataset = Subset(dataset, range(min(int(max_images), len(dataset))))

    loader = DataLoader(
        dataset,
        batch_size=int(cfg.extraction.batch_size),
        shuffle=False,
        num_workers=int(cfg.extraction.num_workers),
        pin_memory=device.type == "cuda",
    )

    hook_specs = specs_from_config(cfg.hooks)
    requested_hooks = args.hooks or list(cfg.extraction.hooks)
    hook_specs = {name: hook_specs[name] for name in requested_hooks}
    hook_modules = resolve_hook_modules(model.image_encoder, hook_specs)

    captured: dict[str, torch.Tensor] = {}
    handles = []
    for hook_name, (module_path, module) in hook_modules.items():
        print(f"Registering {hook_name}: image_encoder.{module_path}")

        def capture(_module, _inputs, output, name=hook_name):
            captured[name] = output.detach().cpu()
            return None

        handles.append(module.register_forward_hook(capture))

    labels_seen = 0
    try:
        with HDF5ActivationWriter(
            output_path,
            hook_names=list(hook_specs),
            dtype=str(cfg.extraction.storage_dtype),
            compression=str(cfg.extraction.get("compression", "gzip")),
        ) as writer:
            with torch.inference_mode():
                for batch_idx, (images, labels, paths) in enumerate(loader):
                    captured.clear()
                    images = images.to(device, non_blocking=device.type == "cuda")
                    _ = model.image_encoder(images)
                    missing = sorted(set(hook_specs) - set(captured))
                    if missing:
                        raise RuntimeError(f"Missing captured activations for hooks: {missing}")

                    label_array = labels.detach().cpu().numpy().astype(np.int64)
                    image_paths = [str(path) for path in paths]
                    image_ids = [Path(path).stem for path in image_paths]
                    writer.append_batch(image_ids, image_paths, label_array, captured)
                    labels_seen += len(image_ids)
                    if (batch_idx + 1) % int(cfg.extraction.log_every_n_batches) == 0:
                        print(f"Extracted {labels_seen} images into {output_path}")
                    clear_memory(device)
    finally:
        for handle in handles:
            handle.remove()

    print(
        f"Done. split={split} images={labels_seen} backbone={model_cfg.backbone} "
        f"checkpoint={checkpoint_path} output={output_path}"
    )


if __name__ == "__main__":
    main()
