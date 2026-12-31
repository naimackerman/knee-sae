#!/usr/bin/env python3
"""Causal tests of one latent family in the SAE it was annotated in.

Necessity (zero-ablation), energy-matched random controls, sufficiency (keep-only)
and mean substitution. Writes one JSON file with the raw metrics and effect sizes.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

# Must be set before CUDA starts.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from knee_sae.config import expand_path, load_config
from knee_sae.device import resolve_device
from knee_sae.hooks import resolve_hook_modules, specs_from_config
from knee_sae.patella_bridge import load_grader
from knee_sae.sae import load_sae

from scripts.evaluate_feature_ablation import (
    build_criterion,
    build_loader,
    evaluate,
)
from knee_sae import causal_validation as cval


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "local_mps.yaml"))
    p.add_argument("--sae-checkpoint", required=True)
    p.add_argument("--feature-groups", required=True, help="feature_groups.json (nested by stage).")
    p.add_argument("--stage", default="stage4")
    p.add_argument("--group", default="joint_space_contour")
    p.add_argument(
        "--latent-stats",
        required=True,
        help="npz with freq/mean_mag_all/mean_active (from compute_latent_energy_stats.py).",
    )
    p.add_argument("--split", default="test")
    p.add_argument("--max-images", type=int, default=None)
    p.add_argument("--n-control", type=int, default=10, help="Energy-matched control sets.")
    p.add_argument("--n-random-suff", type=int, default=5, help="Random keep-only families.")
    p.add_argument("--tol-pct", type=float, default=5.0, help="Energy percentile match window.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--recon-gap", type=float, default=-0.0019, help="SAE reconstruction QWK gap.")
    p.add_argument("--output", default=str(REPO_ROOT / "outputs" / "causal_validation.json"))
    p.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    device = resolve_device(str(cfg.device))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    patella_root = expand_path(cfg.patella_root)
    checkpoint_path = expand_path(cfg.checkpoint_path)
    if None in (patella_root, checkpoint_path):
        raise ValueError("patella_root and checkpoint_path are required.")

    model, checkpoint = load_grader(patella_root, checkpoint_path, device)
    criterion = build_criterion(patella_root, checkpoint, device)
    loader = build_loader(cfg, checkpoint, args.split, args.max_images, device)

    sae, sae_checkpoint = load_sae(expand_path(args.sae_checkpoint), device)
    hook_name = str(sae_checkpoint["hook_name"])
    hook_specs = specs_from_config(cfg.hooks)
    module_path, module = resolve_hook_modules(
        model.image_encoder, {hook_name: hook_specs[hook_name]}
    )[hook_name]

    js_ids = cval.load_feature_family(args.feature_groups, args.stage, args.group)
    stats = np.load(args.latent_stats)
    mean_mag_all = stats["mean_mag_all"]
    latent_dim = int(sae.latent_dim)

    def run(selected=(), mode: str | None = None, means: np.ndarray | None = None,
            save_per_example: bool = False) -> dict:
        with cval.hooked(module, cval.sae_hook(sae, mode, selected, means)):
            return evaluate(model, loader, criterion, device,
                            save_per_example=save_per_example)

    t_start = time.time()
    out: dict = {
        "meta": {
            "stage": args.stage,
            "group": args.group,
            "family_size": len(js_ids),
            "family_ids": js_ids,
            "split": args.split,
            "hook": f"image_encoder.{module_path}",
            "latent_dim": latent_dim,
            "n_control": args.n_control,
            "n_random_suff": args.n_random_suff,
            "seed": args.seed,
        }
    }

    base = run(save_per_example=True)
    qb = base["qwk"]
    out["baseline"] = base

    nec = run(js_ids, "zero", save_per_example=True)
    out["necessity"] = {
        **cval.relative_effect(qb, nec["qwk"]),
        "accuracy_delta": nec["accuracy"] - base["accuracy"],
        "vs_recon": cval.vs_reconstruction(nec["qwk"] - qb, args.recon_gap),
        "metrics": nec,
    }

    ctrl_sets = cval.energy_matched_controls(
        js_ids, mean_mag_all, args.n_control, args.seed, args.tol_pct
    )
    ctrl_deltas = []
    for i, s in enumerate(ctrl_sets):
        m = run(s, "zero")
        ctrl_deltas.append(m["qwk"] - qb)
        print(f"  control {i + 1}/{args.n_control}: dQWK={m['qwk'] - qb:+.4f}")
    out["control"] = {
        **cval.control_stats(nec["qwk"] - qb, ctrl_deltas),
        "control_deltas": ctrl_deltas,
        "control_sets": [s.tolist() for s in ctrl_sets],
    }

    keep_tgt = run(js_ids, "keep-only")
    suff_sets = cval.energy_matched_controls(
        js_ids, mean_mag_all, args.n_random_suff, args.seed + 1, args.tol_pct
    )
    keep_rnd = []
    for j, rs in enumerate(suff_sets):
        m = run(rs, "keep-only")
        keep_rnd.append(m["qwk"])
        print(f"  keep-random {j + 1}/{args.n_random_suff}: QWK={m['qwk']:.4f}")
    out["sufficiency"] = {
        **cval.sufficiency_contrast(keep_tgt["qwk"], keep_rnd, qb),
        "keep_target_metrics": keep_tgt,
    }

    # The mean over all tokens, zeros included, keeps the substituted activation small.
    cf = run(js_ids, "mean", mean_mag_all)
    out["counterfactual"] = {
        **cval.relative_effect(qb, cf["qwk"]),
        "ratio_to_control_sd": abs(cf["qwk"] - qb) / out["control"]["control_sd"]
        if out["control"]["control_sd"]
        else float("inf"),
        "metrics": cf,
    }

    out["meta"]["runtime_sec"] = round(time.time() - t_start, 1)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {out_path}")
    print(
        f"Necessity dQWK={out['necessity']['delta']:+.4f} "
        f"({out['necessity']['relative_pct']:+.1f}%, "
        f"{out['necessity']['vs_recon']['ratio']:.0f}x recon gap); "
        f"control mean={out['control']['control_mean']:+.4f} "
        f"sd={out['control']['control_sd']:.4f} "
        f"(effect {out['control']['ratio_to_sd']:.0f}x sd); "
        f"sufficiency keep-JS retains {out['sufficiency']['keep_target_retained']:.1%} "
        f"vs random {out['sufficiency']['keep_random_retained']:.1%}; "
        f"counterfactual dQWK={out['counterfactual']['delta']:+.4f}"
    )


if __name__ == "__main__":
    main()
