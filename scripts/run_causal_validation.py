#!/usr/bin/env python3
"""Run the full causal-validation suite on one SAE feature family.

Necessity (zero-ablation), energy-matched random controls, sufficiency
(keep-only vs random), counterfactual robustness (sparsity-respecting mean
substitution), and dose-response over nested subsets -- all in a single model
load. Writes one JSON with the raw metrics and the paper effect-size
framing.

Example
-------
knee-sae-causal \
    --sae-checkpoint outputs/research_runs/cuda_stage4_cached_new/sae_runs/stage4_x8/best.pt \
    --feature-groups results/feature_groups.json \
    --stage stage4 --group joint_space_contour \
    --latent-stats results/latent_stats.npz \
    --split test --output outputs/causal_validation.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

# Must be set before any CUDA/cuBLAS initialization for deterministic matmuls.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from knee_sae.config import expand_path, load_config
from knee_sae.device import resolve_device
from knee_sae.hooks import resolve_hook_modules, specs_from_config
from knee_sae.patella_bridge import load_hybrid_model
from knee_sae.sae import load_sae

# Reuse the single-family evaluation machinery -- do not duplicate it.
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
        help="npz with freq/mean_mag_all/mean_active (from knee-sae-latent-stats).",
    )
    p.add_argument("--split", default="test")
    p.add_argument("--max-images", type=int, default=None)
    p.add_argument("--n-control", type=int, default=10, help="Energy-matched control sets.")
    p.add_argument("--n-random-suff", type=int, default=5, help="Random keep-only families.")
    p.add_argument("--tol-pct", type=float, default=5.0, help="Energy percentile match window.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--dose-sizes",
        default="5,10,25,50,100",
        help="Comma list of nested subset sizes for dose-response (family size appended).",
    )
    p.add_argument("--recon-gap", type=float, default=-0.0019, help="SAE reconstruction QWK gap.")
    p.add_argument("--output", default=str(REPO_ROOT / "outputs" / "causal_validation.json"))
    p.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    device = resolve_device(str(cfg.device))

    # ---- lock determinism so the point estimate and its bootstrap CI come ---
    # ---- from the identical forward pass (single-run consolidation) ---------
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

    # ---- one model + SAE + loader load, reused across all experiments -------
    model, checkpoint, model_cfg, _ = load_hybrid_model(patella_root, checkpoint_path, device)
    criterion = build_criterion(patella_root, checkpoint, device)
    loader, uses_external = build_loader(cfg, checkpoint, model_cfg, args.split, args.max_images, device)

    sae, sae_checkpoint = load_sae(expand_path(args.sae_checkpoint), device)
    hook_name = str(sae_checkpoint["hook_name"])
    hook_specs = specs_from_config(cfg.hooks)
    module_path, module = resolve_hook_modules(
        model.image_encoder, {hook_name: hook_specs[hook_name]}
    )[hook_name]

    # ---- feature family + energy stats --------------------------------------
    js_ids = cval.load_feature_family(args.feature_groups, args.stage, args.group)
    stats = np.load(args.latent_stats)
    mean_mag_all = stats["mean_mag_all"]  # sparsity-respecting energy proxy
    latent_dim = int(sae.latent_dim)

    def run(selected_ids, mode: str, mean_source: np.ndarray | None = None,
            save_per_example: bool = False) -> dict:
        sel = torch.tensor(sorted(selected_ids), dtype=torch.long, device=device)
        mv = None
        if mode == "mean":
            mv = torch.tensor(mean_source[sorted(selected_ids)], dtype=torch.float32, device=device)
        module._forward_hooks.clear()
        handle = module.register_forward_hook(cval.make_modified_sae_hook(sae, mode, sel, mv))
        try:
            m = evaluate(model, loader, criterion, device, uses_external,
                         save_per_example=save_per_example)
        finally:
            handle.remove()
            module._forward_hooks.clear()
        return m

    def baseline_recon(save_per_example: bool = False) -> dict:
        """SAE in-loop, nothing ablated (the correct baseline)."""
        def hook(_m, _i, output):
            from knee_sae.activations import flatten_activation, unflatten_activation

            flat, _ = flatten_activation(output)
            recon = sae.decode(sae.encode(flat.float()))
            return unflatten_activation(recon.to(dtype=output.dtype), tuple(output.shape))

        module._forward_hooks.clear()
        handle = module.register_forward_hook(hook)
        try:
            m = evaluate(model, loader, criterion, device, uses_external,
                         save_per_example=save_per_example)
        finally:
            handle.remove()
            module._forward_hooks.clear()
        return m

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

    base = baseline_recon(save_per_example=True)
    qb = base["qwk"]
    out["baseline"] = base

    # 1. Necessity -----------------------------------------------------------
    nec = run(js_ids, "zero", save_per_example=True)
    out["necessity"] = {
        **cval.relative_effect(qb, nec["qwk"]),
        "accuracy_delta": nec["accuracy"] - base["accuracy"],
        "vs_recon": cval.vs_reconstruction(nec["qwk"] - qb, args.recon_gap),
        "metrics": nec,
    }

    # 2. Energy-matched controls --------------------------------------------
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

    # 3. Sufficiency (keep-only) --------------------------------------------
    # The random keep-only families are energy-matched to the joint-space family
    # (same size, matched activation-energy percentile), so a keep-JS vs
    # keep-random contrast is not confounded by how active the kept latents are
    # -- matches the paper's "random energy-matched latents."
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

    # 4. Counterfactual robustness (sparsity-respecting mean) ---------------
    cf = run(js_ids, "mean", mean_source=mean_mag_all)
    out["counterfactual"] = {
        **cval.relative_effect(qb, cf["qwk"]),
        "ratio_to_control_sd": abs(cf["qwk"] - qb) / out["control"]["control_sd"]
        if out["control"]["control_sd"]
        else float("inf"),
        "note": "mean_mag_all (mean over ALL tokens) respects sparsity; "
        "mean-over-active forces constant firing and is invalid.",
        "metrics": cf,
    }

    # 5. Dose-response over nested subsets ----------------------------------
    # Rank the family by activation energy (mean_mag_all) descending, so top-k
    # is the k most active latents -- matches the paper's "ranked by
    # feature activation." js_ids is latent-id-sorted, which is NOT that order.
    js_by_energy = sorted(js_ids, key=lambda i: float(mean_mag_all[i]), reverse=True)
    dose_sizes = [int(x) for x in args.dose_sizes.split(",") if x.strip()]
    dose_sizes = [k for k in dose_sizes if k < len(js_ids)] + [len(js_ids)]
    dose_deltas = []
    for k in dose_sizes:
        m = run(js_by_energy[:k], "zero")
        dose_deltas.append(m["qwk"] - qb)
        print(f"  dose top-{k}: dQWK={m['qwk'] - qb:+.4f}")
    out["dose_response"] = {
        **cval.classify_dose(dose_sizes, dose_deltas, out["control"]["control_sd"]),
        "deltas": dose_deltas,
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
        f"counterfactual dQWK={out['counterfactual']['delta']:+.4f}; "
        f"dose={out['dose_response']['label']}"
    )


if __name__ == "__main__":
    main()
