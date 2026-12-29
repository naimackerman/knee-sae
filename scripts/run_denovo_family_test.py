#!/usr/bin/env python3
"""Does a joint-space-like family re-emerge in a retrained SAE, de novo?

The seed-replication experiment transfers the seed-0 clinician-labelled family
into a new dictionary by decoder-direction matching, and finds no causal effect.
That result is ambiguous by construction: per-latent matching itself fails
(median cosine ~0.46), so a null ablation is exactly what one expects whether or
not the new dictionary encodes the concept at all. Feature splitting and
absorption would produce the same pattern.

This script separates the two explanations. It selects a joint-space-like family
in the *new* dictionary without using any seed-0 latent index and without any
clinician label, by the same label-free spatial criterion used as the
anti-circularity control in the paper: a joint-space latent should place its
activation mass on the central rows of the 7x7 Stage-4 grid, where a centred
JSN-cropped knee puts the tibiofemoral joint line. It then ablates that de novo
family and compares against energy-matched controls.

Interpretation:
  - de novo family ablates like seed 0  -> the *concept* is stable across seeds;
    only its per-latent decomposition is not. The mechanism claim survives, the
    "these 102 latents" claim does not.
  - de novo family ablates like nothing -> no stable joint-space mechanism is
    recoverable in this model by this method, and the seed-0 result should be
    read as dictionary-specific.

The spatial score is computed directly from the cached activation grid
coordinates (no exemplar export, no model forward pass), so it is exact rather
than a top-k exemplar approximation.

Usage
-----
python scripts/run_denovo_family_test.py \
    --sae outputs/seed_replication/seed1/sae_runs/stage4_x8/best.pt \
    --train-acts outputs/research_runs/cuda_stage4_cached_new/activations/train_convnext_hooks.h5 \
    --ref-sae outputs/research_runs/cuda_stage4_cached_new/sae_runs/stage4_x8/best.pt \
    --feature-groups results/feature_groups.json \
    --output outputs/seed_replication/denovo_seed1.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import h5py
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from knee_sae import causal_validation as cval
from knee_sae.config import expand_path, load_config
from knee_sae.device import resolve_device
from knee_sae.hooks import resolve_hook_modules, specs_from_config
from knee_sae.patella_bridge import load_hybrid_model
from knee_sae.sae import load_sae
from scripts.evaluate_feature_ablation import build_criterion, build_loader, evaluate

G = 7  # Stage-4 grid is 7x7


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "local_mps.yaml"))
    p.add_argument("--sae", required=True, help="SAE to test (a retrained seed)")
    p.add_argument("--train-acts", required=True)
    p.add_argument("--ref-sae", default=None, help="seed-0 SAE, for the same-criterion sanity check")
    p.add_argument("--feature-groups", default=None)
    p.add_argument("--stage", default="stage4")
    p.add_argument("--group", default="joint_space_contour")
    p.add_argument("--split", default="test")
    p.add_argument("--family-size", type=int, default=102)
    p.add_argument("--central-rows", default="2,3,4", help="grid rows counted as central")
    p.add_argument("--n-control", type=int, default=3)
    p.add_argument("--stride", type=int, default=2, help="token subsample stride for scoring")
    p.add_argument("--output", required=True)
    return p.parse_args()


def spatial_scores(sae, acts_path: str, stage: str, central_rows, stride: int, device,
                   topk: int = 16):
    """Per-latent: share of its *top-k exemplar* activation weight on central rows.

    Scoring over the top-k activating tokens (rather than all tokens) is
    essential. Because the radiographs are JSN-cropped and centred, nearly every
    latent places most of its total mass on central rows -- an all-token score
    saturates near 1.0 for the whole dictionary and carries no signal. The
    exemplar-restricted score asks the discriminative question: when this latent
    fires *hardest*, where does it fire? This matches the paper's
    anti-circularity control.

    Returns (central_frac, energy, total_mass), all indexed by latent.
    """
    with h5py.File(acts_path, "r") as f:
        a = f[f"{stage}/activations"][::stride].astype(np.float32)
        gy = f[f"{stage}/grid_y"][::stride].astype(np.int64)
    L = int(sae.latent_dim)
    mass_all = np.zeros(L, dtype=np.float64)
    total = 0
    # Running per-latent top-k activation values and the grid row each came from.
    best_v = np.zeros((L, topk), dtype=np.float32)
    best_r = np.full((L, topk), -1, dtype=np.int16)
    chunk = 4096
    with torch.no_grad():
        for i in range(0, len(a), chunk):
            z = sae.encode(torch.tensor(a[i:i + chunk], device=device)).abs().cpu().numpy()
            rows = gy[i:i + chunk].astype(np.int16)
            mass_all += z.sum(0)
            total += len(z)
            k = min(topk, z.shape[0])
            idx = np.argpartition(-z, k - 1, axis=0)[:k]          # [k, L]
            vals = np.take_along_axis(z, idx, axis=0)              # [k, L]
            cand_v = np.concatenate([best_v, vals.T], axis=1)      # [L, topk+k]
            cand_r = np.concatenate([best_r, rows[idx].T], axis=1)
            keep = np.argsort(-cand_v, axis=1)[:, :topk]
            best_v = np.take_along_axis(cand_v, keep, axis=1)
            best_r = np.take_along_axis(cand_r, keep, axis=1)
    central = np.isin(best_r, np.array(central_rows, dtype=np.int16))
    wsum = best_v.sum(1)
    frac = np.divide((best_v * central).sum(1), wsum, out=np.zeros(L), where=wsum > 0)
    energy = mass_all / max(total, 1)
    return frac, energy, mass_all


def main() -> None:
    args = parse_args()
    central_rows = [int(r) for r in args.central_rows.split(",")]
    t0 = time.time()

    cfg = load_config(args.config, [])
    device = resolve_device(str(cfg.device))
    sae, _ = load_sae(expand_path(args.sae), device)

    print("scoring latents by central-row activation mass ...")
    frac, energy, mass = spatial_scores(sae, args.train_acts, args.stage,
                                        central_rows, args.stride, device)
    live = mass > 0
    print(f"  {live.sum()}/{len(live)} live latents")

    # De novo family: the highest central-mass live latents. Ties and near-dead
    # latents are excluded by requiring a minimum share of the dictionary's mass,
    # so we do not select latents that are 'central' only because they barely fire.
    min_mass = np.quantile(mass[live], 0.25)
    eligible = np.where(live & (mass >= min_mass))[0]
    order = eligible[np.argsort(-frac[eligible])]
    denovo = sorted(int(i) for i in order[: args.family_size])
    print(f"  de novo family: {len(denovo)} latents, "
          f"central-mass frac median={np.median(frac[denovo]):.3f} "
          f"(all live median={np.median(frac[live]):.3f})")

    out = {
        "meta": {
            "sae": args.sae, "stage": args.stage, "split": args.split,
            "family_size": args.family_size, "central_rows": central_rows,
            "stride": args.stride, "device": str(device),
        },
        "denovo_family": denovo,
        "central_frac_median_family": float(np.median(frac[denovo])),
        "central_frac_median_live": float(np.median(frac[live])),
    }

    # Sanity check: does this same criterion recover the seed-0 clinician family?
    if args.ref_sae and args.feature_groups:
        ref, _ = load_sae(expand_path(args.ref_sae), device)
        rfrac, _, rmass = spatial_scores(ref, args.train_acts, args.stage,
                                         central_rows, args.stride, device)
        js = cval.load_feature_family(args.feature_groups, args.stage, args.group)
        rlive = rmass > 0
        rel = np.where(rlive & (rmass >= np.quantile(rmass[rlive], 0.25)))[0]
        rorder = rel[np.argsort(-rfrac[rel])]
        rtop = set(int(i) for i in rorder[: args.family_size])
        overlap = len(rtop & set(js))
        exp = args.family_size * len(js) / max(int(rlive.sum()), 1)
        out["reference_criterion_check"] = {
            "overlap_with_clinician_family": overlap,
            "expected_by_chance": exp,
            "enrichment": overlap / exp if exp else None,
        }
        print(f"  [check] same criterion on seed-0 recovers {overlap}/{args.family_size} "
              f"clinician latents ({overlap / exp:.1f}x chance)" if exp else "")

    # ---- ablate the de novo family on the held-out split --------------------
    model, checkpoint, model_cfg, _ = load_hybrid_model(
        expand_path(cfg.patella_root), expand_path(cfg.checkpoint_path), device)
    criterion = build_criterion(expand_path(cfg.patella_root), checkpoint, device)
    loader, uses_external = build_loader(cfg, checkpoint, model_cfg, args.split, None, device)
    hook_specs = specs_from_config(cfg.hooks)
    _, module = resolve_hook_modules(model.image_encoder, {args.stage: hook_specs[args.stage]})[args.stage]

    def run(selected=None):
        module._forward_hooks.clear()
        if selected is None:
            def hook(_m, _i, output):
                from knee_sae.activations import flatten_activation, unflatten_activation
                flat, _ = flatten_activation(output)
                recon = sae.decode(sae.encode(flat.float()))
                return unflatten_activation(recon.to(dtype=output.dtype), tuple(output.shape))
            h = module.register_forward_hook(hook)
        else:
            sel = torch.tensor(sorted(selected), dtype=torch.long, device=device)
            h = module.register_forward_hook(cval.make_modified_sae_hook(sae, "zero", sel, None))
        try:
            return evaluate(model, loader, criterion, device, uses_external)
        finally:
            h.remove(); module._forward_hooks.clear()

    base = run(None); qb = base["qwk"]
    nec = run(denovo); d = nec["qwk"] - qb
    print(f"  baseline={qb:.4f} ablated={nec['qwk']:.4f} dQWK={d:+.4f}")

    ctrls = cval.energy_matched_controls(denovo, energy, args.n_control, 0, 5.0)
    cd = []
    for i, s in enumerate(ctrls):
        m = run(s); cd.append(m["qwk"] - qb)
        print(f"    control {i + 1}/{args.n_control}: dQWK={m['qwk'] - qb:+.4f}")

    sd = float(np.std(cd, ddof=1)) if len(cd) > 1 else 0.0
    out.update({
        "baseline_qwk": qb, "ablated_qwk": nec["qwk"], "delta_qwk": d,
        "delta_acc": nec["accuracy"] - base["accuracy"],
        "control_deltas": cd, "control_mean": float(np.mean(cd)), "control_sd": sd,
        "ratio_to_control_sd": abs(d) / sd if sd else None,
        "runtime_sec": round(time.time() - t0, 1),
    })
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2))
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
