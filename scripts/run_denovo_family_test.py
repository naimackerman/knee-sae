#!/usr/bin/env python3
"""Ablate the latents that fire most centrally, chosen without clinician labels.

Each latent is scored by the share of its 16 strongest activations that lies on the
central rows of the 7x7 stage-4 grid, where the joint line falls. The 102 highest-scoring
latents are ablated on the test split and compared with energy-matched random sets.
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
from knee_sae.patella_bridge import load_grader
from knee_sae.sae import load_sae
from scripts.evaluate_feature_ablation import build_criterion, build_loader, evaluate


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "local_mps.yaml"))
    p.add_argument("--sae", required=True, help="SAE to test (a retrained seed)")
    p.add_argument("--train-acts", required=True)
    p.add_argument("--stage", default="stage4")
    p.add_argument("--split", default="test")
    p.add_argument("--family-size", type=int, default=102)
    p.add_argument("--central-rows", default="2,3,4", help="grid rows counted as central")
    p.add_argument("--n-control", type=int, default=3)
    p.add_argument("--stride", type=int, default=2, help="token subsample stride for scoring")
    p.add_argument("--output", required=True)
    return p.parse_args()


def spatial_scores(sae, acts_path: str, stage: str, central_rows, stride: int, device,
                   topk: int = 16):
    """Return central share, mean activation and total activation of every latent.

    Only the strongest activations are scored. Over all tokens, nearly every latent
    is central in these joint-centered crops.
    """
    with h5py.File(acts_path, "r") as f:
        a = f[f"{stage}/activations"][::stride].astype(np.float32)
        gy = f[f"{stage}/grid_y"][::stride].astype(np.int64)
    L = int(sae.latent_dim)
    mass_all = np.zeros(L, dtype=np.float64)
    total = 0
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
            idx = np.argpartition(-z, k - 1, axis=0)[:k]
            vals = np.take_along_axis(z, idx, axis=0)
            cand_v = np.concatenate([best_v, vals.T], axis=1)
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

    # The weakest quarter is excluded: latents that barely fire can score high by accident.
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

    model, checkpoint = load_grader(
        expand_path(cfg.patella_root), expand_path(cfg.checkpoint_path), device)
    criterion = build_criterion(expand_path(cfg.patella_root), checkpoint, device)
    loader = build_loader(cfg, checkpoint, args.split, None, device)
    hook_specs = specs_from_config(cfg.hooks)
    _, module = resolve_hook_modules(model.image_encoder, {args.stage: hook_specs[args.stage]})[args.stage]

    def run(selected=None):
        hook = cval.sae_hook(sae) if selected is None else cval.sae_hook(sae, "zero", selected)
        with cval.hooked(module, hook):
            return evaluate(model, loader, criterion, device)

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
