#!/usr/bin/env python3
"""Checks on the mechanism claims.

Three questions:

1. Is the necessity effect an SAE-in-the-loop artifact?  The main battery
   measures every delta against the SAE reconstruction with the reconstruction
   error dropped.  Here the intervention is applied with the error term
   restored (Marks et al., 2024):

       x' = W_d f'(x) + b_d + (x - x_hat),

   so an unedited pass reproduces the model exactly and the delta is measured
   against the unhooked model.  Done for the clinician family (seed 0), for each
   dictionary's attribution set, and for energy-matched controls.

2. Do attribution sets reproduce the clinician family's behavioral signature?
   Grade-transition matrices (baseline recon prediction -> ablated prediction)
   for every attribution set.  The clinician family's signature is KL0->KL1
   dominance with no moves of two or more grades.

3. Do attribution sets from different dictionaries share a subspace?  Pairwise
   principal-angle overlap between attribution sets' decoder spans, against an
   energy-matched null (random live latents at the same energy percentiles in
   each dictionary).  Unlike the clinician-family transfer, neither side is
   selected for cosine similarity, so no selection correction is needed.

Usage:  python3 scripts/run_mechanism_checks.py
Writes: results/mechanism_checks/mechanism_checks_n10.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from itertools import combinations
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from knee_sae import causal_validation as cval
from knee_sae.activations import flatten_activation, unflatten_activation
from knee_sae.config import expand_path, load_config
from knee_sae.device import resolve_device
from knee_sae.hooks import resolve_hook_modules, specs_from_config
from knee_sae.patella_bridge import load_hybrid_model
from knee_sae.sae import load_sae
from scripts.evaluate_feature_ablation import build_criterion, build_loader, evaluate

SAE_PATHS = {
    0: "outputs/research_runs/cuda_stage4_cached_new/sae_runs/stage4_x8/best.pt",
    1: "outputs/seed_replication/seed1/sae_runs/stage4_x8/best.pt",
    2: "outputs/seed_replication/seed2/sae_runs/stage4_x8/best.pt",
    3: "outputs/seed_replication/seed3/sae_runs/stage4_x8/best.pt",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "local_mps.yaml"))
    p.add_argument("--stage", default="stage4")
    p.add_argument("--split", default="test")
    p.add_argument("--n-control-seed", type=int, default=3,
                   help="energy-matched controls per retrained dictionary")
    p.add_argument("--draws", type=int, default=50, help="principal-angle null draws")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default="results/mechanism_checks/mechanism_checks_n10.json")
    return p.parse_args()


def transition(base: list[int], abl: list[int]) -> dict:
    b, a = np.asarray(base), np.asarray(abl)
    M = np.zeros((5, 5), int)
    np.add.at(M, (b, a), 1)
    step = np.abs(a - b)
    moved = int((step > 0).sum())
    return {
        "matrix": M.tolist(),
        "n_moved": moved,
        "n_moved_ge2": int((step >= 2).sum()),
        "kl0_to_kl1": int(M[0, 1]),
        "kl0_to_kl1_share": float(M[0, 1] / moved) if moved else None,
        "net_per_grade": (np.bincount(a, minlength=5) - np.bincount(b, minlength=5)).tolist(),
    }


def decoder_unit(sae) -> np.ndarray:
    W = sae.decoder.weight.detach().float().cpu().numpy()  # (d, L)
    return W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-12)


def onb(W, idx):
    Q, _ = np.linalg.qr(W[:, sorted(idx)])
    return Q


def overlap(Qa, Qb) -> float:
    c = np.clip(np.linalg.svd(Qa.T @ Qb, compute_uv=False), 0.0, 1.0)
    return float((c ** 2).mean())


def main() -> None:
    args = parse_args()
    t0 = time.time()
    cfg = load_config(args.config, [])
    device = resolve_device(str(cfg.device))
    torch.manual_seed(args.seed)

    model, checkpoint, model_cfg, _ = load_hybrid_model(
        expand_path(cfg.patella_root), expand_path(cfg.checkpoint_path), device)
    criterion = build_criterion(expand_path(cfg.patella_root), checkpoint, device)
    _, module = resolve_hook_modules(
        model.image_encoder, {args.stage: specs_from_config(cfg.hooks)[args.stage]})[args.stage]
    loader, uses_ext = build_loader(cfg, checkpoint, model_cfg, args.split, None, device)

    clin = sorted(json.load(open(REPO_ROOT / "results/causal_validation.json"))["meta"]["family_ids"])
    main_ctrls = json.load(open(REPO_ROOT / "results/control_sets.json"))
    main_ctrls = [main_ctrls[k] for k in sorted(k for k in main_ctrls if k.startswith("rep"))]
    attr = {s: sorted(json.load(open(REPO_ROOT / f"results/attribution/attr_seed{s}.json"))["attribution_family"])
            for s in SAE_PATHS}

    def run(hook=None, per_example=True):
        module._forward_hooks.clear()
        hh = module.register_forward_hook(hook) if hook is not None else None
        try:
            return evaluate(model, loader, criterion, device, uses_ext, save_per_example=per_example)
        finally:
            if hh is not None:
                hh.remove()
            module._forward_hooks.clear()

    def sae_hook(sae, selected=None, restore_error=False, energy_acc=None):
        sel = (torch.tensor(sorted(selected), dtype=torch.long, device=device)
               if selected is not None else None)

        def hook(_m, _i, output):
            flat, _ = flatten_activation(output)
            x = flat.float()
            z = sae.encode(x)
            if energy_acc is not None:
                energy_acc["sum"] += z.abs().sum(0).float().cpu().double()
                energy_acc["n"] += z.shape[0]
            x_hat = sae.decode(z)
            if sel is not None:
                z = z.clone()
                z.index_fill_(1, sel, 0.0)
            out = sae.decode(z)
            if restore_error:
                out = out + (x - x_hat)
            return unflatten_activation(out.to(dtype=output.dtype), tuple(output.shape))
        return hook

    full = run(None)
    print(f"full model QWK={full['qwk']:.4f}")
    res: dict = {"meta": {"split": args.split, "device": str(device), "sae_paths": SAE_PATHS,
                          "clinician_family_size": len(clin)},
                 "full_model_qwk": full["qwk"], "per_seed": {}}
    W, energy = {}, {}

    for s, path in SAE_PATHS.items():
        sae, _ = load_sae(expand_path(str(REPO_ROOT / path)), device)
        sae.eval()
        W[s] = decoder_unit(sae)
        acc = {"sum": torch.zeros(int(sae.latent_dim), dtype=torch.float64), "n": 0}
        with torch.no_grad():
            recon = run(sae_hook(sae, energy_acc=acc))
            energy[s] = (acc["sum"] / max(acc["n"], 1)).numpy()
            err_id = run(sae_hook(sae, restore_error=True))  # sanity: should equal full model
            a_rec = run(sae_hook(sae, attr[s]))
            a_err = run(sae_hook(sae, attr[s], restore_error=True))
            ctrl_sets = (main_ctrls if s == 0 else
                         cval.energy_matched_controls(attr[s], energy[s], args.n_control_seed, args.seed, 5.0))
            # Controls are measured under the error-restored intervention; for
            # seed 0 these are the main battery's ten sets (built for the
            # clinician family), for seeds 1-3 fresh sets matched to the
            # attribution family.
            c_err = [run(sae_hook(sae, c, restore_error=True), per_example=False)["qwk"] - full["qwk"]
                     for c in ctrl_sets]

        entry = {
            "recon_qwk": recon["qwk"],
            "error_restored_identity_qwk": err_id["qwk"],
            "attribution": {
                "delta_recon": a_rec["qwk"] - recon["qwk"],
                "delta_error_restored": a_err["qwk"] - full["qwk"],
                "transition_recon": transition(recon["per_example"]["predictions"],
                                               a_rec["per_example"]["predictions"]),
                "transition_error_restored": transition(full["per_example"]["predictions"],
                                                        a_err["per_example"]["predictions"]),
            },
            "controls_error_restored": {"deltas": c_err, "mean": float(np.mean(c_err)),
                                        "sd": float(np.std(c_err, ddof=1)), "n": len(c_err),
                                        "matched_to": "clinician" if s == 0 else "attribution"},
        }
        sd = entry["controls_error_restored"]["sd"]
        entry["attribution"]["ratio_error_restored_to_control_sd"] = (
            abs(entry["attribution"]["delta_error_restored"]) / sd if sd else None)

        if s == 0:
            with torch.no_grad():
                c_rec = run(sae_hook(sae, clin))
                c_err_run = run(sae_hook(sae, clin, restore_error=True))
            d_err = c_err_run["qwk"] - full["qwk"]
            entry["clinician"] = {
                "delta_recon": c_rec["qwk"] - recon["qwk"],
                "delta_error_restored": d_err,
                "ratio_error_restored_to_control_sd": abs(d_err) / sd if sd else None,
                "transition_recon": transition(recon["per_example"]["predictions"],
                                               c_rec["per_example"]["predictions"]),
                "transition_error_restored": transition(full["per_example"]["predictions"],
                                                        c_err_run["per_example"]["predictions"]),
            }
            print(f"seed 0 clinician: recon d={entry['clinician']['delta_recon']:+.4f}  "
                  f"error-restored d={d_err:+.4f}")
        print(f"seed {s}: recon={recon['qwk']:.4f} identity={err_id['qwk']:.4f} | attribution "
              f"recon d={entry['attribution']['delta_recon']:+.4f} error-restored "
              f"d={entry['attribution']['delta_error_restored']:+.4f} | ctrl(err) "
              f"{np.mean(c_err):+.4f}+/-{sd:.4f}")
        res["per_seed"][str(s)] = entry
        del sae
        if device.type == "mps":
            torch.mps.empty_cache()

    # ---- cross-seed subspace agreement of attribution sets ------------------ #
    rng = np.random.default_rng(args.seed)
    pa = {}
    for a, b in combinations(sorted(SAE_PATHS), 2):
        real = overlap(onb(W[a], attr[a]), onb(W[b], attr[b]))
        null = []
        for d in range(args.draws):
            ra = cval.energy_matched_controls(attr[a], energy[a], 1, int(rng.integers(1 << 31)), 5.0)[0]
            rb = cval.energy_matched_controls(attr[b], energy[b], 1, int(rng.integers(1 << 31)), 5.0)[0]
            null.append(overlap(onb(W[a], ra), onb(W[b], rb)))
        null = np.array(null)
        pa[f"{a}-{b}"] = {"mean_cos2": real, "null_mean": float(null.mean()),
                          "null_sd": float(null.std()), "z": float((real - null.mean()) / null.std())}
        print(f"attr span {a}-{b}: {real:.4f} vs energy-matched null "
              f"{null.mean():.4f}+/-{null.std():.4f} (z={(real - null.mean()) / null.std():+.1f})")
    res["attribution_principal_angles"] = {"draws": args.draws, "null": "energy-matched random", "pairs": pa}
    res["runtime_sec"] = round(time.time() - t0, 1)

    out = REPO_ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {out}  ({res['runtime_sec']} s)")


if __name__ == "__main__":
    main()
