#!/usr/bin/env python3
"""Repeat the family ablation with the SAE reconstruction error restored.

The edited activation is decode(edited latents) + (x - decode(latents)), so an unedited
pass equals the original grader and effects are measured against it. That identity is
checked for all four SAEs. Writes results/mechanism_checks/mechanism_checks_n10.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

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


def main() -> None:
    args = parse_args()
    t0 = time.time()
    cfg = load_config(args.config, [])
    device = resolve_device(str(cfg.device))
    torch.manual_seed(args.seed)

    model, checkpoint = load_grader(
        expand_path(cfg.patella_root), expand_path(cfg.checkpoint_path), device)
    criterion = build_criterion(expand_path(cfg.patella_root), checkpoint, device)
    _, module = resolve_hook_modules(
        model.image_encoder, {args.stage: specs_from_config(cfg.hooks)[args.stage]})[args.stage]
    loader = build_loader(cfg, checkpoint, args.split, None, device)

    clin = sorted(json.load(open(REPO_ROOT / "results/causal_validation.json"))["meta"]["family_ids"])
    main_ctrls = json.load(open(REPO_ROOT / "results/control_sets.json"))
    main_ctrls = [main_ctrls[k] for k in sorted(k for k in main_ctrls if k.startswith("rep"))]

    def run(hook=None, per_example=True):
        with cval.hooked(module, hook):
            return evaluate(model, loader, criterion, device, save_per_example=per_example)

    def edit(sae, selected=None, restore_error=False):
        mode, latents = (None, ()) if selected is None else ("zero", selected)
        return cval.sae_hook(sae, mode, latents, restore_error=restore_error)

    full = run(None)
    print(f"full model QWK={full['qwk']:.4f}")
    res: dict = {"meta": {"split": args.split, "device": str(device), "sae_paths": SAE_PATHS,
                          "clinician_family_size": len(clin)},
                 "full_model_qwk": full["qwk"], "per_seed": {}}

    for s, path in SAE_PATHS.items():
        sae, _ = load_sae(expand_path(str(REPO_ROOT / path)), device)
        sae.eval()
        recon, identity = run(edit(sae)), run(edit(sae, restore_error=True))
        entry = {"recon_qwk": recon["qwk"], "error_restored_identity_qwk": identity["qwk"]}
        print(f"seed {s}: recon={recon['qwk']:.4f} identity={identity['qwk']:.4f}")

        if s == 0:
            deltas = [run(edit(sae, c, restore_error=True), per_example=False)["qwk"] - full["qwk"]
                      for c in main_ctrls]
            sd = float(np.std(deltas, ddof=1))
            entry["controls_error_restored"] = {"deltas": deltas, "mean": float(np.mean(deltas)), "sd": sd,
                                                "n": len(deltas), "matched_to": "clinician"}
            c_rec, c_err = run(edit(sae, clin)), run(edit(sae, clin, restore_error=True))
            d_err = c_err["qwk"] - full["qwk"]
            entry["clinician"] = {
                "delta_recon": c_rec["qwk"] - recon["qwk"],
                "delta_error_restored": d_err,
                "ratio_error_restored_to_control_sd": abs(d_err) / sd if sd else None,
                "transition_recon": transition(recon["per_example"]["predictions"],
                                               c_rec["per_example"]["predictions"]),
                "transition_error_restored": transition(full["per_example"]["predictions"],
                                                        c_err["per_example"]["predictions"]),
            }
            print(f"family: recon d={entry['clinician']['delta_recon']:+.4f} error-restored d={d_err:+.4f} | "
                  f"controls {np.mean(deltas):+.4f}+/-{sd:.4f}")
        res["per_seed"][str(s)] = entry

    res["runtime_sec"] = round(time.time() - t0, 1)

    out = REPO_ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {out}  ({res['runtime_sec']} s)")


if __name__ == "__main__":
    main()
