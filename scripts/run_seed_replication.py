#!/usr/bin/env python3
"""Test whether the joint-space causal result survives SAE retraining.

This is the paper's most consequential open threat. All headline numbers come
from one Top-K SAE at one seed, and Top-K dictionaries are reported to be more
seed-dependent than L1 ReLU ones (Paulo & Belrose, arXiv:2501.16615), with as
little as 30% cross-seed feature overlap. If the family reshuffles or its effect
vanishes under retraining, the causal claim must be downgraded.

Because latent indices are meaningless across dictionaries, the clinician labels
cannot be transferred by index. We match the family geometrically instead: each
seed-0 joint-space latent is a decoder column (a direction in the 768-d Stage-4
activation space), and we find, in the new dictionary, the latent whose decoder
column is most aligned with it. That yields both

  (a) a *stability* measure -- the distribution of best-match cosine
      similarities, i.e. how much of the family actually re-emerges; and
  (b) a *transferred family* on which to re-run the necessity ablation.

Per seed the pipeline is: train SAE (same hyperparameters, different seed) on
the cached train activations -> compute latent energy stats -> match the family
-> zero-ablate it on the test split -> run energy-matched random controls.

Usage
-----
python scripts/run_seed_replication.py --seeds 1,2,3 \
    --train-acts outputs/research_runs/cuda_stage4_cached_new/activations/train_convnext_hooks.h5 \
    --ref-sae outputs/research_runs/cuda_stage4_cached_new/sae_runs/stage4_x8/best.pt \
    --feature-groups results/feature_groups.json \
    --out-root outputs/seed_replication
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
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
from knee_sae.patella_bridge import load_hybrid_model
from knee_sae.sae import load_sae
from scripts.evaluate_feature_ablation import build_criterion, build_loader, evaluate


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "local_mps.yaml"))
    p.add_argument("--seeds", default="1,2,3")
    p.add_argument("--train-acts", required=True)
    p.add_argument("--ref-sae", required=True, help="seed-0 SAE the labels belong to")
    p.add_argument("--feature-groups", required=True)
    p.add_argument("--stage", default="stage4")
    p.add_argument("--group", default="joint_space_contour")
    p.add_argument("--split", default="test")
    p.add_argument("--n-control", type=int, default=5)
    p.add_argument("--max-steps", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=16384)
    p.add_argument("--out-root", default=str(REPO_ROOT / "outputs" / "seed_replication"))
    p.add_argument("--retrain", action="store_true", help="train again and overwrite existing SAEs")
    p.add_argument("--output", default=None, help="result file; default <out-root>/seed_replication.json")
    p.add_argument("--max-images", type=int, default=None, help="cap eval images (smoke test only)")
    return p.parse_args()


def train_seed_sae(seed: int, out_dir: Path, args, device_str: str) -> Path:
    """Train one SAE with the reference hyperparameters, changing only the seed."""
    run_dir = out_dir / "sae_runs" / f"{args.stage}_x8"
    best, latest = run_dir / "best.pt", run_dir / "latest.pt"

    def resolve() -> Path:
        # best.pt is only written on a logging step; short runs leave only latest.pt.
        if best.exists():
            return best
        if latest.exists():
            print(f"  [seed {seed}] no best.pt, using latest.pt")
            return latest
        raise FileNotFoundError(f"no SAE checkpoint under {run_dir}")

    if not args.retrain and (best.exists() or latest.exists()):
        print(f"  [seed {seed}] reusing existing checkpoint")
        return resolve()
    cmd = [
        sys.executable, str(REPO_ROOT / "scripts" / "train_sae.py"),
        "--config", args.config,
        "--hook", args.stage,
        "--activation-path", args.train_acts,
        f"seed={seed}",
        f"device={device_str}",
        f"output_dir={out_dir}",
        # Reference hyperparameters (from the seed-0 checkpoint config).
        "sae.expansion_factor=8", "sae.top_k=64", "sae.l1_coefficient=0.0",
        "sae.learning_rate=3.0e-4", "sae.weight_decay=0.0",
        f"sae.batch_size={args.batch_size}", "sae.grad_accum_steps=1",
        f"sae.max_steps={args.max_steps}", "sae.max_tokens=null",
        "sae.normalize_decoder=true", "sae.gradient_clip_norm=1.0",
        "sae.amp=false", "sae.cache_activations=cpu",
        "sae.log_every_steps=250", "sae.save_every_steps=1000",
    ]
    print(f"  [seed {seed}] training ...")
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:]); print(r.stderr[-3000:])
        raise RuntimeError(f"SAE training failed for seed {seed}")
    print(f"  [seed {seed}] trained in {time.time() - t:.0f}s")
    return resolve()


def match_family(ref_sae, new_sae, family_ids: list[int]) -> dict:
    """Match seed-0 family latents into a new dictionary by decoder direction.

    Decoder columns are unit-norm (the SAE normalises them), so cosine
    similarity is just the dot product. For each reference family latent we take
    the best-matching new latent; ``matched_ids`` is the de-duplicated set.
    """
    Wr = ref_sae.decoder.weight.detach().cpu().numpy()   # [768, L_ref]
    Wn = new_sae.decoder.weight.detach().cpu().numpy()   # [768, L_new]
    Wr = Wr / np.maximum(np.linalg.norm(Wr, axis=0, keepdims=True), 1e-8)
    Wn = Wn / np.maximum(np.linalg.norm(Wn, axis=0, keepdims=True), 1e-8)
    S = Wr[:, family_ids].T @ Wn                          # [n_family, L_new]
    best = S.argmax(1)
    sims = S.max(1)
    matched = sorted(set(int(b) for b in best))
    return {
        "matched_ids": matched,
        "n_matched_unique": len(matched),
        "cos_mean": float(sims.mean()),
        "cos_median": float(np.median(sims)),
        "cos_min": float(sims.min()),
        "cos_max": float(sims.max()),
        "frac_above_0.5": float((sims > 0.5).mean()),
        "frac_above_0.7": float((sims > 0.7).mean()),
        "cos_all": sims.tolist(),
    }


def main() -> None:
    args = parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    output = Path(args.output) if args.output else out_root / "seed_replication.json"

    cfg = load_config(args.config, [])
    device = resolve_device(str(cfg.device))
    device_str = str(device)

    family_ids = cval.load_feature_family(args.feature_groups, args.stage, args.group)
    ref_sae, _ = load_sae(expand_path(args.ref_sae), device)
    print(f"reference family: {len(family_ids)} latents; device={device_str}")

    # Model + loader are loaded once and reused across every seed.
    model, checkpoint, model_cfg, _ = load_hybrid_model(
        expand_path(cfg.patella_root), expand_path(cfg.checkpoint_path), device)
    criterion = build_criterion(expand_path(cfg.patella_root), checkpoint, device)
    loader, uses_external = build_loader(cfg, checkpoint, model_cfg, args.split, args.max_images, device)
    hook_specs = specs_from_config(cfg.hooks)
    _, module = resolve_hook_modules(model.image_encoder, {args.stage: hook_specs[args.stage]})[args.stage]

    def eval_with(sae, selected=None, mode="zero") -> dict:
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
            h = module.register_forward_hook(cval.make_modified_sae_hook(sae, mode, sel, None))
        try:
            return evaluate(model, loader, criterion, device, uses_external)
        finally:
            h.remove(); module._forward_hooks.clear()

    results = {"meta": {"seeds": seeds, "reference_sae": args.ref_sae,
                        "family_size": len(family_ids), "split": args.split,
                        "max_steps": args.max_steps, "device": device_str},
               "per_seed": []}

    for seed in seeds:
        t0 = time.time()
        print(f"\n=== seed {seed} ===")
        out_dir = out_root / f"seed{seed}"
        ckpt = train_seed_sae(seed, out_dir, args, device_str)
        sae, _ = load_sae(ckpt, device)

        match = match_family(ref_sae, sae, family_ids)
        print(f"  family match: {match['n_matched_unique']} unique latents, "
              f"cos median={match['cos_median']:.3f}, "
              f">0.5: {match['frac_above_0.5']:.0%}, >0.7: {match['frac_above_0.7']:.0%}")

        base = eval_with(sae, None)
        qb = base["qwk"]
        nec = eval_with(sae, match["matched_ids"], "zero")
        d = nec["qwk"] - qb
        print(f"  baseline QWK={qb:.4f}  ablated={nec['qwk']:.4f}  dQWK={d:+.4f}")

        # Energy stats for this dictionary, computed from the cached activations
        # via the SAE encoder, so controls are matched in the new basis.
        import h5py
        with h5py.File(args.train_acts, "r") as f:
            acts = f[f"{args.stage}/activations"]
            n = acts.shape[0]
            step = max(1, n // 60000)
            sub = acts[::step].astype(np.float32)
        with torch.no_grad():
            mags = []
            for i in range(0, len(sub), 8192):
                z = sae.encode(torch.tensor(sub[i:i + 8192], device=device))
                mags.append(z.abs().mean(0).cpu().numpy())
            energy = np.mean(mags, axis=0)

        ctrl_sets = cval.energy_matched_controls(
            match["matched_ids"], energy, args.n_control, seed, 5.0)
        ctrl = []
        for i, s in enumerate(ctrl_sets):
            m = eval_with(sae, s, "zero")
            ctrl.append(m["qwk"] - qb)
            print(f"    control {i + 1}/{args.n_control}: dQWK={m['qwk'] - qb:+.4f}")

        entry = {
            "seed": seed, "checkpoint": str(ckpt), "match": match,
            "baseline_qwk": qb, "ablated_qwk": nec["qwk"], "delta_qwk": d,
            "delta_acc": nec["accuracy"] - base["accuracy"],
            "control_deltas": ctrl,
            "control_mean": float(np.mean(ctrl)),
            "control_sd": float(np.std(ctrl, ddof=1)) if len(ctrl) > 1 else 0.0,
            "ratio_to_control_sd": abs(d) / (np.std(ctrl, ddof=1) + 1e-12) if len(ctrl) > 1 else None,
            "runtime_sec": round(time.time() - t0, 1),
        }
        results["per_seed"].append(entry)
        output.write_text(json.dumps(results, indent=2))
        print(f"  seed {seed} done in {entry['runtime_sec']:.0f}s")

    deltas = [e["delta_qwk"] for e in results["per_seed"]]
    results["summary"] = {
        "delta_mean": float(np.mean(deltas)),
        "delta_sd": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
        "delta_min": float(np.min(deltas)), "delta_max": float(np.max(deltas)),
        "all_negative": bool(all(d < 0 for d in deltas)),
        "cos_median_mean": float(np.mean([e["match"]["cos_median"] for e in results["per_seed"]])),
    }
    output.write_text(json.dumps(results, indent=2))
    print("\nSUMMARY", json.dumps(results["summary"], indent=2))


if __name__ == "__main__":
    main()
