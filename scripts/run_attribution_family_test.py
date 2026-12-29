#!/usr/bin/env python3
"""Label-independent family selection by attribution to the KL0/KL1 decision.

This is the test that both open threats reduce to.

Threat 1 (circularity): the paper's family was chosen by clinician
inspection and then ablated, so the causal result shows that *those* latents
matter, not that they matter *because* they encode joint-space narrowing. The
spatial control is too weak to settle it (AUROC 0.609; the JSN crop centres the
joint, so firing position barely discriminates).

Threat 2 (seed stability): the clinician family, transferred into retrained
dictionaries by decoder matching, has no causal effect (dQWK ~ -0.0001 across
three seeds). But that transfer *itself* fails (median cosine ~0.46), so it
cannot distinguish "the concept is absent from the new dictionary" from "the
concept is present but decomposed differently".

Both are answered by selecting the family from the model's own decision rather
than from labels or geometry. For each latent we accumulate a gradient x
activation attribution to the KL0/KL1 decision boundary, computed on the TRAIN
split (selection), then ablate the top-scoring latents on TEST (evaluation), so
selection never sees the evaluation data.

The grader uses cumulative-ordinal logits, so ``logits[:, 0]`` = P(grade > 0) is
exactly the KL0-vs-KL1 boundary; for a 5-way head we fall back to
``logit[1] - logit[0]``.

Two runs give the answer:

  seed 0 (validation gate)  Does attribution recover the clinician family?
      Overlap well above chance means the criterion finds the same structure the
      clinician did, without labels -- which is the direct answer to threat 1.
      If it does not, the criterion is uninformative and the seed-1 run below
      must not be interpreted (this is the mistake the spatial control made).

  seed 1 (concept stability)  Is there a causally important, joint-space-looking
      family in a retrained dictionary at all? A large ablation effect means the
      *concept* is stable and only its per-latent decomposition is not -- the
      mechanism claim survives with a corrected unit of analysis. A null means
      no stable joint-space mechanism is recoverable, and the seed-0 result is
      dictionary-specific.

Usage
-----
python scripts/run_attribution_family_test.py \
    --sae outputs/research_runs/cuda_stage4_cached_new/sae_runs/stage4_x8/best.pt \
    --feature-groups results/feature_groups.json \
    --exemplars outputs/research_runs/cuda_stage4_cached_new/exemplars/stage4_all_features_topk16.jsonl \
    --output results/attribution/attr_seed0.json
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
from knee_sae.activations import flatten_activation, unflatten_activation
from knee_sae.config import expand_path, load_config
from knee_sae.device import resolve_device
from knee_sae.hooks import resolve_hook_modules, specs_from_config
from knee_sae.patella_bridge import load_hybrid_model
from knee_sae.sae import load_sae
from scripts.evaluate_feature_ablation import build_criterion, build_loader, evaluate

G = 7


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "local_mps.yaml"))
    p.add_argument("--sae", required=True)
    p.add_argument("--feature-groups", required=True, help="clinician labels (for the gate only)")
    p.add_argument("--exemplars", default=None,
                   help="exemplar jsonl for the selected set's spatial profile (optional)")
    p.add_argument("--stage", default="stage4")
    p.add_argument("--group", default="joint_space_contour")
    p.add_argument("--attr-split", default="train", help="split used to SELECT latents")
    p.add_argument("--eval-split", default="test", help="split used to EVALUATE the ablation")
    p.add_argument("--family-size", type=int, default=102)
    p.add_argument("--attr-max-images", type=int, default=2000,
                   help="images used for attribution (backward passes are the cost)")
    p.add_argument("--n-control", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", required=True)
    return p.parse_args()


def kl01_target(logits: torch.Tensor) -> torch.Tensor:
    """Scalar per image measuring the KL0 -> KL1 decision."""
    if logits.shape[1] == 4:      # cumulative ordinal: P(y > 0)
        return logits[:, 0]
    return logits[:, 1] - logits[:, 0]


def main() -> None:
    args = parse_args()
    t0 = time.time()
    cfg = load_config(args.config, [])
    device = resolve_device(str(cfg.device))
    torch.manual_seed(args.seed)

    sae, sae_ckpt = load_sae(expand_path(args.sae), device)
    L = int(sae.latent_dim)
    model, checkpoint, model_cfg, _ = load_hybrid_model(
        expand_path(cfg.patella_root), expand_path(cfg.checkpoint_path), device)
    criterion = build_criterion(expand_path(cfg.patella_root), checkpoint, device)
    hook_specs = specs_from_config(cfg.hooks)
    _, module = resolve_hook_modules(model.image_encoder, {args.stage: hook_specs[args.stage]})[args.stage]

    # ---------------- attribution pass (selection, on train) --------------- #
    attr_loader, uses_external = build_loader(
        cfg, checkpoint, model_cfg, args.attr_split, args.attr_max_images, device)

    # MPS has no float64; accumulate in float32 on device and cast on readout.
    acc_dtype = torch.float32 if device.type == "mps" else torch.float64
    attr_sum = torch.zeros(L, dtype=acc_dtype, device=device)
    energy_sum = torch.zeros(L, dtype=acc_dtype, device=device)
    n_tok = 0
    captured: dict[str, torch.Tensor] = {}

    def attr_hook(_m, _i, output):
        flat, _ = flatten_activation(output)
        z = sae.encode(flat.float())
        z.retain_grad()
        captured["z"] = z
        recon = sae.decode(z)
        return unflatten_activation(recon.to(dtype=output.dtype), tuple(output.shape))

    module._forward_hooks.clear()
    h = module.register_forward_hook(attr_hook)
    print(f"attribution pass on {args.attr_split} (<= {args.attr_max_images} images) ...")
    try:
        for bi, batch in enumerate(attr_loader):
            if uses_external:
                images, features, labels = batch
                features = features.to(device)
            else:
                images, labels, _ = batch
                features = None
            images = images.to(device)
            model.zero_grad(set_to_none=True)
            logits = model(images, features) if uses_external else model(images)
            kl01_target(logits).sum().backward()
            z = captured["z"]
            if z.grad is not None:
                # grad x activation, summed over tokens; sign preserved so we can
                # separate latents that push toward KL1 from those that push to KL0.
                attr_sum += (z.detach() * z.grad.detach()).sum(0).to(acc_dtype)
                energy_sum += z.detach().abs().sum(0).to(acc_dtype)
                n_tok += z.shape[0]
            if bi % 100 == 0:
                print(f"  batch {bi}, tokens {n_tok}")
    finally:
        h.remove(); module._forward_hooks.clear()
        model.zero_grad(set_to_none=True)

    attr = (attr_sum / max(n_tok, 1)).cpu().numpy()
    energy = (energy_sum / max(n_tok, 1)).cpu().numpy()
    print(f"  accumulated over {n_tok} tokens")

    # Rank by attribution magnitude: latents the KL0/KL1 decision leans on most,
    # in either direction.
    live = energy > 0
    score = np.where(live, np.abs(attr), -np.inf)
    top = sorted(int(i) for i in np.argsort(-score)[: args.family_size])

    out: dict = {
        "meta": {"sae": args.sae, "stage": args.stage,
                 "attr_split": args.attr_split, "eval_split": args.eval_split,
                 "attr_images": args.attr_max_images, "family_size": args.family_size,
                 "n_tokens": n_tok, "device": str(device)},
        "attribution_family": top,
        "n_live": int(live.sum()),
    }

    # ---------------- validation gate: overlap with clinician labels ------- #
    js = set(cval.load_feature_family(args.feature_groups, args.stage, args.group))
    ov = len(set(top) & js)
    exp = args.family_size * len(js) / max(int(live.sum()), 1)
    out["gate"] = {
        "clinician_family_size": len(js),
        "overlap": ov,
        "expected_by_chance": exp,
        "enrichment": ov / exp if exp else None,
    }
    print(f"\nGATE: attribution top-{args.family_size} recovers {ov}/{len(js)} clinician latents "
          f"({exp:.1f} expected, {ov / exp:.1f}x)" if exp else "")

    # Spatial profile of the selected set, for "is it joint-space-like?"
    if args.exemplars and Path(args.exemplars).exists():
        cen = {}
        for line in open(args.exemplars):
            d = json.loads(line)
            ex = d["examples"]
            if not ex:
                continue
            w = np.array([float(e["activation_value"]) for e in ex])
            if w.sum() <= 0:
                continue
            w = w / w.sum()
            r = np.array([(e["token_index"] % (G * G)) // G for e in ex])
            cen[d["feature_id"]] = float(w[(r >= 2) & (r <= 4)].sum())
        sel = [cen[i] for i in top if i in cen]
        allv = [cen[i] for i in cen if live[i]]
        jsv = [cen[i] for i in js if i in cen]
        out["spatial_profile"] = {
            "selected_mean_central": float(np.mean(sel)) if sel else None,
            "clinician_mean_central": float(np.mean(jsv)) if jsv else None,
            "all_live_mean_central": float(np.mean(allv)) if allv else None,
        }
        if sel:
            print(f"  spatial: selected mean central weight={np.mean(sel):.3f} "
                  f"(clinician {np.mean(jsv):.3f}, all live {np.mean(allv):.3f})")

    # ---------------- ablate the attribution family on the eval split ------ #
    eval_loader, uses_ext2 = build_loader(cfg, checkpoint, model_cfg, args.eval_split, None, device)

    def run(selected=None):
        module._forward_hooks.clear()
        if selected is None:
            def hook(_m, _i, output):
                flat, _ = flatten_activation(output)
                recon = sae.decode(sae.encode(flat.float()))
                return unflatten_activation(recon.to(dtype=output.dtype), tuple(output.shape))
            hh = module.register_forward_hook(hook)
        else:
            sel = torch.tensor(sorted(selected), dtype=torch.long, device=device)
            hh = module.register_forward_hook(cval.make_modified_sae_hook(sae, "zero", sel, None))
        try:
            return evaluate(model, eval_loader, criterion, device, uses_ext2)
        finally:
            hh.remove(); module._forward_hooks.clear()

    base = run(None); qb = base["qwk"]
    nec = run(top); d = nec["qwk"] - qb
    print(f"\nbaseline={qb:.4f} ablated={nec['qwk']:.4f} dQWK={d:+.4f}")

    ctrls = cval.energy_matched_controls(top, energy, args.n_control, args.seed, 5.0)
    cd = []
    for i, s in enumerate(ctrls):
        m = run(s); cd.append(m["qwk"] - qb)
        print(f"  control {i + 1}/{args.n_control}: dQWK={m['qwk'] - qb:+.4f}")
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
