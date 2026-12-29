#!/usr/bin/env python3
"""Supervised-baseline control for the SAE feature-family causal claim.

Asks whether a *simple supervised* readout of the same Stage-4 activations
locates the KL0/KL1 boundary as well as the clinician-labelled SAE family, and
whether removing it damages the grader as much. Without this, the evidence supports "some direction in Stage-4
space carries the KL0/KL1 boundary" more securely than it supports "the SAE
decomposition is the right description of that direction" (Kantamneni et al.,
arXiv:2502.16681).

Two experiments:

A. DECODING (no forward pass; cached activations only)
   Logistic regression for KL0 vs KL1, trained on train and evaluated on test,
   over four representations, all mean-pooled per image:
     - raw Stage-4 channels (768-d)
     - SAE latents restricted to the joint-space family (102-d)
     - SAE latents restricted to energy-matched random sets (102-d, n draws)
     - all SAE latents (6144-d)
   If the family decodes the boundary near the raw-representation ceiling and
   far above matched-random latents, the family carries the boundary
   information; if raw wins outright, the SAE is not adding decoding value.

B. SUBSPACE ABLATION (forward passes)
   Fit multinomial logistic regression on pooled raw activations over all 5 KL
   grades, take the top-r right singular vectors of its weight matrix as the
   "grade-relevant subspace", and project Stage-4 activations orthogonal to it
   at the hook. Sweep r and ask: how many raw dimensions must be removed to
   match the -0.0560 QWK drop produced by ablating the 102 SAE latents?
   Random r-dimensional subspaces give the null.

   Note on baselines: the SAE-family delta is measured against the
   SAE-reconstruction baseline; the subspace delta is measured against the full
   model, since no SAE is in the loop. Both are "remove a grade-relevant
   direction from Stage 4 and re-grade", but the reference points differ and
   the comparison is of magnitude, not a paired test.

Usage
-----
python scripts/run_probe_baseline.py \
    --train-acts outputs/research_runs/cuda_stage4_cached_new/activations/train_convnext_hooks.h5 \
    --test-acts  outputs/probe_baseline/test_stage4.h5 \
    --sae-checkpoint outputs/research_runs/cuda_stage4_cached_new/sae_runs/stage4_x8/best.pt \
    --feature-groups results/feature_groups.json \
    --latent-stats results/latent_stats.npz \
    --output outputs/probe_baseline/probe_baseline.json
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))  # so `scripts.*` resolves when run directly

from knee_sae import causal_validation as cval
from knee_sae.activations import flatten_activation, unflatten_activation
from knee_sae.config import expand_path, load_config
from knee_sae.device import resolve_device
from knee_sae.hooks import resolve_hook_modules, specs_from_config
from knee_sae.patella_bridge import load_hybrid_model
from knee_sae.sae import load_sae
from scripts.evaluate_feature_ablation import build_criterion, build_loader, evaluate


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "local_mps.yaml"))
    p.add_argument("--train-acts", required=True)
    p.add_argument("--test-acts", required=True)
    p.add_argument("--sae-checkpoint", required=True)
    p.add_argument("--feature-groups", required=True)
    p.add_argument("--latent-stats", required=True)
    p.add_argument("--stage", default="stage4")
    p.add_argument("--group", default="joint_space_contour")
    p.add_argument("--split", default="test", help="split for the forward-pass experiment")
    p.add_argument("--n-control", type=int, default=5, help="matched-random draws (experiment A)")
    p.add_argument("--n-rand-subspace", type=int, default=5, help="random subspaces (experiment B)")
    p.add_argument("--ranks", default="1,2,3,4,8,16", help="subspace ranks to sweep in experiment B")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-forward", action="store_true", help="run experiment A only")
    p.add_argument("--output", default=str(REPO_ROOT / "outputs" / "probe_baseline" / "probe_baseline.json"))
    p.add_argument("overrides", nargs="*")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Cached-activation loading
# --------------------------------------------------------------------------- #
def load_pooled(path: str, stage: str) -> tuple[np.ndarray, np.ndarray]:
    """Mean-pool the per-token activations to one vector per image.

    Returns (X [n_images, C], y [n_images]).
    """
    with h5py.File(path, "r") as f:
        acts = f[f"{stage}/activations"][:].astype(np.float32)
        img_idx = f[f"{stage}/image_index"][:].astype(np.int64)
        labels = f["labels"][:].astype(np.int64)
    n_img = int(img_idx.max()) + 1
    C = acts.shape[1]
    sums = np.zeros((n_img, C), dtype=np.float64)
    counts = np.zeros(n_img, dtype=np.int64)
    np.add.at(sums, img_idx, acts)
    np.add.at(counts, img_idx, 1)
    X = (sums / np.maximum(counts, 1)[:, None]).astype(np.float32)
    return X, labels[:n_img]


def sae_latents_pooled(X_raw: np.ndarray, sae, device) -> np.ndarray:
    """Encode pooled raw activations through the SAE encoder.

    Pooling before encoding is a deliberate simplification: it keeps every
    representation in experiment A on the same per-image footing (one vector per
    image) so the comparison isolates *which basis* is used, not how tokens are
    aggregated.
    """
    out = []
    with torch.no_grad():
        for i in range(0, len(X_raw), 512):
            t = torch.tensor(X_raw[i : i + 512], dtype=torch.float32, device=device)
            out.append(sae.encode(t).cpu().numpy())
    return np.concatenate(out, 0)


# --------------------------------------------------------------------------- #
# Experiment A -- decoding
# --------------------------------------------------------------------------- #
def kl01_probe(Xtr, ytr, Xte, yte, seed: int = 0) -> dict:
    """Binary KL0-vs-KL1 logistic probe; AUROC + balanced accuracy on test."""
    mtr, mte = ytr <= 1, yte <= 1
    Xtr, ytr = Xtr[mtr], (ytr[mtr] == 1).astype(int)
    Xte, yte = Xte[mte], (yte[mte] == 1).astype(int)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, C=1.0, random_state=seed)
    clf.fit(sc.transform(Xtr), ytr)
    s = clf.decision_function(sc.transform(Xte))
    return {
        "auroc": float(roc_auc_score(yte, s)),
        "balanced_acc": float(balanced_accuracy_score(yte, (s > 0).astype(int))),
        "n_train": int(len(ytr)),
        "n_test": int(len(yte)),
        "dim": int(Xtr.shape[1]),
    }


# --------------------------------------------------------------------------- #
# Experiment B -- grade-relevant subspace
# --------------------------------------------------------------------------- #
def grade_subspace(Xtr: np.ndarray, ytr: np.ndarray, seed: int = 0) -> np.ndarray:
    """Right singular vectors of a 5-class multinomial LR weight matrix.

    Returns V [768, k] with orthonormal columns, ordered by singular value.
    """
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, C=1.0, random_state=seed)
    clf.fit(sc.transform(Xtr), ytr)
    W = clf.coef_  # [n_classes, C]
    # Undo the standardisation so the directions live in raw activation space.
    W = W / np.maximum(sc.scale_, 1e-8)[None, :]
    _, _, Vt = np.linalg.svd(W, full_matrices=False)
    return np.ascontiguousarray(Vt.T)  # [C, k]


def make_projection_hook(basis: torch.Tensor):
    """Project the hook activation orthogonal to the columns of ``basis``.

    ``basis`` is [C, r] with orthonormal columns. Applied per spatial token.
    """
    def hook(_m, _i, output):
        flat, _ = flatten_activation(output)
        x = flat.float()
        x = x - (x @ basis) @ basis.T
        return unflatten_activation(x.to(dtype=output.dtype), tuple(output.shape))

    return hook


def random_orthonormal(C: int, r: int, rng: np.random.Generator) -> np.ndarray:
    A = rng.standard_normal((C, r))
    Q, _ = np.linalg.qr(A)
    return Q[:, :r]


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    cfg = load_config(args.config, args.overrides)
    device = resolve_device(str(cfg.device))
    torch.manual_seed(args.seed)

    sae, sae_ckpt = load_sae(expand_path(args.sae_checkpoint), device)
    js_ids = cval.load_feature_family(args.feature_groups, args.stage, args.group)
    energy = np.load(args.latent_stats)["mean_mag_all"]

    print("Loading cached activations ...")
    Xtr, ytr = load_pooled(args.train_acts, args.stage)
    Xte, yte = load_pooled(args.test_acts, args.stage)
    print(f"  train {Xtr.shape} test {Xte.shape}")

    out: dict = {
        "meta": {
            "stage": args.stage,
            "group": args.group,
            "family_size": len(js_ids),
            "n_train_images": int(len(ytr)),
            "n_test_images": int(len(yte)),
            "seed": args.seed,
            "device": str(device),
        }
    }

    # ---------------- Experiment A: decoding ------------------------------- #
    print("\n[A] KL0-vs-KL1 decoding")
    Ztr = sae_latents_pooled(Xtr, sae, device)
    Zte = sae_latents_pooled(Xte, sae, device)

    a: dict = {}
    a["raw_channels"] = kl01_probe(Xtr, ytr, Xte, yte, args.seed)
    print(f"  raw 768-d          AUROC={a['raw_channels']['auroc']:.4f}")
    a["sae_all"] = kl01_probe(Ztr, ytr, Zte, yte, args.seed)
    print(f"  SAE all 6144-d     AUROC={a['sae_all']['auroc']:.4f}")
    a["sae_joint_space"] = kl01_probe(Ztr[:, js_ids], ytr, Zte[:, js_ids], yte, args.seed)
    print(f"  SAE joint-space    AUROC={a['sae_joint_space']['auroc']:.4f}")

    ctrl = cval.energy_matched_controls(js_ids, energy, args.n_control, args.seed, 5.0)
    ctrl_auroc = []
    for i, s in enumerate(ctrl):
        r = kl01_probe(Ztr[:, s], ytr, Zte[:, s], yte, args.seed)
        ctrl_auroc.append(r["auroc"])
        print(f"  SAE matched-random {i + 1}/{len(ctrl)}  AUROC={r['auroc']:.4f}")
    a["sae_matched_random"] = {
        "auroc_mean": float(np.mean(ctrl_auroc)),
        "auroc_sd": float(np.std(ctrl_auroc, ddof=1)) if len(ctrl_auroc) > 1 else 0.0,
        "auroc_all": ctrl_auroc,
        "n_draws": len(ctrl_auroc),
    }
    out["decoding"] = a

    if args.skip_forward:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(out, indent=2))
        print(f"\nWrote {args.output} (decoding only)")
        return

    # ---------------- Experiment B: subspace ablation ---------------------- #
    print("\n[B] grade-relevant subspace ablation")
    V = grade_subspace(Xtr, ytr, args.seed)
    C = Xtr.shape[1]
    print(f"  probe subspace basis {V.shape}")

    patella_root = expand_path(cfg.patella_root)
    checkpoint_path = expand_path(cfg.checkpoint_path)
    model, checkpoint, model_cfg, _ = load_hybrid_model(patella_root, checkpoint_path, device)
    criterion = build_criterion(patella_root, checkpoint, device)
    loader, uses_external = build_loader(cfg, checkpoint, model_cfg, args.split, None, device)
    hook_name = str(sae_ckpt["hook_name"])
    hook_specs = specs_from_config(cfg.hooks)
    _, module = resolve_hook_modules(model.image_encoder, {hook_name: hook_specs[hook_name]})[hook_name]

    def run_projection(basis_np: np.ndarray | None) -> dict:
        module._forward_hooks.clear()
        handle = None
        if basis_np is not None:
            b = torch.tensor(basis_np, dtype=torch.float32, device=device)
            handle = module.register_forward_hook(make_projection_hook(b))
        try:
            return evaluate(model, loader, criterion, device, uses_external)
        finally:
            if handle is not None:
                handle.remove()
            module._forward_hooks.clear()

    full = run_projection(None)
    q_full = full["qwk"]
    print(f"  full-model baseline QWK={q_full:.4f}")
    out["full_model_baseline"] = full

    ranks = [int(r) for r in args.ranks.split(",") if r.strip()]
    ranks = [r for r in ranks if r <= V.shape[1] or r <= C]
    sweep = []
    for r in ranks:
        if r <= V.shape[1]:
            basis = V[:, :r]
            kind = "probe"
        else:
            # Beyond the probe's rank, pad with the leading PCs of the residual
            # so the comparison keeps going to larger r honestly labelled.
            kind = "probe+pc"
            Xc = Xtr - Xtr.mean(0, keepdims=True)
            R = Xc - (Xc @ V) @ V.T
            _, _, Vt2 = np.linalg.svd(R, full_matrices=False)
            basis = np.concatenate([V, Vt2.T[:, : r - V.shape[1]]], axis=1)
            basis, _ = np.linalg.qr(basis)
        m = run_projection(basis)
        d = m["qwk"] - q_full
        sweep.append({"rank": r, "kind": kind, "qwk": m["qwk"], "delta_qwk": d,
                      "accuracy": m["accuracy"]})
        print(f"  rank {r:>3} ({kind:8}) QWK={m['qwk']:.4f}  dQWK={d:+.4f}")
    out["probe_subspace_sweep"] = sweep

    rand = []
    r_ref = min(4, C)
    for i in range(args.n_rand_subspace):
        basis = random_orthonormal(C, r_ref, rng)
        m = run_projection(basis)
        rand.append(m["qwk"] - q_full)
        print(f"  random rank-{r_ref} {i + 1}/{args.n_rand_subspace}: dQWK={m['qwk'] - q_full:+.4f}")
    out["random_subspace_control"] = {
        "rank": r_ref,
        "deltas": rand,
        "mean": float(np.mean(rand)),
        "sd": float(np.std(rand, ddof=1)) if len(rand) > 1 else 0.0,
    }

    out["meta"]["runtime_sec"] = round(time.time() - t0, 1)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2))
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
