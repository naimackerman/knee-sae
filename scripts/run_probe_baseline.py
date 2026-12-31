#!/usr/bin/env python3
"""Remove the directions of a supervised linear probe and measure the grader.

A five-class logistic regression is fitted to the image-mean stage-4 activations of the
training images. The leading r right singular vectors of its weight matrix are projected
out of every token. Random rank-4 subspaces are the control. The changes are measured
against the original grader, because no SAE is involved.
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
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from knee_sae import causal_validation as cval
from knee_sae.activations import flatten_activation, unflatten_activation
from knee_sae.config import expand_path, load_config
from knee_sae.device import resolve_device
from knee_sae.hooks import resolve_hook_modules, specs_from_config
from knee_sae.patella_bridge import load_grader
from scripts.evaluate_feature_ablation import build_criterion, build_loader, evaluate


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "local_mps.yaml"))
    p.add_argument("--train-acts", required=True)
    p.add_argument("--stage", default="stage4")
    p.add_argument("--split", default="test")
    p.add_argument("--n-rand-subspace", type=int, default=5, help="random rank-4 subspaces")
    p.add_argument("--ranks", default="1,2,3,4", help="numbers of probe directions to remove (at most 4)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=str(REPO_ROOT / "outputs" / "probe_baseline" / "probe_baseline.json"))
    p.add_argument("overrides", nargs="*")
    return p.parse_args()


def load_pooled(path: str, stage: str) -> tuple[np.ndarray, np.ndarray]:
    """Image-mean activations and KL grades."""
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


def grade_subspace(Xtr: np.ndarray, ytr: np.ndarray, seed: int = 0) -> np.ndarray:
    """Orthonormal probe directions as columns, ordered by singular value."""
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, C=1.0, random_state=seed)
    clf.fit(sc.transform(Xtr), ytr)
    W = clf.coef_
    # Undo the standardization, so the directions apply to raw activations.
    W = W / np.maximum(sc.scale_, 1e-8)[None, :]
    _, _, Vt = np.linalg.svd(W, full_matrices=False)
    return np.ascontiguousarray(Vt.T)


def make_projection_hook(basis: torch.Tensor):
    """Remove the orthonormal columns of ``basis`` from every token."""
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

    print("Loading cached activations ...")
    Xtr, ytr = load_pooled(args.train_acts, args.stage)

    out: dict = {
        "meta": {
            "stage": args.stage,
            "n_train_images": int(len(ytr)),
            "seed": args.seed,
            "device": str(device),
        }
    }

    V = grade_subspace(Xtr, ytr, args.seed)
    C = Xtr.shape[1]
    print(f"  probe subspace basis {V.shape}")

    patella_root = expand_path(cfg.patella_root)
    checkpoint_path = expand_path(cfg.checkpoint_path)
    model, checkpoint = load_grader(patella_root, checkpoint_path, device)
    criterion = build_criterion(patella_root, checkpoint, device)
    loader = build_loader(cfg, checkpoint, args.split, None, device)
    hook_specs = specs_from_config(cfg.hooks)
    _, module = resolve_hook_modules(model.image_encoder, {args.stage: hook_specs[args.stage]})[args.stage]

    def run_projection(basis_np: np.ndarray | None) -> dict:
        hook = None
        if basis_np is not None:
            hook = make_projection_hook(torch.tensor(basis_np, dtype=torch.float32, device=device))
        with cval.hooked(module, hook):
            return evaluate(model, loader, criterion, device)

    full = run_projection(None)
    q_full = full["qwk"]
    print(f"  full-model baseline QWK={q_full:.4f}")
    out["full_model_baseline"] = full

    ranks = [int(r) for r in args.ranks.split(",") if r.strip()]
    # The five class weights sum to zero, so only four directions carry information.
    if max(ranks) > 4:
        raise ValueError("the probe has rank 4")
    sweep = []
    for r in ranks:
        basis = V[:, :r]
        m = run_projection(basis)
        d = m["qwk"] - q_full
        sweep.append({"rank": r, "qwk": m["qwk"], "delta_qwk": d,
                      "accuracy": m["accuracy"]})
        print(f"  rank {r} QWK={m['qwk']:.4f}  dQWK={d:+.4f}")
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
