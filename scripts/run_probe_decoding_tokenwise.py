#!/usr/bin/env python3
"""KL0-vs-KL1 decoding with SAE latents computed per token, then mean-pooled.

Companion to ``run_probe_baseline.py`` experiment A. That script mean-pools the
raw Stage-4 tokens first and then encodes the pooled vector through the SAE,
which feeds the SAE an input it was never trained on (it was trained on single
tokens). Here every token is encoded first and the sparse codes are then
mean-pooled per image, which is how the SAE is used everywhere else in the paper.

For comparison, the old pooled-then-encoded variant is recomputed in the same
run, so the two can be read side by side.

The computation uses numpy and scikit-learn. torch only loads the checkpoint.

Example
-------
python scripts/run_probe_decoding_tokenwise.py \
  --train-acts outputs/research_runs/cuda_stage4_cached_new/activations/train_convnext_hooks.h5 \
  --test-acts  outputs/probe_baseline/test_stage4.h5 \
  --sae-checkpoint outputs/research_runs/cuda_stage4_cached_new/sae_runs/stage4_x8/best.pt \
  --feature-groups results/feature_groups.json \
  --latent-stats   results/latent_stats.npz \
  --output results/probe_baseline/probe_decoding_tokenwise.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


def load_weights(path: str) -> dict:
    """SAE weights of a checkpoint as numpy arrays."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = {k: v.float().numpy() for k, v in ckpt["model_state_dict"].items()}
    return {"W_e": state["encoder.weight"], "b_e": state["encoder.bias"],
            "W_d": state["decoder.weight"], "b_d": state["decoder.bias"], "top_k": np.array(ckpt["top_k"])}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-acts", required=True)
    p.add_argument("--test-acts", required=True)
    p.add_argument("--sae-checkpoint", required=True)
    p.add_argument("--feature-groups", required=True)
    p.add_argument("--latent-stats", required=True)
    p.add_argument("--stage", default="stage4")
    p.add_argument("--group", default="joint_space_contour")
    p.add_argument("--n-control", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk", type=int, default=4096)
    p.add_argument("--output", required=True)
    return p.parse_args()


# ------------------------------------------------------------------ SAE ---- #
def encode(x: np.ndarray, We: np.ndarray, be: np.ndarray, k: int) -> np.ndarray:
    """TopK(ReLU(W_e x + b_e), k), matching SparseAutoencoder.encode."""
    pre = np.maximum(x @ We.T + be, 0.0)
    idx = np.argpartition(pre, -k, axis=1)[:, -k:]
    out = np.zeros_like(pre)
    rows = np.arange(pre.shape[0])[:, None]
    out[rows, idx] = pre[rows, idx]
    return out


def load_split(path: str, stage: str, We, be, k, chunk):
    """Return raw-pooled X, SAE(pooled) Z_old, pooled SAE(token) Z_new, labels."""
    with h5py.File(path, "r") as f:
        ds = f[f"{stage}/activations"]
        img_idx = f[f"{stage}/image_index"][:].astype(np.int64)
        labels = f["labels"][:].astype(np.int64)
        n_img = int(img_idx.max()) + 1
        C, L = ds.shape[1], We.shape[0]
        raw_sum = np.zeros((n_img, C), np.float64)
        lat_sum = np.zeros((n_img, L), np.float64)
        cnt = np.zeros(n_img, np.int64)
        for i in range(0, ds.shape[0], chunk):
            x = ds[i : i + chunk].astype(np.float32)
            ii = img_idx[i : i + chunk]
            # scatter-add rows into their images with a sparse indicator matrix
            S = sparse.csr_matrix((np.ones(len(ii)), (ii, np.arange(len(ii)))),
                                  shape=(n_img, len(ii)))
            raw_sum += S @ x
            lat_sum += S @ encode(x, We, be, k)
            cnt += np.bincount(ii, minlength=n_img)
    X = (raw_sum / np.maximum(cnt, 1)[:, None]).astype(np.float32)
    Z_new = (lat_sum / np.maximum(cnt, 1)[:, None]).astype(np.float32)
    Z_old = np.concatenate([encode(X[j : j + 512], We, be, k) for j in range(0, n_img, 512)])
    return X, Z_old, Z_new, labels[:n_img]


# ------------------------------------------------ same probe as the paper -- #
def kl01_probe(Xtr, ytr, Xte, yte, seed=0) -> dict:
    mtr, mte = ytr <= 1, yte <= 1
    Xtr, ytr = Xtr[mtr], (ytr[mtr] == 1).astype(int)
    Xte, yte = Xte[mte], (yte[mte] == 1).astype(int)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, C=1.0, random_state=seed)
    clf.fit(sc.transform(Xtr), ytr)
    s = clf.decision_function(sc.transform(Xte))
    return {"auroc": float(roc_auc_score(yte, s)),
            "balanced_acc": float(balanced_accuracy_score(yte, (s > 0).astype(int))),
            "n_train": int(len(ytr)), "n_test": int(len(yte)), "dim": int(Xtr.shape[1])}


def energy_matched_controls(target_ids, energy, n_sets, seed, tol_pct=5.0):
    """Verbatim logic of knee_sae.causal_validation.energy_matched_controls."""
    energy = np.asarray(energy, float)
    target_ids = np.asarray(sorted(target_ids), int)
    L = len(energy)
    order = np.argsort(energy)
    pct = np.empty(L)
    pct[order] = np.linspace(0, 100, L)
    tgt = set(target_ids.tolist())
    pool = np.array([i for i in range(L) if i not in tgt])
    pool_pct = pct[pool]
    rng = np.random.default_rng(seed)
    sets = []
    for _ in range(n_sets):
        used, chosen = set(), []
        for tid in target_ids:
            lo, hi = pct[tid] - tol_pct, pct[tid] + tol_pct
            cand = pool[(pool_pct >= lo) & (pool_pct <= hi)]
            cand = np.array([c for c in cand if c not in used])
            if len(cand) == 0:
                nearest = pool[np.argsort(np.abs(pool_pct - pct[tid]))][:50]
                cand = np.array([c for c in nearest if c not in used])
            pick = int(rng.choice(cand))
            chosen.append(pick)
            used.add(pick)
        sets.append(np.array(sorted(chosen)))
    return sets


def main() -> None:
    a = parse_args()
    t0 = time.time()
    w = load_weights(a.sae_checkpoint)
    We, be, k = w["W_e"].astype(np.float32), w["b_e"].astype(np.float32), int(w["top_k"])
    js = [int(x) for x in json.load(open(a.feature_groups))[a.stage][a.group]["feature_ids"]]
    energy = np.load(a.latent_stats)["mean_mag_all"]

    print("encoding train tokens ...", flush=True)
    Xtr, Zo_tr, Zn_tr, ytr = load_split(a.train_acts, a.stage, We, be, k, a.chunk)
    print(f"  {Xtr.shape[0]} images ({time.time() - t0:.0f}s)\nencoding test tokens ...", flush=True)
    Xte, Zo_te, Zn_te, yte = load_split(a.test_acts, a.stage, We, be, k, a.chunk)
    print(f"  {Xte.shape[0]} images ({time.time() - t0:.0f}s)", flush=True)

    ctrl = energy_matched_controls(js, energy, a.n_control, a.seed, 5.0)
    out = {"meta": {"stage": a.stage, "group": a.group, "family_size": len(js),
                    "n_control": a.n_control, "seed": a.seed,
                    "n_train_images": int(len(ytr)), "n_test_images": int(len(yte))},
           "raw_channels": kl01_probe(Xtr, ytr, Xte, yte, a.seed)}
    for tag, Ztr, Zte in [("pooled_then_encoded", Zo_tr, Zo_te),
                          ("encoded_then_pooled", Zn_tr, Zn_te)]:
        res = {"sae_all": kl01_probe(Ztr, ytr, Zte, yte, a.seed),
               "sae_joint_space": kl01_probe(Ztr[:, js], ytr, Zte[:, js], yte, a.seed)}
        aucs = [kl01_probe(Ztr[:, s], ytr, Zte[:, s], yte, a.seed)["auroc"] for s in ctrl]
        res["sae_matched_random"] = {"auroc_mean": float(np.mean(aucs)),
                                     "auroc_sd": float(np.std(aucs, ddof=1)),
                                     "auroc_all": aucs}
        res["n_dead_on_test_images"] = int((Zte.max(0) == 0).sum())
        out[tag] = res
        print(f"[{tag}] all={res['sae_all']['auroc']:.4f}  family={res['sae_joint_space']['auroc']:.4f}  "
              f"matched-random={res['sae_matched_random']['auroc_mean']:.4f}"
              f"±{res['sae_matched_random']['auroc_sd']:.4f}", flush=True)
    print(f"[raw 768-d] {out['raw_channels']['auroc']:.4f}")
    out["meta"]["runtime_sec"] = round(time.time() - t0, 1)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(out, indent=2))
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
