#!/usr/bin/env python3
"""Separate KL0 from KL1 with a logistic regression on SAE latents or raw activations.

Every token is encoded, then the latents are averaged per image. Compares the clinician
family, energy-matched random sets, all latents and the raw activations by test AUROC.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from knee_sae.causal_validation import energy_matched_controls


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


def encode(x: np.ndarray, We: np.ndarray, be: np.ndarray, k: int) -> np.ndarray:
    """TopK(ReLU(W_e x + b_e), k), matching SparseAutoencoder.encode."""
    pre = np.maximum(x @ We.T + be, 0.0)
    idx = np.argpartition(pre, -k, axis=1)[:, -k:]
    out = np.zeros_like(pre)
    rows = np.arange(pre.shape[0])[:, None]
    out[rows, idx] = pre[rows, idx]
    return out


def load_split(path: str, stage: str, We, be, k, chunk):
    """Image-mean activations, image-mean latents and KL grades."""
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
            S = sparse.csr_matrix((np.ones(len(ii)), (ii, np.arange(len(ii)))),
                                  shape=(n_img, len(ii)))
            raw_sum += S @ x
            lat_sum += S @ encode(x, We, be, k)
            cnt += np.bincount(ii, minlength=n_img)
    X = (raw_sum / np.maximum(cnt, 1)[:, None]).astype(np.float32)
    Z = (lat_sum / np.maximum(cnt, 1)[:, None]).astype(np.float32)
    return X, Z, labels[:n_img]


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


def main() -> None:
    a = parse_args()
    t0 = time.time()
    w = load_weights(a.sae_checkpoint)
    We, be, k = w["W_e"].astype(np.float32), w["b_e"].astype(np.float32), int(w["top_k"])
    js = [int(x) for x in json.load(open(a.feature_groups))[a.stage][a.group]["feature_ids"]]
    energy = np.load(a.latent_stats)["mean_mag_all"]

    print("encoding train tokens ...", flush=True)
    Xtr, Ztr, ytr = load_split(a.train_acts, a.stage, We, be, k, a.chunk)
    print(f"  {Xtr.shape[0]} images ({time.time() - t0:.0f}s)\nencoding test tokens ...", flush=True)
    Xte, Zte, yte = load_split(a.test_acts, a.stage, We, be, k, a.chunk)
    print(f"  {Xte.shape[0]} images ({time.time() - t0:.0f}s)", flush=True)

    ctrl = energy_matched_controls(js, energy, a.n_control, a.seed, 5.0)
    out = {"meta": {"stage": a.stage, "group": a.group, "family_size": len(js),
                    "n_control": a.n_control, "seed": a.seed,
                    "n_train_images": int(len(ytr)), "n_test_images": int(len(yte))},
           "raw_channels": kl01_probe(Xtr, ytr, Xte, yte, a.seed)}
    aucs = [kl01_probe(Ztr[:, s], ytr, Zte[:, s], yte, a.seed)["auroc"] for s in ctrl]
    res = {"sae_all": kl01_probe(Ztr, ytr, Zte, yte, a.seed),
           "sae_joint_space": kl01_probe(Ztr[:, js], ytr, Zte[:, js], yte, a.seed),
           "sae_matched_random": {"auroc_mean": float(np.mean(aucs)), "auroc_sd": float(np.std(aucs, ddof=1)),
                                  "auroc_all": aucs},
           "n_dead_on_test_images": int((Zte.max(0) == 0).sum())}
    out["encoded_then_pooled"] = res
    print(f"all={res['sae_all']['auroc']:.4f}  family={res['sae_joint_space']['auroc']:.4f}  "
          f"matched-random={res['sae_matched_random']['auroc_mean']:.4f}"
          f"±{res['sae_matched_random']['auroc_sd']:.4f}", flush=True)
    print(f"[raw 768-d] {out['raw_channels']['auroc']:.4f}")
    out["meta"]["runtime_sec"] = round(time.time() - t0, 1)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(out, indent=2))
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
