#!/usr/bin/env python3
"""Activation statistics of every latent over the cached training tokens.

``mean_mag_all``, the mean over all tokens, is the energy used to match control sets and
the value used in mean substitution. Also stores the firing frequency and the mean over
active tokens.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from knee_sae.sae import load_sae


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sae-checkpoint", required=True)
    p.add_argument("--activations", required=True, help="HDF5 of cached hook activations.")
    p.add_argument("--dataset", default="stage4/activations")
    p.add_argument("--batch-size", type=int, default=16384)
    p.add_argument("--output", default=str(REPO_ROOT / "results" / "latent_stats.npz"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cpu")
    sae, _ = load_sae(_expand(args.sae_checkpoint), device)
    D = int(sae.latent_dim)

    n_active = torch.zeros(D, dtype=torch.float64)
    sum_mag = torch.zeros(D, dtype=torch.float64)
    n_tok = 0
    torch.set_grad_enabled(False)
    with h5py.File(args.activations, "r") as f:
        acts = f[args.dataset]
        total = acts.shape[0]
        for i in range(0, total, args.batch_size):
            x = torch.from_numpy(acts[i : i + args.batch_size].astype(np.float32))
            feats = sae.encode(x)
            nz = feats > 0
            n_active += nz.sum(0).double()
            sum_mag += feats.sum(0).double()
            n_tok += x.shape[0]

    freq = (n_active / n_tok).numpy()
    mean_mag_all = (sum_mag / n_tok).numpy()
    mean_active = (sum_mag / n_active.clamp_min(1)).numpy()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        freq=freq,
        mean_mag_all=mean_mag_all,
        mean_active=mean_active,
        Ntok=n_tok,
    )
    print(f"tokens={n_tok} latents={D} dead(freq==0)={int((freq == 0).sum())}")
    print(
        "mean_mag_all min/median/max = %.5f / %.5f / %.5f"
        % (mean_mag_all.min(), np.median(mean_mag_all), mean_mag_all.max())
    )
    print(f"Wrote {out_path}")


def _expand(path: str) -> Path:
    return Path(path).expanduser().resolve()


if __name__ == "__main__":
    main()
