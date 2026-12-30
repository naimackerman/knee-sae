#!/usr/bin/env python3
"""Accumulate per-latent activation statistics for the SAE over cached tokens.

Produces the energy proxy (``mean_mag_all``) that drives the energy-matched
control-set construction and the sparsity-respecting counterfactual in the
causal-validation suite, plus activation frequency and mean-when-active.

Reads the cached hook activations HDF5 written by ``extract_activations`` and
streams them through the SAE encoder in batches, so it never holds the full
token matrix in memory.

Example
-------
python scripts/compute_latent_energy_stats.py \
    --sae-checkpoint outputs/research_runs/cuda_stage4_cached_new/sae_runs/stage4_x8/best.pt \
    --activations outputs/research_runs/cuda_stage4_cached_new/activations/train_convnext_hooks.h5 \
    --dataset stage4/activations \
    --output results/latent_stats.npz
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
    p.add_argument(
        "--dataset",
        default=None,
        help="HDF5 dataset path, e.g. 'stage4/activations'. "
        "Defaults to '<stage>/activations' from the SAE hook_name.",
    )
    p.add_argument("--batch-size", type=int, default=16384)
    p.add_argument("--output", default=str(REPO_ROOT / "results" / "latent_stats.npz"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cpu")
    sae, sae_checkpoint = load_sae(_expand(args.sae_checkpoint), device)
    D = int(sae.latent_dim)

    dataset = args.dataset
    if dataset is None:
        # hook_name like 'stages.3.blocks.2' -> stage index -> 'stage4/activations'
        hook_name = str(sae_checkpoint["hook_name"])
        stage_idx = None
        for tok in hook_name.replace(".", " ").split():
            if tok.isdigit():
                stage_idx = int(tok)
                break
        if stage_idx is None:
            raise ValueError(f"Could not infer dataset from hook_name={hook_name!r}; pass --dataset.")
        dataset = f"stage{stage_idx + 1}/activations"

    n_active = torch.zeros(D, dtype=torch.float64)
    sum_mag = torch.zeros(D, dtype=torch.float64)
    sum_sq = torch.zeros(D, dtype=torch.float64)
    n_tok = 0
    torch.set_grad_enabled(False)
    with h5py.File(args.activations, "r") as f:
        acts = f[dataset]
        total = acts.shape[0]
        for i in range(0, total, args.batch_size):
            x = torch.from_numpy(acts[i : i + args.batch_size].astype(np.float32))
            feats = sae.encode(x)  # (b, D) top-k sparse
            nz = feats > 0
            n_active += nz.sum(0).double()
            sum_mag += feats.sum(0).double()
            sum_sq += (feats * feats).sum(0).double()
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
