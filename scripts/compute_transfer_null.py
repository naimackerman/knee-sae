"""Selection-matched null for per-latent cross-seed dictionary matching.

For each retrained seed, `seed_replication.json` stores the best-match cosine
achieved by each of the 102 joint-space latents against that seed's dictionary
(`match.cos_all`).  That number is only interpretable against a null: how well
does an *arbitrary* set of 102 reference latents match a re-trained dictionary?

This script draws non-family reference latents (matched in count, and with an
energy-matched variant) and records the best-match cosine each achieves, so the
figure can plot observed against chance on the same axis.

Output: results/subspace/latent_match_null.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "outputs/research_runs/cuda_stage4_cached_new/sae_runs/stage4_x8/best.pt"
SEEDS = {s: ROOT / f"outputs/seed_replication/seed{s}/sae_runs/stage4_x8/best.pt"
         for s in (1, 2, 3)}
GROUPS = ROOT / "results/feature_groups.json"
ENERGY = ROOT / "results/latent_stats.npz"
OUT = ROOT / "results/subspace/latent_match_null.json"
N_DRAWS = 20
RNG_SEED = 0


def decoder(path: Path) -> np.ndarray:
    """Unit-norm decoder directions, shape (latent_dim, input_dim)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    key = next(k for k in sd if "decoder" in k and sd[k].ndim == 2)
    W = sd[key].detach().float().numpy()
    if W.shape[0] == ck["input_dim"]:
        W = W.T
    W = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-9)
    return W


def best_cos(ref: np.ndarray, seed: np.ndarray, ids: np.ndarray) -> np.ndarray:
    return (ref[ids] @ seed.T).max(axis=1)


def main() -> int:
    groups = json.loads(GROUPS.read_text())
    fam = np.array(sorted(int(i) for i in
                          groups["stage4"]["joint_space_contour"]["feature_ids"]))
    energy = np.load(ENERGY)["mean_mag_all"]
    Wref = decoder(REF)
    live = np.where(energy > 0)[0]
    pool = np.setdiff1d(live, fam)
    rng = np.random.default_rng(RNG_SEED)

    # energy-matched pool: non-family live latents whose energy falls inside the
    # family's energy range, so the null is not trivially made of dead latents.
    lo, hi = float(energy[fam].min()), float(energy[fam].max())
    matched_pool = pool[(energy[pool] >= lo) & (energy[pool] <= hi)]

    out = {"meta": {"family_size": int(fam.size), "n_draws": N_DRAWS,
                    "rng_seed": RNG_SEED, "live_latents": int(live.size),
                    "energy_range": [lo, hi],
                    "matched_pool": int(matched_pool.size)},
           "per_seed": {}}
    for s, path in SEEDS.items():
        Wseed = decoder(path)
        obs = best_cos(Wref, Wseed, fam)
        rnd, mat = [], []
        for _ in range(N_DRAWS):
            rnd.append(best_cos(Wref, Wseed, rng.choice(pool, fam.size, replace=False)))
            mat.append(best_cos(Wref, Wseed, rng.choice(matched_pool, fam.size, replace=False)))
        out["per_seed"][str(s)] = {
            "observed_median": float(np.median(obs)),
            "observed_all": [float(x) for x in obs],
            "random_median": float(np.median(np.concatenate(rnd))),
            "random_all": [float(x) for x in np.concatenate(rnd)],
            "energy_matched_median": float(np.median(np.concatenate(mat))),
            "energy_matched_all": [float(x) for x in np.concatenate(mat)],
        }
        print(f"  seed {s}: observed median {np.median(obs):.3f}  "
              f"random null {np.median(np.concatenate(rnd)):.3f}  "
              f"energy-matched null {np.median(np.concatenate(mat)):.3f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print("wrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
