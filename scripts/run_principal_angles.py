#!/usr/bin/env python3
"""Subspace-level transfer test for the joint-space feature family.

Tests whether nearest-cosine (elementwise) matching fails while the
family's *subspace* survives retraining. Compares the seed-0 clinician
family's decoder span against its transferred image in each retrained
dictionary, using principal angles, against two nulls:

  random null     -- random 102-latent sets in the target dictionary
  selection null  -- a random 102-latent "family" in seed 0, transferred by the
                     SAME nearest-cosine rule; this is the fair null, because
                     the real matched set was itself selected for cosine
                     similarity and so is biased upward.

Usage:  python3 scripts/run_principal_angles.py [--draws 50]
Writes: results/subspace/principal_angles.json
"""
import argparse, json, os, numpy as np, torch

REF = "outputs/research_runs/cuda_stage4_cached_new/sae_runs/stage4_x8/best.pt"
SEED = "outputs/seed_replication/seed{}/sae_runs/stage4_x8/best.pt"


def decoder(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    W = ck["model_state_dict"]["decoder.weight"].float().numpy()      # (768, n_latent)
    return W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-12)


def onb(W, idx):
    Q, _ = np.linalg.qr(W[:, idx])
    return Q


def cos_angles(Qa, Qb):
    return np.clip(np.linalg.svd(Qa.T @ Qb, compute_uv=False), 0.0, 1.0)


def overlap(Qa, Qb):
    """Mean squared cosine of principal angles: fraction of Qa's energy in Qb."""
    return float((cos_angles(Qa, Qb) ** 2).mean())


def nearest_cosine_match(Wref, idx, Wtgt):
    return sorted(set((Wref[:, idx].T @ Wtgt).argmax(1).tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    fam = json.load(open("results/causal_validation.json"))["meta"]["family_ids"]
    matched = {d["seed"]: sorted(set(d["match"]["matched_ids"]))
               for d in json.load(open("results/seed_replication/seed_replication.json"))["per_seed"]}

    W = {0: decoder(REF)}
    for s in (1, 2, 3):
        W[s] = decoder(SEED.format(s))
    live = {s: [i for i in range(W[s].shape[1]) if np.linalg.norm(W[s][:, i]) > 1e-8] for s in W}

    Q0 = onb(W[0], fam)
    out = {"meta": {"family_size": len(fam), "activation_dim": W[0].shape[0],
                    "draws": a.draws, "rng_seed": a.seed}, "per_seed": {}}

    for s in (1, 2, 3):
        Qm = onb(W[s], matched[s])
        c = cos_angles(Q0, Qm)
        real = float((c ** 2).mean())

        rnd = np.array([overlap(Q0, onb(W[s], rng.choice(live[s], len(fam), replace=False)))
                        for _ in range(a.draws)])
        sel = np.array([overlap(onb(W[0], (r := rng.choice(live[0], len(fam), replace=False))),
                                onb(W[s], nearest_cosine_match(W[0], r, W[s])))
                        for _ in range(a.draws)])

        out["per_seed"][str(s)] = {
            "n_matched_unique": len(matched[s]),
            "mean_cos2": real,
            "n_angles_cos_gt_0.9": int((c > 0.9).sum()),
            "n_angles_cos_gt_0.7": int((c > 0.7).sum()),
            "random_null": {"mean": float(rnd.mean()), "sd": float(rnd.std()),
                            "z": float((real - rnd.mean()) / rnd.std())},
            "selection_null": {"mean": float(sel.mean()), "sd": float(sel.std()),
                               "z": float((real - sel.mean()) / sel.std())},
        }
        print(f"seed {s}: mean_cos2={real:.4f} | random null {rnd.mean():.4f} "
              f"(z={(real-rnd.mean())/rnd.std():+.1f}) | selection null {sel.mean():.4f} "
              f"(z={(real-sel.mean())/sel.std():+.1f})")

    os.makedirs("results/subspace", exist_ok=True)
    json.dump(out, open("results/subspace/principal_angles.json", "w"), indent=2)
    print("\nwrote results/subspace/principal_angles.json")


if __name__ == "__main__":
    main()
