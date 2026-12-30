#!/usr/bin/env python3
"""Exploratory check: latent sets selected by attribution to the expected grade.

The expected grade, sum_k k * softmax(z)_k, favors no grade boundary. The sets
are compared with energy-matched random sets, and their KL0->KL1 share with that
of random shifts of the activations that change as many predictions.
Writes results/expected_grade.json.
"""

import argparse
from itertools import combinations

import numpy as np
import torch

from knee_sae.pooled import margin_attribution
from knee_sae.study import Study, clinician_family, images_of_grades, random_families, write_result
from study_attribution import SEEDS, ablate, basis, overlap

SIZES = (51, 102, 204)


def expected_grade_attribution(ev, codes, reconstruction):
    pooled = reconstruction.clone().requires_grad_(True)
    (ev.head(pooled).softmax(1) * torch.arange(5.0)).sum().backward()
    return (codes * (pooled.grad @ ev.decoder)).mean(0).abs().numpy()


def shares_of_random_shifts(ev, changed, n, rng):
    """KL0->KL1 share of random constant shifts scaled to change about ``changed`` predictions."""
    before, x, shares = ev.baseline[True], ev.activations, []
    for _ in range(n):
        shift = torch.as_tensor(rng.standard_normal(x.shape[1]), dtype=torch.float32) * x.std(0)
        low, high = 0.0, 8.0
        for _ in range(14):
            middle = (low + high) / 2
            after = ev._predict(x + middle * shift)
            low, high = (middle, high) if (after != before).sum() < changed else (low, middle)
        moved = after != before
        shares.append(((before == 0) & (after == 1)).sum() / max(moved.sum(), 1))
    return np.array(shares)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-controls", type=int, default=1000)
    parser.add_argument("--n-shifts", type=int, default=200)
    args = parser.parse_args()

    study = Study(args.device)
    labels = study.train[1]
    images_of_grades(labels)
    halves = np.random.default_rng(0).permutation(len(labels)).reshape(2, -1)
    out, sets, decoders, energies = {}, {}, {}, {}
    for seed in SEEDS:
        sae = study.sae(seed)
        ev, codes = study.evaluator(sae), study.train_codes(sae)
        energies[seed], decoders[seed] = codes.mean(0).numpy(), ev.decoder.numpy()
        reconstruction = codes @ ev.decoder.T + sae.decoder.bias.cpu()
        order = np.argsort(-expected_grade_attribution(ev, codes, reconstruction))
        margin = np.argsort(-margin_attribution(ev, codes, reconstruction, 0))[:102]
        split = [set(np.argsort(-expected_grade_attribution(ev, codes[h], reconstruction[h]))[:102]) for h in halves]
        sets[seed] = np.sort(order[:102])
        result = {"latents": sets[seed], "shared_with_kl01_margin_set": len(set(sets[seed]) & set(margin)),
                  "shared_between_halves_of_training_images": len(split[0] & split[1]), "sizes": {}}
        for size in SIZES:
            latents = np.sort(order[:size])
            controls = random_families(latents, energies[seed], args.n_controls, seed=size)
            result["sizes"][size] = {name: ablate(ev, latents, controls, restore)
                                     for name, restore in (("reconstruction", False), ("error_restored", True))}
        main_result = result["sizes"][102]["error_restored"]
        shifts = shares_of_random_shifts(ev, main_result["changed"], args.n_shifts, np.random.default_rng(seed))
        result["random_shift_kl0_to_kl1_share"] = {
            "median": np.median(shifts), "p95": np.percentile(shifts, 95), "max": shifts.max(),
            "p": (1 + (shifts >= main_result["kl0_to_kl1_share"]).sum()) / (1 + len(shifts))}
        if seed == 0:
            family = clinician_family()
            result["clinician_latents"] = len(set(family) & set(sets[0]))
            result["clinician_share_p"] = (1 + (shifts >= ablate(
                ev, family, [family, family[:-1]], True)["kl0_to_kl1_share"]).sum()) / (1 + len(shifts))
        out[seed] = result
        for size in SIZES:
            r = result["sizes"][size]["error_restored"]
            print(f"seed {seed} n={size}: {r['delta_qwk']:+.4f} p={r['p']:.3f} KL0>1 {r['kl0_to_kl1_share']:.0%} "
                  f"boundaries {np.round(r['share_at_boundary'], 2)}", flush=True)
        print("   ", {k: v for k, v in result.items() if k not in ("latents", "sizes")}, flush=True)

    pairs = {}
    for a, b in combinations(SEEDS, 2):
        observed = overlap(basis(decoders[a], sets[a]), basis(decoders[b], sets[b]))
        draws = [random_families(sets[s], energies[s], 200, seed=99) for s in (a, b)]
        null = np.array([overlap(basis(decoders[a], x), basis(decoders[b], y)) for x, y in zip(*draws)])
        pairs[f"{a}-{b}"] = {"overlap": observed, "null_mean": null.mean(), "null_max": null.max(),
                             "p": (1 + (null >= observed).sum()) / (1 + len(null))}
        print(f"overlap {a}-{b}: {observed:.3f} random {null.mean():.3f} max {null.max():.3f}", flush=True)
    write_result("expected_grade", {"training_images": len(labels), "dictionaries": out, "subspace_overlap": pairs})


if __name__ == "__main__":
    main()
