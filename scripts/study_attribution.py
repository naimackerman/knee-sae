#!/usr/bin/env python3
"""Label-free latent sets selected by attribution on the training images of every grade.

The 102 latents with the highest gradient x activation for each margin
z[k+1] - z[k] are ablated on the test set and compared with random sets matched
on training energy. "all" uses every training image, "neighbors" only those of
grades k and k+1. Writes results/attribution_all_grades.json.
"""

import argparse
from itertools import combinations

import numpy as np

from knee_sae.pooled import margin_attribution, transition_matrix
from knee_sae.study import Study, against_null, clinician_family, images_of_grades, random_families, write_result

SIZE, SEEDS = 102, (0, 1, 2, 3)
MARGINS = ("KL0/KL1", "KL1/KL2", "KL2/KL3", "KL3/KL4")


def ablate(ev, latents, controls, restore):
    before, after = ev.baseline[restore], ev.predict(latents, restore)
    moves, changed = transition_matrix(before, after), int((before != after).sum())
    return {
        **against_null(ev.qwk(after) - ev.qwk(before), [ev.delta_qwk(c, restore) for c in controls]),
        "transitions": moves, "changed": changed, "moved_two_or_more": int((np.abs(before - after) > 1).sum()),
        "kl0_to_kl1_share": float(moves[0, 1]) / changed,
        "share_at_boundary": [float(moves[j, j + 1] + moves[j + 1, j]) / changed for j in range(4)],
    }


def basis(decoder, latents):
    return np.linalg.qr(decoder[:, latents].astype(np.float64))[0]


def overlap(a, b):
    return float((np.linalg.svd(a.T @ b, compute_uv=False) ** 2).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-controls", type=int, default=1000)
    parser.add_argument("--n-subspace", type=int, default=200)
    args = parser.parse_args()

    study, family = Study(args.device), set(clinician_family())
    labels = study.train[1]
    images_of_grades(labels)
    dictionaries, decoders, energies = {}, {}, {}
    for seed in SEEDS:
        sae = study.sae(seed)
        ev, codes = study.evaluator(sae), study.train_codes(sae)
        energies[seed], decoders[seed] = codes.mean(0).numpy(), ev.decoder.numpy()
        reconstruction = codes @ ev.decoder.T + sae.decoder.bias.cpu()
        sets = {}
        for source in ("all", "neighbors"):
            sets[source] = {}
            for k, margin in enumerate(MARGINS):
                images = images_of_grades(labels, range(5) if source == "all" else (k, k + 1))
                score = margin_attribution(ev, codes[images], reconstruction[images], k)
                latents = np.sort(np.argsort(-score)[:SIZE])
                controls = random_families(latents, energies[seed], args.n_controls, seed=k)
                sets[source][margin] = {
                    "images": len(images), "latents": latents,
                    "shared_with_kl01": len(set(latents) & set(sets[source].get("KL0/KL1", {"latents": latents})["latents"])),
                    "reconstruction": ablate(ev, latents, controls, False),
                    "error_restored": ablate(ev, latents, controls, True),
                }
        dictionaries[seed] = sets
        kl01 = sets["all"]["KL0/KL1"]
        print(f"seed {seed}: " + " ".join(
            f"{m} {kl01[m]['delta_qwk']:+.4f} p={kl01[m]['p']:.3f} KL0>1 {kl01[m]['kl0_to_kl1_share']:.0%}"
            for m in ("reconstruction", "error_restored")), flush=True)

    pairs = {}
    for a, b in combinations(SEEDS, 2):
        chosen = [dictionaries[s]["all"]["KL0/KL1"]["latents"] for s in (a, b)]
        observed = overlap(*(basis(decoders[s], x) for s, x in zip((a, b), chosen)))
        random = [random_families(x, energies[s], args.n_subspace, seed=99) for s, x in zip((a, b), chosen)]
        null = np.array([overlap(basis(decoders[a], x), basis(decoders[b], y)) for x, y in zip(*random)])
        pairs[f"{a}-{b}"] = {"overlap": observed, "null_mean": null.mean(), "null_max": null.max(),
                             "z": (observed - null.mean()) / null.std(ddof=1),
                             "p": (1 + (null >= observed).sum()) / (1 + len(null))}
    write_result("attribution_all_grades", {
        "set_size": SIZE, "training_images": len(labels), "images_per_grade": np.bincount(labels),
        "clinician_latents_in_kl01_set": len(family & set(dictionaries[0]["all"]["KL0/KL1"]["latents"])),
        "dictionaries": dictionaries, "subspace_overlap": pairs,
    })


if __name__ == "__main__":
    main()
