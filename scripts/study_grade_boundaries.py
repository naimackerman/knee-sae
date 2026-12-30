#!/usr/bin/env python3
"""Label-free latent sets for each adjacent-grade margin, in several dictionaries.

For every dictionary and every margin z[k+1] - z[k], the 102 latents with the
highest gradient x activation on 2,000 training images are ablated on the test
set. Also reports how much the sets of different dictionaries overlap as
subspaces. Writes results/grade_boundaries.json.

Superseded by study_attribution.py: the images are sorted by grade, so the first
2,000 used here are all KL0.
"""

import argparse
from itertools import combinations

import numpy as np

from knee_sae.pooled import boundary_accuracy, margin_attribution, transition_matrix
from knee_sae.study import Study, against_null, clinician_family, random_families, write_result

SIZE, N_ATTRIBUTION, N_SUBSPACE = 102, 2000, 50
MARGINS = ("KL0/KL1", "KL1/KL2", "KL2/KL3", "KL3/KL4")


def orthonormal(decoder, latents):
    return np.linalg.qr(decoder[:, latents].astype(np.float64))[0]


def overlap(a, b):
    """Mean squared cosine of the principal angles between two subspaces."""
    return float((np.linalg.svd(a.T @ b, compute_uv=False) ** 2).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--n-controls", type=int, default=200)
    args = parser.parse_args()

    study, dictionaries, decoders, energies = Study(args.device), {}, {}, {}
    for seed in args.seeds:
        sae = study.sae(seed)
        ev, codes = study.evaluator(sae), study.train_codes(sae)
        energies[seed], decoders[seed] = codes.mean(0).numpy(), ev.decoder.numpy()
        head = codes[:N_ATTRIBUTION]
        reconstruction = head @ ev.decoder.T + sae.decoder.bias.cpu()
        margins = {}
        for k, name in enumerate(MARGINS):
            latents = np.sort(np.argsort(-margin_attribution(ev, head, reconstruction, k))[:SIZE])
            controls = random_families(latents, energies[seed], args.n_controls, seed=k)
            entry = {"latents": latents}
            for mode, restore in (("reconstruction", False), ("error_restored", True)):
                before, after = ev.baseline[restore], ev.predict(latents, restore)
                moves = transition_matrix(before, after)
                entry[mode] = {
                    **against_null(ev.qwk(after) - ev.qwk(before), [ev.delta_qwk(c, restore) for c in controls]),
                    "transitions": moves, "changed": int((before != after).sum()),
                    "moved_two_or_more": int((np.abs(before - after) > 1).sum()),
                    "share_at_boundary": [float(moves[j, j + 1] + moves[j + 1, j]) / max(1, (before != after).sum())
                                          for j in range(4)],
                    "boundary_accuracy_change": boundary_accuracy(ev.labels, after) - boundary_accuracy(ev.labels, before),
                }
            margins[name] = entry
        dictionaries[seed] = {
            "qwk_reconstruction": ev.qwk(ev.baseline[False]), "margins": margins,
            "shared_with_kl01": {m: len(set(margins[m]["latents"]) & set(margins["KL0/KL1"]["latents"])) for m in MARGINS},
        }
        print(f"seed {seed}: " + ", ".join(f"{m} {v['error_restored']['delta_qwk']:+.4f}" for m, v in margins.items()))
    in_family = set(clinician_family()) & set(dictionaries[0]["margins"]["KL0/KL1"]["latents"]) if 0 in dictionaries else ()

    pairs = {}
    for a, b in combinations(args.seeds, 2):
        sets = [dictionaries[s]["margins"]["KL0/KL1"]["latents"] for s in (a, b)]
        null = [random_families(x, energies[s], N_SUBSPACE, seed=99) for s, x in zip((a, b), sets)]
        bases = [[orthonormal(decoders[s], c) for c in group] for s, group in zip((a, b), null)]
        observed = overlap(orthonormal(decoders[a], sets[0]), orthonormal(decoders[b], sets[1]))
        values = np.array([overlap(x, y) for x, y in zip(*bases)])
        pairs[f"{a}-{b}"] = {"overlap": observed, "null_mean": values.mean(), "null_sd": values.std(ddof=1),
                             "z": (observed - values.mean()) / values.std(ddof=1)}
    write_result("grade_boundaries", {"set_size": SIZE, "attribution_images": N_ATTRIBUTION,
                                      "clinician_latents_in_kl01_set": len(in_family),
                                      "dictionaries": dictionaries, "subspace_overlap": pairs})


if __name__ == "__main__":
    main()
