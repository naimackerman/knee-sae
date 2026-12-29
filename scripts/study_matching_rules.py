#!/usr/bin/env python3
"""Does the clinician family's effect transfer to a retrained dictionary, and
does the answer depend on how latents are matched?

For one retrained dictionary this script
  1. carries the clinician family over with each matching rule and ablates it,
  2. repeats this for 200 random families to obtain a null for each rule,
  3. tests each rule on 200 further families with varied effects (benchmark),
  4. finds the mismatched latents that hide the effect under cosine matching.
Writes results/matching_seed<seed>.json. The rules were chosen after the first
results were known, so this analysis is exploratory.
"""

import argparse

import numpy as np
from scipy.stats import spearmanr

from knee_sae.matching import DEFAULT_THRESHOLD, activation_correlation, decoder_cosine, match_best, matching_rules
from knee_sae.pooled import transition_matrix
from knee_sae.study import Study, against_null, clinician_family, random_families, write_result


def varied_families(energy, size, n, seed):
    """Families drawn with probability proportional to energy, so their effects differ widely."""
    rng = np.random.default_rng(seed)
    return [rng.choice(len(energy), size, replace=False, p=energy / energy.sum()) for _ in range(n)]


def hidden_effect(ev, family, cosine, correlation, energy, energy_target):
    """The effect of the cosine-matched set once each single latent is spared."""
    targets = match_best(cosine, family)
    spared = [ev.delta_qwk(np.delete(targets, j)) for j in range(len(targets))]
    worst = targets[int(np.argmin(spared))]
    sources = [i for i in family if cosine[i].argmax() == worst]
    source = max(sources, key=lambda i: cosine[i, worst])
    agreeing = np.unique([cosine[i].argmax() for i in family if correlation[i, cosine[i].argmax()] >= DEFAULT_THRESHOLD])
    return {
        "delta_qwk_all": ev.delta_qwk(targets), "delta_qwk_sparing_one": min(spared),
        "spared_latent": int(worst), "reference_latent": int(source),
        "cosine": cosine[source, worst], "activation_correlation": correlation[source, worst],
        "energy_ratio": energy_target[worst] / energy[source],
        "delta_qwk_correlated_pairs_only": ev.delta_qwk(agreeing), "n_correlated_pairs": len(agreeing),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-null", type=int, default=200)
    parser.add_argument("--test-activations", default=None)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    study, family = Study(args.device, args.test_activations), clinician_family()
    reference, target = study.sae(0), study.sae(args.seed)
    ev_ref, ev = study.evaluator(reference), study.evaluator(target)
    cosine = decoder_cosine(reference, target)
    correlation = activation_correlation(reference, target, study.train[0])
    energy = study.train_codes(reference).mean(0).numpy()
    null = random_families(family, energy, args.n_null, seed=11)
    varied = varied_families(energy, len(family), args.n_null, seed=12)
    varied_reference = np.array([ev_ref.delta_qwk(f) for f in varied])

    rules = {}
    for name, match in matching_rules(cosine, correlation).items():
        latents = match(family)
        after = ev.predict(latents)
        moved = transition_matrix(ev.baseline[True], after)
        transferred = np.array([ev.delta_qwk(match(f)) for f in varied])
        rules[name] = {
            "latents": latents, "n": len(latents),
            **against_null(ev.delta_qwk(latents), [ev.delta_qwk(match(f)) for f in null]),
            "delta_qwk_reconstruction": ev.delta_qwk(latents, restore_error=False),
            "transitions": moved, "changed": int((after != ev.baseline[True]).sum()),
            "kl0_to_kl1": int(moved[0, 1]), "predictions_after": after,
            "benchmark": {"spearman": spearmanr(varied_reference, transferred).statistic,
                          "mean_absolute_error": np.abs(varied_reference - transferred).mean(),
                          "transferred": transferred.round(5)},
        }
        r = rules[name]
        print(f"seed {args.seed} {name:22s} n={r['n']:3d} dQWK {r['delta_qwk']:+.4f} p={r['p']:.3f} "
              f"KL0>1 {r['kl0_to_kl1']}/{r['changed']} rho {r['benchmark']['spearman']:.2f} "
              f"MAE {r['benchmark']['mean_absolute_error']:.4f}", flush=True)

    family_ix = np.array(family)
    write_result(args.name or f"matching_seed{args.seed}", {
        "seed": args.seed, "role": "exploratory",
        "test_activations": study.test_path.name, "threshold": DEFAULT_THRESHOLD,
        "reference_delta_qwk": ev_ref.delta_qwk(family), "labels": ev.labels,
        "predictions_before": ev.baseline[True],
        "similarity": {"median_best_cosine": np.median(cosine[family_ix].max(1)),
                       "median_best_correlation": np.median(correlation[family_ix].max(1)),
                       "same_best_target": (cosine[family_ix].argmax(1) == correlation[family_ix].argmax(1)).mean()},
        "benchmark_reference": varied_reference.round(5),
        "rules": rules, "hidden_effect": hidden_effect(ev, family, cosine, correlation, energy,
                                       study.train_codes(target).mean(0).numpy()),
    })


if __name__ == "__main__":
    main()
