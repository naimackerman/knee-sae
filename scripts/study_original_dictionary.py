#!/usr/bin/env python3
"""Causal tests of the clinician family inside the dictionary it was annotated in.

Writes results/original_dictionary.json.
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from knee_sae.pooled import boundary_accuracy, margin_attribution, pool, transition_matrix
from knee_sae.study import Study, against_null, bootstrap_delta, clinician_family, random_families, write_result


def necessity(ev, family, controls, restore_error):
    before, after = ev.baseline[restore_error], ev.predict(family, restore_error)
    control_predictions = [ev.predict(c, restore_error) for c in controls]
    gain = lambda p: boundary_accuracy(ev.labels, p) - boundary_accuracy(ev.labels, before)
    control_gain = np.array([gain(p) for p in control_predictions])
    return {
        **against_null(ev.qwk(after) - ev.qwk(before), [ev.qwk(p) - ev.qwk(before) for p in control_predictions]),
        "ci95": bootstrap_delta(ev.labels, before, after),
        "accuracy_change": float((after == ev.labels).mean() - (before == ev.labels).mean()),
        "transitions": transition_matrix(before, after),
        "boundary_accuracy_change": gain(after),
        "boundary_control_mean": control_gain.mean(0), "boundary_control_sd": control_gain.std(0, ddof=1),
        "predictions_before": before, "predictions_after": after,
    }


def sufficiency(ev, family, controls):
    baseline = ev.qwk(ev.baseline[False])
    kept = ev.qwk(ev.predict_keep_only(family))
    random = np.array([ev.qwk(ev.predict_keep_only(c)) for c in controls])
    return {"qwk": kept, "retained": kept / baseline, "random_mean": random.mean(),
            "random_median": np.median(random), "random_sd": random.std(ddof=1),
            "random_max": random.max(), "n_random": len(random)}


def concentration(ev, family, attribution):
    """How much of the effect rests on the latents ranked highest on TRAINING attribution."""
    ranked = np.array(sorted(family, key=lambda i: -attribution[i]))
    return {"ranked_latents": ranked[:10],
            "only_top": {k: ev.delta_qwk(ranked[:k]) for k in (1, 3, 5, 10, 20)},
            "without_top": {k: ev.delta_qwk(ranked[k:]) for k in (1, 3, 5, 10, 20)}}


def auroc_kl01(x_train, y_train, x_test, y_test):
    a, b = y_train <= 1, y_test <= 1
    scaler = StandardScaler().fit(x_train[a])
    model = LogisticRegression(max_iter=3000).fit(scaler.transform(x_train[a]), y_train[a])
    return float(roc_auc_score(y_test[b], model.decision_function(scaler.transform(x_test[b]))))


def probe(ev, x_train, y_train, train_codes, family, controls):
    """Dense linear-probe baseline: remove its directions, and compare KL0/KL1 decoding."""
    scaler = StandardScaler().fit(x_train)
    weights = LogisticRegression(max_iter=3000).fit(scaler.transform(x_train), y_train).coef_ / scaler.scale_
    directions = np.linalg.svd(weights, full_matrices=False)[2].T
    x = ev.activations
    base = ev.qwk(ev.baseline[True])

    def remove(basis):
        basis = torch.as_tensor(np.ascontiguousarray(basis), dtype=torch.float32)
        return ev.qwk(ev.head(x - (x @ basis) @ basis.T).argmax(1).numpy()) - base

    rng = np.random.default_rng(0)
    random = [remove(np.linalg.qr(rng.standard_normal((768, 4)))[0]) for _ in range(100)]
    codes_train, codes_test, y = train_codes.numpy(), ev.codes.numpy(), ev.labels
    subsets = [auroc_kl01(codes_train[:, c], y_train, codes_test[:, c], y) for c in controls[:20]]
    return {
        "delta_qwk_by_rank": {r: remove(directions[:, :r]) for r in (1, 2, 3, 4)},
        "random_rank4_mean": np.mean(random), "random_rank4_sd": np.std(random, ddof=1),
        "auroc_activations": auroc_kl01(x_train, y_train, x.numpy(), y),
        "auroc_family": auroc_kl01(codes_train[:, family], y_train, codes_test[:, family], y),
        "auroc_random_mean": np.mean(subsets), "auroc_random_sd": np.std(subsets, ddof=1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-controls", type=int, default=200)
    parser.add_argument("--test-activations", default=None)
    parser.add_argument("--name", default="original_dictionary")
    args = parser.parse_args()

    study, family = Study(args.device, args.test_activations), clinician_family()
    sae = study.sae(0)
    ev = study.evaluator(sae)
    train_codes = study.train_codes(sae)
    energy = train_codes.mean(0).numpy()
    controls = random_families(family, energy, args.n_controls, seed=0)
    reconstruction = train_codes @ ev.decoder.T + sae.decoder.bias.cpu()
    attribution = margin_attribution(ev, train_codes, reconstruction, 0)
    labels = torch.as_tensor(ev.labels)
    loss = {k: float(F.cross_entropy(study.head(h), labels)) for k, h in
            (("original", ev.activations), ("reconstruction", ev.reconstruction))}
    substituted = ev.predict_mean_substituted(family, energy)
    write_result(args.name, {
        "test_activations": study.test_path.name, "n_test": len(labels), "family_size": len(family),
        "active_latents": int((energy > 0).sum()), "labels": ev.labels,
        "fidelity": {"qwk_original": ev.qwk(ev.baseline[True]), "qwk_reconstruction": ev.qwk(ev.baseline[False]),
                     "cross_entropy": loss, "ratio": loss["original"] / loss["reconstruction"]},
        "necessity": {"reconstruction": necessity(ev, family, controls, False),
                      "error_restored": necessity(ev, family, controls, True)},
        "mean_substitution": {"delta_qwk": ev.qwk(substituted) - ev.qwk(ev.baseline[False])},
        "sufficiency": sufficiency(ev, family, controls),
        "concentration": concentration(ev, family, attribution),
        "probe": probe(ev, pool(study.train[0]).numpy(), study.train[1], train_codes, family, controls),
    })


if __name__ == "__main__":
    main()
