#!/usr/bin/env python3
"""Compare every number reported in the paper with the stored result files.

Needs only the files in results/ (no GPU, model or images). Exits with status 1
if a stored result does not round to the reported value.
"""

import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def collect() -> list[tuple[str, str, float, float, int]]:
    """Rows of (source file, quantity, stored value, reported value, decimals)."""
    rows = []

    def add(source, quantity, stored, reported, decimals):
        rows.append((source, quantity, float(stored), reported, decimals))

    src = "predictions/causal_validation_test.json"
    run = load(src)
    before, after = (np.array(run[k]["per_example"]["predictions"]) if k == "baseline"
                     else np.array(run[k]["metrics"]["per_example"]["predictions"]) for k in ("baseline", "necessity"))
    add(src, "family ablation, change in QWK", run["necessity"]["delta"], -0.0560, 4)
    add(src, "matched controls, mean", run["control"]["control_mean"], -0.0004, 4)
    add(src, "matched controls, SD", run["control"]["control_sd"], 0.0024, 4)
    add(src, "keep-only family, QWK", run["sufficiency"]["keep_target_qwk"], 0.707, 3)
    add(src, "mean substitution, change in QWK", run["counterfactual"]["delta"], -0.0186, 4)
    add(src, "changed predictions", (before != after).sum(), 447, 0)
    for a, b, n in ((0, 1, 354), (1, 2, 50), (3, 2, 35), (2, 1, 8)):
        add(src, f"changed from KL{a} to KL{b}", ((before == a) & (after == b)).sum(), n, 0)

    src = "predictions/necessity_ci_test.json"
    ci = load(src)
    add(src, "95% CI, lower", ci["qwk_ci_low"], -0.0688, 4)
    add(src, "95% CI, upper", ci["qwk_ci_high"], -0.0432, 4)

    src = "seed_replication/seed_replication.json"
    replication = load(src)
    for entry, delta, cosine in zip(replication["per_seed"], (0.0041, -0.0037, -0.0008), (0.454, 0.471, 0.469)):
        add(src, f"seed {entry['seed']}, cosine matching, change in QWK", entry["delta_qwk"], delta, 4)
        add(src, f"seed {entry['seed']}, median best cosine", entry["match"]["cos_median"], cosine, 3)
    add(src, "seeds 1-3, cosine matching, mean", replication["summary"]["delta_mean"], -0.0001, 4)

    src = "mechanism_checks/mechanism_checks_n10.json"
    checks = load(src)
    add(src, "family ablation, error restored", checks["per_seed"]["0"]["clinician"]["delta_error_restored"], -0.0602, 4)
    for seed, recon, restored in ((0, -0.0307, -0.0401), (1, -0.0237, -0.0339), (2, -0.0168, -0.0163), (3, -0.0493, -0.0421)):
        entry = checks["per_seed"][str(seed)]["attribution"]
        add(src, f"seed {seed}, attribution set", entry["delta_recon"], recon, 4)
        add(src, f"seed {seed}, attribution set, error restored", entry["delta_error_restored"], restored, 4)
    pairs = [p["mean_cos2"] for p in checks["attribution_principal_angles"]["pairs"].values()]
    add(src, "attribution subspace overlap, minimum", min(pairs), 0.52, 2)
    add(src, "attribution subspace overlap, maximum", max(pairs), 0.54, 2)

    for seed, delta, n, cosine, p in ((1, -0.053, 57, -0.001, 0.54), (2, -0.054, 59, -0.006, 0.17), (3, -0.052, 59, -0.002, 0.28)):
        src = f"matching_seed{seed}.json"
        same_inputs = load(src)["rules"]["cosine"]
        add(src, f"seed {seed}, cosine matching, same inputs", same_inputs["delta_qwk"], cosine, 3)
        add(src, f"seed {seed}, cosine matching, p", same_inputs["p"], p, 2)
        rule = load(src)["rules"]["activation_threshold"]
        add(src, f"seed {seed}, activation matching (r >= 0.7)", rule["delta_qwk"], delta, 3)
        add(src, f"seed {seed}, activation matching, p", rule["p"], 0.005, 3)
        add(src, f"seed {seed}, matched latents", rule["n"], n, 0)

    src = "grade_boundaries.json"
    shares = [entry["share_at_boundary"][0] for d in load(src)["dictionaries"].values()
              for m in ("KL1/KL2", "KL2/KL3") for entry in (d["margins"][m][k] for k in ("reconstruction", "error_restored"))]
    add(src, "other-margin sets, KL0/KL1 share, minimum", min(shares), 0.64, 2)
    add(src, "other-margin sets, KL0/KL1 share, maximum", max(shares), 0.84, 2)

    src = "original_dictionary.json"
    original = load(src)
    add(src, "shared inputs, family ablation", original["necessity"]["reconstruction"]["delta_qwk"], -0.062, 3)
    add(src, "shared inputs, error restored", original["necessity"]["error_restored"]["delta_qwk"], -0.058, 3)
    add(src, "without the three top-ranked latents", original["concentration"]["without_top"]["3"], -0.009, 3)

    add(src, "keep-only, 200 random sets, mean QWK", original["sufficiency"]["random_mean"], 0.06, 2)
    add(src, "keep-only, 200 random sets, maximum QWK", original["sufficiency"]["random_max"], 0.35, 2)

    src = "probe_baseline/probe_baseline_r3.json"
    sweep = {r["rank"]: r["delta_qwk"] for r in load(src)["probe_subspace_sweep"]}
    add(src, "probe, rank 3 removed", sweep[3], -0.0597, 4)
    add(src, "probe, rank 4 removed", sweep[4], -0.0944, 4)
    src = "probe_baseline/probe_decoding_tokenwise.json"
    add(src, "family AUROC, KL0 vs KL1", load(src)["encoded_then_pooled"]["sae_joint_space"]["auroc"], 0.789, 3)
    add("spatial_reid.json", "spatial centrality AUROC", load("spatial_reid.json")["auroc"], 0.75, 2)
    add("energy_match_ks.json", "control energy match, KS p", load("energy_match_ks.json")["p"], 0.19, 2)
    return rows


def main() -> int:
    failed = 0
    for source, quantity, stored, reported, decimals in collect():
        ok = abs(stored - reported) <= 0.5 * 10**-decimals + 1e-9
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {quantity:48s} {stored:+10.4f}  reported {reported:+.{decimals}f}  {source}")
    print(f"\n{failed} mismatches")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
