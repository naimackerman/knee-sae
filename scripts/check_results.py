#!/usr/bin/env python3
"""Compare every number reported in the paper with the stored result files.

Also checks the superseded attribution results, which were selected on KL0 images only.

Needs only the files in results/ (no GPU, model or images). Exits with status 1
if a stored result does not round to the reported value.
"""

import json
from itertools import chain
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
# Experiment behind each result file: (title, command that reruns it).
EXPERIMENTS = {
    "predictions/": ("Necessity, sufficiency, behavioral signature, reconstruction (Fig. 3)", "make reproduce"),
    "label_groups": ("Other label groups of the annotated latents",
                     "python scripts/evaluate_feature_ablation.py --feature-ids <ids>"),
    "seed_replication/seed_replication": ("Decoder cosine matching in the retrained SAEs (Table I)", "make seeds"),
    "seed_replication/denovo": ("Sets chosen only for central activation", "make spatial"),
    "attribution_all_grades": ("Attribution sets and higher boundaries (Table I)", "make attribution"),
    "expected_grade": ("Sets selected by attribution to the expected grade", "make attribution"),
    "mechanism_checks/": ("Error-restored family effect; superseded attribution sets (KL0 images only)", "make mechanism"),
    "subspace/": ("Subspace overlap of the clinician family", "make mechanism"),
    "attribution/": ("Superseded attribution sets (KL0 images only)", "make attribution-kl0"),
    "matching_seed": ("Matching rules under identical conditions (Table II)", "make matching"),
    "original_dictionary": ("200 random sets and few-latent check on shared inputs", "make matching"),
    "grade_boundaries": ("Superseded KL1/KL2 and KL2/KL3 sets (KL0 images only)", "make attribution-kl0"),
    "probe_baseline/": ("Supervised probe", "make probe"),
    "spatial_reid": ("Spatial centrality score (Fig. 2 caption)", "make spatial"),
    "energy_match_ks": ("Energy match of the control sets", "make spatial"),
}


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
    baseline = run["baseline"]["qwk"]
    add(src, "baseline QWK", baseline, 0.849, 3)
    add(src, "QWK after family ablation", baseline + run["necessity"]["delta"], 0.793, 3)
    add(src, "family ablation, change in accuracy", run["necessity"]["accuracy_delta"], -0.111, 3)
    add(src, "family effect / control SD", run["control"]["ratio_to_sd"], 23, 0)
    add(src, "keep-only family, QWK", run["sufficiency"]["keep_target_qwk"], 0.707, 3)
    add(src, "keep-only family, % of baseline", 100 * run["sufficiency"]["keep_target_retained"], 83.3, 1)
    add(src, "keep-only, 5 random sets, mean QWK", run["sufficiency"]["keep_random_mean_qwk"], 0.0023, 4)
    add(src, "keep-only, 5 random sets, SD", run["sufficiency"]["keep_random_sd_qwk"], 0.0029, 4)
    add(src, "mean substitution / control SD", abs(run["counterfactual"]["delta"]) / run["control"]["control_sd"], 7.8, 1)
    add(src, "mean substitution, change in QWK", run["counterfactual"]["delta"], -0.0186, 4)
    add(src, "changed predictions", (before != after).sum(), 447, 0)
    for a, b, n in ((0, 1, 354), (1, 2, 50), (3, 2, 35), (2, 1, 8)):
        add(src, f"changed from KL{a} to KL{b}", ((before == a) & (after == b)).sum(), n, 0)
    for grade, n_before, n_after in ((0, 652, 298), (1, 398, 710)):
        add(src, f"KL{grade} predictions before ablation", (before == grade).sum(), n_before, 0)
        add(src, f"KL{grade} predictions after ablation", (after == grade).sum(), n_after, 0)
    add(src, "changed predictions, %", 100 * (before != after).mean(), 27.0, 1)
    add(src, "largest change, in grades", np.abs(before - after).max(), 1, 0)
    for grade, n in enumerate((639, 296, 447, 223, 51)):
        add(src, f"test images with KL{grade}", run["baseline"]["target_counts"][grade], n, 0)

    src = "predictions/fidelity_test_stage4.json"
    fidelity = load(src)
    add(src, "QWK, original activations", fidelity["full"]["qwk"], 0.8511, 4)
    add(src, "QWK, SAE reconstruction", fidelity["sae_reconstruction"]["qwk"], 0.8493, 4)
    add(src, "QWK lost by reconstruction", fidelity["full"]["qwk"] - fidelity["sae_reconstruction"]["qwk"], 0.0017, 4)
    add(src, "cross-entropy ratio", fidelity["loss_recovery_ratio"], 0.9926, 4)

    src = "predictions/necessity_ci_test.json"
    ci = load(src)
    add(src, "95% CI, lower", ci["qwk_ci_low"], -0.0688, 4)
    add(src, "95% CI, upper", ci["qwk_ci_high"], -0.0432, 4)

    src = "seed_replication/seed_replication.json"
    replication = load(src)
    for entry, delta, cosine in zip(replication["per_seed"], (0.0041, -0.0037, -0.0008), (0.454, 0.471, 0.469)):
        add(src, f"seed {entry['seed']}, cosine matching, change in QWK", entry["delta_qwk"], delta, 4)
        add(src, f"seed {entry['seed']}, median best cosine", entry["match"]["cos_median"], cosine, 3)
    for entry, ratio, unique in zip(replication["per_seed"], (1.9, 1.6, 0.3), (99, 98, 99)):
        add(src, f"seed {entry['seed']}, cosine matching / control SD", entry["ratio_to_control_sd"], ratio, 1)
        add(src, f"seed {entry['seed']}, unique targets", entry["match"]["n_matched_unique"], unique, 0)
    add(src, "seeds 1-3, cosine matching, mean", replication["summary"]["delta_mean"], -0.0001, 4)
    add(src, "seeds 1-3, cosine matching, SD", replication["summary"]["delta_sd"], 0.0039, 4)
    add(src, "seeds 1-3, mean of the median cosines", replication["summary"]["cos_median_mean"], 0.465, 3)
    base = [entry["baseline_qwk"] for entry in replication["per_seed"]]
    add(src, "retrained SAEs, reconstruction QWK, minimum", min(base), 0.847, 3)
    add(src, "retrained SAEs, reconstruction QWK, maximum", max(base), 0.849, 3)

    src = "subspace/principal_angles.json"
    angles = load(src)["per_seed"].values()
    for name, values, low, high, decimals in (
            ("family subspace overlap", [a["mean_cos2"] for a in angles], 0.41, 0.42, 2),
            ("random-set subspace overlap", [a["selection_null"]["mean"] for a in angles], 0.28, 0.29, 2),
            ("family subspace overlap, z", [a["selection_null"]["z"] for a in angles], 9, 13, 0)):
        add(src, f"{name}, minimum", min(values), low, decimals)
        add(src, f"{name}, maximum", max(values), high, decimals)

    src = "mechanism_checks/mechanism_checks_n10.json"
    checks = load(src)
    add(src, "family ablation, error restored", checks["per_seed"]["0"]["clinician"]["delta_error_restored"], -0.0602, 4)
    for seed, recon, restored in ((0, -0.0307, -0.0401), (1, -0.0237, -0.0339), (2, -0.0168, -0.0163), (3, -0.0493, -0.0421)):
        entry = checks["per_seed"][str(seed)]["attribution"]
        add(src, f"seed {seed}, attribution set", entry["delta_recon"], recon, 4)
        add(src, f"seed {seed}, attribution set, error restored", entry["delta_error_restored"], restored, 4)
    controls = checks["per_seed"]["0"]["controls_error_restored"]
    add(src, "error-restored controls, mean", controls["mean"], -0.0008, 4)
    add(src, "error-restored controls, SD", controls["sd"], 0.0014, 4)
    add(src, "family effect, error restored / control SD",
        checks["per_seed"]["0"]["clinician"]["ratio_error_restored_to_control_sd"], 43, 0)
    for seed, ratio, decimals, share, share_restored in ((0, 28, 0, 71, 74), (1, 11, 0, 68, 67), (2, 3.7, 1, 65, 63), (3, 21, 0, 79, 78)):
        entry = checks["per_seed"][str(seed)]["attribution"]
        add(src, f"seed {seed}, attribution set / control SD", entry["ratio_error_restored_to_control_sd"], ratio, decimals)
        add(src, f"seed {seed}, attribution set, % KL0 to KL1", 100 * entry["transition_recon"]["kl0_to_kl1_share"], share, 0)
        add(src, f"seed {seed}, % KL0 to KL1, error restored",
            100 * entry["transition_error_restored"]["kl0_to_kl1_share"], share_restored, 0)
    for mode, value in (("delta_recon", -0.0299), ("delta_error_restored", -0.0308)):
        add(src, f"seeds 1-3, attribution sets, mean {mode}",
            np.mean([checks["per_seed"][s]["attribution"][mode] for s in "123"]), value, 4)
    add(src, "attribution sets, most changes of 2+ grades", max(
        v["attribution"][mode]["n_moved_ge2"] for v in checks["per_seed"].values()
        for mode in ("transition_recon", "transition_error_restored")), 6, 0)
    null = [p["null_mean"] for p in checks["attribution_principal_angles"]["pairs"].values()]
    z = [p["z"] for p in checks["attribution_principal_angles"]["pairs"].values()]
    add(src, "random overlap, minimum", min(null), 0.32, 2)
    add(src, "random overlap, maximum", max(null), 0.35, 2)
    add(src, "attribution overlap z, minimum", min(z), 14, 0)
    add(src, "attribution overlap z, maximum", max(z), 21, 0)
    repeats = [checks["full_model_qwk"], *(v["error_restored_identity_qwk"] for v in checks["per_seed"].values())]
    add(src, "variation of QWK within one run", max(repeats) - min(repeats), 0.003, 3)
    pairs = [p["mean_cos2"] for p in checks["attribution_principal_angles"]["pairs"].values()]
    add(src, "attribution subspace overlap, minimum", min(pairs), 0.52, 2)
    add(src, "attribution subspace overlap, maximum", max(pairs), 0.54, 2)

    earlier = load("attribution/attr_seed2.json")["delta_qwk"]
    add("attribution/attr_seed2.json", "seed 2, attribution set, earlier run", earlier, -0.0246, 4)
    add("attribution/attr_seed2.json", "variation of QWK between runs",
        abs(earlier - checks["per_seed"]["2"]["attribution"]["delta_recon"]), 0.008, 3)
    family = set(load("feature_groups.json")["stage4"]["joint_space_contour"]["feature_ids"])
    shared = family & set(load("attribution/attr_seed0.json")["attribution_family"])
    add("attribution/attr_seed0.json", "family latents in the attribution set", len(shared), 9, 0)

    for seed, argmax, argmax_p, energy, correlation, spared in (
            (1, -0.054, 0.07, 3.3, -0.07, -0.052), (2, -0.055, 0.09, 3.7, 0.17, -0.055), (3, -0.054, 0.02, 3.0, 0.45, -0.052)):
        src = f"matching_seed{seed}.json"
        study = load(src)
        add(src, f"seed {seed}, activation matching, no threshold", study["rules"]["activation"]["delta_qwk"], argmax, 3)
        add(src, f"seed {seed}, activation, no threshold, p", study["rules"]["activation"]["p"], argmax_p, 2)
        hidden = study["hidden_effect"]
        add(src, f"seed {seed}, latent hiding the effect", hidden["reference_latent"], 6138, 0)
        add(src, f"seed {seed}, energy ratio of that pair", hidden["energy_ratio"], energy, 1)
        add(src, f"seed {seed}, activation correlation of that pair", hidden["activation_correlation"], correlation, 2)
        add(src, f"seed {seed}, cosine matching without that latent", hidden["delta_qwk_sparing_one"], spared, 3)
    last = load("matching_seed3.json")["rules"]["activation_threshold"]
    add("matching_seed3.json", "seed 3, KL0 to KL1 changes", last["kl0_to_kl1"], 51, 0)
    add("matching_seed3.json", "seed 3, changed predictions", last["changed"], 333, 0)

    for seed, delta, n, cosine, p in ((1, -0.053, 57, -0.001, 0.54), (2, -0.054, 59, -0.006, 0.17), (3, -0.052, 59, -0.002, 0.28)):
        src = f"matching_seed{seed}.json"
        same_inputs = load(src)["rules"]["cosine"]
        add(src, f"seed {seed}, cosine matching, same inputs", same_inputs["delta_qwk"], cosine, 3)
        add(src, f"seed {seed}, cosine matching, p", same_inputs["p"], p, 2)
        rule = load(src)["rules"]["activation_threshold"]
        add(src, f"seed {seed}, activation matching (r >= 0.7)", rule["delta_qwk"], delta, 3)
        add(src, f"seed {seed}, activation matching, p", rule["p"], 0.005, 3)
        add(src, f"seed {seed}, matched latents", rule["n"], n, 0)

    src = "attribution_all_grades.json"
    study = load(src)
    sets = study["dictionaries"]
    add(src, "training images", study["training_images"], 5778, 0)
    add(src, "family latents in the attribution set", study["clinician_latents_in_kl01_set"], 11, 0)
    for seed, recon, restored, share in ((0, -0.0374, -0.0356, 59), (1, -0.0307, -0.0335, 53),
                                         (2, -0.0218, -0.0274, 40), (3, -0.0211, -0.0250, 70)):
        entry = sets[str(seed)]["all"]["KL0/KL1"]
        add(src, f"seed {seed}, attribution set", entry["reconstruction"]["delta_qwk"], recon, 4)
        add(src, f"seed {seed}, attribution set, error restored", entry["error_restored"]["delta_qwk"], restored, 4)
        add(src, f"seed {seed}, attribution set, % KL0 to KL1", 100 * entry["reconstruction"]["kl0_to_kl1_share"], share, 0)
        add(src, f"seed {seed}, attribution set, largest p",
            max(entry[mode]["p"] for mode in ("reconstruction", "error_restored")), 0.001, 3)
    kl01 = [d["all"]["KL0/KL1"] for d in sets.values()]
    for mode, mean in (("reconstruction", -0.0245), ("error_restored", -0.0287)):
        add(src, f"seeds 1-3, mean, {mode}", np.mean([e[mode]["delta_qwk"] for e in kl01[1:]]), mean, 4)
    restored = [100 * e["error_restored"]["kl0_to_kl1_share"] for e in kl01]
    add(src, "% KL0 to KL1, error restored, minimum", min(restored), 40, 0)
    add(src, "% KL0 to KL1, error restored, maximum", max(restored), 67, 0)
    add(src, "most changes of 2+ grades",
        max(e[m]["moved_two_or_more"] for e in kl01 for m in ("reconstruction", "error_restored")), 2, 0)
    for images, low, high in (("all", 0.53, 0.78), ("neighbors", 0.31, 0.56)):
        other = [d[images][m][k]["share_at_boundary"][0] for d in sets.values()
                 for m in ("KL1/KL2", "KL2/KL3") for k in ("reconstruction", "error_restored")]
        add(src, f"other margins, KL0/KL1 share, {images}, minimum", min(other), low, 2)
        add(src, f"other margins, KL0/KL1 share, {images}, maximum", max(other), high, 2)
    shared = [d["neighbors"][m]["shared_with_kl01"] for d in sets.values() for m in ("KL1/KL2", "KL2/KL3")]
    add(src, "other margins, latents shared, neighbors, minimum", min(shared), 36, 0)
    add(src, "other margins, latents shared, neighbors, maximum", max(shared), 62, 0)
    pairs = study["subspace_overlap"].values()
    for key, low, high, decimals in (("overlap", 0.51, 0.53, 2), ("null_mean", 0.33, 0.35, 2), ("z", 14, 16, 0), ("p", 0.005, 0.005, 3)):
        add(src, f"subspace {key}, minimum", min(p[key] for p in pairs), low, decimals)
        add(src, f"subspace {key}, maximum", max(p[key] for p in pairs), high, decimals)

    src = "expected_grade.json"
    expected = load(src)["dictionaries"].values()
    main_sets = [d["sizes"]["102"]["error_restored"] for d in expected]
    add(src, "largest p", max(e["p"] for e in main_sets), 0.001, 3)
    add(src, "% KL0 to KL1, minimum", min(100 * e["kl0_to_kl1_share"] for e in main_sets), 52, 0)
    add(src, "% KL0 to KL1, maximum", max(100 * e["kl0_to_kl1_share"] for e in main_sets), 73, 0)
    for key, low, high in (("median", 6, 12), ("max", 83, 92)):
        values = [100 * d["random_shift_kl0_to_kl1_share"][key] for d in expected]
        add(src, f"random shifts, % KL0 to KL1, {key}, lowest seed", min(values), low, 0)
        add(src, f"random shifts, % KL0 to KL1, {key}, highest seed", max(values), high, 0)

    src = "grade_boundaries.json"
    shares = [entry["share_at_boundary"][0] for d in load(src)["dictionaries"].values()
              for m in ("KL1/KL2", "KL2/KL3") for entry in (d["margins"][m][k] for k in ("reconstruction", "error_restored"))]
    add(src, "other-margin sets, KL0/KL1 share, minimum", min(shares), 0.64, 2)
    add(src, "other-margin sets, KL0/KL1 share, maximum", max(shares), 0.84, 2)

    overlap = list(chain.from_iterable((d["shared_with_kl01"][m] for m in ("KL1/KL2", "KL2/KL3"))
                                       for d in load(src)["dictionaries"].values()))
    add(src, "latents shared with the KL0/KL1 set, minimum", min(overlap), 56, 0)
    add(src, "latents shared with the KL0/KL1 set, maximum", max(overlap), 76, 0)

    src = "original_dictionary.json"
    original = load(src)
    add(src, "shared inputs, family ablation", original["necessity"]["reconstruction"]["delta_qwk"], -0.062, 3)
    add(src, "shared inputs, error restored", original["necessity"]["error_restored"]["delta_qwk"], -0.058, 3)
    add(src, "without the top-ranked latent", original["concentration"]["without_top"]["1"], -0.006, 3)
    add(src, "top-ranked latent", original["concentration"]["ranked_latents"][0], 5264, 0)
    add(src, "top-ranked latent alone", original["concentration"]["only_top"]["1"], -0.014, 3)
    add(src, "without the three top-ranked latents", original["concentration"]["without_top"]["3"], -0.009, 3)

    active = original["active_latents"]
    add(src, "active latents", active, 5493, 0)
    add(src, "family share of active latents, %", 100 * len(family) / active, 1.9, 1)
    add(src, "chance overlap with the attribution set", len(family) ** 2 / active, 1.9, 1)
    add(src, "keep-only, 200 random sets, median QWK", original["sufficiency"]["random_median"], 0.02, 2)
    add(src, "keep-only, 200 random sets, mean QWK", original["sufficiency"]["random_mean"], 0.06, 2)
    add(src, "keep-only, 200 random sets, maximum QWK", original["sufficiency"]["random_max"], 0.35, 2)

    src = "probe_baseline/probe_baseline_r3.json"
    probe = load(src)
    sweep = {r["rank"]: r["delta_qwk"] for r in probe["probe_subspace_sweep"]}
    add(src, "random rank-4 subspaces, mean", probe["random_subspace_control"]["mean"], -0.0029, 4)
    add(src, "random rank-4 subspaces, SD", probe["random_subspace_control"]["sd"], 0.0031, 4)
    add(src, "probe, rank 3 removed", sweep[3], -0.0597, 4)
    add(src, "probe, rank 4 removed", sweep[4], -0.0944, 4)
    src = "probe_baseline/probe_decoding_tokenwise.json"
    decoding = load(src)
    add(src, "family AUROC, KL0 vs KL1", decoding["encoded_then_pooled"]["sae_joint_space"]["auroc"], 0.789, 3)
    add(src, "all activations AUROC, KL0 vs KL1", decoding["raw_channels"]["auroc"], 0.782, 3)
    add(src, "random sets AUROC, mean", decoding["encoded_then_pooled"]["sae_matched_random"]["auroc_mean"], 0.735, 3)
    add(src, "random sets AUROC, SD", decoding["encoded_then_pooled"]["sae_matched_random"]["auroc_sd"], 0.014, 3)

    src = "label_groups.json"
    groups = load(src)["groups"]
    add(src, "annotated latents", len(set(chain.from_iterable(g["feature_ids"] for g in groups.values()))), 512, 0)
    others = [d for name, g in groups.items() if name != "joint_space_contour" for d in g["delta_qwk_runs"]]
    add(src, "other groups, largest effect stays below 0.01", max(map(abs, others)) < 0.01, 1, 0)

    src = "spatial_reid.json"
    spatial = load(src)
    add(src, "spatial centrality AUROC", spatial["auroc"], 0.61, 2)
    add(src, "central activation, family, %", 100 * spatial["central_weight_js_mean"], 98.2, 1)
    add(src, "central activation, other latents, %", 100 * spatial["central_weight_nonjs_mean"], 81.7, 1)
    add(src, "family tokens within one row of the joint line, %", 100 * spatial["family_tokens_within_one_row"], 96, 0)
    add("seed_replication/denovo_seed0_n10.json", "central-activation set, seed 0",
        load("seed_replication/denovo_seed0_n10.json")["delta_qwk"], 0.0036, 4)
    add("seed_replication/denovo_seed1.json", "central-activation set, seed 1",
        load("seed_replication/denovo_seed1.json")["delta_qwk"], 0.0014, 4)
    add("energy_match_ks.json", "control energy match, KS p", load("energy_match_ks.json")["p"], 0.19, 2)
    return rows


def main() -> int:
    failed = 0
    # Group by experiment, in the order of EXPERIMENTS.
    order = list(EXPERIMENTS)
    rows = sorted(collect(), key=lambda r: next(i for i, k in enumerate(order) if r[0].startswith(k)))
    current = None
    for source, quantity, stored, reported, decimals in rows:
        ok = abs(stored - reported) <= 0.5 * 10**-decimals + 1e-9
        failed += not ok
        title, command = next(v for k, v in EXPERIMENTS.items() if source.startswith(k))
        if title != current:
            print(f"\n{title}   [rerun: {command}]")
            current = title
        print(f"  {'ok  ' if ok else 'FAIL'} {quantity:52s} {stored:+10.4f}  reported {reported:+.{decimals}f}  {source}")
    print(f"\n{len(rows)} values checked, {failed} mismatches")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
