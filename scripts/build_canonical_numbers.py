#!/usr/bin/env python3
"""Regenerate canonical_numbers.json from the committed per-example JSONs.

``canonical_numbers.json`` is the single source of truth the paper is
built from. This script derives every value in it from the deterministic
seed-0 outputs in ``results/predictions/`` -- the causal-test JSONs, the
bootstrap-CI JSONs, and the fidelity JSONs -- so the file is a *derived*
artifact rather than a hand-maintained one. Running it then running
``verify_canonical.py`` is the full round trip: raw predictions -> canonical
numbers -> checked against canonical + main.tex.

Rounding matches the paper's reporting precision (4 dp for QWK/deltas,
1 dp for percentages and large ratios). Because JSON drops trailing zeros,
``0.8490`` serialises as ``0.849``; that is the same number.

Usage
-----
    python scripts/build_canonical_numbers.py                  # -> canonical_numbers.json
    python scripts/build_canonical_numbers.py --output /tmp/c.json --check
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
POD = REPO_ROOT / "results" / "predictions"

R4, R2, R1 = 4, 2, 1


def _load(name: str) -> dict:
    return json.loads((POD / name).read_text())


def build_split(split: str) -> dict:
    cv = _load(f"causal_validation_{split}.json")
    ci = _load(f"necessity_ci_{split}.json")
    f3 = _load(f"fidelity_{split}_stage3.json")
    f4 = _load(f"fidelity_{split}_stage4.json")

    base = cv["baseline"]
    nec = cv["necessity"]
    ctl = cv["control"]
    suf = cv["sufficiency"]
    cf = cv["counterfactual"]
    dose = cv["dose_response"]

    def r(x, nd):
        return round(float(x), nd)

    return {
        "n_images": int(base["n"]),
        "baseline_sae_recon_qwk": r(base["qwk"], R4),
        "baseline_sae_recon_acc": r(base["accuracy"], R4),
        "necessity": {
            "ablated_qwk": r(nec["ablated"], R4),
            "delta_qwk": r(nec["delta"], R4),
            "relative_pct": r(nec["relative_pct"], R1),
            "delta_qwk_ci95": [r(ci["qwk_ci_low"], R4), r(ci["qwk_ci_high"], R4)],
            "delta_acc": r(nec["accuracy_delta"], R4),
            "delta_acc_ci95": [r(ci["accuracy_ci_low"], R4), r(ci["accuracy_ci_high"], R4)],
            "p_ge_zero": r(ci["qwk_p_ge_zero"], R4),
            "vs_recon_ratio": r(nec["vs_recon"]["ratio"], R1),
            "recon_gap": r(nec["vs_recon"]["recon_gap"], R4),
            "bootstrap_samples": int(ci["bootstrap_samples"]),
            "bootstrap_seed": int(ci["seed"]),
            "ci_level": float(ci["ci_level"]),
        },
        "control": {
            "n_control": int(ctl["n_control"]),
            "mean_delta": r(ctl["control_mean"], R4),
            "sd_delta": r(ctl["control_sd"], R4),
            "min": r(ctl["control_min"], R4),
            "max": r(ctl["control_max"], R4),
            "ratio_to_sd": r(ctl["ratio_to_sd"], R1),
            "ratio_to_mean": r(ctl["ratio_to_mean"], R1),
        },
        "sufficiency": {
            "keep_js_qwk": r(suf["keep_target_qwk"], R4),
            "keep_js_retained_pct": r(100.0 * suf["keep_target_retained"], R1),
            "keep_random_mean_qwk": r(suf["keep_random_mean_qwk"], R4),
            "keep_random_retained_pct": r(100.0 * suf["keep_random_retained"], R2),
            "keep_random_sd_qwk": r(suf["keep_random_sd_qwk"], R4),
            "fold_advantage": r(suf["fold_advantage"], R1),
        },
        "counterfactual_mean_sub": {
            "ablated_qwk": r(cf["ablated"], R4),
            "delta_qwk": r(cf["delta"], R4),
            "relative_pct": r(cf["relative_pct"], R1),
            "ratio_to_control_sd": r(cf["ratio_to_control_sd"], R1),
        },
        "dose_response": {
            "label": dose["label"],
            "sizes": list(dose["sizes"]),
            "deltas": [r(d, R4) for d in dose["deltas"]],
            "control_band": r(dose["control_band"], R4),
        },
        "fidelity_table2": {
            "stage3": {
                "full_qwk": r(f3["full"]["qwk"], R4),
                "recon_qwk": r(f3["sae_reconstruction"]["qwk"], R4),
                "delta_qwk": r(f3["qwk_delta"], R4),
                "loss_recovery_ratio": r(f3["loss_recovery_ratio"], R4),
            },
            "stage4": {
                "full_qwk": r(f4["full"]["qwk"], R4),
                "recon_qwk": r(f4["sae_reconstruction"]["qwk"], R4),
                "delta_qwk": r(f4["qwk_delta"], R4),
                "loss_recovery_ratio": r(f4["loss_recovery_ratio"], R4),
            },
        },
    }


def build(meta_from: dict | None) -> dict:
    # Preserve the human-authored _meta block if an existing file is passed in;
    # only refresh the generated timestamp.
    meta = dict(meta_from) if meta_from else {}
    meta.setdefault("description",
                    "Canonical numbers for knee-sae paper. ALL values trace to "
                    "ONE deterministic GPU run (seed 0).")
    meta["generated"] = datetime.now().isoformat(timespec="seconds")
    meta.setdefault("sources",
                    "results/predictions/ (published CUDA run, seed 0, "
                    "CUBLAS_WORKSPACE_CONFIG=:4096:8, torch.use_deterministic_algorithms)")
    return {"_meta": meta, "test": build_split("test"), "val": build_split("val")}


def _canon_no_meta(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "_meta"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, default=REPO_ROOT / "canonical_numbers.json")
    ap.add_argument("--check", action="store_true",
                    help="do not write; compare regenerated numbers against the "
                         "existing file and exit non-zero on any difference")
    args = ap.parse_args()

    existing = json.loads(args.output.read_text()) if args.output.exists() else None
    meta_from = existing.get("_meta") if existing else None
    rebuilt = build(meta_from)

    if args.check:
        if existing is None:
            print(f"[error] {args.output} does not exist; nothing to check against")
            raise SystemExit(2)
        a = _canon_no_meta(existing)
        b = _canon_no_meta(rebuilt)
        if a == b:
            print(f"OK  regenerated numbers match {args.output.name} exactly (ignoring _meta).")
            raise SystemExit(0)
        # Report the first few differing leaf paths.
        diffs = []

        def walk(pa, x, y):
            if isinstance(x, dict) and isinstance(y, dict):
                for k in x.keys() | y.keys():
                    walk(pa + [k], x.get(k), y.get(k))
            elif x != y:
                diffs.append(f"  {'.'.join(map(str, pa))}: existing={x!r} rebuilt={y!r}")

        walk([], a, b)
        print(f"DIFF  {len(diffs)} field(s) differ between {args.output.name} and rebuild:")
        print("\n".join(diffs[:40]))
        raise SystemExit(1)

    args.output.write_text(json.dumps(rebuilt, indent=2) + "\n")
    print(f"wrote {args.output} (test + val, derived from {POD.relative_to(REPO_ROOT)}/)")


if __name__ == "__main__":
    main()
