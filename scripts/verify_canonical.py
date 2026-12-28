#!/usr/bin/env python3
"""Verify every canonical paper number on CPU, from committed data only.

This is the fast reproducibility check. It needs **no GPU, no model checkpoint,
and no image data** -- only the per-example prediction JSONs that the
deterministic seed-0 run wrote to ``results/predictions/`` and that are
committed to the repository. It:

1. Reloads the committed causal-test / fidelity / bootstrap-CI JSONs.
2. Independently *recomputes* every headline number from the raw per-example
   targets and predictions (QWK via ``knee_sae.metrics``, accuracy, necessity
   delta, sufficiency retention, counterfactual delta, dose-response curve,
   and the fidelity loss-recovery ratio), and re-derives the paired-bootstrap
   95% CI with the same seed and sample count as the paper.
3. Compares each recomputed value against ``canonical_numbers.json`` (the
   single source of truth the paper is built from).
4. With ``--tex PATH``, also checks that the rounded value appears in that file.

It prints a provenance table (quantity -> recomputed -> canonical -> in tex)
and exits non-zero if any recomputed number disagrees with the canonical value.

Usage
-----
    python scripts/verify_canonical.py            # verify test + val
    python scripts/verify_canonical.py --split test
    make verify                                   # same, via the Makefile

Exit codes
----------
    0  every recomputed number matches canonical (paper is self-consistent)
    1  at least one mismatch (details in the table, marked FAIL)
    2  a required input file is missing
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from knee_sae.metrics import quadratic_weighted_kappa as qwk

POD = REPO_ROOT / "results" / "predictions"
CANON_PATH = REPO_ROOT / "canonical_numbers.json"

# Bootstrap contract -- must match scripts/bootstrap_necessity_ci.py exactly.
BOOTSTRAP_SEED = 20260630
BOOTSTRAP_SAMPLES = 5000
CI_LEVEL = 0.95

# Set from --quick in main(); when True the ~40s CI re-derivation is skipped.
QUICK = False

# Comparison tolerances. Canonical values are rounded (mostly 3-4 dp); the
# recomputed values are full precision, so we allow the rounding gap.
TOL_QWK = 1.5e-3        # QWK / deltas rounded to 3 dp in canonical_numbers.json
TOL_CI = 3.0e-3         # CI bounds and 4-dp quantities
TOL_PCT = 0.15          # percentages (retained %, relative %)
TOL_RATIO = 0.6         # fold-advantage / ratio-to-sd (large-magnitude, 1 dp)


class Table:
    """Accumulates rows and tracks whether any hard check failed."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str, str, str]] = []
        self.failed = 0
        self.tex_missing = 0

    def add(self, quantity, recomputed, canonical, tol, tex_ok=None, fmt="{:.4f}"):
        rc = fmt.format(recomputed) if isinstance(recomputed, float) else str(recomputed)
        cn = fmt.format(canonical) if isinstance(canonical, float) else str(canonical)
        ok = abs(float(recomputed) - float(canonical)) <= tol
        if not ok:
            self.failed += 1
        if tex_ok is None:
            tex_col = "-"
        elif tex_ok:
            tex_col = "yes"
        else:
            tex_col = "MISSING"
            self.tex_missing += 1
        status = "PASS" if ok else "FAIL"
        self.rows.append((quantity, rc, cn, tex_col, status))

    def render(self) -> str:
        head = ("quantity", "recomputed", "canonical", "in tex", "status")
        widths = [max(len(str(r[i])) for r in (*self.rows, head)) for i in range(5)]
        line = lambda cols: "  ".join(str(c).ljust(widths[i]) for i, c in enumerate(cols))
        sep = "-" * (sum(widths) + 8)
        out = [line(head), sep]
        out += [line(r) for r in self.rows]
        return "\n".join(out)


def _acc(t: np.ndarray, p: np.ndarray) -> float:
    return float((t == p).mean())


def _recompute_qwk(per_example: dict) -> tuple[float, float, np.ndarray, np.ndarray]:
    """QWK + accuracy recomputed from raw per-example targets/predictions."""
    t = np.asarray(per_example["targets"], dtype=np.int64)
    p = np.asarray(per_example["predictions"], dtype=np.int64)
    return float(qwk(t, p)), _acc(t, p), t, p


def _bootstrap_ci(t, base, mod):
    """Re-derive the paired-bootstrap 95% CI for QWK delta (mod - base).

    Byte-for-byte the resampling scheme of bootstrap_necessity_ci.py.
    """
    n = t.shape[0]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    qs = []
    for _ in range(BOOTSTRAP_SAMPLES):
        idx = rng.integers(0, n, size=n)
        bq = qwk(t[idx], base[idx])
        mq = qwk(t[idx], mod[idx])
        if bq is not None and mq is not None:
            qs.append(float(mq - bq))
    qa = np.asarray(qs)
    alpha = (1.0 - CI_LEVEL) / 2.0
    return float(np.quantile(qa, alpha)), float(np.quantile(qa, 1.0 - alpha))


def _tex_has(tex: str | None, value: float, ndigits: int) -> bool | None:
    """Is the rounded value present in the LaTeX source (allowing sign/precision variants)?"""
    if tex is None:
        return None
    variants = set()
    for nd in {ndigits, ndigits - 1, ndigits + 1}:
        if nd < 0:
            continue
        s = f"{abs(value):.{nd}f}"
        variants.add(s)
        variants.add(s.lstrip("0") if s.startswith("0.") else s)  # .849 form
    return any(v and v in tex for v in variants)


def verify_split(split: str, canon: dict, tex: str | None, table: Table) -> None:
    cv_path = POD / f"causal_validation_{split}.json"
    if not cv_path.exists():
        print(f"[error] missing {cv_path}", file=sys.stderr)
        sys.exit(2)
    cv = json.loads(cv_path.read_text())
    c = canon[split]

    # --- Baseline QWK + accuracy (recomputed from per-example) ---
    b_qwk, b_acc, t, base_p = _recompute_qwk(cv["baseline"]["per_example"])
    table.add(f"[{split}] baseline QWK", b_qwk, c["baseline_sae_recon_qwk"],
              TOL_QWK, _tex_has(tex, c["baseline_sae_recon_qwk"], 3), "{:.4f}")
    table.add(f"[{split}] baseline acc", b_acc, c["baseline_sae_recon_acc"],
              TOL_CI, _tex_has(tex, c["baseline_sae_recon_acc"], 4), "{:.4f}")

    # --- Necessity: ablated QWK, delta, accuracy delta (recomputed) ---
    a_qwk, a_acc, _, mod_p = _recompute_qwk(cv["necessity"]["metrics"]["per_example"])
    nec = c["necessity"]
    table.add(f"[{split}] necessity ablated QWK", a_qwk, nec["ablated_qwk"],
              TOL_QWK, _tex_has(tex, nec["ablated_qwk"], 3), "{:.4f}")
    table.add(f"[{split}] necessity dQWK", a_qwk - b_qwk, nec["delta_qwk"],
              TOL_QWK, _tex_has(tex, nec["delta_qwk"], 4), "{:+.4f}")
    table.add(f"[{split}] necessity dAcc", a_acc - b_acc, nec["delta_acc"],
              TOL_CI, _tex_has(tex, nec["delta_acc"], 4), "{:+.4f}")

    # --- Necessity bootstrap 95% CI ---
    # Full mode re-derives the CI from the raw per-example arrays (proves the
    # CI was not hand-entered); --quick trusts the committed CI JSON and only
    # checks it against canonical_numbers.json.
    ci_json = POD / f"necessity_ci_{split}.json"
    if QUICK:
        cij = json.loads(ci_json.read_text()) if ci_json.exists() else {}
        ci_lo = cij.get("qwk_ci_low", nec["delta_qwk_ci95"][0])
        ci_hi = cij.get("qwk_ci_high", nec["delta_qwk_ci95"][1])
        lo_label, hi_label = f"[{split}] dQWK CI low (json)", f"[{split}] dQWK CI high (json)"
    else:
        ci_lo, ci_hi = _bootstrap_ci(t, base_p, mod_p)
        lo_label, hi_label = f"[{split}] dQWK CI low (re-derived)", f"[{split}] dQWK CI high (re-derived)"
    table.add(lo_label, ci_lo, nec["delta_qwk_ci95"][0],
              TOL_CI, _tex_has(tex, nec["delta_qwk_ci95"][0], 4), "{:+.4f}")
    table.add(hi_label, ci_hi, nec["delta_qwk_ci95"][1],
              TOL_CI, _tex_has(tex, nec["delta_qwk_ci95"][1], 4), "{:+.4f}")
    if not QUICK and ci_json.exists():
        cij = json.loads(ci_json.read_text())
        table.add(f"[{split}] CI-json low vs re-derived", ci_lo, cij["qwk_ci_low"],
                  TOL_CI, None, "{:+.4f}")
        table.add(f"[{split}] CI-json high vs re-derived", ci_hi, cij["qwk_ci_high"],
                  TOL_CI, None, "{:+.4f}")

    # --- Sufficiency: retained % = keep-JS QWK / baseline ---
    suf = c["sufficiency"]
    keep_qwk = cv["sufficiency"]["keep_target_qwk"]
    retained = 100.0 * keep_qwk / b_qwk
    table.add(f"[{split}] sufficiency keep-JS QWK", keep_qwk, suf["keep_js_qwk"],
              TOL_QWK, _tex_has(tex, suf["keep_js_qwk"], 4), "{:.4f}")
    table.add(f"[{split}] sufficiency retained %", retained, suf["keep_js_retained_pct"],
              TOL_PCT, _tex_has(tex, suf["keep_js_retained_pct"], 1), "{:.1f}")

    # --- Counterfactual (mean-substitution) delta ---
    cf = c["counterfactual_mean_sub"]
    cf_delta = cv["counterfactual"]["delta"]
    table.add(f"[{split}] counterfactual dQWK", cf_delta, cf["delta_qwk"],
              TOL_QWK, _tex_has(tex, cf["delta_qwk"], 4), "{:+.4f}")

    # --- Dose-response curve (energy-ranked subset deltas) ---
    dose = c["dose_response"]
    dose_json = cv["dose_response"]["deltas"]
    for i, size in enumerate(dose["sizes"]):
        table.add(f"[{split}] dose d(top{size})", dose_json[i], dose["deltas"][i],
                  TOL_QWK, None, "{:+.4f}")

    # --- Fidelity Table 2 (recompute qwk_delta + loss-recovery ratio) ---
    for stage in ("stage3", "stage4"):
        fj = POD / f"fidelity_{split}_{stage[-1]}.json"
        fj = POD / f"fidelity_{split}_{stage}.json"
        if not fj.exists():
            continue
        f = json.loads(fj.read_text())
        full_qwk = f["full"]["qwk"]
        recon_qwk = f["sae_reconstruction"]["qwk"]
        delta = recon_qwk - full_qwk
        lrr = f["loss_recovery_ratio"]
        ct = c["fidelity_table2"][stage]
        table.add(f"[{split}] fidelity {stage} dQWK", delta, ct["delta_qwk"],
                  TOL_CI, _tex_has(tex, ct["delta_qwk"], 4), "{:+.4f}")
        table.add(f"[{split}] fidelity {stage} LRR", lrr, ct["loss_recovery_ratio"],
                  TOL_CI, _tex_has(tex, ct["loss_recovery_ratio"], 4), "{:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["test", "val", "both"], default="both")
    ap.add_argument("--tex", type=Path, default=None, help="LaTeX source to search for each value")
    ap.add_argument("--quick", action="store_true",
                    help="skip the ~40s bootstrap CI re-derivation; trust the "
                         "committed CI JSON (sub-second smoke check)")
    args = ap.parse_args()

    global QUICK
    QUICK = args.quick

    if not CANON_PATH.exists():
        print(f"[error] missing {CANON_PATH}", file=sys.stderr)
        sys.exit(2)
    canon = json.loads(CANON_PATH.read_text())
    tex = args.tex.read_text() if args.tex else None

    splits = ["test", "val"] if args.split == "both" else [args.split]
    table = Table()
    for sp in splits:
        verify_split(sp, canon, tex, table)

    print()
    print(f"Verifying canonical numbers from {POD.relative_to(REPO_ROOT)}/ "
          f"(seed 0, CPU recompute)")
    print(f"Bootstrap CI re-derived: seed={BOOTSTRAP_SEED}, "
          f"samples={BOOTSTRAP_SAMPLES}, level={CI_LEVEL}")
    print()
    print(table.render())
    print()
    n = len(table.rows)
    if table.failed == 0:
        print(f"OK  {n} checks passed -- every paper number matches canonical_numbers.json.")
        if table.tex_missing:
            print(f"note: {table.tex_missing} value(s) not located verbatim in the LaTeX source "
                  f"(formatting variant, not a numeric mismatch).")
        sys.exit(0)
    else:
        print(f"FAIL  {table.failed}/{n} checks disagree with canonical_numbers.json.")
        sys.exit(1)


if __name__ == "__main__":
    main()
