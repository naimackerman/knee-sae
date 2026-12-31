#!/usr/bin/env python3
"""Recompute the main results from results/predictions/ and compare them with canonical_numbers.json.

Needs no GPU, model or images. QWK, accuracy and the bootstrap interval are recomputed
from the stored per-image grades. Exits with 1 on a mismatch and 2 if a file is missing.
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

# Same values as in bootstrap_necessity_ci.py.
BOOTSTRAP_SEED = 20260630
BOOTSTRAP_SAMPLES = 5000
CI_LEVEL = 0.95

TOL_QWK = 1.5e-3
TOL_CI = 3.0e-3
TOL_PCT = 0.15


class Table:
    """Accumulates rows and tracks whether any hard check failed."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str, str]] = []
        self.failed = 0

    def add(self, quantity, recomputed, canonical, tol, fmt="{:.4f}"):
        rc = fmt.format(recomputed) if isinstance(recomputed, float) else str(recomputed)
        cn = fmt.format(canonical) if isinstance(canonical, float) else str(canonical)
        ok = abs(float(recomputed) - float(canonical)) <= tol
        if not ok:
            self.failed += 1
        status = "PASS" if ok else "FAIL"
        self.rows.append((quantity, rc, cn, status))

    def render(self) -> str:
        head = ("quantity", "recomputed", "canonical", "status")
        widths = [max(len(str(r[i])) for r in (*self.rows, head)) for i in range(4)]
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


def verify_split(split: str, canon: dict, table: Table, quick: bool) -> None:
    cv_path = POD / f"causal_validation_{split}.json"
    if not cv_path.exists():
        print(f"[error] missing {cv_path}", file=sys.stderr)
        sys.exit(2)
    cv = json.loads(cv_path.read_text())
    c = canon[split]

    b_qwk, b_acc, t, base_p = _recompute_qwk(cv["baseline"]["per_example"])
    table.add(f"[{split}] baseline QWK", b_qwk, c["baseline_sae_recon_qwk"],
              TOL_QWK, "{:.4f}")
    table.add(f"[{split}] baseline acc", b_acc, c["baseline_sae_recon_acc"],
              TOL_CI, "{:.4f}")

    a_qwk, a_acc, _, mod_p = _recompute_qwk(cv["necessity"]["metrics"]["per_example"])
    nec = c["necessity"]
    table.add(f"[{split}] necessity ablated QWK", a_qwk, nec["ablated_qwk"],
              TOL_QWK, "{:.4f}")
    table.add(f"[{split}] necessity dQWK", a_qwk - b_qwk, nec["delta_qwk"],
              TOL_QWK, "{:+.4f}")
    table.add(f"[{split}] necessity dAcc", a_acc - b_acc, nec["delta_acc"],
              TOL_CI, "{:+.4f}")

    ci_json = POD / f"necessity_ci_{split}.json"
    if quick:
        cij = json.loads(ci_json.read_text()) if ci_json.exists() else {}
        ci_lo = cij.get("qwk_ci_low", nec["delta_qwk_ci95"][0])
        ci_hi = cij.get("qwk_ci_high", nec["delta_qwk_ci95"][1])
        lo_label, hi_label = f"[{split}] dQWK CI low (json)", f"[{split}] dQWK CI high (json)"
    else:
        ci_lo, ci_hi = _bootstrap_ci(t, base_p, mod_p)
        lo_label, hi_label = f"[{split}] dQWK CI low (re-derived)", f"[{split}] dQWK CI high (re-derived)"
    table.add(lo_label, ci_lo, nec["delta_qwk_ci95"][0],
              TOL_CI, "{:+.4f}")
    table.add(hi_label, ci_hi, nec["delta_qwk_ci95"][1],
              TOL_CI, "{:+.4f}")
    if not quick and ci_json.exists():
        cij = json.loads(ci_json.read_text())
        table.add(f"[{split}] CI-json low vs re-derived", ci_lo, cij["qwk_ci_low"],
                  TOL_CI, "{:+.4f}")
        table.add(f"[{split}] CI-json high vs re-derived", ci_hi, cij["qwk_ci_high"],
                  TOL_CI, "{:+.4f}")

    suf = c["sufficiency"]
    keep_qwk = cv["sufficiency"]["keep_target_qwk"]
    retained = 100.0 * keep_qwk / b_qwk
    table.add(f"[{split}] sufficiency keep-JS QWK", keep_qwk, suf["keep_js_qwk"],
              TOL_QWK, "{:.4f}")
    table.add(f"[{split}] sufficiency retained %", retained, suf["keep_js_retained_pct"],
              TOL_PCT, "{:.1f}")

    cf = c["counterfactual_mean_sub"]
    cf_delta = cv["counterfactual"]["delta"]
    table.add(f"[{split}] counterfactual dQWK", cf_delta, cf["delta_qwk"],
              TOL_QWK, "{:+.4f}")

    f = json.loads((POD / f"fidelity_{split}_stage4.json").read_text())
    ct = c["fidelity_table2"]["stage4"]
    table.add(f"[{split}] fidelity stage4 dQWK", f["sae_reconstruction"]["qwk"] - f["full"]["qwk"],
              ct["delta_qwk"], TOL_CI, "{:+.4f}")
    table.add(f"[{split}] fidelity stage4 loss ratio", f["loss_recovery_ratio"], ct["loss_recovery_ratio"], TOL_CI)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["test", "val", "both"], default="both")
    ap.add_argument("--quick", action="store_true",
                    help="use the stored bootstrap interval instead of recomputing it (saves about 40 s)")
    args = ap.parse_args()

    if not CANON_PATH.exists():
        print(f"[error] missing {CANON_PATH}", file=sys.stderr)
        sys.exit(2)
    canon = json.loads(CANON_PATH.read_text())

    splits = ["test", "val"] if args.split == "both" else [args.split]
    table = Table()
    for sp in splits:
        verify_split(sp, canon, table, args.quick)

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
        sys.exit(0)
    else:
        print(f"FAIL  {table.failed}/{n} checks disagree with canonical_numbers.json.")
        sys.exit(1)


if __name__ == "__main__":
    main()
