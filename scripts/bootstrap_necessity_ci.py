#!/usr/bin/env python3
"""Paired bootstrap 95% CI for the single-baseline joint-space necessity ablation.

Reads one per-example ablation JSON (produced by evaluate_feature_ablation.py
with --save-per-example) and computes the paired image-level bootstrap CI for
the QWK and accuracy deltas of ``modified_sae_reconstruction`` minus
``sae_reconstruction``. This is the single-baseline replacement for the
directory-globbing bootstrap_stage4_control_ablation.py, run against the one
canonical test-split file.

Example
-------
python scripts/bootstrap_necessity_ci.py \
    --results outputs/ci_predictions/js_ablation_test_with_predictions.json \
    --output outputs/ci_predictions/necessity_ci.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from knee_sae.metrics import quadratic_weighted_kappa


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--bootstrap-samples", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20260630)
    p.add_argument("--ci", type=float, default=0.95)
    return p.parse_args()


def deltas(t: np.ndarray, base: np.ndarray, mod: np.ndarray) -> tuple[float, float]:
    bq = quadratic_weighted_kappa(t, base)
    mq = quadratic_weighted_kappa(t, mod)
    qd = float("nan") if (bq is None or mq is None) else float(mq - bq)
    ad = float((t == mod).mean() - (t == base).mean())
    return qd, ad


def load_pairs(d: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, float | None, float | None]:
    """Return (targets, baseline_preds, ablated_preds, base_qwk, ablated_qwk).

    Accepts two schemas:
    1. evaluate_feature_ablation.py --save-per-example:
       d["sae_reconstruction"]["per_example"] / d["modified_sae_reconstruction"]["per_example"]
    2. run_causal_validation.py battery (single-run consolidation):
       d["baseline"]["per_example"] / d["necessity"]["metrics"]["per_example"]
    """
    if "sae_reconstruction" in d and "modified_sae_reconstruction" in d:
        b = d["sae_reconstruction"]
        m = d["modified_sae_reconstruction"]
        return (
            np.asarray(b["per_example"]["targets"], dtype=np.int64),
            np.asarray(b["per_example"]["predictions"], dtype=np.int64),
            np.asarray(m["per_example"]["predictions"], dtype=np.int64),
            b.get("qwk"), m.get("qwk"),
        )
    if "baseline" in d and "necessity" in d:
        b = d["baseline"]
        m = d["necessity"]["metrics"]
        return (
            np.asarray(b["per_example"]["targets"], dtype=np.int64),
            np.asarray(b["per_example"]["predictions"], dtype=np.int64),
            np.asarray(m["per_example"]["predictions"], dtype=np.int64),
            b.get("qwk"), m.get("qwk"),
        )
    raise KeyError("Unrecognized per-example schema in results JSON.")


def main() -> None:
    a = parse_args()
    d = json.loads(a.results.read_text())
    t, base, mod, base_qwk, ablated_qwk = load_pairs(d)
    assert t.shape == base.shape == mod.shape, (t.shape, base.shape, mod.shape)
    n = int(t.shape[0])

    pq, pa = deltas(t, base, mod)
    rng = np.random.default_rng(a.seed)
    qs, as_ = [], []
    for _ in range(a.bootstrap_samples):
        idx = rng.integers(0, n, size=n)
        qd, ad = deltas(t[idx], base[idx], mod[idx])
        if np.isfinite(qd):
            qs.append(qd)
        as_.append(ad)
    qa = np.asarray(qs)
    aa = np.asarray(as_)
    alpha = (1.0 - a.ci) / 2.0
    out = {
        "n_images": n,
        "bootstrap_samples": a.bootstrap_samples,
        "ci_level": a.ci,
        "seed": a.seed,
        "sae_recon_qwk": base_qwk,
        "ablated_qwk": ablated_qwk,
        "qwk_delta": pq,
        "qwk_ci_low": float(np.quantile(qa, alpha)),
        "qwk_ci_high": float(np.quantile(qa, 1.0 - alpha)),
        "qwk_p_ge_zero": float((qa >= 0.0).mean()),
        "accuracy_delta": pa,
        "accuracy_ci_low": float(np.quantile(aa, alpha)),
        "accuracy_ci_high": float(np.quantile(aa, 1.0 - alpha)),
        "accuracy_p_ge_zero": float((aa >= 0.0).mean()),
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
