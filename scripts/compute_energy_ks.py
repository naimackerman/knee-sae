#!/usr/bin/env python3
"""Kolmogorov-Smirnov check that the energy-matched controls match the family.

Reports the D and p quoted in the paper. Pools the ten control
sets into one sample and tests it against the 102 joint-space latents' activation
energy (``mean_mag_all``). Needs only numpy and two committed artifacts, so it
runs on CPU in under a second.

    python scripts/compute_energy_ks.py
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def ks_2samp(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Two-sample KS statistic with the asymptotic Kolmogorov p-value."""
    a, b = np.sort(a), np.sort(b)
    n1, n2 = len(a), len(b)
    allv = np.concatenate([a, b])
    d = float(np.max(np.abs(np.searchsorted(a, allv, "right") / n1
                            - np.searchsorted(b, allv, "right") / n2)))
    en = math.sqrt(n1 * n2 / (n1 + n2))
    lam = (en + 0.12 + 0.11 / en) * d
    p = 2.0 * sum((-1) ** (k - 1) * math.exp(-2.0 * k * k * lam * lam)
                  for k in range(1, 101))
    return d, min(max(p, 0.0), 1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--latent-stats", default=str(REPO_ROOT / "results" / "latent_stats.npz"))
    ap.add_argument("--battery", default=str(REPO_ROOT / "results" / "predictions" / "causal_validation_test.json"))
    ap.add_argument("--output", default=str(REPO_ROOT / "results" / "energy_match_ks.json"))
    a = ap.parse_args()

    energy = np.load(a.latent_stats)["mean_mag_all"]
    battery = json.loads(Path(a.battery).read_text())
    family = np.asarray(battery["meta"]["family_ids"], int)
    controls = [np.asarray(s, int) for s in battery["control"]["control_sets"]]

    pooled = np.concatenate([energy[c] for c in controls])
    d, p = ks_2samp(energy[family], pooled)
    per_set = [ks_2samp(energy[family], energy[c]) for c in controls]

    out = {
        "test": "two-sample Kolmogorov-Smirnov, family vs pooled controls",
        "n_family": int(len(family)),
        "n_control_sets": len(controls),
        "n_pooled_control_latents": int(len(pooled)),
        "D": round(d, 4),
        "p": round(p, 4),
        "per_control_set": [{"D": round(x, 4), "p": round(y, 4)} for x, y in per_set],
    }
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(out, indent=2))
    print(f"family (n={len(family)}) vs pooled controls (n={len(pooled)}): "
          f"D={d:.4f}, p={p:.4f}")
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
