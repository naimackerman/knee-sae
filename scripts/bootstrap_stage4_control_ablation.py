#!/usr/bin/env python3
"""Bootstrap confidence intervals for Stage 4 val/test ablation deltas."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from knee_sae.metrics import quadratic_weighted_kappa


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("outputs/research_runs/cuda_stage4_cached_new/feature_ablation_stage4_val_test_controls_with_predictions"),
        help="Directory containing ablation JSONs generated with --save-per-example.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/research_runs/top512_annotation_analysis"),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260630)
    parser.add_argument("--ci", type=float, default=0.95)
    return parser.parse_args()


def parse_name(path: Path) -> dict | None:
    stem = path.stem
    semantic = re.match(r"(?P<split>val|test)_stage4_(?P<group>.+?)_(?P<subset>top\d+|all)_zero$", stem)
    if semantic:
        out = semantic.groupdict()
        out["kind"] = "semantic"
        out["repeat"] = ""
        return out

    random = re.match(
        r"(?P<split>val|test)_stage4_random_control_(?P<subset>top\d+|all)_rep(?P<repeat>\d+)_zero$",
        stem,
    )
    if random:
        out = random.groupdict()
        out["kind"] = "random_control"
        out["group"] = "random_control"
        return out
    return None


def per_example(result: dict, key: str) -> tuple[np.ndarray, np.ndarray]:
    data = result[key].get("per_example")
    if not data:
        raise ValueError(f"{key} does not contain per_example data. Re-run evaluate_feature_ablation.py with --save-per-example.")
    targets = np.asarray(data["targets"], dtype=np.int64)
    predictions = np.asarray(data["predictions"], dtype=np.int64)
    if targets.shape != predictions.shape:
        raise ValueError(f"{key} targets/predictions have mismatched shapes: {targets.shape} vs {predictions.shape}.")
    return targets, predictions


def accuracy(targets: np.ndarray, predictions: np.ndarray) -> float:
    return float((targets == predictions).mean())


def metric_delta(targets: np.ndarray, baseline_predictions: np.ndarray, modified_predictions: np.ndarray) -> tuple[float, float]:
    baseline_qwk = quadratic_weighted_kappa(targets, baseline_predictions)
    modified_qwk = quadratic_weighted_kappa(targets, modified_predictions)
    if baseline_qwk is None or modified_qwk is None:
        qwk_delta = float("nan")
    else:
        qwk_delta = float(modified_qwk - baseline_qwk)
    acc_delta = accuracy(targets, modified_predictions) - accuracy(targets, baseline_predictions)
    return qwk_delta, float(acc_delta)


def bootstrap_delta(
    targets: np.ndarray,
    baseline_predictions: np.ndarray,
    modified_predictions: np.ndarray,
    rng: np.random.Generator,
    n_bootstrap: int,
    ci: float,
) -> dict:
    point_qwk, point_acc = metric_delta(targets, baseline_predictions, modified_predictions)
    n = int(targets.shape[0])
    qwk_samples: list[float] = []
    acc_samples: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        qwk_delta, acc_delta = metric_delta(targets[idx], baseline_predictions[idx], modified_predictions[idx])
        if np.isfinite(qwk_delta):
            qwk_samples.append(qwk_delta)
        acc_samples.append(acc_delta)

    alpha = (1.0 - ci) / 2.0
    qwk_array = np.asarray(qwk_samples, dtype=np.float64)
    acc_array = np.asarray(acc_samples, dtype=np.float64)
    out = {
        "n_images": n,
        "point_qwk_delta_vs_sae": point_qwk,
        "point_accuracy_delta_vs_sae": point_acc,
        "qwk_ci_low": float(np.quantile(qwk_array, alpha)) if qwk_array.size else None,
        "qwk_ci_high": float(np.quantile(qwk_array, 1.0 - alpha)) if qwk_array.size else None,
        "qwk_bootstrap_p_ge_zero": float((qwk_array >= 0.0).mean()) if qwk_array.size else None,
        "accuracy_ci_low": float(np.quantile(acc_array, alpha)),
        "accuracy_ci_high": float(np.quantile(acc_array, 1.0 - alpha)),
        "accuracy_bootstrap_p_ge_zero": float((acc_array >= 0.0).mean()),
        "bootstrap_samples": n_bootstrap,
        "ci_level": ci,
    }
    return out


def read_result(path: Path, rng: np.random.Generator, n_bootstrap: int, ci: float) -> dict:
    result = json.loads(path.read_text(encoding="utf-8"))
    sae_targets, sae_predictions = per_example(result, "sae_reconstruction")
    modified_targets, modified_predictions = per_example(result, "modified_sae_reconstruction")
    if not np.array_equal(sae_targets, modified_targets):
        raise ValueError(f"Target arrays differ between SAE and modified SAE in {path}.")
    metrics = bootstrap_delta(sae_targets, sae_predictions, modified_predictions, rng, n_bootstrap, ci)
    metrics.update(
        {
            "path": str(path),
            "n_features": len(result.get("feature_ids", [])),
            "sae_qwk": result["sae_reconstruction"].get("qwk"),
            "ablated_qwk": result["modified_sae_reconstruction"].get("qwk"),
            "sae_accuracy": result["sae_reconstruction"].get("accuracy"),
            "ablated_accuracy": result["modified_sae_reconstruction"].get("accuracy"),
        }
    )
    return metrics


def fmt(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def ci_text(point: object, low: object, high: object) -> str:
    if point is None or low is None or high is None:
        return ""
    return f"{float(point):.6f} [{float(low):.6f}, {float(high):.6f}]"


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    rows: list[dict] = []
    for path in sorted(args.results_dir.glob("*.json")):
        meta = parse_name(path)
        if meta is None:
            continue
        rows.append({**meta, **read_result(path, rng, args.bootstrap_samples, args.ci)})

    if not rows:
        raise SystemExit(f"No compatible JSON results found under {args.results_dir}.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / "stage4_val_test_controls_bootstrap_ci_raw.csv"
    raw_fields = [
        "kind",
        "split",
        "group",
        "subset",
        "repeat",
        "n_features",
        "n_images",
        "point_qwk_delta_vs_sae",
        "qwk_ci_low",
        "qwk_ci_high",
        "qwk_bootstrap_p_ge_zero",
        "point_accuracy_delta_vs_sae",
        "accuracy_ci_low",
        "accuracy_ci_high",
        "accuracy_bootstrap_p_ge_zero",
        "bootstrap_samples",
        "ci_level",
        "sae_qwk",
        "ablated_qwk",
        "sae_accuracy",
        "ablated_accuracy",
        "path",
    ]
    with raw_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=raw_fields)
        writer.writeheader()
        writer.writerows(rows)

    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["split"], row["group"], row["subset"])].append(row)

    aggregate_rows: list[dict] = []
    for (split, group, subset), items in sorted(grouped.items()):
        qwk_points = [float(item["point_qwk_delta_vs_sae"]) for item in items]
        acc_points = [float(item["point_accuracy_delta_vs_sae"]) for item in items]
        aggregate_rows.append(
            {
                "split": split,
                "group": group,
                "subset": subset,
                "runs": len(items),
                "n_features": items[0]["n_features"],
                "n_images": items[0]["n_images"],
                "mean_qwk_delta_vs_sae": mean(qwk_points),
                "sd_qwk_delta_vs_sae": pstdev(qwk_points) if len(qwk_points) > 1 else 0.0,
                "mean_accuracy_delta_vs_sae": mean(acc_points),
                "sd_accuracy_delta_vs_sae": pstdev(acc_points) if len(acc_points) > 1 else 0.0,
            }
        )

    aggregate_path = args.output_dir / "stage4_val_test_controls_bootstrap_ci_aggregate.csv"
    aggregate_fields = [
        "split",
        "group",
        "subset",
        "runs",
        "n_features",
        "n_images",
        "mean_qwk_delta_vs_sae",
        "sd_qwk_delta_vs_sae",
        "mean_accuracy_delta_vs_sae",
        "sd_accuracy_delta_vs_sae",
    ]
    with aggregate_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=aggregate_fields)
        writer.writeheader()
        writer.writerows(aggregate_rows)

    random_lookup = {
        (row["split"], row["subset"]): row
        for row in aggregate_rows
        if row["group"] == "random_control"
    }
    lines = ["# Stage 4 Val/Test Bootstrap Confidence Intervals", ""]
    lines.append("Metric: paired bootstrap over images for `modified_sae_reconstruction - sae_reconstruction`.")
    lines.append(f"Bootstrap samples: `{args.bootstrap_samples}`. CI level: `{args.ci:.2f}`.")
    lines.append("")
    for split in ["val", "test"]:
        lines.append(f"## {split}")
        lines.append("")
        lines.append(
            "| group | subset | n features | n images | QWK delta [CI] | random mean QWK delta | excess QWK drop vs random | accuracy delta [CI] | p(QWK delta >= 0) |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in rows:
            if row["split"] != split or row["kind"] != "semantic":
                continue
            random_row = random_lookup.get((split, row["subset"]))
            random_qwk = random_row["mean_qwk_delta_vs_sae"] if random_row else None
            excess = None
            if random_qwk is not None:
                excess = float(row["point_qwk_delta_vs_sae"]) - float(random_qwk)
            lines.append(
                "| {group} | {subset} | {n_features} | {n_images} | {qwk_ci} | {random_qwk} | {excess} | {acc_ci} | {p_ge_zero} |".format(
                    group=row["group"],
                    subset=row["subset"],
                    n_features=row["n_features"],
                    n_images=row["n_images"],
                    qwk_ci=ci_text(row["point_qwk_delta_vs_sae"], row["qwk_ci_low"], row["qwk_ci_high"]),
                    random_qwk=fmt(random_qwk),
                    excess=fmt(excess),
                    acc_ci=ci_text(row["point_accuracy_delta_vs_sae"], row["accuracy_ci_low"], row["accuracy_ci_high"]),
                    p_ge_zero=fmt(row["qwk_bootstrap_p_ge_zero"]),
                )
            )
        lines.append("")
        lines.append("Random-control distribution across 10 matched repeats:")
        lines.append("")
        lines.append("| subset | n features | runs | mean QWK delta | sd QWK delta | mean accuracy delta | sd accuracy delta |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for row in aggregate_rows:
            if row["split"] == split and row["group"] == "random_control":
                lines.append(
                    "| {subset} | {n_features} | {runs} | {qwk} | {sdqwk} | {acc} | {sdacc} |".format(
                        subset=row["subset"],
                        n_features=row["n_features"],
                        runs=row["runs"],
                        qwk=fmt(row["mean_qwk_delta_vs_sae"]),
                        sdqwk=fmt(row["sd_qwk_delta_vs_sae"]),
                        acc=fmt(row["mean_accuracy_delta_vs_sae"]),
                        sdacc=fmt(row["sd_accuracy_delta_vs_sae"]),
                    )
                )
        lines.append("")

    md_path = args.output_dir / "stage4_val_test_controls_bootstrap_ci_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(raw_path)
    print(aggregate_path)
    print(md_path)


if __name__ == "__main__":
    main()
