#!/usr/bin/env python3
"""Summarize Stage 4 val/test semantic and matched-control ablations."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("outputs/research_runs/cuda_stage4_cached_new/feature_ablation_stage4_val_test_controls"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/research_runs/top512_annotation_analysis"),
    )
    return parser.parse_args()


def read_result(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "path": str(path),
        "qwk_delta_vs_sae": data.get("qwk_delta_vs_sae_reconstruction"),
        "loss_delta_vs_sae": data.get("loss_delta_vs_sae_reconstruction"),
        "accuracy_delta_vs_sae": data.get("accuracy_delta_vs_sae_reconstruction"),
        "sae_qwk": data["sae_reconstruction"].get("qwk"),
        "ablated_qwk": data["modified_sae_reconstruction"].get("qwk"),
        "sae_accuracy": data["sae_reconstruction"].get("accuracy"),
        "ablated_accuracy": data["modified_sae_reconstruction"].get("accuracy"),
        "n_features": len(data.get("feature_ids", [])),
    }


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


def format_float(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.6f}"


def main() -> None:
    args = parse_args()
    rows: list[dict] = []
    for path in sorted(args.results_dir.glob("*.json")):
        meta = parse_name(path)
        if meta is None:
            continue
        rows.append({**meta, **read_result(path)})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / "stage4_val_test_controls_raw_summary.csv"
    fieldnames = [
        "kind",
        "split",
        "group",
        "subset",
        "repeat",
        "n_features",
        "qwk_delta_vs_sae",
        "loss_delta_vs_sae",
        "accuracy_delta_vs_sae",
        "sae_qwk",
        "ablated_qwk",
        "sae_accuracy",
        "ablated_accuracy",
        "path",
    ]
    with raw_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["split"], row["group"], row["subset"])].append(row)

    aggregate_rows: list[dict] = []
    for (split, group, subset), items in sorted(grouped.items()):
        qwk = [float(item["qwk_delta_vs_sae"]) for item in items if item["qwk_delta_vs_sae"] is not None]
        loss = [float(item["loss_delta_vs_sae"]) for item in items if item["loss_delta_vs_sae"] is not None]
        acc = [float(item["accuracy_delta_vs_sae"]) for item in items if item["accuracy_delta_vs_sae"] is not None]
        aggregate_rows.append(
            {
                "split": split,
                "group": group,
                "subset": subset,
                "runs": len(items),
                "n_features": items[0]["n_features"] if items else "",
                "mean_qwk_delta_vs_sae": mean(qwk) if qwk else None,
                "sd_qwk_delta_vs_sae": pstdev(qwk) if len(qwk) > 1 else 0.0,
                "mean_loss_delta_vs_sae": mean(loss) if loss else None,
                "sd_loss_delta_vs_sae": pstdev(loss) if len(loss) > 1 else 0.0,
                "mean_accuracy_delta_vs_sae": mean(acc) if acc else None,
                "sd_accuracy_delta_vs_sae": pstdev(acc) if len(acc) > 1 else 0.0,
            }
        )

    aggregate_path = args.output_dir / "stage4_val_test_controls_aggregate_summary.csv"
    agg_fields = [
        "split",
        "group",
        "subset",
        "runs",
        "n_features",
        "mean_qwk_delta_vs_sae",
        "sd_qwk_delta_vs_sae",
        "mean_loss_delta_vs_sae",
        "sd_loss_delta_vs_sae",
        "mean_accuracy_delta_vs_sae",
        "sd_accuracy_delta_vs_sae",
    ]
    with aggregate_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=agg_fields)
        writer.writeheader()
        writer.writerows(aggregate_rows)

    random_lookup = {
        (row["split"], row["subset"]): row
        for row in aggregate_rows
        if row["group"] == "random_control"
    }
    lines = ["# Stage 4 Val/Test Controls Summary", ""]
    lines.append("Metric: `modified_sae_reconstruction - sae_reconstruction`.")
    lines.append("")
    for split in ["val", "test"]:
        lines.append(f"## {split}")
        lines.append("")
        lines.append(
            "| group | subset | n | runs | delta QWK | random mean delta QWK | excess QWK drop vs random | delta loss | delta accuracy |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in aggregate_rows:
            if row["split"] != split or row["group"] == "random_control":
                continue
            random_row = random_lookup.get((split, row["subset"]))
            random_qwk = random_row["mean_qwk_delta_vs_sae"] if random_row else None
            excess = None
            if random_qwk is not None and row["mean_qwk_delta_vs_sae"] is not None:
                excess = row["mean_qwk_delta_vs_sae"] - random_qwk
            lines.append(
                "| {group} | {subset} | {n_features} | {runs} | {qwk} | {rqwk} | {excess} | {loss} | {acc} |".format(
                    group=row["group"],
                    subset=row["subset"],
                    n_features=row["n_features"],
                    runs=row["runs"],
                    qwk=format_float(row["mean_qwk_delta_vs_sae"]),
                    rqwk=format_float(random_qwk),
                    excess=format_float(excess),
                    loss=format_float(row["mean_loss_delta_vs_sae"]),
                    acc=format_float(row["mean_accuracy_delta_vs_sae"]),
                )
            )
        lines.append("")
        lines.append("Random controls:")
        lines.append("")
        lines.append("| subset | n | runs | mean delta QWK | sd delta QWK | mean delta loss | mean delta accuracy |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for row in aggregate_rows:
            if row["split"] == split and row["group"] == "random_control":
                lines.append(
                    "| {subset} | {n_features} | {runs} | {qwk} | {sdqwk} | {loss} | {acc} |".format(
                        subset=row["subset"],
                        n_features=row["n_features"],
                        runs=row["runs"],
                        qwk=format_float(row["mean_qwk_delta_vs_sae"]),
                        sdqwk=format_float(row["sd_qwk_delta_vs_sae"]),
                        loss=format_float(row["mean_loss_delta_vs_sae"]),
                        acc=format_float(row["mean_accuracy_delta_vs_sae"]),
                    )
                )
        lines.append("")

    md_path = args.output_dir / "stage4_val_test_controls_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(raw_path)
    print(aggregate_path)
    print(md_path)


if __name__ == "__main__":
    main()
