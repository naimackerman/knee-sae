#!/usr/bin/env python3
"""Create a ranked CSV annotation table from rendered SAE contact sheets."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Path to render_feature_contact_sheets.py manifest.json.")
    parser.add_argument("--output", default=None, help="CSV path. Defaults to feature_annotations_ranked.csv beside the manifest.")
    parser.add_argument("--top-n", type=int, default=None, help="Write only the top N features by max activation.")
    return parser.parse_args()


def load_manifest(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest).expanduser().resolve()
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest = load_manifest(manifest_path)
    output_dir = Path(str(manifest.get("output_dir", manifest_path.parent))).expanduser().resolve()
    records = list(manifest.get("rendered_features", []))
    records.sort(key=lambda record: float(record.get("max_activation", 0.0)), reverse=True)
    if args.top_n is not None:
        records = records[: args.top_n]

    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else manifest_path.parent / "feature_annotations_ranked.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "rank",
        "feature_id",
        "hook_name",
        "max_activation",
        "examples",
        "knee_side_summary",
        "left_examples",
        "right_examples",
        "unknown_side_examples",
        "sheet_path",
        "status",
        "label_hypothesis",
        "anatomy_region",
        "pathology_relevance",
        "artifact_risk",
        "reviewer_notes",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for rank, record in enumerate(records, start=1):
            sheet_path = output_dir / str(record.get("path", ""))
            side_counts = record.get("knee_side_counts") or {}
            writer.writerow(
                {
                    "rank": rank,
                    "feature_id": record.get("feature_id", ""),
                    "hook_name": record.get("hook_name", ""),
                    "max_activation": f"{float(record.get('max_activation', 0.0)):.6f}",
                    "examples": record.get("examples", ""),
                    "knee_side_summary": record.get("knee_side_summary", ""),
                    "left_examples": side_counts.get("left", ""),
                    "right_examples": side_counts.get("right", ""),
                    "unknown_side_examples": side_counts.get("unknown", ""),
                    "sheet_path": str(sheet_path),
                    "status": "unreviewed",
                    "label_hypothesis": "",
                    "anatomy_region": "",
                    "pathology_relevance": "",
                    "artifact_risk": "",
                    "reviewer_notes": "",
                }
            )

    print(f"Wrote {len(records)} rows to {output_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
