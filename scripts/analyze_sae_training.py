#!/usr/bin/env python3
"""Analyze SAE training logs and flag dense or slow runs."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", default=None, help="Path to sae_runs/<hook>_x*/metrics.jsonl.")
    parser.add_argument("--checkpoint", default=None, help="Optional latest.pt/best.pt checkpoint path.")
    parser.add_argument("--run-dir", default=None, help="Research run dir; used with --hook.")
    parser.add_argument("--hook", default="stage3")
    parser.add_argument("--expansion-factor", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--started-hours-ago", type=float, default=None, help="Fallback ETA when old logs lack timing.")
    parser.add_argument("--max-active-fraction", type=float, default=0.20)
    parser.add_argument("--target-active-fraction", type=float, default=0.05)
    parser.add_argument("--recent-window", type=int, default=20)
    parser.add_argument("--write-report", default=None)
    return parser.parse_args()


def resolve_metrics_path(args: argparse.Namespace) -> Path:
    if args.metrics:
        return Path(args.metrics).expanduser().resolve()
    if not args.run_dir:
        raise ValueError("Provide --metrics or --run-dir.")
    return (
        Path(args.run_dir).expanduser().resolve()
        / "sae_runs"
        / f"{args.hook}_x{args.expansion_factor}"
        / "metrics.jsonl"
    )


def resolve_checkpoint_path(args: argparse.Namespace, metrics_path: Path) -> Path | None:
    if args.checkpoint:
        path = Path(args.checkpoint).expanduser().resolve()
        return path if path.exists() else None
    for name in ("latest.pt", "best.pt"):
        path = metrics_path.parent / name
        if path.exists():
            return path
    return None


def load_metrics(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Bad JSON on {path}:{line_no}: {exc}") from exc
    return rows


def load_checkpoint_metadata(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg = checkpoint.get("config", {})
    sae_cfg = cfg.get("sae", {}) if isinstance(cfg, dict) else {}
    return {
        "checkpoint": str(path),
        "input_dim": checkpoint.get("input_dim"),
        "latent_dim": checkpoint.get("latent_dim"),
        "expansion_factor": checkpoint.get("expansion_factor"),
        "optimizer_step": checkpoint.get("optimizer_step"),
        "l1_coefficient": sae_cfg.get("l1_coefficient"),
        "configured_max_steps": sae_cfg.get("max_steps"),
        "configured_max_tokens": sae_cfg.get("max_tokens"),
    }


def finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def pct(value: float | None) -> str:
    if value is None:
        return "unknown"
    return f"{100.0 * value:.1f}%"


def fmt(value: Any, digits: int = 4) -> str:
    number = finite_float(value)
    if number is None:
        return "unknown"
    return f"{number:.{digits}f}"


def estimate_timing(rows: list[dict[str, Any]], latest: dict[str, Any], args: argparse.Namespace, max_steps: int | None) -> dict[str, Any]:
    step = int(latest["step"])
    steps_per_hour = finite_float(latest.get("steps_per_hour"))
    elapsed_seconds = finite_float(latest.get("elapsed_seconds"))
    source = "log"

    if steps_per_hour is None and args.started_hours_ago and args.started_hours_ago > 0:
        steps_per_hour = step / args.started_hours_ago
        elapsed_seconds = args.started_hours_ago * 3600.0
        source = "started-hours-ago"

    eta_hours = None
    if steps_per_hour and max_steps:
        eta_hours = max(0, max_steps - step) / steps_per_hour

    return {
        "timing_source": source if steps_per_hour else "unavailable",
        "elapsed_hours": None if elapsed_seconds is None else elapsed_seconds / 3600.0,
        "steps_per_hour": steps_per_hour,
        "eta_hours": eta_hours,
    }


def recent_slope(rows: list[dict[str, Any]], key: str, window: int) -> float | None:
    if len(rows) < 2:
        return None
    recent = rows[-min(window, len(rows)):]
    first = finite_float(recent[0].get(key))
    last = finite_float(recent[-1].get(key))
    first_step = finite_float(recent[0].get("step"))
    last_step = finite_float(recent[-1].get("step"))
    if None in (first, last, first_step, last_step) or last_step == first_step:
        return None
    return (last - first) / (last_step - first_step)


def build_summary(args: argparse.Namespace, metrics_path: Path, checkpoint_path: Path | None) -> dict[str, Any]:
    rows = load_metrics(metrics_path)
    checkpoint_meta = load_checkpoint_metadata(checkpoint_path)
    if not rows:
        return {
            "metrics_path": str(metrics_path),
            "checkpoint_metadata": checkpoint_meta,
            "rows": 0,
            "latest": {},
            "best_reconstruction": {},
            "latent_dim": checkpoint_meta.get("latent_dim"),
            "active_fraction": None,
            "active_features": None,
            "l1_penalty": None,
            "recent_reconstruction_slope_per_step": None,
            "timing_source": "unavailable",
            "elapsed_hours": None,
            "steps_per_hour": None,
            "eta_hours": None,
            "recommendations": [
                "No metric rows were found. This can happen when max_steps is lower than log_every_steps. "
                "Rerun with sae.log_every_steps=1 for smoke/debug runs."
            ],
        }
    latest = rows[-1]
    best_recon_row = min(rows, key=lambda row: float(row.get("reconstruction_loss", float("inf"))))

    latent_dim = latest.get("latent_dim") or checkpoint_meta.get("latent_dim")
    active_fraction = latest.get("active_fraction")
    if active_fraction is None and latent_dim:
        active_fraction = float(latest["l0"]) / float(latent_dim)

    max_steps = args.max_steps or checkpoint_meta.get("configured_max_steps")
    if max_steps is not None:
        max_steps = int(max_steps)

    timing = estimate_timing(rows, latest, args, max_steps)
    slope = recent_slope(rows, "reconstruction_loss", args.recent_window)
    latest_recon = finite_float(latest.get("reconstruction_loss"))
    best_recon = finite_float(best_recon_row.get("reconstruction_loss"))
    latest_l1_penalty = latest.get("l1_penalty")
    if latest_l1_penalty is None:
        l1_coeff = latest.get("l1_coefficient") or checkpoint_meta.get("l1_coefficient")
        if l1_coeff is not None:
            latest_l1_penalty = float(l1_coeff) * float(latest.get("l1_loss", 0.0))

    recommendations = []
    if active_fraction is not None and active_fraction > args.max_active_fraction:
        recommendations.append(
            "Stop or checkpoint this run for reconstruction only; it is too dense for interpretability. "
            "Rerun a short sweep with higher sae.l1_coefficient values such as 0.01, 0.03, and 0.1, "
            "or use sae.top_k=64/128 to directly cap active latents."
        )
    elif active_fraction is not None and active_fraction > args.target_active_fraction:
        recommendations.append(
            "This is moderately dense. Continue only if loss recovery is the priority; for feature discovery, try a higher L1 coefficient or sae.top_k."
        )
    elif active_fraction is not None:
        recommendations.append("Sparsity is in a better range; judge the run by reconstruction loss and downstream recovery.")

    if latest_recon is not None and best_recon is not None and latest_recon > best_recon * 1.8:
        recommendations.append("Recent reconstruction loss is much worse than best; training may be unstable. Consider lower learning_rate.")
    if slope is not None and abs(slope) < 1.0e-5:
        recommendations.append("Recent reconstruction improvement is nearly flat; more steps may have limited value.")
    if timing.get("eta_hours") is not None and timing["eta_hours"] > 24:
        recommendations.append("ETA is over 24 hours on this machine. Prefer short local sweeps and move full runs to CUDA.")

    if not recommendations:
        recommendations.append("Run looks usable; continue until the planned step count or until validation/loss recovery stops improving.")

    return {
        "metrics_path": str(metrics_path),
        "checkpoint_metadata": checkpoint_meta,
        "rows": len(rows),
        "latest": latest,
        "best_reconstruction": best_recon_row,
        "latent_dim": latent_dim,
        "active_fraction": active_fraction,
        "active_features": latest.get("l0"),
        "l1_penalty": latest_l1_penalty,
        "recent_reconstruction_slope_per_step": slope,
        **timing,
        "recommendations": recommendations,
    }


def print_summary(summary: dict[str, Any]) -> None:
    latest = summary["latest"]
    best = summary["best_reconstruction"]
    print(f"Metrics: {summary['metrics_path']}")
    print(f"Rows: {summary['rows']}")
    print(f"Latest step: {latest.get('step')}")
    print(f"Reconstruction loss: latest={fmt(latest.get('reconstruction_loss'))}, best={fmt(best.get('reconstruction_loss'))} at step {best.get('step')}")
    print(f"Total loss: {fmt(latest.get('loss'))}")
    print(f"L1 loss: {fmt(latest.get('l1_loss'))}")
    print(f"L1 penalty contribution: {fmt(summary.get('l1_penalty'))}")
    print(f"Active latents l0: {fmt(summary.get('active_features'), 1)} / {summary.get('latent_dim')} ({pct(summary.get('active_fraction'))})")
    print(f"Timing source: {summary.get('timing_source')}")
    print(f"Elapsed hours: {fmt(summary.get('elapsed_hours'), 2)}")
    print(f"Steps/hour: {fmt(summary.get('steps_per_hour'), 1)}")
    print(f"ETA hours: {fmt(summary.get('eta_hours'), 2)}")
    print("\nRecommendation:")
    for item in summary["recommendations"]:
        print(f"- {item}")


def main() -> None:
    args = parse_args()
    metrics_path = resolve_metrics_path(args)
    checkpoint_path = resolve_checkpoint_path(args, metrics_path)
    summary = build_summary(args, metrics_path, checkpoint_path)
    print_summary(summary)
    if args.write_report:
        output_path = Path(args.write_report).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote report: {output_path}")


if __name__ == "__main__":
    main()
