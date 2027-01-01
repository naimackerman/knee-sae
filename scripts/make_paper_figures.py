#!/usr/bin/env python3
"""Draw Fig. 2 (exemplars) and Fig. 3 (grade transitions) from the result files.

Each figure is saved as PNG and PDF.

    python scripts/make_paper_figures.py --only transition
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle


REPO_ROOT = Path(__file__).resolve().parent.parent

EXEMPLAR_JSONL = "outputs/exemplars/stage4_top16.jsonl"
FEATURE_GROUPS = "results/feature_groups.json"
ENERGY_NPZ = "results/latent_stats.npz"
IMAGE_ROOT = "kneexrai-fork/KneeXrayData/ClsKLData/kneeKL224_jsn_crop"

CAUSAL_TEST = "results/predictions/causal_validation_test.json"

STAGE = "stage4"
FAMILY = "joint_space_contour"

GRID_W = 7
IMAGE_PX = 224
PATCH_SCALE = 1.0      # patch side in token widths
INSET_SCALE = 2.0      # inset field of view in patch widths
INSET_FRAC = 0.42      # inset size as a fraction of the panel

# Fig. 2 shows, for each grade, the strongest family activations on the joint line row,
# with each patient used once and each latent at most twice.
JOINT_ROW = 3
MAX_PANELS_PER_LATENT = 2
N_EXEMPLAR_PANELS = 4

C_FAMILY = "#c0392b"
C_TEXT = "#1a1a1a"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 200,
            "savefig.dpi": 400,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,  # IEEE rejects Type 3 fonts
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.6,
            "axes.edgecolor": "#333333",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": C_TEXT,
            "text.color": C_TEXT,
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "lines.linewidth": 1.2,
            "legend.frameon": False,
        }
    )


def save_figure(fig: plt.Figure, out_dir: Path, name: str) -> list[Path]:
    png, pdf = out_dir / f"{name}.png", out_dir / f"{name}.pdf"
    fig.savefig(png)
    fig.savefig(pdf, metadata={"CreationDate": None})
    plt.close(fig)
    return [png, pdf]


def load_json(root: Path, rel: str) -> dict:
    path = root / rel
    if not path.exists():
        raise SystemExit(f"missing required input: {path}")
    with path.open() as fh:
        return json.load(fh)


def family_ids(root: Path) -> list[int]:
    groups = load_json(root, FEATURE_GROUPS)
    return [int(x) for x in groups[STAGE][FAMILY]["feature_ids"]]


def family_energy_order(root: Path) -> tuple[list[int], np.ndarray]:
    """Family latent ids sorted by activation energy, descending."""
    ids = family_ids(root)
    energy = np.load(root / ENERGY_NPZ)["mean_mag_all"]
    order = sorted(ids, key=lambda i: float(energy[i]), reverse=True)
    return order, energy


def load_exemplar_records(root: Path, wanted: set[int]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    with (root / EXEMPLAR_JSONL).open() as fh:
        for line in fh:
            rec = json.loads(line)
            fid = int(rec["feature_id"])
            if fid in wanted:
                out[fid] = rec["examples"]
    return out


def patient_of(image_id: str) -> str:
    """Patient id behind a knee id (the id without its L or R suffix)."""
    s = str(image_id)
    return s[:-1] if s[-1] in "LR" else s


def family_token_pool(root: Path) -> dict[int, list[tuple[float, int, dict]]]:
    """Strongest tokens of the family latents, grouped by the grade of the knee."""
    fam = set(family_ids(root))
    pool: dict[int, list[tuple[float, int, dict]]] = {g: [] for g in range(5)}
    for fid, examples in load_exemplar_records(root, fam).items():
        for ex in examples:
            pool[int(ex["kl_label"])].append(
                (float(ex["activation_value"]), fid, ex)
            )
    return pool


def select_grade_rows(root: Path) -> list[tuple[int, list[tuple[int, dict]]]]:
    """[(grade, [(latent, example), ...]), ...] for KL0 to KL4."""
    pool = family_token_pool(root)
    rows = []
    for grade in range(5):
        candidates = sorted(
            (t for t in pool[grade] if int(t[2]["grid_y"]) == JOINT_ROW),
            key=lambda t: -t[0],
        )
        patients: set[str] = set()
        per_latent: dict[int, int] = {}
        panels: list[tuple[int, dict]] = []
        for _, fid, ex in candidates:
            pat = patient_of(ex["image_id"])
            if pat in patients or per_latent.get(fid, 0) >= MAX_PANELS_PER_LATENT:
                continue
            patients.add(pat)
            per_latent[fid] = per_latent.get(fid, 0) + 1
            panels.append((fid, ex))
            if len(panels) == N_EXEMPLAR_PANELS:
                break
        if len(panels) < N_EXEMPLAR_PANELS:
            raise SystemExit(
                f"KL{grade}: only {len(panels)} panels satisfy the exemplar rule"
            )
        rows.append((grade, panels))
    return rows


def local_image_path(root: Path, cached_path: str) -> Path:
    """The exemplar file stores the path on the machine that wrote it."""
    marker = "kneeKL224_jsn_crop/"
    if marker not in cached_path:
        raise SystemExit(f"unrecognized exemplar image path: {cached_path}")
    return root / IMAGE_ROOT / cached_path.split(marker, 1)[1]


def token_box(ex: dict) -> tuple[float, float, float]:
    """Pixel-space (x0, y0, side) of the maximally activating token's patch."""
    cell = IMAGE_PX / GRID_W
    side = cell * PATCH_SCALE
    cx = (int(ex["grid_x"]) + 0.5) * cell
    cy = (int(ex["grid_y"]) + 0.5) * cell
    x0 = float(np.clip(cx - side / 2, 0, IMAGE_PX - side))
    y0 = float(np.clip(cy - side / 2, 0, IMAGE_PX - side))
    return x0, y0, side


def render_exemplars(root: Path, out_dir: Path) -> list[Path]:
    order, energy = family_energy_order(root)
    rows = select_grade_rows(root)

    for grade, panels in rows:
        assert all(int(ex["kl_label"]) == grade for _, ex in panels)
        assert all(int(ex["grid_y"]) == JOINT_ROW for _, ex in panels)
        pats = {patient_of(ex["image_id"]) for _, ex in panels}
        assert len(pats) == N_EXEMPLAR_PANELS, f"KL{grade}: repeated patient"
        splits = sorted({local_image_path(root, ex["image_path"]).parent.parent.name
                         for _, ex in panels})
        print(
            f"  KL{grade}: latents "
            f"{[f'{fid} (rank {order.index(fid) + 1}/{len(order)})' for fid, _ in panels]}, "
            f"act={[round(float(ex['activation_value']), 1) for _, ex in panels]}, "
            f"cols={[int(ex['grid_x']) for _, ex in panels]}, split={splits}"
        )

    ncol = N_EXEMPLAR_PANELS
    nrow = len(rows)
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, 2.25 * nrow))
    axes = np.atleast_2d(axes)

    for r, (grade, panels) in enumerate(rows):
        for c, (fid, ex) in enumerate(panels):
            ax = axes[r, c]
            img = plt.imread(local_image_path(root, ex["image_path"]))
            if img.ndim == 3:
                img = img[..., 0]
            ax.imshow(img, cmap="gray", extent=(0, IMAGE_PX, IMAGE_PX, 0))
            x0, y0, side = token_box(ex)

            def token_patch():
                return Rectangle(
                    (x0, y0), side, side, facecolor=C_FAMILY, alpha=0.30,
                    edgecolor=C_FAMILY, linewidth=0.8, zorder=3,
                )

            ax.add_patch(token_patch())
            cx, cy = x0 + side / 2, y0 + side / 2
            span = side * INSET_SCALE
            ix0 = float(np.clip(cx - span / 2, 0, IMAGE_PX - span))
            iy0 = float(np.clip(cy - span / 2, 0, IMAGE_PX - span))

            inset_x = 0.02 if cx > IMAGE_PX / 2 else 1.0 - 0.02 - INSET_FRAC
            inset = ax.inset_axes([inset_x, 0.02, INSET_FRAC, INSET_FRAC])
            inset.imshow(img, cmap="gray", extent=(0, IMAGE_PX, IMAGE_PX, 0),
                         interpolation="bicubic")
            inset.add_patch(token_patch())
            inset.set_xlim(ix0, ix0 + span)
            inset.set_ylim(iy0 + span, iy0)
            inset.set_xticks([])
            inset.set_yticks([])
            for spine in inset.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor(C_FAMILY)
                spine.set_linewidth(0.9)

            ax.set_xlim(0, IMAGE_PX)
            ax.set_ylim(IMAGE_PX, 0)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            # Large labels: the figure is printed at about half this size.
            ax.set_title(
                f"Latent {fid}\nActivation {float(ex['activation_value']):.1f}",
                fontsize=12.5, pad=3.0, linespacing=1.15,
            )
            if c == 0:
                ax.text(
                    -0.07, 0.5, f"KL{grade}",
                    transform=ax.transAxes, rotation=90,
                    va="center", ha="center", fontsize=14,
                    fontweight="bold",
                )

    fig.subplots_adjust(wspace=0.06, hspace=0.42)
    return save_figure(fig, out_dir, "fig_exemplars")


def render_transition_matrix(root: Path, out_dir: Path) -> list[Path]:
    cv = load_json(root, CAUSAL_TEST)
    base = np.asarray(cv["baseline"]["per_example"]["predictions"], dtype=int)
    abl = np.asarray(cv["necessity"]["metrics"]["per_example"]["predictions"],
                     dtype=int)
    if base.shape != abl.shape:
        raise SystemExit("baseline/ablated prediction arrays differ in length")

    k = 5
    T = np.zeros((k, k), dtype=int)
    for i, j in zip(base, abl):
        T[i, j] += 1

    n = int(T.sum())
    unchanged = int(np.trace(T))
    moved = n - unchanged
    off = [(i, j, int(T[i, j])) for i in range(k) for j in range(k)
           if i != j and T[i, j] > 0]
    max_step = max(abs(i - j) for i, j, _ in off)
    skips = sum(c for i, j, c in off if abs(i - j) >= 2)
    print(f"  n={n} unchanged={unchanged} ({unchanged / n:.1%}) moved={moved}")
    print(f"  max |grade step|={max_step}  cases moving >=2 grades={skips}")
    for i, j, c in off:
        print(f"    KL{i} -> KL{j}: {c} ({c / moved:.1%} of all movement)")
    print("  full matrix (rows = baseline, cols = ablated):")
    for i in range(k):
        print("    " + " ".join(f"{T[i, j]:5d}" for j in range(k)))

    row_frac = T / np.maximum(T.sum(axis=1, keepdims=True), 1)
    cmap = LinearSegmentedColormap.from_list("family_reds", ["#ffffff", C_FAMILY])

    fig, ax = plt.subplots(figsize=(3.45, 3.05))
    image = ax.imshow(100 * row_frac, cmap=cmap, vmin=0, vmax=100)
    bar = fig.colorbar(image, cax=ax.inset_axes([1.05, 0, 0.05, 1]),
                       ticks=range(0, 101, 25))
    bar.set_label("share of baseline grade (%)")
    bar.outline.set_linewidth(0.6)
    for i in range(k):
        for j in range(k):
            if T[i, j] == 0:
                color, weight = "#9e9e9e", "normal"
            else:
                color = "white" if row_frac[i, j] > 0.55 else C_TEXT
                weight = "bold" if i != j else "normal"
            ax.text(j, i, f"{T[i, j]}", ha="center", va="center",
                    fontsize=7.6, color=color, fontweight=weight)
    ax.set_xticks(range(k), [f"KL{i}" for i in range(k)])
    ax.set_yticks(range(k), [f"KL{i}" for i in range(k)])
    ax.set_xlabel("predicted grade after ablation")
    ax.set_ylabel("predicted grade at baseline")
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    return save_figure(fig, out_dir, "fig_transition_matrix")


BUILDERS = {
    "exemplars": render_exemplars,
    "transition": render_transition_matrix,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default: <repo>/outputs/figures")
    ap.add_argument("--only", nargs="+", choices=sorted(BUILDERS),
                    default=sorted(BUILDERS))
    args = ap.parse_args(argv)

    root = args.repo_root.resolve()
    out_dir = args.out_dir or (root / "outputs" / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_style()

    written = []
    for name in args.only:
        print(f"[{name}]")
        for path in BUILDERS[name](root, out_dir):
            written.append(path)
            print(f"  -> {path.relative_to(root) if root in path.parents else path}")
    print(f"\n{len(written)} file(s) written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
