#!/usr/bin/env python3
"""Render the paper figure set from committed result files.

Every number drawn here is read from a file under the repo -- nothing is
hardcoded from the paper. The script prints a provenance line for each
value it plots so a reader can compare the figures against the JSONs.

Figures produced
----------------
fig_exemplars.png         Feature exemplars, one row per KL grade (5 x 4 knees)
fig_transition_matrix.png Ablation grade-transition matrix

Usage
-----
    python scripts/make_paper_figures.py                     # all figures
    python scripts/make_paper_figures.py --only transition
    python scripts/make_paper_figures.py --out-dir /tmp/figs

Exemplar rendering deliberately differs from
``scripts/render_feature_contact_sheets.py`` (which produces the full 512-sheet
browsing set): panels here are deduplicated to one per distinct knee and carry
anonymized indices instead of dataset subject accessions, because these sheets
are published.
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

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent

EXEMPLAR_JSONL = "outputs/exemplars/stage4_top16.jsonl"  # written by `make exemplars`
FEATURE_GROUPS = "results/feature_groups.json"
ENERGY_NPZ = "results/latent_stats.npz"
IMAGE_ROOT = "kneexrai-fork/KneeXrayData/ClsKLData/kneeKL224_jsn_crop"

CAUSAL_TEST = "results/predictions/causal_validation_test.json"

STAGE = "stage4"
FAMILY = "joint_space_contour"

# Stage-4 activation grid for 224 px inputs (7x7 tokens of 32 px).
GRID_H, GRID_W = 7, 7
IMAGE_PX = 224
PATCH_SCALE = 1.0      # drawn token patch = one activation cell
INSET_SCALE = 2.0      # inset shows this many patch widths
INSET_FRAC = 0.42      # inset size as a fraction of the panel

# Exemplar selection: one row per KL grade, four panels per row.
#
# The rule conditions on the grade of the *knee*, not on the purity of a
# latent. An earlier version picked, per grade, the highest-energy family
# member whose top-4 distinct knees were all of that grade; grade purity is
# not a property the family-level claim needs, and requiring it selected
# atypical latents -- the KL1 row it forced (latent 4269) peaked one token row
# below the joint line, so the marked patch sat on subchondral bone rather
# than on the joint space, and a clinical reader could not see the feature the
# row was meant to illustrate.
#
# What is selected instead: for each grade, the strongest responses of any
# family latent on knees of that grade whose peak token lies in the family's
# modal token row (JOINT_ROW -- the row the tibiofemoral joint line falls in
# for these joint-centred crops). At most MAX_PANELS_PER_LATENT panels come
# from one latent, and no patient contributes twice. The modal-row restriction
# is a presentation choice on an illustrative figure, not evidence: the
# spatial claim itself is the row distribution over the whole family, which
# render_exemplars prints so the caption can quote it.
JOINT_ROW = 3
MAX_PANELS_PER_LATENT = 2
N_EXEMPLAR_PANELS = 4

# Palette: the target family is the only thing that gets colour.
C_FAMILY = "#c0392b"   # same red as the earlier figure set
C_TEXT = "#1a1a1a"


def apply_style() -> None:
    """Publication rcParams. Inlined so the repo script needs no extra deps."""
    plt.rcParams.update(
        {
            "figure.dpi": 200,
            "savefig.dpi": 400,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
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


# --------------------------------------------------------------------------
# Loading helpers
# --------------------------------------------------------------------------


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
    """Every top-k token of every family latent, bucketed by the knee's grade.

    The raw top-k list is per *token*, so one radiograph contributes several
    neighbouring tokens of the same latent; the per-panel constraints in
    select_grade_rows are what stop that from turning into four panels of the
    same knee or the same latent.
    """
    fam = set(family_ids(root))
    pool: dict[int, list[tuple[float, int, dict]]] = {g: [] for g in range(5)}
    for fid, examples in load_exemplar_records(root, fam).items():
        for ex in examples:
            pool[int(ex["kl_label"])].append(
                (float(ex["activation_value"]), fid, ex)
            )
    return pool


def family_row_stats(root: Path) -> tuple[dict[int, float], dict[int, float]]:
    """Where the family's responses sit vertically, as row shares.

    Two views: the share of family latents whose single strongest token falls
    in each token row, and the share of all their top-k tokens. This is the
    quantitative form of the spatial claim the exemplar figure illustrates.
    """
    fam = family_ids(root)
    records = load_exemplar_records(root, set(fam))
    peak = {r: 0 for r in range(GRID_H)}
    allrows = {r: 0 for r in range(GRID_H)}
    n_tok = 0
    for fid in fam:
        peak[int(records[fid][0]["grid_y"])] += 1
        for ex in records[fid]:
            allrows[int(ex["grid_y"])] += 1
            n_tok += 1
    return ({r: peak[r] / len(fam) for r in peak},
            {r: allrows[r] / n_tok for r in allrows})


def select_grade_rows(root: Path) -> list[tuple[int, list[tuple[int, dict]]]]:
    """Per-grade exemplar panels under the rule documented at JOINT_ROW.

    Returns [(grade, [(latent_id, example), ...]), ...] for KL0-KL4.
    """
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
    """Remap the cache's absolute (remote) image path onto this checkout."""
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


# --------------------------------------------------------------------------
# Figure 1: exemplars
# --------------------------------------------------------------------------


def render_exemplars(root: Path, out_dir: Path) -> Path:
    order, energy = family_energy_order(root)
    rows = select_grade_rows(root)
    peak_share, token_share = family_row_stats(root)

    print(f"  family row shares (row {JOINT_ROW} = joint line): "
          f"peak token {100 * peak_share[JOINT_ROW]:.0f}% of {len(order)} latents; "
          f"all top-k tokens {100 * token_share[JOINT_ROW]:.0f}% in row "
          f"{JOINT_ROW}, {100 * sum(token_share[r] for r in (JOINT_ROW - 1, JOINT_ROW, JOINT_ROW + 1)):.0f}% "
          f"within one row of it")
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
            f"knees {[str(ex['image_id']) for _, ex in panels]}, "
            f"act={[round(float(ex['activation_value']), 1) for _, ex in panels]}, "
            f"cols={[int(ex['grid_x']) for _, ex in panels]}, split={splits}"
        )

    print(f"  token patch {IMAGE_PX / GRID_W * PATCH_SCALE:.0f} px, inset covers "
          f"{IMAGE_PX / GRID_W * PATCH_SCALE * INSET_SCALE:.0f} px at "
          f"{INSET_FRAC * IMAGE_PX / (IMAGE_PX / GRID_W * PATCH_SCALE * INSET_SCALE):.2f}x "
          f"the panel scale")

    covered = sorted(grade for grade, _ in rows)
    if covered != list(range(5)):
        raise SystemExit(f"rows must cover KL0-KL4 exactly once, got {covered}")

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

            # One geometry, two rectangles: the token patch is drawn on the
            # radiograph and drawn again inside the inset. The inset displays
            # the SAME array restricted to a wider neighbourhood of that patch,
            # at a larger on-page size than the region it covers -- so it is a
            # magnification of the boxed region (see zoom factor printed
            # below), not a same-scale crop, and the box cannot drift from it.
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
                # The publication rcParams hide the top/right spines; the inset
                # needs all four to read as a framed magnification.
                spine.set_visible(True)
                spine.set_edgecolor(C_FAMILY)
                spine.set_linewidth(0.9)

            ax.set_xlim(0, IMAGE_PX)
            ax.set_ylim(IMAGE_PX, 0)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            # The figure is printed at single-column width (about half its
            # drawn size), so labels are set large enough to stay legible.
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
    path = out_dir / "fig_exemplars.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# Figure 4: grade-transition matrix
# --------------------------------------------------------------------------


def render_transition_matrix(root: Path, out_dir: Path) -> Path:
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
    ax.imshow(row_frac, cmap=cmap, vmin=0, vmax=1)
    for i in range(k):
        for j in range(k):
            # Every cell is annotated, zeros included, so absent transitions
            # are visibly absent rather than ambiguous.
            if T[i, j] == 0:
                color, weight = "#9e9e9e", "normal"
            else:
                color = "white" if row_frac[i, j] > 0.55 else C_TEXT
                weight = "bold" if i != j else "normal"
            ax.text(j, i, f"{T[i, j]}", ha="center", va="center",
                    fontsize=7.6, color=color, fontweight=weight)
    for i in range(k):
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False,
                               edgecolor="#333333", linewidth=0.8, ls=":"))
    ax.set_xticks(range(k), [f"KL{i}" for i in range(k)])
    ax.set_yticks(range(k), [f"KL{i}" for i in range(k)])
    ax.set_xlabel("predicted grade after ablation")
    ax.set_ylabel("predicted grade at baseline")
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    path = out_dir / "fig_transition_matrix.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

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
        written.append(BUILDERS[name](root, out_dir))
        print(f"  -> {written[-1].relative_to(root) if root in written[-1].parents else written[-1]}")
    print(f"\n{len(written)} figure(s) written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
