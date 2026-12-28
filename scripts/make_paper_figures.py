#!/usr/bin/env python3
"""Render the paper figure set from committed result files.

Every number drawn here is read from a file under the repo -- nothing is
hardcoded from the paper. The script prints a provenance line for each
value it plots so a reader can compare the figures against the JSONs.

Figures produced
----------------
fig_exemplars.png         Feature exemplars, one row per KL grade (5 x 4 knees)
fig_necessity.png         Ablation effect vs energy-matched controls
fig_sufficiency.png       Keep-only-family vs keep-only-random
fig_transition_matrix.png Ablation grade-transition matrix
fig_seed_forest.png       Cross-seed transfer vs label-free attribution recovery
fig_transfer.png          Latent-level vs subspace-level survival of retraining

Usage
-----
    python scripts/make_paper_figures.py                     # all figures
    python scripts/make_paper_figures.py --only exemplars transfer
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

RUN = "outputs/research_runs/cuda_stage4_cached_new"
SAE_CKPT = f"{RUN}/sae_runs/stage4_x8/best.pt"
EXEMPLAR_JSONL = f"{RUN}/exemplars/stage4_all_features_topk16.jsonl"
FEATURE_GROUPS = "results/feature_groups.json"
ENERGY_NPZ = "results/latent_stats.npz"
IMAGE_ROOT = "kneexrai-fork/KneeXrayData/ClsKLData/kneeKL224_jsn_crop"

CAUSAL_TEST = "results/predictions/causal_validation_test.json"
NECESSITY_CI = "results/predictions/necessity_ci_test.json"
SEED_REPLICATION = "results/seed_replication/seed_replication.json"
ATTRIBUTION_GLOB = "results/attribution/attr_seed{seed}.json"
PRINCIPAL_ANGLES = "results/subspace/principal_angles.json"
LATENT_MATCH_NULL = "results/subspace/latent_match_null.json"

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
C_ATTRIB = "#2166ac"
C_CONTROL = "#9e9e9e"
C_BAND = "#d9d9d9"
C_TEXT = "#1a1a1a"
C_REF = "#6a6a6a"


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
# Figure 2 and 3: necessity, sufficiency
# --------------------------------------------------------------------------


def _necessity_inputs(root: Path) -> dict:
    cv = load_json(root, CAUSAL_TEST)
    ci = load_json(root, NECESSITY_CI)
    return {
        "target": float(cv["necessity"]["delta"]),
        "ctrl": np.asarray(cv["control"]["control_deltas"], dtype=float),
        "ctrl_mean": float(cv["control"]["control_mean"]),
        "ctrl_sd": float(cv["control"]["control_sd"]),
        "lo": float(ci["qwk_ci_low"]),
        "hi": float(ci["qwk_ci_high"]),
        "n_ctrl": int(cv["meta"]["n_control"]),
        "resamples": int(ci["bootstrap_samples"]),
        "boot_seed": int(ci["seed"]),
    }


def render_necessity(root: Path, out_dir: Path) -> Path:
    d = _necessity_inputs(root)
    target, ctrl = d["target"], d["ctrl"]
    lo, hi, cm, cs = d["lo"], d["hi"], d["ctrl_mean"], d["ctrl_sd"]

    print(f"  necessity  dQWK={target:+.4f} CI=[{lo:+.4f}, {hi:+.4f}] "
          f"({d['resamples']} resamples, seed {d['boot_seed']})")
    print(f"  controls   n={d['n_ctrl']} mean={cm:+.4f} sd={cs:.4f} "
          f"range=[{ctrl.min():+.4f}, {ctrl.max():+.4f}]")

    fig, ax = plt.subplots(figsize=(3.5, 2.75))
    ax.axvspan(cm - 2 * cs, cm + 2 * cs, color=C_BAND, zorder=0)
    ax.axvline(0.0, color=C_REF, lw=0.7, ls=":", zorder=1)

    rng = np.random.default_rng(0)
    jitter = rng.uniform(-0.16, 0.16, size=ctrl.size)
    ax.scatter(ctrl, np.full(ctrl.size, 1.0) + jitter, s=13,
               facecolor="white", edgecolor=C_CONTROL, linewidth=0.7, zorder=3)
    ax.errorbar([target], [0.0],
                xerr=[[target - lo], [hi - target]],
                fmt="o", color=C_FAMILY, markersize=6, capsize=3,
                elinewidth=1.2, capthick=1.2, zorder=4)
    ax.annotate(f"{target:+.4f}", xy=(target, 0.0), xytext=(target, -0.36),
                ha="center", va="center", fontsize=7.4, color=C_FAMILY,
                fontweight="bold")

    ax.set_yticks([0.0, 1.0])
    ax.set_yticklabels(["joint-space\nfamily", "matched\ncontrols"])
    ax.set_ylim(1.7, -1.65)
    ax.set_xlim(min(lo, ctrl.min()) - 0.010, max(ctrl.max(), 0.0) + 0.006)
    ax.set_xlabel(r"$\Delta$QWK from ablating 102 latents"
                  "\n" r"$\leftarrow$ stronger causal effect")
    ax.tick_params(axis="y", length=0)

    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], marker="o", color=C_FAMILY, ls="-", markersize=6,
               label="point estimate, 95% bootstrap CI"),
        Line2D([], [], marker="o", color=C_CONTROL, ls="none", markersize=5,
               markerfacecolor="white",
               label=f"one energy-matched control set ({d['n_ctrl']} total)"),
        Rectangle((0, 0), 1, 1, facecolor=C_BAND,
                  label=r"control mean $\pm2$ sd"),
    ]
    ax.legend(handles=handles, loc="upper right", ncol=1, frameon=False,
              fontsize=6.9, handletextpad=0.6, borderaxespad=0.3)
    fig.subplots_adjust(bottom=0.28, top=0.97, left=0.215, right=0.975)

    path = out_dir / "fig_necessity.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def render_sufficiency(root: Path, out_dir: Path) -> Path:
    cv = load_json(root, CAUSAL_TEST)
    baseline = float(cv["baseline"]["qwk"])
    keep_t = float(cv["sufficiency"]["keep_target_qwk"])
    keep_r_mean = float(cv["sufficiency"]["keep_random_mean_qwk"])
    keep_r_sd = float(cv["sufficiency"]["keep_random_sd_qwk"])
    n_suff = int(cv["meta"]["n_random_suff"])

    print(f"  sufficiency keep-family={keep_t:.4f} "
          f"({100 * keep_t / baseline:.1f}% of baseline) "
          f"keep-random={keep_r_mean:.4f}+-{keep_r_sd:.4f} (n={n_suff}) "
          f"baseline={baseline:.4f}")

    fig, ax = plt.subplots(figsize=(3.3, 2.70))
    ax.axhline(baseline, color=C_REF, lw=0.9, ls="--", zorder=1)
    ax.bar([0], [keep_t], width=0.5, color=C_FAMILY, zorder=2)
    ax.bar([1], [keep_r_mean], width=0.5, color=C_CONTROL, zorder=2)
    ax.errorbar([1], [keep_r_mean], yerr=[2 * keep_r_sd], fmt="none",
                ecolor="#555555", elinewidth=1.0, capsize=3, capthick=1.0,
                zorder=3)
    ax.text(0, keep_t + 0.020, f"{keep_t:.3f}", ha="center", fontsize=7.4,
            color=C_FAMILY, fontweight="bold")
    ax.text(1, keep_r_mean + 2 * keep_r_sd + 0.020, f"{keep_r_mean:.3f}",
            ha="center", fontsize=7.4, color="#555555")

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["joint-space", "matched\nrandom"])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, baseline * 1.62)
    ax.set_ylabel("QWK, all other latents zeroed")

    from matplotlib.lines import Line2D
    handles = [
        Rectangle((0, 0), 1, 1, facecolor=C_FAMILY,
                  label="keep the 102 joint-space latents"),
        Rectangle((0, 0), 1, 1, facecolor=C_CONTROL,
                  label=f"keep 102 matched random latents"
                        f"\n(mean $\\pm2$ sd, n={n_suff})"),
        Line2D([], [], color=C_REF, ls="--", lw=0.9,
               label=f"all 6144 latents kept ({baseline:.3f})"),
    ]
    ax.legend(handles=handles, loc="upper right", ncol=1, frameon=False,
              fontsize=6.9, handletextpad=0.6, borderaxespad=0.3)
    fig.subplots_adjust(bottom=0.14, top=0.97, left=0.165, right=0.975)

    path = out_dir / "fig_sufficiency.png"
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
# Figure 5: cross-seed forest
# --------------------------------------------------------------------------


def render_seed_forest(root: Path, out_dir: Path) -> Path:
    cv = load_json(root, CAUSAL_TEST)
    ci = load_json(root, NECESSITY_CI)
    sr = load_json(root, SEED_REPLICATION)

    rows: list[dict] = []
    rows.append({
        "label": "seed 0 (reference)",
        "delta": float(cv["necessity"]["delta"]),
        "lo": float(ci["qwk_ci_low"]),
        "hi": float(ci["qwk_ci_high"]),
        "cmean": float(cv["control"]["control_mean"]),
        "csd": float(cv["control"]["control_sd"]),
        "nctrl": int(cv["meta"]["n_control"]),
        "group": "clinician",
        "color": C_FAMILY,
    })
    for entry in sr["per_seed"]:
        cd = np.asarray(entry["control_deltas"], dtype=float)
        rows.append({
            "label": f"seed {entry['seed']}",
            "delta": float(entry["delta_qwk"]),
            "lo": None, "hi": None,
            "cmean": float(entry["control_mean"]),
            "csd": float(entry["control_sd"]),
            "nctrl": int(cd.size),
            "group": "transfer",
            "color": C_FAMILY,
        })
    for seed in (0, 1, 2, 3):
        path = root / ATTRIBUTION_GLOB.format(seed=seed)
        if not path.exists():
            continue
        a = json.loads(path.read_text())
        cd = np.asarray(a["control_deltas"], dtype=float)
        rows.append({
            "label": f"seed {seed}" + (" (reference)" if seed == 0 else ""),
            "delta": float(a["delta_qwk"]),
            "lo": None, "hi": None,
            "cmean": float(a["control_mean"]),
            "csd": float(a["control_sd"]),
            "nctrl": int(cd.size),
            "group": "attrib",
            "color": C_ATTRIB,
        })

    headers = {
        "clinician": "Clinician-labelled family, dictionary it was found in",
        "transfer": "Same family transferred to a fresh dictionary",
        "attrib": "Label-free attribution-selected family, per dictionary",
    }
    groups = [g for g in ("clinician", "transfer", "attrib")
              if any(r["group"] == g for r in rows)]
    blocks = {g: [r for r in rows if r["group"] == g] for g in groups}

    for row in rows:
        print(f"  {row['group']:<9} {row['label']:<20} "
              f"dQWK={row['delta']:+.4f} "
              f"control mean={row['cmean']:+.4f} sd={row['csd']:.4f} "
              f"(n={row['nctrl']})")

    xmin = min(min(r["delta"] for r in rows),
               min(r["lo"] for r in rows if r["lo"] is not None)) - 0.010
    xmax = max(max(r["delta"] for r in rows),
               max(r["cmean"] + 2 * r["csd"] for r in rows)) + 0.006

    counts = [len(blocks[g]) for g in groups]
    fig, axes = plt.subplots(
        len(groups), 1, sharex=True,
        figsize=(6.4, 0.40 * sum(counts) + 2.10),
        gridspec_kw={"height_ratios": counts, "hspace": 0.55},
    )
    axes = np.atleast_1d(axes)

    # Group membership is carried by the per-axes titles and the y tick labels,
    # both of which sit outside the data area; nothing is drawn inside.
    for ax, g in zip(axes, groups):
        block = blocks[g]
        ax.axvline(0.0, color=C_REF, lw=0.7, ls=":", zorder=1)
        for y, row in enumerate(block):
            ax.add_patch(Rectangle(
                (row["cmean"] - 2 * row["csd"], y - 0.26),
                4 * row["csd"], 0.52,
                facecolor=C_BAND, edgecolor="none", zorder=2,
            ))
            if row["lo"] is not None:
                ax.errorbar(
                    [row["delta"]], [y],
                    xerr=[[row["delta"] - row["lo"]], [row["hi"] - row["delta"]]],
                    fmt="none", ecolor=row["color"], elinewidth=1.2,
                    capsize=3, capthick=1.2, zorder=4,
                )
            ax.plot([row["delta"]], [y], "o", color=row["color"],
                    markersize=5.5, zorder=5)
        ax.set_yticks(range(len(block)))
        ax.set_yticklabels([r["label"] for r in block])
        ax.set_ylim(len(block) - 0.5, -0.5)
        ax.set_xlim(xmin, xmax)
        ax.set_title(headers[g], loc="left", fontsize=7.4, fontweight="bold",
                     pad=3.0)
        ax.tick_params(axis="y", length=0)

    axes[-1].set_xlabel(r"$\Delta$QWK from ablating 102 latents"
                        "\n" r"$\leftarrow$ stronger causal effect")

    from matplotlib.lines import Line2D
    fig.legend(
        handles=[
            Line2D([], [], marker="o", color=C_FAMILY, ls="none",
                   markersize=5.5, label="clinician-labelled family"),
            Line2D([], [], marker="o", color=C_ATTRIB, ls="none",
                   markersize=5.5, label="attribution-selected family"),
            Line2D([], [], marker="|", color=C_FAMILY, ls="none",
                   markersize=8, label="95% bootstrap CI (reference row only)"),
            Rectangle((0, 0), 1, 1, facecolor=C_BAND,
                      label=r"per-dictionary control $\pm2$ sd"),
        ],
        loc="upper right", bbox_to_anchor=(0.988, 0.998), ncol=2,
        frameon=False, fontsize=7.0,
    )
    fig.subplots_adjust(bottom=0.115, top=0.885, left=0.215, right=0.985)
    path = out_dir / "fig_seed_forest.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# Figure 6: latent-level vs subspace-level survival of retraining
# --------------------------------------------------------------------------


def _decoder_matrix(root: Path) -> np.ndarray:
    import torch

    obj = torch.load(root / SAE_CKPT, map_location="cpu", weights_only=False)
    state = obj.get("model_state_dict", obj) if isinstance(obj, dict) else obj
    for key in ("decoder.weight", "W_dec", "decoder.linear.weight", "dec.weight"):
        if key in state:
            W = state[key].detach().cpu().numpy().astype(np.float64)
            break
    else:
        raise SystemExit(f"no decoder weight in checkpoint; keys={list(state)[:20]}")
    # Want (activation_dim, latent_dim).
    return W if W.shape[0] < W.shape[1] else W.T


def _cumulative_spectrum(M: np.ndarray) -> np.ndarray:
    s = np.linalg.svd(M, compute_uv=False)
    e = s ** 2
    return np.cumsum(e) / e.sum()


def _rank_at(cum: np.ndarray, frac: float) -> int:
    return int(np.searchsorted(cum, frac) + 1)


def report_geometry(root: Path, draws: int = 50) -> None:
    """Print the decoder-subspace effective ranks quoted in the Results text.

    These numbers are reported in prose rather than plotted: a cumulative
    spectrum reads as a claim about eigenvalue decay, when the point being made
    is only that the family's directions are not concentrated in a few of them.
    """
    ids = family_ids(root)
    W = _decoder_matrix(root)
    d = W.shape[0]
    cols = W[:, ids]
    r_raw = _rank_at(_cumulative_spectrum(cols), 0.90)
    r_unit = _rank_at(
        _cumulative_spectrum(cols / np.linalg.norm(cols, axis=0, keepdims=True)), 0.90
    )
    rng = np.random.default_rng(0)
    iso = np.zeros((draws, len(ids)))
    for t in range(draws):
        G = rng.standard_normal((d, len(ids)))
        G /= np.linalg.norm(G, axis=0, keepdims=True)
        iso[t] = _cumulative_spectrum(G)
    r_iso = _rank_at(iso.mean(axis=0), 0.90)
    print(f"  decoder {W.shape}, family {len(ids)} columns, activation dim {d}")
    print(f"  90% effective rank: raw={r_raw}  unit-normalized={r_unit}  "
          f"isotropic reference={r_iso} (mean of {draws} draws)")


def render_transfer(root: Path, out_dir: Path) -> Path:
    """Latent-level vs subspace-level survival of SAE retraining.

    Panel A asks whether an individual joint-space latent reappears in a
    dictionary trained from a different seed (best-match cosine, against a
    non-family energy-matched null). Panel B asks the same question of the
    102-dimensional subspace they span (mean squared cosine of principal
    angles, against the selection null). The contrast is the point: the
    parameterization is seed-dependent, the subspace much less so.
    """
    lm = load_json(root, LATENT_MATCH_NULL)
    pa = load_json(root, PRINCIPAL_ANGLES)
    seeds = sorted(lm["per_seed"], key=int)

    obs = np.concatenate([np.asarray(lm["per_seed"][s]["observed_all"])
                          for s in seeds])
    nul = np.concatenate([np.asarray(lm["per_seed"][s]["energy_matched_all"])
                          for s in seeds])
    for s in seeds:
        e = lm["per_seed"][s]
        print(f"  seed {s}: best-match cosine median observed="
              f"{e['observed_median']:.3f}  energy-matched null="
              f"{e['energy_matched_median']:.3f}  random null="
              f"{e['random_median']:.3f}")
    print(f"  pooled: observed n={obs.size} median={np.median(obs):.3f} "
          f"frac>=0.7={np.mean(obs >= 0.7):.3f} | "
          f"null n={nul.size} median={np.median(nul):.3f} "
          f"frac>=0.7={np.mean(nul >= 0.7):.3f} "
          f"({lm['meta']['n_draws']} draws of {lm['meta']['family_size']})")

    obs_c2 = [float(pa["per_seed"][s]["mean_cos2"]) for s in seeds]
    nul_m = [float(pa["per_seed"][s]["selection_null"]["mean"]) for s in seeds]
    nul_s = [float(pa["per_seed"][s]["selection_null"]["sd"]) for s in seeds]
    for s, o, m, sd in zip(seeds, obs_c2, nul_m, nul_s):
        print(f"  seed {s}: mean cos^2={o:.4f}  selection null={m:.4f}+-{sd:.4f}  "
              f"z={float(pa['per_seed'][s]['selection_null']['z']):+.2f}")
    report_geometry(root)

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.0, 2.6))

    bins = np.linspace(0, 1, 41)
    axA.hist(nul, bins=bins, density=True, color=C_BAND, zorder=1)
    axA.hist(obs, bins=bins, density=True, histtype="step", color=C_FAMILY,
             lw=1.5, zorder=3)
    axA.axvline(np.median(nul), color="#777777", ls="--", lw=0.9, zorder=2)
    axA.axvline(np.median(obs), color=C_FAMILY, ls="--", lw=0.9, zorder=4)
    axA.set_xlim(0, 1)
    # Headroom so the upper-right legend clears the densities.
    axA.set_ylim(0, axA.get_ylim()[1] * 1.55)
    axA.set_xlabel("best-match cosine to a re-trained dictionary\n"
                   r"1.0 $=$ the same direction was re-learned")
    axA.set_ylabel("density")
    axA.set_title("A  Do individual latents survive?", loc="left",
                  fontweight="bold")

    from matplotlib.lines import Line2D
    axA.legend(
        handles=[
            Line2D([], [], color=C_FAMILY, lw=1.5,
                   label=f"joint-space latents (n={obs.size})"),
            Rectangle((0, 0), 1, 1, facecolor=C_BAND,
                      label=f"energy-matched non-family (n={nul.size})"),
            Line2D([], [], color="#777777", ls="--", lw=0.9, label="median"),
        ],
        loc="upper right", fontsize=6.6, frameon=False, handletextpad=0.6,
    )

    xs = np.arange(len(seeds))
    axB.bar(xs - 0.18, obs_c2, width=0.34, color=C_FAMILY, zorder=2)
    axB.bar(xs + 0.18, nul_m, width=0.34, color=C_CONTROL, zorder=2)
    axB.errorbar(xs + 0.18, nul_m, yerr=[2 * s for s in nul_s], fmt="none",
                 ecolor="#555555", elinewidth=1.0, capsize=3, capthick=1.0,
                 zorder=3)
    axB.axhline(1.0, color=C_REF, lw=0.7, ls=":", zorder=1)
    axB.set_xticks(xs, [f"seed {s}" for s in seeds])
    axB.set_ylabel(r"mean $\cos^{2}$ of principal angles")
    axB.set_ylim(0, 1.42)
    axB.set_title("B  Does the subspace they span survive?", loc="left",
                  fontweight="bold")
    axB.legend(
        handles=[
            Rectangle((0, 0), 1, 1, facecolor=C_FAMILY,
                      label="matched joint-space subspace"),
            Rectangle((0, 0), 1, 1, facecolor=C_CONTROL,
                      label=r"selection null (mean $\pm2$ sd)"),
            Line2D([], [], color=C_REF, ls=":", lw=0.7,
                   label="1.0 = identical subspace"),
        ],
        loc="upper right", ncol=1, fontsize=6.6, frameon=False,
        handletextpad=0.6, borderaxespad=0.3,
    )

    fig.subplots_adjust(wspace=0.30)
    path = out_dir / "fig_transfer.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

BUILDERS = {
    "exemplars": render_exemplars,
    "necessity": render_necessity,
    "sufficiency": render_sufficiency,
    "transition": render_transition_matrix,
    "forest": render_seed_forest,
    "transfer": render_transfer,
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
