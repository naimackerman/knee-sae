#!/usr/bin/env python3
"""Label-free spatial re-identification of the joint-space feature family.

Using ONLY the cached top-16 exemplar token positions (no forward pass, no
clinician labels), score every live SAE latent by the fraction of its
activation weight that lands in the central rows of the 7x7 Stage-4 grid --
where a centred JSN-cropped knee places the tibiofemoral joint line. Then ask
whether that purely spatial score separates the 102 clinician-labelled
joint-space latents from the rest.

This is a *control* analysis: it demonstrates that the joint-space family is
recoverable from spatial firing structure alone, so the family is not an
artefact of the clinician labelling step.

Inputs (all under outputs/, git-ignored -- see docs/REPRODUCIBILITY.md for how
to regenerate them):
  outputs/research_runs/cuda_stage4_cached_new/exemplars/stage4_all_features_topk16.jsonl
  results/feature_groups.json
  results/latent_stats.npz

Output:
  <--out> figure (PNG) + sibling .json with the summary statistics.

Usage:
  python scripts/make_spatial_reid_figure.py
  python scripts/make_spatial_reid_figure.py --out paper/figures/fig_spatial_reid.png
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Repo root = parent of scripts/ -- portable to a fresh clone.
REPO = Path(__file__).resolve().parent.parent
G = 7  # Stage-4 spatial grid is 7x7 tokens


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=REPO / "outputs" / "fig_spatial_reid.png",
                    help="output PNG path (a sibling .json of stats is written next to it)")
    ap.add_argument("--exemplars", type=Path,
                    default=REPO / "outputs/research_runs/cuda_stage4_cached_new/exemplars/stage4_all_features_topk16.jsonl")
    ap.add_argument("--feature-groups", type=Path,
                    default=REPO / "results/feature_groups.json")
    ap.add_argument("--energy", type=Path,
                    default=REPO / "results/latent_stats.npz")
    args = ap.parse_args()

    for p in (args.exemplars, args.feature_groups, args.energy):
        if not p.exists():
            raise SystemExit(f"missing input: {p}\nSee docs/REPRODUCIBILITY.md for how to regenerate outputs/.")

    out_fig = args.out
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    out_json = out_fig.with_suffix(".json")

    fg = json.load(open(args.feature_groups))["stage4"]
    js = set(fg["joint_space_contour"]["feature_ids"])
    live = set(np.load(args.energy)["mean_mag_all"].nonzero()[0].tolist())

    central = {}
    rowmap = {}  # per-latent 7x7 activation footprint, for the mean heatmaps
    with open(args.exemplars) as fh:
        for line in fh:
            d = json.loads(line)
            fid = d["feature_id"]
            rws, cols, wts = [], [], []
            for e in d["examples"]:
                pos = e["token_index"] % (G * G)
                rws.append(pos // G)
                cols.append(pos % G)
                wts.append(float(e["activation_value"]))
            if not rws:
                continue
            rws = np.array(rws); cols = np.array(cols)
            # Normalise WITHOUT an additive epsilon. `wts/(wts.sum()+eps)` leaks
            # activation magnitude into the score: when every exemplar is central
            # the fraction becomes 1-eps/sum, i.e. a monotone function of raw
            # activation. That silently ranks latents by energy rather than
            # geometry -- exactly the confound the matched controls exist to
            # exclude. Latents with zero weight are skipped above instead.
            wts = np.array(wts)
            if wts.sum() <= 0:
                continue
            wts = wts / wts.sum()
            central[fid] = float(wts[(rws >= 2) & (rws <= 4)].sum())
            Hm = np.zeros((G, G))
            for r, c, w in zip(rws, cols, wts):
                Hm[r, c] += w
            rowmap[fid] = Hm

    allf = [i for i in range(6144) if i in live and i in central]
    cw = np.array([central[i] for i in allf])
    isjs = np.array([i in js for i in allf])

    # AUROC via the rank-sum identity (no sklearn dependency).
    order = np.argsort(np.argsort(cw))
    auc = (order[isjs].mean() - (isjs.sum() - 1) / 2) / ((~isjs).sum())
    # NOTE: a "top-102 by score" overlap statistic is NOT reportable here. Once
    # the epsilon above is removed, ~3,000 latents tie at exactly 1.0 (every
    # exemplar central), so any top-102 cut is decided by arbitrary tie-breaking
    # rather than by the score. Random draws from the tie group recover ~2 of the
    # clinician family. Only the full-distribution statistics below (AUROC and
    # the mean central weights), which are tie-robust, are meaningful.
    top = set(np.array(allf)[np.argsort(-cw)[:102]].tolist())
    ov = len(top & js)
    exp = 102 * isjs.sum() / len(allf)

    thr = np.unique(cw)[::-1]
    P = int(isjs.sum()); Nn = int((~isjs).sum())
    tpr = [0.0]; fpr = [0.0]
    for t in thr:
        pred = cw >= t
        tpr.append(float((pred & isjs).sum() / P))
        fpr.append(float((pred & ~isjs).sum() / Nn))
    tpr = np.array(tpr); fpr = np.array(fpr)

    js_ids_live = [i for i in allf if i in js]
    non_ids = [i for i in allf if i not in js]
    Hjs = np.mean([rowmap[i] for i in js_ids_live], axis=0)
    Hnon = np.mean([rowmap[i] for i in non_ids], axis=0)

    stats = dict(grid=G, n_live_with_exemplars=len(allf), n_clinician_js=P,
                 auroc=float(auc), central_weight_js_mean=float(cw[isjs].mean()),
                 central_weight_nonjs_mean=float(cw[~isjs].mean()),
                 tie_group_at_1p0=int((cw >= 1.0 - 1e-12).sum()),
                 top102_overlap_NOT_REPORTABLE=int(ov),
                 top102_overlap_note=("tie-dominated; decided by tie-breaking order, "
                                      "not by the score -- do not cite"))
    out_json.write_text(json.dumps(stats, indent=2) + "\n")
    print("STATS", json.dumps(stats))

    # ---------------- figure -------------------------------------------------
    BASE, SUB, TICK = 9, 8, 7
    plt.rcParams.update({"font.size": BASE, "axes.titlesize": BASE, "axes.labelsize": BASE,
                         "xtick.labelsize": TICK, "ytick.labelsize": TICK, "legend.fontsize": SUB,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 300, "savefig.dpi": 300, "font.family": "DejaVu Sans"})
    JS_C = "#1f4e8c"; NON_C = "#b8b8b8"

    fig = plt.figure(figsize=(9.2, 3.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.25], wspace=0.42)

    axA = fig.add_subplot(gs[0, 0])
    bins = np.linspace(0, 1, 26)
    axA.hist(cw[~isjs], bins=bins, density=True, color=NON_C, alpha=0.85,
             label=f"other live latents (n={Nn})")
    axA.hist(cw[isjs], bins=bins, density=True, histtype="step", color=JS_C, lw=1.8,
             label=f"joint-space family (n={P})")
    axA.set_xlabel("activation weight in central rows"); axA.set_ylabel("density")
    axA.set_title("Joint-space latents fire\ncentrally, without labels", loc="left")
    axA.legend(frameon=False, loc="upper left", fontsize=6.5)
    axA.margins(x=0.02)

    axB = fig.add_subplot(gs[0, 1])
    axB.plot([0, 1], [0, 1], color="#cccccc", lw=1, ls="--")
    axB.plot(fpr, tpr, color=JS_C, lw=1.9)
    axB.set_xlabel("false positive rate"); axB.set_ylabel("true positive rate")
    axB.set_title("Spatial score separates\nthe family", loc="left")
    axB.text(0.55, 0.18, f"AUROC = {auc:.2f}", color=JS_C, fontsize=SUB, fontweight="bold")
    axB.set_xlim(-0.02, 1.02); axB.set_ylim(-0.02, 1.02); axB.set_aspect("equal")

    gsC = gs[0, 2].subgridspec(1, 2, wspace=0.18)
    vmax = max(Hjs.max(), Hnon.max())
    im = None
    for k, (H, ttl) in enumerate([(Hjs, "joint-space"), (Hnon, "other")]):
        axc = fig.add_subplot(gsC[0, k])
        im = axc.imshow(H, cmap="magma", vmin=0, vmax=vmax, aspect="equal")
        axc.set_title(ttl, fontsize=TICK)
        axc.set_xticks([]); axc.set_yticks([])
        if k == 0:
            axc.set_ylabel("grid row\n(top → bottom)", fontsize=6.5)
    fig.text(0.845, 0.93, "Mean activation footprint (7×7)", ha="center", fontsize=SUB)
    cax = fig.add_axes([0.965, 0.20, 0.010, 0.55])
    cb = fig.colorbar(im, cax=cax); cb.set_label("mean weight", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)

    fig.subplots_adjust(left=0.075, right=0.95, top=0.82, bottom=0.17)
    fig.savefig(out_fig, bbox_inches="tight")
    print("wrote", out_fig)


if __name__ == "__main__":
    main()
