"""Ask which cell types the diffusion model helps on, and what those cell types have in common.

For every held-out cell type this measures four properties of the data itself and lines them up against
how much the diffusion model gains (or loses) over scGen. The point is that the gain is not uniform:
the feedback on the design review asked which conditions make the diffusion worth using, and a per-cell-type
scatter with a correlation is the smallest honest answer.

Data properties, all computed from the held-out cell type's own cells:
  n_stim              number of held-out stimulated cells (how much evidence the metrics rest on)
  effect_size         L2 norm of (stim mean - ctrl mean) over the top 100 DEGs; how strongly IFN-beta hits it
  shift_atypical      1 - cosine(own shift, mean shift of the other cell types); the mean-shift baseline and
                      anything that borrows the effect from other cell types assumes this is near 0
  ctrl_distance       L2 distance from this cell type's control mean to the mean of all other control cells;
                      how far the starting point sits from the rest of the training data

Writes results/tables/when_does_it_help.csv and results/figures/when_does_it_help.png.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import pearsonr, spearmanr

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import dense, top_degs  # noqa: E402

CELL_TYPES = ["CD4 T", "CD14 Mono", "B", "CD8 T", "NK", "FCGR3A Mono", "DC"]
PROPERTIES = ["n_stim", "effect_size", "shift_atypical", "ctrl_distance"]
PROPERTY_LABELS = {
    "n_stim": "held-out stim cells",
    "effect_size": "stimulation effect size\n(‖Δmean‖, top 100 DEGs)",
    "shift_atypical": "how atypical the shift is\n(1 − cos with other cell types)",
    "ctrl_distance": "distance of ctrl mean\nfrom the other cell types",
}


def data_properties(adata):
    rows = []
    for ct in CELL_TYPES:
        is_ct = adata.obs["cell_type"] == ct
        degs = top_degs(adata, ct)
        idx = adata.var_names.get_indexer(degs)
        own_ctrl = dense(adata[is_ct & (adata.obs["condition"] == "ctrl")].X).mean(0)
        own_stim = dense(adata[is_ct & (adata.obs["condition"] == "stim")].X).mean(0)
        rest = adata[~is_ct]
        rest_ctrl = dense(rest[rest.obs["condition"] == "ctrl"].X).mean(0)
        rest_stim = dense(rest[rest.obs["condition"] == "stim"].X).mean(0)

        own_shift, rest_shift = own_stim - own_ctrl, rest_stim - rest_ctrl
        cos = float(own_shift[idx] @ rest_shift[idx]
                    / (np.linalg.norm(own_shift[idx]) * np.linalg.norm(rest_shift[idx])))
        rows.append({
            "cell_type": ct,
            "n_stim": int((is_ct & (adata.obs["condition"] == "stim")).sum()),
            "effect_size": float(np.linalg.norm(own_shift[idx])),
            "shift_atypical": 1 - cos,
            "ctrl_distance": float(np.linalg.norm(own_ctrl - rest_ctrl)),
        })
    return pd.DataFrame(rows).set_index("cell_type")


def main(args):
    runs = pd.read_csv(ROOT / "results" / "tables" / "diffusion_metrics_all_runs.csv")
    if args.method not in set(runs["method"]):
        raise SystemExit(f"method {args.method!r} not in the table; available:\n"
                         + runs['method'].drop_duplicates().to_string(index=False))

    mean = runs.groupby(["cell_type", "method"])[[args.metric]].mean()[args.metric]
    gain = pd.DataFrame({
        "diffusion": mean.xs(args.method, level="method"),
        "reference": mean.xs(args.reference, level="method"),
    })
    # for MMD smaller is better, so the gain is the reference minus the model
    gain["gain"] = (gain["reference"] - gain["diffusion"]
                    if args.metric.startswith("mmd") else gain["diffusion"] - gain["reference"])

    props = data_properties(sc.read_h5ad(ROOT / "data" / "processed" / args.data))
    table = props.join(gain).loc[[c for c in CELL_TYPES if c in gain.index]]
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(out / "when_does_it_help.csv")
    print(table.round(3).to_string())

    fig, axes = plt.subplots(1, len(PROPERTIES), figsize=(3.1 * len(PROPERTIES), 3.3))
    for ax, prop in zip(axes, PROPERTIES):
        ax.scatter(table[prop], table["gain"], s=45, c="tab:red", zorder=3)
        for ct, row in table.iterrows():
            ax.annotate(ct, (row[prop], row["gain"]), fontsize=7, xytext=(4, 3),
                        textcoords="offset points")
        ax.axhline(0, color="k", lw=0.8, ls="--", zorder=0)
        if len(table) >= 3:
            r, p = pearsonr(table[prop], table["gain"])
            rho, _ = spearmanr(table[prop], table["gain"])
            ax.set_title(f"r = {r:.2f} (p = {p:.2f}), ρ = {rho:.2f}", fontsize=8.5)
        ax.set_xlabel(PROPERTY_LABELS[prop], fontsize=8)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel(f"{args.metric}: gain over\n{args.reference}", fontsize=8.5)
    fig.suptitle(f"When does the diffusion model help?  ({args.method} vs {args.reference})", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(ROOT / "results" / "figures" / "when_does_it_help.png", dpi=200)
    print(f"\nwrote {out / 'when_does_it_help.csv'} and figures/when_does_it_help.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="kang_ifnb_hvg2000.h5ad")
    parser.add_argument("--method", default="diffusion (cell type cond.)")
    parser.add_argument("--reference", default="scGen")
    parser.add_argument("--metric", default="mmd_top100", choices=["mmd_top100", "r2_top100", "r2_all",
                                                                   "var_ratio_top100"])
    main(parser.parse_args())
