"""Collect every diffusion run and put it next to the baselines and scGen.

Each diffusion run sweeps t0 and the guidance weight, so one row has to be chosen per run before the
methods can be compared, and how that row is chosen decides whether the comparison is honest.

  --select fixed     the same (t0, w) for every run. These were tuned on CD4 T seed 0, so the number is
                     what someone would have got by trusting that one pilot run.
  --select loco      for each held-out cell type, (t0, w) is the best average over the OTHER cell types.
                     Nothing about the evaluated cell type enters the choice, so this is the comparison
                     to quote. It matters because the best t0 depends on where SDEdit starts from:
                     keeping the pilot's t0 after changing the starting point measures the wrong thing.
  --select best_mmd  the best row of each run. An oracle, reported only as an upper bound.

Writes results/tables/diffusion_metrics_{all_runs,summary}.csv and results/figures/method_comparison.png.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CELL_TYPES = ["CD4 T", "CD14 Mono", "B", "CD8 T", "NK", "FCGR3A Mono", "DC"]
METRICS = ["r2_all", "r2_top100", "mmd_top100", "var_ratio_top100"]
LOWER_IS_BETTER = {"mmd_top100"}

# folder -> label used in the tables and the figure
VARIANTS = {
    "diffusion_ct": "diffusion (cell type cond.)",
    "diffusion": "diffusion (no cell type cond.)",
    "diffusion_ct_from_mean_shift": "diffusion from mean shift",
    "diffusion_ct_from_scgen": "diffusion from scGen",
    "latent_diffusion_ct": "latent diffusion",
    "latent_diffusion_ct_from_mean_shift": "latent diffusion from mean shift",
}
BASELINES = ["control as-is", "gene-space mean shift", "scGen", "vae reconstruction", "latent mean shift"]
COLORS = {"control as-is": "tab:blue", "gene-space mean shift": "tab:orange", "scGen": "tab:green",
          "vae reconstruction": "dimgrey", "latent mean shift": "tab:olive",
          "diffusion (cell type cond.)": "tab:red", "diffusion (no cell type cond.)": "tab:pink",
          "diffusion from mean shift": "tab:purple", "diffusion from scGen": "tab:brown",
          "latent diffusion": "tab:cyan", "latent diffusion from mean shift": "navy"}


def load_diffusion(select, t0, guidance, metric="mmd_top100"):
    frames = []
    for folder, label in VARIANTS.items():
        for f in sorted((ROOT / "results" / folder).glob("*/metrics.csv")):
            m = pd.read_csv(f)
            m["variant"] = label
            frames.append(m)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    keys = ["variant", "cell_type", "seed"]
    if select == "fixed":
        picked = df[np.isclose(df["t0"], t0) & np.isclose(df["guidance"], guidance)].copy()
        missing = df.groupby(keys).ngroups - picked.groupby(keys).ngroups
        if missing:
            print(f"warning: {missing} run(s) have no t0={t0:g} w={guidance:g} row")
    elif select == "loco":
        parts = []
        for (variant, cell_type), group in df.groupby(["variant", "cell_type"]):
            others = df[(df["variant"] == variant) & (df["cell_type"] != cell_type)]
            if others.empty:
                print(f"  loco: {variant} has only {cell_type}, so nothing can be selected on — skipped")
                continue
            scores = others.groupby(["t0", "guidance"])[metric].mean()
            best_t0, best_w = scores.idxmin() if metric in LOWER_IS_BETTER else scores.idxmax()
            print(f"  loco: {variant:32s} {cell_type:12s} -> t0={best_t0:g}, w={best_w:g}"
                  f"  (best {metric} on the other {others['cell_type'].nunique()} cell types)")
            parts.append(group[np.isclose(group["t0"], best_t0) & np.isclose(group["guidance"], best_w)])
        picked = pd.concat(parts, ignore_index=True)
    else:
        picked = df.loc[df.groupby(keys)["mmd_top100"].idxmin()].copy()
    # with fixed or loco every run of a variant is one method; best_mmd splits them by the setting it picked
    picked["method"] = picked["variant"] + picked.apply(
        lambda r: f" (t0={r['t0']:g}, w={r['guidance']:g})" if select == "best_mmd" else "", axis=1)
    return picked


def load_baselines():
    frames = [pd.read_csv(f) for f in sorted((ROOT / "results" / "scgen").glob("*/metrics.csv"))]
    # the VAE ceiling and scGen's arithmetic on that VAE, written by 10_latent_diffusion_holdout.py.
    # Both start folders hold the same file, so only one is read, and its gene-space mean shift row is
    # dropped because results/scgen already carries it.
    for f in sorted((ROOT / "results" / "latent_diffusion_ct").glob("*/baselines.csv")):
        b = pd.read_csv(f)
        frames.append(b[b["method"] != "gene-space mean shift"])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main(args):
    diff = load_diffusion(args.select, args.t0, args.guidance, args.select_metric)
    base = load_baselines()
    if diff.empty:
        raise SystemExit("no diffusion runs found under results/diffusion*")

    keep = ["cell_type", "seed", "method"] + METRICS
    runs = pd.concat([base[keep], diff[keep]], ignore_index=True)
    # anything reading this file later has to know which row was picked per run, because the protocol
    # changes the numbers; the report builder refuses to use a table that was not written with loco
    runs["select"] = args.select
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "diffusion_metrics_all_runs.csv", index=False)

    summary = runs.groupby(["cell_type", "method"])[METRICS].agg(["mean", "std", "count"]).round(4)
    summary.to_csv(out / "diffusion_metrics_summary.csv")

    overall = runs.groupby("method")[METRICS].agg(["mean", "std"]).round(4)
    overall.to_csv(out / "diffusion_metrics_overall.csv")
    print(f"\n=== averaged over all cell types and seeds (select={args.select}"
          f"{f', t0={args.t0:g}, w={args.guidance:g}' if args.select == 'fixed' else ''}) ===")
    print(overall.to_string())
    print(f"\nruns per method:\n{runs.groupby('method').size().to_string()}")

    methods = [m for m in BASELINES + list(VARIANTS.values()) if m in set(runs["method"])]
    mean = runs.groupby(["cell_type", "method"])[METRICS].mean()
    std = runs.groupby(["cell_type", "method"])[METRICS].std().fillna(0)
    cell_types = [c for c in CELL_TYPES if c in mean.index.get_level_values(0)]

    x = np.arange(len(cell_types))
    w = 0.8 / max(len(methods), 1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.4))
    titles = {"r2_all": "R² of mean expression (all genes)",
              "r2_top100": "R² of mean expression (top 100 DEGs)",
              "mmd_top100": "MMD (top 100 DEGs, lower is better)",
              "var_ratio_top100": "variance ratio (top 100 DEGs, 1 is ideal)"}
    for ax, col in zip(axes.ravel(), METRICS):
        for i, m in enumerate(methods):
            rows = [(ct, m) for ct in cell_types if (ct, m) in mean.index]
            if not rows:
                continue
            pos = x[[cell_types.index(ct) for ct, _ in rows]] + (i - (len(methods) - 1) / 2) * w
            ax.bar(pos, mean.loc[rows, col], w, yerr=std.loc[rows, col], capsize=1.5,
                   color=COLORS.get(m, "grey"), label=m)
        ax.set_xticks(x)
        ax.set_xticklabels(cell_types, fontsize=8, rotation=20)
        ax.set_title(titles[col], fontsize=9)
        ax.tick_params(labelsize=8)
        if col == "var_ratio_top100":
            ax.axhline(1.0, color="k", lw=0.8, ls="--", zorder=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Held-out cell type prediction: mean ± sd over seeds", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    fig.savefig(ROOT / "results" / "figures" / "method_comparison.png", dpi=200)
    print(f"\nwrote {out / 'diffusion_metrics_summary.csv'} and figures/method_comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--select", choices=["fixed", "loco", "best_mmd"], default="loco")
    parser.add_argument("--select_metric", default="mmd_top100", choices=METRICS,
                        help="metric that --select loco optimises on the other cell types")
    parser.add_argument("--t0", type=float, default=0.4)
    parser.add_argument("--guidance", type=float, default=4.0)
    main(parser.parse_args())
