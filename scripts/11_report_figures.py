"""Build the figures that go into the 중간 점검 / 최종 보고서 (그림 1, 2, 4).

The analysis scripts each draw what they need to check their own result, which makes their figures too
wide or too detailed for a report page. This script draws three figures sized for the document, from the
tables the analysis scripts already wrote, so nothing is recomputed and the numbers cannot drift apart.

  fig_methods      every method on all four metrics, 7 cell types x 3 seeds
  fig_t0_tradeoff  what t0 buys and what it costs: mean MMD against seed-to-seed spread, for both
                   starting points. This is the finding the report is built around
  fig_latent       gene space against latent space, with the VAE's own reconstruction of the held-out
                   cells included, which is what makes the latent variance ratios readable
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures" / "report"
CELL_TYPES = ["CD4 T", "CD14 Mono", "B", "CD8 T", "NK", "FCGR3A Mono", "DC"]
METRICS = ["r2_all", "r2_top100", "mmd_top100", "var_ratio_top100"]
TITLES = {"r2_all": "R² of mean expression (all genes)",
          "r2_top100": "R² of mean expression (top 100 DEGs)",
          "mmd_top100": "MMD (top 100 DEGs, lower is better)",
          "var_ratio_top100": "variance ratio (top 100 DEGs, 1 is ideal)"}
LABELS = {
    "control as-is": "control as-is", "gene-space mean shift": "gene-space mean shift", "scGen": "scGen",
    "diffusion (cell type cond.)": "diffusion (from ctrl)",
    "diffusion (no cell type cond.)": "diffusion (no cell type cond.)",
    "diffusion from mean shift": "diffusion (from mean shift)",
    "vae reconstruction": "VAE reconstruction", "latent mean shift": "latent mean shift",
    "latent diffusion": "latent diffusion (from ctrl)",
    "latent diffusion from mean shift": "latent diffusion (from mean shift)",
}
COLORS = {"control as-is": "tab:blue", "gene-space mean shift": "tab:orange", "scGen": "tab:green",
          "diffusion (cell type cond.)": "tab:red", "diffusion (no cell type cond.)": "tab:pink",
          "diffusion from mean shift": "tab:purple", "vae reconstruction": "dimgrey",
          "latent mean shift": "tab:olive", "latent diffusion": "tab:cyan",
          "latent diffusion from mean shift": "navy"}


def grid(folder, guidance=None):
    """Every t0/guidance row of every run of one variant."""
    files = sorted((ROOT / "results" / folder).glob("*/metrics.csv"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df[df["guidance"] == guidance] if guidance is not None else df


def fig_methods(runs, order, path):
    methods = [m for m in order if m in set(runs["method"])]
    mean = runs.groupby(["cell_type", "method"])[METRICS].mean()
    std = runs.groupby(["cell_type", "method"])[METRICS].std().fillna(0)
    cell_types = [c for c in CELL_TYPES if c in mean.index.get_level_values(0)]
    x = np.arange(len(cell_types))
    w = 0.8 / max(len(methods), 1)
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 4.4))
    for ax, col in zip(axes.ravel(), METRICS):
        for i, m in enumerate(methods):
            rows = [(ct, m) for ct in cell_types if (ct, m) in mean.index]
            if not rows:
                continue
            pos = x[[cell_types.index(ct) for ct, _ in rows]] + (i - (len(methods) - 1) / 2) * w
            ax.bar(pos, mean.loc[rows, col], w, yerr=std.loc[rows, col], capsize=1.2,
                   color=COLORS.get(m, "grey"), label=LABELS.get(m, m))
        ax.set_xticks(x)
        ax.set_xticklabels(cell_types, fontsize=8, rotation=25, ha="right")
        ax.set_title(TITLES[col], fontsize=9)
        ax.tick_params(labelsize=8)
        if col == "var_ratio_top100":
            ax.axhline(1.0, color="k", lw=0.8, ls="--", zorder=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(path, dpi=220)
    plt.close(fig)


def fig_t0_tradeoff(baselines, path, guidance=4.0):
    """Left: how good the prediction gets. Right: how reproducible it is. Both against t0."""
    variants = [("diffusion_ct", "diffusion (from ctrl)", "tab:red"),
                ("diffusion_ct_from_mean_shift", "diffusion (from mean shift)", "tab:purple")]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))
    for folder, label, color in variants:
        df = grid(folder, guidance)
        if df.empty:
            continue
        mean = df.groupby("t0")["mmd_top100"].mean()
        spread = df.groupby(["t0", "cell_type"])["r2_all"].std().groupby("t0").mean()
        axes[0].plot(mean.index, mean.values, "o-", color=color, label=label)
        axes[1].plot(spread.index, spread.values, "o-", color=color, label=label)
    for name, color, style in [("gene-space mean shift", "tab:orange", "--"), ("scGen", "tab:green", ":")]:
        if name in baselines.index:
            axes[0].axhline(baselines.loc[name, "mmd_top100"], color=color, ls=style, lw=1.0,
                            label=LABELS.get(name, name))
    axes[0].set_ylabel("MMD (top 100 DEGs)", fontsize=8.5)
    axes[0].set_title("prediction quality", fontsize=9)
    axes[1].set_ylabel("seed-to-seed SD of R² (all genes)", fontsize=8.5)
    axes[1].set_title("reproducibility (lower is more stable)", fontsize=9)
    for ax in axes:
        ax.set_xlabel("t0 (how much noise is added)", fontsize=8.5)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=7, frameon=False)
        ax.grid(lw=0.4, alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def fig_latent(runs, path):
    """Three things the latent variant changes: accuracy, the variance it can produce, and stability.

    The third panel is the point of the figure. In gene space the seed-to-seed spread grows with t0,
    which is what makes the gene-space model unusable at the t0 where it predicts best; in latent space
    the same curve is flat. Dimensionality, input distribution and the pretrained VAE all change at once,
    so the figure shows that the instability is tied to the gene-space setup, not which of those causes it.

    scGen is latent arithmetic in its own VAE, so it is drawn apart as the baseline rather than inside
    either bracket.
    """
    groups = [(None, ["scGen"]),
              ("gene space", ["gene-space mean shift", "diffusion from mean shift"]),
              ("latent space", ["vae reconstruction", "latent mean shift", "latent diffusion",
                                "latent diffusion from mean shift"])]
    present = set(runs["method"])
    groups = [(name, [m for m in ms if m in present]) for name, ms in groups]
    groups = [(name, ms) for name, ms in groups if ms]
    methods = [m for _, ms in groups for m in ms]
    if not methods:
        return False
    short = {"gene-space mean shift": "mean shift", "scGen": "scGen",
             "diffusion from mean shift": "diffusion (shift)",
             "vae reconstruction": "VAE recon.", "latent mean shift": "mean shift",
             "latent diffusion": "diffusion (ctrl)",
             "latent diffusion from mean shift": "diffusion (shift)"}
    agg = runs.groupby("method")[METRICS].agg(["mean", "std"])
    # drawn no wider than it is printed (17 cm), so the tick labels do not shrink on the page
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.2))
    for ax, col in zip(axes, ["mmd_top100", "var_ratio_top100"]):
        pos = np.arange(len(methods))
        ax.bar(pos, [agg.loc[m, (col, "mean")] for m in methods], 0.65,
               yerr=[agg.loc[m, (col, "std")] for m in methods], capsize=2,
               color=[COLORS.get(m, "grey") for m in methods])
        sizes = [len(ms) for _, ms in groups]
        for edge in np.cumsum(sizes)[:-1]:
            ax.axvline(edge - 0.5, color="k", lw=0.8, alpha=0.5)
        ax.set_xticks(pos)
        ax.set_xticklabels([short.get(m, m) for m in methods], fontsize=8, rotation=40,
                           ha="right", rotation_mode="anchor")
        ax.set_title(TITLES[col], fontsize=9)
        ax.tick_params(labelsize=8)
        if col == "var_ratio_top100":
            ax.axhline(1.0, color="k", lw=0.8, ls="--", zorder=0)
        # headroom so the group labels never sit on top of a bar or an error bar
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi * 1.16)
        first = 0
        for (name, ms), n in zip(groups, sizes):
            if name:
                ax.text(first + (n - 1) / 2, hi * 1.13, name, fontsize=6.5, va="top", ha="center")
            first += n

    for folder, label, color, style in [
            ("diffusion_ct", "gene space, from ctrl", "tab:red", "o-"),
            ("diffusion_ct_from_mean_shift", "gene space, from mean shift", "tab:purple", "s-"),
            ("latent_diffusion_ct", "latent space, from ctrl", "tab:cyan", "o-"),
            ("latent_diffusion_ct_from_mean_shift", "latent space, from mean shift", "navy", "s-")]:
        df = grid(folder, 4.0)
        if df.empty:
            continue
        sd = df.groupby(["t0", "cell_type"])["r2_all"].std().groupby("t0").mean()
        axes[2].plot(sd.index, sd.values, style, color=color, label=label, ms=3.5, lw=1.2)
    axes[2].set_xlabel("t0 (how much noise is added)", fontsize=8.5)
    axes[2].set_ylabel("seed-to-seed SD of R² (all genes)", fontsize=8.5)
    axes[2].set_title("reproducibility (lower is more stable)", fontsize=9)
    axes[2].tick_params(labelsize=8)
    # the gene-space curves rise into the upper right, so the legend gets its own band above them
    lo, hi = axes[2].get_ylim()
    axes[2].set_ylim(lo, hi * 1.55)
    axes[2].legend(fontsize=7, frameon=False, loc="upper left")
    axes[2].grid(lw=0.4, alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return True


def main(args):
    FIG.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(ROOT / "results" / "tables" / "diffusion_metrics_all_runs.csv")
    baselines = runs.groupby("method")[METRICS].mean()

    order = ["control as-is", "gene-space mean shift", "scGen", "diffusion (cell type cond.)",
             "diffusion (no cell type cond.)", "diffusion from mean shift"]
    fig_methods(runs[runs["method"].isin(order)], order, FIG / "fig_methods.png")
    fig_t0_tradeoff(baselines, FIG / "fig_t0_tradeoff.png", args.guidance)
    made = fig_latent(runs, FIG / "fig_latent.png")
    print(f"wrote {FIG / 'fig_methods.png'}")
    print(f"wrote {FIG / 'fig_t0_tradeoff.png'}")
    print(f"wrote {FIG / 'fig_latent.png'}" if made else "fig_latent skipped: no latent runs yet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--guidance", type=float, default=4.0,
                        help="guidance weight shown in the t0 figure")
    main(parser.parse_args())
