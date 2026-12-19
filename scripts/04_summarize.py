"""Collect metrics from every held-out run into one table and one figure."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["control as-is", "gene-space mean shift", "scGen"]
COLORS = ["tab:blue", "tab:orange", "tab:green"]
CELL_TYPES = ["CD4 T", "CD14 Mono", "B", "CD8 T", "NK", "FCGR3A Mono", "DC"]
METRICS = ["r2_all", "r2_top100", "mmd_top100", "var_ratio_top100"]


def main():
    files = sorted((ROOT / "results" / "scgen").glob("*/metrics.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "holdout_metrics_all_runs.csv", index=False)

    summary = df.groupby(["cell_type", "method"])[METRICS].agg(["mean", "std"]).round(4)
    summary.to_csv(out / "holdout_metrics_summary.csv")
    print(summary.to_string())

    mean = df.groupby(["cell_type", "method"])[METRICS].mean()
    std = df.groupby(["cell_type", "method"])[METRICS].std().fillna(0)
    x = np.arange(len(CELL_TYPES))
    w = 0.26
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4))
    for ax, col, label in [(axes[0], "r2_top100", "R² of mean expression (top 100 DEGs)"),
                           (axes[1], "mmd_top100", "MMD (top 100 DEGs, lower is better)")]:
        for i, (m, color) in enumerate(zip(METHODS, COLORS)):
            rows = [(ct, m) for ct in CELL_TYPES]
            ax.bar(x + (i - 1) * w, mean.loc[rows, col], w, yerr=std.loc[rows, col],
                   capsize=2, color=color, label=m)
        ax.set_xticks(x)
        ax.set_xticklabels(CELL_TYPES, fontsize=8.5, rotation=20)
        ax.set_ylabel(label, fontsize=9)
    axes[0].set_ylim(0, 1)
    axes[0].legend(fontsize=8, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.02))
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "holdout_summary.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
