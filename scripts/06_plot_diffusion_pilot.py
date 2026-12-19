"""R² vs MMD of the diffusion pilot runs (seed 0) next to the baselines and scGen, one panel per cell type."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASELINES = [("control as-is", "tab:blue"), ("gene-space mean shift", "tab:orange"), ("scGen", "tab:green")]
VARIANTS = [("diffusion_ct", "diffusion from ctrl", "tab:red"),
            ("diffusion_ct_from_mean_shift", "diffusion from mean shift", "tab:purple"),
            ("diffusion_ct_from_scgen", "diffusion from scGen", "tab:brown")]


def main(args):
    fig, axes = plt.subplots(1, len(args.cell_types), figsize=(3.4 * len(args.cell_types), 3.5))
    for ax, ct in zip(axes, args.cell_types):
        tag = f"{ct.replace(' ', '_')}_seed{args.seed}"
        ref = pd.read_csv(ROOT / "results" / "scgen" / tag / "metrics.csv").set_index("method")
        for name, color in BASELINES:
            ax.scatter(ref.loc[name, "r2_top100"], ref.loc[name, "mmd_top100"], s=60, marker="s", c=color,
                       label=name, zorder=3)
        for folder, label, color in VARIANTS:
            path = ROOT / "results" / folder / tag / "metrics.csv"
            if not path.exists():
                continue
            m = pd.read_csv(path)
            m = m[(m["guidance"] == args.guidance) & (m["t0"] <= args.max_t0)].sort_values("t0")
            ax.plot(m["r2_top100"], m["mmd_top100"], "o-", ms=3.5, c=color, label=label)
            for _, row in m.iloc[[0, -1]].iterrows():
                ax.annotate(f"{row['t0']:g}", (row["r2_top100"], row["mmd_top100"]), fontsize=7, color=color,
                            xytext=(3, 3), textcoords="offset points")
        ax.set_title(ct, fontsize=10)
        ax.set_xlabel("R² (top 100 DEGs), higher is better", fontsize=8.5)
        ax.set_ylabel("MMD (top 100 DEGs), lower is better", fontsize=8.5)
        ax.tick_params(labelsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(f"Diffusion pilot (seed {args.seed}, guidance w={args.guidance:g}; numbers on the lines are t0)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(ROOT / "results" / "figures" / "diffusion_pilot.png", dpi=200)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell_types", nargs="+", default=["CD4 T", "CD14 Mono", "B"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--guidance", type=float, default=4.0)
    parser.add_argument("--max_t0", type=float, default=0.6)
    main(parser.parse_args())
