"""Split the seed-to-seed spread of the diffusion model into a training part and a sampling part.

Running 05_diffusion_holdout.py with three seeds showed that some runs are far worse than others even
though the training loss is the same to four decimals (B seed 0 and CD4 T seed 1 both land at roughly
half the R^2 of their sibling seeds). `--seed` in that script sets one torch seed before the model is
built, so it fixes the weight initialisation, the batch order, the training noise and the sampling noise
all at once, and the three-seed results cannot say which of them is responsible.

This script separates them. For each held-out cell type it trains `--model_seeds` independent models and
draws `--reps` independent SDEdit samples from each one, so the spread within a model (sampling noise)
and the spread between models (initialisation and training trajectory) can be compared directly.

It also records one quantity that needs no held-out labels: the size of the classifier-free guidance
correction, ||eps(stim) - eps(null)|| / ||eps(null)||, on the starting cells. If a failed run is one
where the model never learned a usable stimulation direction for the unseen cell type, that number
should be small exactly for the runs that score badly, which would make a failure detectable in advance.

Writes results/tables/sampling_variability{,_decomposition}.csv and
results/figures/sampling_variability.png.
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scanpy as sc
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.diffusion import load_diffusion_holdout  # noqa: E402
from src.evaluation import dense, evaluate, top_degs  # noqa: E402

dh = load_diffusion_holdout()

METRICS = ["r2_all", "r2_top100", "mmd_top100", "var_ratio_top100"]
SAMPLING_SEED_BASE = 10_000  # kept apart from the model seeds so the two sources stay independent


def prepare(adata, cell_type, device):
    """Everything 05_diffusion_holdout.py sets up before training, for one held-out cell type."""
    is_ct = adata.obs["cell_type"] == cell_type
    held_out = is_ct & (adata.obs["condition"] == "stim")
    train = adata[~held_out]
    x_train = dense(train.X)
    mu, sd = x_train.mean(0), np.maximum(x_train.std(0), 1e-3)

    def to_model_space(x):
        return torch.tensor(np.clip((x - mu) / sd, -10, 10), dtype=torch.float32, device=device)

    cell_types = list(adata.obs["cell_type"].cat.categories)
    x_model = to_model_space(x_train)
    lo, hi = x_model.min(0).values, x_model.max(0).values
    return {
        "x_model": x_model,
        "cond": torch.tensor((train.obs["condition"] == "stim").to_numpy().astype(np.int64), device=device),
        "ct_train": torch.tensor(train.obs["cell_type"].cat.codes.to_numpy().astype(np.int64), device=device),
        "n_ct": len(cell_types),
        "ct_query": cell_types.index(cell_type),
        "x_start": to_model_space(dense(adata[is_ct & (adata.obs["condition"] == "ctrl")].X)),
        "real_stim": adata[held_out],
        "degs": top_degs(adata, cell_type),
        "lo": lo,
        "hi": hi,
        "mu": mu,
        "sd": sd,
        "n_train": int(train.n_obs),
        "n_heldout": int(held_out.sum()),
    }


@torch.no_grad()
def guidance_strength(model, diffusion, x_start, ct_query, t_frac, n_cells=512):
    """How large the classifier-free guidance correction is, relative to the unconditional noise estimate.

    Uses only the starting (control) cells, so it is available without ever looking at the held-out truth.
    """
    xb = x_start[:n_cells]
    step = max(1, round(t_frac * diffusion.T)) - 1
    t = torch.full((len(xb),), step, device=xb.device)
    x = diffusion.add_noise(xb, t, torch.randn_like(xb))
    cts = torch.full_like(t, ct_query)
    eps_stim = model(x, t, torch.full_like(t, dh.STIM), cts)
    eps_null = model(x, t, torch.full_like(t, dh.NULL), cts)
    return float((eps_stim - eps_null).norm(dim=1).mean() / eps_null.norm(dim=1).mean())


def decompose(runs, keys=("cell_type", "t0")):
    """Within-model spread (sampling) against between-model spread (initialisation and training)."""
    rows = []
    for key, g in runs.groupby(list(keys)):
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        for m in METRICS:
            per_model = g.groupby("model_seed")[m]
            within = per_model.std().mean()             # spread across reps, averaged over models
            between = per_model.mean().std()            # spread of the per-model means
            row[f"{m}_within"] = within
            row[f"{m}_between"] = between
            row[f"{m}_ratio"] = between / within if within > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}")
    adata = sc.read_h5ad(ROOT / "data" / "processed" / args.data)
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)

    rows, t_start = [], time.time()
    for cell_type in args.cell_types:
        p = prepare(adata, cell_type, device)
        print(f"\n=== {cell_type}: held out {p['n_heldout']} stim cells, train {p['n_train']} cells ===")
        for model_seed in args.model_seeds:
            torch.manual_seed(model_seed)
            t_train = time.time()
            model, diffusion, losses = dh.train_denoiser(
                p["x_model"], p["cond"], p["ct_train"], p["n_ct"], args, device)
            train_min = (time.time() - t_train) / 60
            for t0 in args.t0:
                strength = guidance_strength(model, diffusion, p["x_start"], p["ct_query"], t0)
                for rep in range(args.reps):
                    torch.manual_seed(SAMPLING_SEED_BASE + rep)
                    z = diffusion.sdedit(model, p["x_start"], t0, dh.STIM, p["ct_query"],
                                         p["lo"], p["hi"], guidance=args.guidance)
                    pred = z.cpu().numpy() * p["sd"] + p["mu"]
                    pred[pred < args.zero_below] = 0
                    row = evaluate({f"t0={t0} rep={rep}": pred}, p["real_stim"].X, adata.var_names, p["degs"])[0]
                    rows.append({"cell_type": cell_type, "model_seed": model_seed, "rep": rep, "t0": t0,
                                 "guidance": args.guidance, "final_loss": round(losses[-1], 4),
                                 "train_minutes": round(train_min, 2), "guidance_strength": round(strength, 4),
                                 **{k: row[k] for k in METRICS}})
            done = pd.DataFrame(rows)
            done = done[(done.cell_type == cell_type) & (done.model_seed == model_seed)]
            print(f"  model seed {model_seed} (loss {losses[-1]:.4f}, {train_min:.1f} min):")
            print(done[["t0", "rep", "guidance_strength"] + METRICS].round(4).to_string(index=False))
            print(f"  elapsed {(time.time() - t_start) / 60:.1f} min")

    runs = pd.DataFrame(rows)
    runs.to_csv(out / "sampling_variability.csv", index=False)
    dec = decompose(runs)
    dec.round(4).to_csv(out / "sampling_variability_decomposition.csv", index=False)

    print("\n=== spread within one trained model (resampling) vs between models (seeds) ===")
    show = ["cell_type", "t0"] + [f"{m}{s}" for m in ("r2_all", "mmd_top100")
                                  for s in ("_within", "_between", "_ratio")]
    print(dec[show].round(4).to_string(index=False))
    print("\nratio > 1 means the seed-to-seed spread comes from training, not from the sampling noise.")

    plot(runs, dec, args)
    print(f"\nwrote {out / 'sampling_variability.csv'} and figures/sampling_variability.png")


def plot(runs, dec, args):
    panels = ["r2_all", "mmd_top100", "guidance_strength"]
    titles = {"r2_all": "R² of mean expression (all genes)",
              "mmd_top100": "MMD (top 100 DEGs, lower is better)",
              "guidance_strength": "‖eps(stim) − eps(null)‖ / ‖eps(null)‖\n(needs no held-out labels)"}
    t0s = sorted(runs["t0"].unique())
    cell_types = list(dict.fromkeys(runs["cell_type"]))
    seeds = sorted(runs["model_seed"].unique())
    colors = plt.cm.tab10(np.linspace(0, 1, 10))

    fig, axes = plt.subplots(len(t0s), len(panels), figsize=(4.0 * len(panels), 3.2 * len(t0s)), squeeze=False)
    for r, t0 in enumerate(t0s):
        for c, col in enumerate(panels):
            ax = axes[r][c]
            sub = runs[runs["t0"] == t0]
            for i, seed in enumerate(seeds):
                s = sub[sub["model_seed"] == seed]
                xpos = [cell_types.index(ct) + (i - (len(seeds) - 1) / 2) * 0.22 for ct in s["cell_type"]]
                ax.scatter(xpos, s[col], s=26, color=colors[i], zorder=3,
                           label=f"model seed {seed}" if r == 0 and c == 0 else None)
            ax.set_xticks(range(len(cell_types)))
            ax.set_xticklabels(cell_types, fontsize=8)
            ax.set_title(f"t0 = {t0:g}: {titles[col]}", fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(axis="y", lw=0.4, alpha=0.4)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(seeds), fontsize=8, frameon=False)
    fig.suptitle(f"Each point is one SDEdit sample ({args.reps} per model, w={args.guidance:g}): "
                 "points of one colour differ only in sampling noise", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(ROOT / "results" / "figures" / "sampling_variability.png", dpi=200)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="kang_ifnb_hvg2000.h5ad")
    parser.add_argument("--cell_types", nargs="+", default=["CD4 T", "B", "CD8 T"],
                        help="CD4 T and B each had one bad seed; CD8 T was stable and acts as a control")
    parser.add_argument("--model_seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--reps", type=int, default=3, help="SDEdit samples drawn from each trained model")
    parser.add_argument("--t0", type=float, nargs="+", default=[0.1, 0.4],
                        help="0.1 barely leaves the starting cells, 0.4 is the operating point")
    parser.add_argument("--guidance", type=float, default=4.0)
    # the training settings below have to match 05_diffusion_holdout.py
    parser.add_argument("--T", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--n_blocks", type=int, default=4)
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument("--p_uncond", type=float, default=0.1)
    parser.add_argument("--zero_below", type=float, default=0.0)
    main(parser.parse_args())
