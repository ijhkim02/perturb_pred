"""Hold out the stimulated cells of one cell type and predict them with a conditional diffusion model (SDEdit).

The model is trained on log-normalized expression (2,000 HVGs, standardized per gene) of all remaining cells,
conditioned on ctrl/stim and, with --cell_type_cond, also on the cell type. Prediction: noise the starting
cells up to step t0*T and denoise them back under the stim condition. The starting cells are the held-out
cell type's control cells, or (--start) those cells after the mean shift baseline or the scGen prediction.
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import dense, evaluate, top_degs  # noqa: E402

CTRL, STIM, NULL = 0, 1, 2


def cosine_betas(T, s=0.008):
    t = torch.arange(T + 1, dtype=torch.float64) / T
    abar = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    return (1 - abar[1:] / abar[:-1]).clamp(max=0.999).float()


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=1)


class Denoiser(nn.Module):
    """MLP that predicts the added noise from (noisy expression, timestep, condition, cell type)."""

    def __init__(self, n_genes, n_cell_types, hidden=1024, n_blocks=4, t_dim=128):
        super().__init__()
        self.t_dim = t_dim
        self.inp = nn.Linear(n_genes, hidden)
        self.t_mlp = nn.Sequential(nn.Linear(t_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.c_emb = nn.Embedding(3, hidden)  # ctrl, stim, and a null label for classifier-free guidance
        self.ct_emb = nn.Embedding(n_cell_types + 1, hidden)  # the last index means "cell type not given"
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(n_blocks))
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, n_genes))

    def forward(self, x, t, c, ct):
        emb = self.t_mlp(timestep_embedding(t, self.t_dim)) + self.c_emb(c) + self.ct_emb(ct)
        h = self.inp(x)
        for block in self.blocks:
            h = h + block(h + emb)
        return self.out(h)


class Diffusion:
    def __init__(self, T, device):
        self.T = T
        self.betas = cosine_betas(T).to(device)
        self.alphas = 1 - self.betas
        self.abar = torch.cumprod(self.alphas, 0)

    def add_noise(self, x0, t, eps):
        a = self.abar[t][:, None]
        return a.sqrt() * x0 + (1 - a).sqrt() * eps

    @torch.no_grad()
    def sdedit(self, model, x0, t0, cond, ct, lo, hi, guidance=1.0, batch_size=4096):
        """Noise x0 up to step t0*T, then run the reverse process back to step 0 under `cond` and `ct`.

        The clean sample predicted at each step is clipped to the per-gene range [lo, hi] of the training
        data; without this the samples blew up for t0 >= 0.5.
        """
        k = max(1, round(t0 * self.T))
        out = []
        for xb in x0.split(batch_size):
            n = len(xb)
            x = self.add_noise(xb, torch.full((n,), k - 1, device=xb.device), torch.randn_like(xb))
            c = torch.full((n,), cond, device=xb.device)
            null = torch.full((n,), NULL, device=xb.device)
            cts = torch.full((n,), ct, device=xb.device)
            for i in reversed(range(k)):
                t = torch.full((n,), i, device=xb.device)
                eps = model(x, t, c, cts)
                if guidance != 1.0:
                    eps_null = model(x, t, null, cts)
                    eps = eps_null + guidance * (eps - eps_null)
                x0_hat = ((x - (1 - self.abar[i]).sqrt() * eps) / self.abar[i].sqrt()).clamp(lo, hi)
                if i == 0:
                    x = x0_hat
                    break
                abar_prev = self.abar[i - 1]
                mean = (abar_prev.sqrt() * self.betas[i] * x0_hat
                        + self.alphas[i].sqrt() * (1 - abar_prev) * x) / (1 - self.abar[i])
                var = self.betas[i] * (1 - abar_prev) / (1 - self.abar[i])
                x = mean + var.sqrt() * torch.randn_like(x)
            out.append(x)
        return torch.cat(out)


def train_denoiser(x, cond, ct, n_cell_types, args, device):
    model = Denoiser(x.shape[1], n_cell_types, hidden=args.hidden, n_blocks=args.n_blocks).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    diffusion = Diffusion(args.T, device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * math.ceil(len(x) / args.batch_size))
    losses = []
    for _ in range(args.epochs):
        total = torch.zeros((), device=device)
        for idx in torch.randperm(len(x), device=device).split(args.batch_size):
            x0, c, cts = x[idx], cond[idx].clone(), ct[idx].clone()
            c[torch.rand(len(c), device=device) < args.p_uncond] = NULL
            cts[torch.rand(len(cts), device=device) < args.p_uncond] = n_cell_types
            t = torch.randint(0, args.T, (len(x0),), device=device)
            eps = torch.randn_like(x0)
            loss = F.mse_loss(model(diffusion.add_noise(x0, t, eps), t, c, cts), eps)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                for p_ema, p in zip(ema.parameters(), model.parameters()):
                    p_ema.lerp_(p, 1 - args.ema)
            total += loss.detach() * len(idx)
        losses.append(total.item() / len(x))
    return ema.eval(), diffusion, losses


def plot_sweep(metrics, ref, ct, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    cols = [("r2_top100", "R² (top 100 DEGs)"), ("mmd_top100", "MMD (top 100 DEGs)"),
            ("var_ratio_top100", "variance ratio (pred / real)")]
    for ax, (col, label) in zip(axes, cols):
        for (w, sub), color in zip(metrics.groupby("guidance"), ["tab:red", "tab:purple", "tab:brown", "tab:pink"]):
            ax.plot(sub["t0"], sub[col], "o-", c=color, label=f"diffusion (w={w:g})")
        if ref is not None:
            for name, color in [("gene-space mean shift", "tab:orange"), ("scGen", "tab:green")]:
                if name in ref.index and col in ref.columns:
                    ax.axhline(ref.loc[name, col], ls="--", c=color, label=name)
        ax.set_xlabel("SDEdit strength t0")
        ax.set_ylabel(label)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Held-out cell type: {ct}")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_umap(groups, path, title):
    combined = ad.concat({name: ad.AnnData(x) for name, x in groups.items()}, label="group", index_unique="-")
    sc.pp.pca(combined, n_comps=30)
    sc.pp.neighbors(combined)
    sc.tl.umap(combined, random_state=0)
    xy = combined.obsm["X_umap"]
    fig, axes = plt.subplots(1, len(groups), figsize=(3 * len(groups), 3.2))
    for ax, name in zip(axes, groups):
        mask = (combined.obs["group"] == name).to_numpy()
        ax.scatter(xy[:, 0], xy[:, 1], s=0.5, c="lightgray", rasterized=True)
        ax.scatter(xy[mask, 0], xy[mask, 1], s=0.8, c="tab:red", rasterized=True)
        ax.set_title(name, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    adata = sc.read_h5ad(ROOT / "data" / "processed" / args.data)
    ct = args.cell_type
    tag = f"{ct.replace(' ', '_')}_seed{args.seed}"
    variant = "diffusion" + ("_ct" if args.cell_type_cond else "") + ("" if args.start == "ctrl" else f"_from_{args.start}")
    out_dir = ROOT / "results" / variant / tag
    fig_dir = ROOT / "results" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    is_ct = adata.obs["cell_type"] == ct
    held_out = is_ct & (adata.obs["condition"] == "stim")
    train = adata[~held_out]
    real_stim = adata[held_out]
    real_ctrl = adata[is_ct & (adata.obs["condition"] == "ctrl")]
    print(f"held out: {ct} stim ({int(held_out.sum())} cells), train: {train.n_obs} cells")

    x_train = dense(train.X)
    mu, sd = x_train.mean(0), np.maximum(x_train.std(0), 1e-3)

    def to_model_space(x):
        return torch.tensor(np.clip((x - mu) / sd, -10, 10), dtype=torch.float32, device=device)

    def to_expression(z):
        x = z * sd + mu
        x[x < args.zero_below] = 0
        return x

    # without --cell_type_cond every cell gets the "not given" cell type label
    cell_types = list(adata.obs["cell_type"].cat.categories)
    n_ct = len(cell_types)
    ct_train = train.obs["cell_type"].cat.codes.to_numpy().astype(np.int64)
    if not args.cell_type_cond:
        ct_train[:] = n_ct
    ct_query = cell_types.index(ct) if args.cell_type_cond else n_ct

    x_model = to_model_space(x_train)
    lo, hi = x_model.min(0).values, x_model.max(0).values
    cond = torch.tensor((train.obs["condition"] == "stim").to_numpy().astype(np.int64), device=device)
    t_start = time.time()
    model, diffusion, losses = train_denoiser(x_model, cond, torch.tensor(ct_train, device=device), n_ct, args, device)
    train_min = (time.time() - t_start) / 60

    if args.start == "scgen":
        start = dense(sc.read_h5ad(ROOT / "results" / "scgen" / tag / "pred.h5ad").X)
    elif args.start == "mean_shift":
        rest = train[train.obs["cell_type"] != ct]
        shift = (dense(rest[rest.obs["condition"] == "stim"].X).mean(0)
                 - dense(rest[rest.obs["condition"] == "ctrl"].X).mean(0))
        start = dense(real_ctrl.X) + shift
    else:
        start = dense(real_ctrl.X)
    x_start = to_model_space(start)
    degs = top_degs(adata, ct)
    rows, umap_preds = [], {}
    for w in args.guidance:
        for t0 in args.t0:
            z = diffusion.sdedit(model, x_start, t0, STIM, ct_query, lo, hi, guidance=w)
            pred = to_expression(z.cpu().numpy())
            row = evaluate({f"{variant} t0={t0} w={w:g}": pred}, real_stim.X, adata.var_names, degs)[0]
            rows.append({"cell_type": ct, "seed": args.seed, "t0": t0, "guidance": w, **row})
            if w == args.guidance[0] and t0 in args.umap_t0:
                umap_preds[f"pred t0={t0}"] = pred
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    print(metrics.drop(columns=["method"]).round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.plot(losses)
    ax.set_xlabel("epoch")
    ax.set_ylabel("noise prediction MSE")
    ax.set_title(f"diffusion training (held out: {ct} stim)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "loss_curve.png", dpi=150)
    plt.close(fig)

    ref_file = ROOT / "results" / "scgen" / tag / "metrics.csv"
    ref = pd.read_csv(ref_file).set_index("method") if ref_file.exists() else None
    plot_sweep(metrics, ref, ct, fig_dir / f"{variant}_{tag}_t0_sweep.png")

    if not args.no_umap:
        others = adata[(adata.obs["condition"] == "stim") & ~is_ct]
        others = others[rng.choice(others.n_obs, min(3000, others.n_obs), replace=False)]
        groups = {"real ctrl": dense(real_ctrl.X), "real stim": dense(real_stim.X), **umap_preds,
                  "other cell types, stim": dense(others.X)}
        plot_umap(groups, fig_dir / f"{variant}_{tag}_umap.png",
                  f"{ct}: real vs diffusion predictions (w={args.guidance[0]:g})")

    info = {
        "cell_type": ct, "seed": args.seed, "n_train_cells": int(train.n_obs),
        "n_heldout_cells": int(held_out.sum()), "train_minutes": round(train_min, 2),
        "final_loss": round(losses[-1], 4),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        **{k: v for k, v in vars(args).items() if k not in ("cell_type", "seed")},
    }
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell_type", default="CD4 T")
    parser.add_argument("--data", default="kang_ifnb_hvg2000.h5ad")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cell_type_cond", action="store_true", help="also condition the model on the cell type")
    parser.add_argument("--start", default="ctrl", choices=["ctrl", "mean_shift", "scgen"],
                        help="cells that SDEdit starts from (scgen needs results/scgen/<run>/pred.h5ad)")
    parser.add_argument("--T", type=int, default=1000, help="number of diffusion steps")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--n_blocks", type=int, default=4)
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument("--p_uncond", type=float, default=0.1, help="label dropout for classifier-free guidance")
    parser.add_argument("--t0", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])
    parser.add_argument("--guidance", type=float, nargs="+", default=[1.0, 2.0, 4.0],
                        help="classifier-free guidance weights (1 = plain conditional model)")
    parser.add_argument("--zero_below", type=float, default=0.0,
                        help="generated values below this are set to 0 (log-normalized scale)")
    parser.add_argument("--umap_t0", type=float, nargs="+", default=[0.2, 0.5, 1.0])
    parser.add_argument("--no_umap", action="store_true",
                        help="skip the UMAP figure; it is the slowest part and the batch runs do not need it")
    main(parser.parse_args())
